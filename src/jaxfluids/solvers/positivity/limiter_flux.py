from typing import Dict, Tuple, Union

import jax
import jax.numpy as jnp

from jaxfluids.config import precision
from jaxfluids.data_types.numerical_setup import NumericalSetup
from jaxfluids.data_types.ml_buffers import MachineLearningSetup
from jaxfluids.diffuse_interface.diffuse_interface_handler import DiffuseInterfaceHandler
from jaxfluids.domain.domain_information import DomainInformation 
from jaxfluids.equation_manager import EquationManager
from jaxfluids.materials.material_manager import MaterialManager

from jaxfluids.data_types.numerical_setup import NumericalSetup
from jaxfluids.data_types.numerical_setup.conservatives import (
    ConvectiveFluxesSetup, PositivitySetup, HighOrderGodunovSetup)
from jaxfluids.data_types.numerical_setup.diffuse_interface import DiffuseInterfaceSetup, THINCSetup

from jaxfluids.solvers.convective_fluxes.flux_splitting_scheme import (
    global_lf_speed_4eqm, make_flux_splitting_stencil)
from jaxfluids.solvers.convective_fluxes.high_order_godunov import HighOrderGodunov
from jaxfluids.solvers.riemann_solvers import (
    HLLC, LaxFriedrichs, LaxFriedrichsAD, SigmoidHLLC, SmoothHLLC, SmoothRusanov, signal_speed_Einfeldt)
from jaxfluids.stencils.reconstruction.shock_capturing.weno import WENO1
from jaxfluids.stencils.reconstruction.central.central_2 import CentralSecondOrderReconstruction

Array = jax.Array

class PositivityLimiterFlux:
    """The PositivityLimiterFlux class implementes functionality
    which ensures that numerical fluxes lead to admissible states
    after temporal integration.

    #TODO rewrite such that integrate_positivity is called at a single
    place for all types of equations, only check_admissability() then
    distinguishes between equation types

    """

    def __init__(
            self,
            domain_information: DomainInformation,
            material_manager: MaterialManager,
            equation_manager: EquationManager,
            numerical_setup: NumericalSetup,
            diffuse_interface_handler: DiffuseInterfaceHandler = None,
            ) -> None:
        self.eps = precision.get_flux_limiter_eps()
        
        self.equation_manager = equation_manager
        self.equation_information = equation_manager.equation_information
        self.material_manager = material_manager
        self.domain_information = domain_information
        
        positivity_setup = numerical_setup.conservatives.positivity
        convective_setup = numerical_setup.conservatives.convective_fluxes
        self.positivity_flux_limiter = positivity_setup.flux_limiter
        self.partition_type = positivity_setup.flux_partition
        self.smooth_eta = getattr(convective_setup.godunov, "smooth_eta", 0.01)
        if self.positivity_flux_limiter == "NASA-SMOOTH":
            if self.equation_information.equation_type != "DIFFUSE-INTERFACE-4EQM":
                raise NotImplementedError("NASA-SMOOTH currently requires ideal-gas 4EQM")
            materials = self.material_manager.diffuse_4eqm_mixture.materials.values()
            if any(float(m.pb) != 0.0 or float(getattr(m, "q", 0.0)) != 0.0
                   or float(getattr(m, "b", 0.0)) != 0.0 for m in materials):
                raise NotImplementedError("NASA-SMOOTH requires zero background pressure/energy shift/covolume")
            self.internal_energy_floor = 2*self.eps.pressure * max(
                float(m.cp/m.gamma/m.R) for m in materials)
        
        splitting = convective_setup.flux_splitting
        godunov = convective_setup.godunov
        self.is_lf_godunov = godunov is not None and issubclass(godunov.riemann_solver, LaxFriedrichs)
        self.velocity_magnitude = (LaxFriedrichsAD.velocity_magnitude
                                   if godunov is not None and godunov.riemann_solver is LaxFriedrichsAD
                                   else jnp.abs)
        self.glf_stencil_size = None
        if splitting is not None and splitting.flux_splitting == "GLF":
            stencil = make_flux_splitting_stencil(
                splitting.reconstruction_stencil, domain_information)
            self.glf_stencil_size = stencil._stencil_size
            self.convective_flux_solver_positive = LaxFriedrichs(
                material_manager, equation_manager, signal_speed=None)
        else:
            self.convective_flux_solver_positive = self._make_godunov_fallback(convective_setup)
        
        self.equation_type = self.equation_information.equation_type
        self.ids_mass = self.equation_information.ids_mass
        self.s_mass = self.equation_information.s_mass
        self.vel_ids = self.equation_information.ids_velocity
        self.vel_slices = self.equation_information.s_velocity
        self.ids_energy = self.equation_information.ids_energy
        self.s_energy = self.equation_information.s_energy
        self.ids_volume_fraction = self.equation_information.ids_volume_fraction
        self.s_volume_fraction = self.equation_information.s_volume_fraction

        nh_cons = domain_information.nh_conservatives
        self.dim = domain_information.dim
        self.active_axes_indices = domain_information.active_axes_indices
        self.is_parallel = domain_information.is_parallel
        self.split_factors = domain_information.split_factors
        self.is_mesh_stretching = domain_information.is_mesh_stretching
        self.is_parallel = domain_information.is_parallel
        self.nhx, self.nhy, self.nhz = domain_information.domain_slices_conservatives
        self.nhx_, self.nhy_, self.nhz_ = domain_information.domain_slices_geometry
        self.nhx__, self.nhy__, self.nhz__ = domain_information.domain_slices_conservatives_to_geometry

        self.central_second_order_reconstruction_stencil = CentralSecondOrderReconstruction(
            self.domain_information.nh_conservatives,
            self.domain_information.inactive_axes)

        # SLICES FOR MINUS, PLUS
        if self.equation_information.levelset_model:
            nh_geometry = domain_information.nh_geometry
            self.cons_positivity_slices = [ 
                [jnp.s_[...,nh_geometry:-nh_geometry+1,self.nhy_,self.nhz_], jnp.s_[...,nh_geometry-1:-nh_geometry,self.nhy_,self.nhz_]],
                [jnp.s_[...,self.nhx_,nh_geometry:-nh_geometry+1,self.nhz_], jnp.s_[...,self.nhx_,nh_geometry-1:-nh_geometry,self.nhz_]],
                [jnp.s_[...,self.nhx_,self.nhy_,nh_geometry:-nh_geometry+1], jnp.s_[...,self.nhx_,self.nhy_,nh_geometry-1:-nh_geometry]],
            ]
        else:
            self.cons_positivity_slices = [ 
                [jnp.s_[...,nh_cons:-nh_cons+1,self.nhy,self.nhz], jnp.s_[...,nh_cons-1:-nh_cons,self.nhy,self.nhz]],
                [jnp.s_[...,self.nhx,nh_cons:-nh_cons+1,self.nhz], jnp.s_[...,self.nhx,nh_cons-1:-nh_cons,self.nhz]],
                [jnp.s_[...,self.nhx,self.nhy,nh_cons:-nh_cons+1], jnp.s_[...,self.nhx,self.nhy,nh_cons-1:-nh_cons]],
            ]

        self.mesh_positivity_slices = [ 
            [jnp.s_[...,nh_cons:-nh_cons+1,:,:], jnp.s_[...,nh_cons-1:-nh_cons,:,:]],
            [jnp.s_[...,:,nh_cons:-nh_cons+1,:], jnp.s_[...,:,nh_cons-1:-nh_cons,:]],
            [jnp.s_[...,:,:,nh_cons:-nh_cons+1], jnp.s_[...,:,:,nh_cons-1:-nh_cons]],
        ]

    def _make_godunov_fallback(self, convective_setup: ConvectiveFluxesSetup) -> HighOrderGodunov:
        high_order = convective_setup.godunov
        smooth_five = (self.equation_information.equation_type == "DIFFUSE-INTERFACE-5EQM"
                       and high_order is not None
                       and high_order.riemann_solver in (SmoothRusanov, SmoothHLLC))
        use_primary_solver = self.is_lf_godunov or smooth_five or (
            high_order is not None and high_order.riemann_solver is SigmoidHLLC)
        godunov_setup = HighOrderGodunovSetup(
            riemann_solver=high_order.riemann_solver if use_primary_solver else HLLC,
            signal_speed=high_order.signal_speed if use_primary_solver else signal_speed_Einfeldt,
            reconstruction_stencil=WENO1,
            split_reconstruction=None,
            reconstruction_variable="PRIMITIVE",
            frozen_state=None,
            catum_setup=None,
            smooth_eta=high_order.smooth_eta if use_primary_solver else 0.01,
            is_double_flux=convective_setup.is_double_flux,
        )
        convective_setup = ConvectiveFluxesSetup(
            convective_solver=HighOrderGodunov, godunov=godunov_setup)
        positivity_setup = PositivitySetup(
            flux_limiter=None,
            flux_partition="UNIFORM",
            is_interpolation_limiter=False,
            limit_velocity=False,
            is_thinc_interpolation_limiter=False,
            is_volume_fraction_limiter=False,
            is_acdi_flux_limiter=False)
        thinc_setup = THINCSetup(
            is_thinc_reconstruction=False,
            thinc_type=None,
            interface_treatment=None,
            interface_projection=None,
            interface_parameter=None,
            volume_fraction_threshold=None)
        diffuse_setup = DiffuseInterfaceSetup(
            None, None, False, None, None, thinc_setup, None)
        return HighOrderGodunov(
            convective_fluxes_setup=convective_setup,
            positivity_setup=positivity_setup,
            diffuse_interface_setup=diffuse_setup,
            material_manager=self.material_manager,
            domain_information=self.domain_information,
            equation_manager=self.equation_manager,
            diffuse_interface_handler=None,
            positivity_handler=None)

    def _compute_fallback_flux(
            self, primitives: Array, conservatives: Array, axis: int,
            curvature: Array | None, ml_setup: MachineLearningSetup | None,
            frozen_eos: Array | None, glf_speed: Array | None = None,
        ) -> Tuple[Array, Array | None, Array | None]:
        if self.glf_stencil_size is not None:
            # Use the high-order stencil to bound the wave speed and the
            # two cells adjacent to the face for the first-order states.
            if glf_speed is None:
                glf_speed = global_lf_speed_4eqm(
                    primitives, axis, self.material_manager, self.equation_information,
                    self.domain_information, self.glf_stencil_size,
                    is_double_flux=frozen_eos is not None)
            right, left = self.cons_positivity_slices[axis]
            face_eos = None if frozen_eos is None else jnp.stack((frozen_eos[left], frozen_eos[right]))
            return self.convective_flux_solver_positive.solve_riemann_problem_xi(
                primitives[left], primitives[right], conservatives[left],
                conservatives[right], axis, frozen_eos=face_eos, dissipation_speed=glf_speed)

        flux, velocity, alpha, *_ = self.convective_flux_solver_positive.compute_flux_xi(
            primitives, conservatives, axis,
            curvature=curvature, ml_setup=ml_setup, frozen_eos=frozen_eos)
        return flux, velocity, alpha

    def compute_positivity_preserving_flux(
            self, 
            flux_xi_convective: Array, 
            u_hat_xi: Array,
            alpha_hat_xi: Array,
            primitives: Array,
            conservatives: Array,
            temperature: Array,
            levelset: Array,
            volume_fraction: Array, 
            apertures: Array, 
            curvature: Array, 
            physical_timestep_size: float, 
            axis: int, 
            ml_setup: MachineLearningSetup = None,
            return_diagnostics: bool = False,
            return_masks: bool = False,
            frozen_eos: Array = None,
        ) -> Tuple[Array, Array]:
        """Computes a positivity-preserving flux if the current convective flux 
        violates positivity. Two positivity-preserving methdods are implemented:

        1) Hu, Adams & Shu (HAS)
        2) Simplified version of HAS 
        3) Wong et al. NASA

        Consists of two main steps:

        1)  a) Pseudo-integration
            b) Check on density/partial density/volume_fraction
            c) Flux limiting
        2)  a) Pseudo-integration
            b) Check on pressure/internal energy/speed of sound
            c) Flux limiting

        :param flux_xi_convective: Buffer of the convectivce flux in xi direction.
        :type flux_xi_convective: Array
        :param primitives: Buffer of primitive variables
        :type primitives: Array
        :param conservatives: Buffer of conservative variables
        :type conservatives: Array
        :param physical_timestep_size: Current physical time step size
        :type physical_timestep_size: float
        :param axis: Spatial direction
        :type axis: int
        :param ml_setup: Dictionary of ML parameters, defaults to None
        :type ml_setup: MachineLearningSetup, optional
        :return: Buffer of positivity-preserving flux
        :rtype: Array
        """
        slice_minus = self.cons_positivity_slices[axis][0]  # i+1 -
        slice_plus = self.cons_positivity_slices[axis][1]   #  i  +
        is_double_flux = frozen_eos is not None
        use_frozen_glf = is_double_flux and self.glf_stencil_size is not None
        physical_conservatives = conservatives
        face_eos = (None, None)
        if is_double_flux:
            face_eos = (frozen_eos[slice_minus], frozen_eos[slice_plus])
            conservatives = self.equation_manager.get_conservatives_from_primitives(primitives, frozen_eos)

        positivity_count = 0
        diagnostics = jnp.zeros(8, dtype=flux_xi_convective.dtype)
        masks = None

        glf_speed = None
        if use_frozen_glf:
            speeds = {direction: global_lf_speed_4eqm(
                primitives, direction, self.material_manager, self.equation_information,
                self.domain_information, self.glf_stencil_size, is_double_flux=True)
                for direction in self.active_axes_indices}
            glf_speed = speeds[axis]
            rate = sum(speeds[direction] / dx for direction, dx in
                       zip(self.active_axes_indices, self.domain_information.smallest_cell_sizes))
            # With weights proportional to a_n/dx_n, lambda_pos * a_n is
            # the total stage CFL in every direction.
            lambda_pos = physical_timestep_size * rate / glf_speed
        else:
            one_cell_sizes_halos = self.domain_information.get_device_one_cell_sizes_halos()
            one_cell_sizes_halos_xi = one_cell_sizes_halos[axis]
            one_sigma_xi = self.compute_partition(primitives, one_cell_sizes_halos, axis)
            lambda_pos = physical_timestep_size * one_cell_sizes_halos_xi * one_sigma_xi

        if self.equation_information.is_compute_temperature:
            temperature_cf = self.central_second_order_reconstruction_stencil.reconstruct_xi(temperature, axis)
        else:
            temperature_cf = None

        # POSITIVITY FIX BASED ON HU, ADAMS, SHU
        if self.positivity_flux_limiter == "HAS":
            # TODO NEEDS UPDATE

            flux_xi_convective_pos, _, _ = self._compute_fallback_flux(
                primitives, conservatives, axis, None, ml_setup, None)

            # FIRST INTEGRATION CHECK - DENSITY
            U_minus = conservatives[slice_minus] + 2 * lambda_pos * flux_xi_convective
            U_minus_LF = conservatives[slice_minus] + 2 * lambda_pos * flux_xi_convective_pos
            theta_minus = jnp.where(U_minus[0] < self.eps.density,
                (self.eps.density - U_minus_LF[0]) / (U_minus[0] - U_minus_LF[0]),
                1.0)

            U_plus = conservatives[slice_plus] - 2 * lambda_pos * flux_xi_convective
            U_plus_LF = conservatives[slice_plus] - 2 * lambda_pos * flux_xi_convective_pos
            theta_plus = jnp.where(U_plus[0] < self.eps.density, 
                (self.eps.density - U_plus_LF[0]) / (U_plus[0] - U_plus_LF[0]), 
                1.0)
            
            theta_rho = jnp.minimum(theta_minus, theta_plus)
            
            flux_xi_convective = (1 - theta_rho) * flux_xi_convective_pos + theta_rho * flux_xi_convective

            # SECOND INTEGRATION CHECK - PRESSURE
            U_minus = conservatives[slice_minus] + 2 * lambda_pos * flux_xi_convective
            W_minus = self.equation_manager.get_primitives_from_conservatives(U_minus)
            W_minus_LF = self.equation_manager.get_primitives_from_conservatives(U_minus_LF)
            theta_minus = jnp.where(W_minus[4] < self.eps.pressure, (self.eps.pressure - W_minus_LF[4]) / (W_minus[4] - W_minus_LF[4]), 1.0)

            U_plus = conservatives[slice_plus] - 2 * lambda_pos * flux_xi_convective
            W_plus = self.equation_manager.get_primitives_from_conservatives(U_plus)
            W_plus_LF = self.equation_manager.get_primitives_from_conservatives(U_plus_LF)
            theta_plus = jnp.where(W_plus[4] < self.eps.pressure, (self.eps.pressure - W_plus_LF[4]) / (W_plus[4] - W_plus_LF[4]), 1.0)
            
            theta_p = jnp.minimum(theta_minus, theta_plus)
            positivity_count = jnp.sum(1 - jnp.minimum(theta_rho, theta_p))
            
            flux_xi_convective = (1 - theta_p) * flux_xi_convective_pos + theta_p * flux_xi_convective

        # SIMPLE - SIMPLIFIED POSITIVITY FIX BASED ON HU ET AL. - BINARY SWITCH BETWEEN HIGH-ORDER AND POSITIVE FLUX
        # NASA   - POSITIVITY FIX ACCORDING TO WONG ET AL. 2021 - BINARY SWITCH BETWEEN HIGH-ORDER AND POSITIVE FLUX
        if self.positivity_flux_limiter in ["SIMPLE", "NASA", "NASA-SMOOTH"]:
            # Evaluate first-order positivity preserving flux
            # LaxFriedrichs applies the energy shifts to physical states.
            fallback_conservatives = physical_conservatives if use_frozen_glf else conservatives
            flux_xi_convective_pos, u_hat_xi_pos, alpha_hat_xi_pos = self._compute_fallback_flux(
                primitives, fallback_conservatives, axis, curvature, ml_setup, frozen_eos, glf_speed)

            if self.equation_type == "TWO-PHASE-LS":
                # NOTE Volume fraction & apertures are stacked 
                # such that they have shape = (2,Nx,Ny,Nz)
                volume_fraction = jnp.stack([volume_fraction, 1.0 - volume_fraction], axis=0)
                apertures = apertures[...,self.nhx_,self.nhy_,self.nhz_]
                apertures = jnp.stack([apertures, 1.0 - apertures], axis=0)
            elif self.equation_information.is_solid_levelset:
                apertures = apertures[...,self.nhx_,self.nhy_,self.nhz_]
            else:
                volume_fraction = apertures = None

            smooth_density = smooth_pressure = None
            if self.positivity_flux_limiter == "NASA-SMOOTH":
                flux_xi_convective, u_hat_xi, smooth_density, smooth_pressure = self._smooth_flux_blend(
                    flux_xi_convective, flux_xi_convective_pos, u_hat_xi, u_hat_xi_pos,
                    conservatives, primitives, lambda_pos, axis)

            # FIRST INTEGRATION CHECK - DENSITY & PARTIAL DENSITIES
            U_minus, U_plus = self.integrate_positivity(
                conservatives=conservatives,
                primitives=primitives,
                lambda_pos=lambda_pos,
                flux_xi_convective=flux_xi_convective,
                u_hat_xi=u_hat_xi,
                axis=axis,
                volume_fraction=volume_fraction,
                apertures=apertures,
                is_double_flux=is_double_flux)

            theta = self.check_admissibility_for_density_and_volume_fraction(
                U_minus, U_plus, apertures, allow_boundary=smooth_density is not None)
            invalid_flux = ~jnp.all(jnp.isfinite(flux_xi_convective), axis=0)
            if u_hat_xi is not None:
                invalid_flux |= ~jnp.isfinite(u_hat_xi)
            if alpha_hat_xi is not None:
                invalid_flux |= ~jnp.all(jnp.isfinite(alpha_hat_xi), axis=0)
            if self.equation_information.is_solid_levelset:
                invalid_flux &= apertures > 0.0
            theta = theta.astype(bool) | invalid_flux
            density_mask = theta.astype(bool)
            if smooth_density is not None:
                density_mask |= smooth_density

            flux_xi_convective, u_hat_xi, alpha_hat_xi, positivity_count = \
            self.apply_limiter_to_high_order_flux(flux_xi_convective,
                                                  flux_xi_convective_pos,
                                                  theta, positivity_count,
                                                  u_hat_xi, u_hat_xi_pos,
                                                  alpha_hat_xi, alpha_hat_xi_pos)

            # SECOND INTEGRATION CHECK - PRESSURE & SPEED OF SOUND
            U_minus, U_plus = self.integrate_positivity(
                conservatives=conservatives,
                primitives=primitives,
                lambda_pos=lambda_pos,
                flux_xi_convective=flux_xi_convective,
                u_hat_xi=u_hat_xi,
                axis=axis,
                volume_fraction=volume_fraction,
                apertures=apertures,
                is_double_flux=is_double_flux)

            theta = self.check_admissibility_pressure_speed_of_sound(
                U_minus, U_plus, apertures, face_eos)
            pressure_mask = theta.astype(bool)
            if smooth_pressure is not None:
                pressure_mask |= smooth_pressure

            flux_xi_convective, u_hat_xi, alpha_hat_xi, positivity_count = \
            self.apply_limiter_to_high_order_flux(flux_xi_convective,
                                                  flux_xi_convective_pos,
                                                  theta, positivity_count,
                                                  u_hat_xi, u_hat_xi_pos,
                                                  alpha_hat_xi, alpha_hat_xi_pos)

            # Verify the actual selected flux. A first-order label is not a
            # guarantee for an arbitrary mixture EOS and time step.
            U_minus, U_plus = self.integrate_positivity(
                conservatives, primitives, lambda_pos, flux_xi_convective,
                u_hat_xi, axis, volume_fraction, apertures, is_double_flux)
            failed = (self.check_admissibility_for_density_and_volume_fraction(
                U_minus, U_plus, apertures, allow_boundary=True).astype(bool)
                | self.check_admissibility_pressure_speed_of_sound(
                    U_minus, U_plus, apertures, face_eos).astype(bool))
            nonfinite = (~jnp.all(jnp.isfinite(U_minus), axis=0)
                         | ~jnp.all(jnp.isfinite(U_plus), axis=0)
                         | ~jnp.all(jnp.isfinite(flux_xi_convective), axis=0))
            failed = failed | nonfinite
            if u_hat_xi is not None:
                failed = failed | ~jnp.isfinite(u_hat_xi)
            if alpha_hat_xi is not None:
                failed = failed | ~jnp.all(jnp.isfinite(alpha_hat_xi), axis=0)
            union = density_mask | pressure_mask
            weights = jnp.arange(union.size, dtype=jnp.float64).reshape(union.shape) + 1.0
            min_mass = jnp.minimum(jnp.min(U_minus[self.s_mass]), jnp.min(U_plus[self.s_mass]))
            # These are diagnostics only; no EOS derivative is detached in the flux.
            p_minus = self.equation_manager.get_primitives_from_conservatives(
                U_minus, frozen_eos=face_eos[0])[self.ids_energy]
            p_plus = self.equation_manager.get_primitives_from_conservatives(
                U_plus, frozen_eos=face_eos[1])[self.ids_energy]
            diagnostics = jax.lax.stop_gradient(jnp.stack([
                jnp.sum(density_mask), jnp.sum(pressure_mask), jnp.sum(union),
                jnp.sum(failed), jnp.sum(nonfinite), min_mass,
                jnp.minimum(jnp.min(p_minus), jnp.min(p_plus)), jnp.sum(weights*union)]))
            # Failure is explicit even for legacy callers that do not request
            # diagnostics; host training code reports the failed face counts.
            flux_xi_convective = jnp.where(failed, jnp.nan, flux_xi_convective)
            if return_masks:
                masks = jax.lax.stop_gradient(jnp.stack([density_mask, pressure_mask, failed]))

        result = flux_xi_convective, u_hat_xi, alpha_hat_xi, positivity_count
        if return_diagnostics:
            result += (diagnostics,)
        if return_masks:
            result += (masks,)
        return result
    
    def _margin_coefficient(self, low_margin, high_margin):
        """C1 conservative lower bound on the admissible high-order fraction.

        For a>0, b>=max(-high_margin,0), a/(a+b) makes the
        interpolated margin nonnegative. The positive-part upper bound
        equals zero away from the transition, keeping unlimited fluxes.
        """
        a = jnp.maximum(low_margin, 0.0)
        width = self.smooth_eta*jnp.hypot(jnp.hypot(low_margin, high_margin), self.eps.density)
        x = -high_margin
        r = jnp.clip(x/width, -1.0, 1.0)
        b = jnp.where(x <= -width, 0.0,
                      jnp.where(x >= width, x, 0.25*width*(r+1.0)**2))
        denominator = a+b
        coefficient = jnp.where(denominator > 0.0,
                                a/jnp.where(denominator > 0.0, denominator, 1.0), 1.0)
        # An absent species on both sides does not constrain the other flux
        # components. Smoothness is asserted in the admissible interior only.
        return jnp.where((low_margin == 0.0) & (high_margin >= 0.0), 1.0, coefficient)

    @staticmethod
    def _blend(low, high, theta):
        """Equivalent convex blend evaluated from its nearer endpoint.

        In particular theta=1 recovers high without cancelling low against
        high-low. Both branches have the same exact value and derivative.
        No derivative of theta or of either endpoint is frozen.
        """
        return jnp.where(theta <= 0.5, low+theta*(high-low),
                         high+(1.0-theta)*(low-high))

    def _smooth_flux_blend(self, high, low, velocity, velocity_low,
                           conservatives, primitives, lambda_pos, axis):
        """Sufficient conservative scaling for the zero-pb ideal-gas mixture.

        Partial densities are affine in theta. E-|m|^2/(2*rho) is
        concave for rho>0. The constant energy floor bounds p_epsilon
        times every possible mixture Cv/R from above. No root-finding or
        frozen limiter derivatives are used. The binary safety checks after
        this method remain authoritative if the low-order endpoint fails.
        """
        finite = jnp.all(jnp.isfinite(high), axis=0) & jnp.isfinite(velocity)
        high = jnp.where(finite, high, low)
        velocity = jnp.where(finite, velocity, velocity_low)
        low_states = self.integrate_positivity(
            conservatives, primitives, lambda_pos, low, velocity_low, axis)
        high_states = self.integrate_positivity(
            conservatives, primitives, lambda_pos, high, velocity, axis)
        theta_density = jnp.ones_like(velocity)
        for lo, hi in zip(low_states, high_states):
            # Leave a margin above the binary check's threshold; a limiting
            # state exactly at zero would immediately trigger the safety net.
            positive_mass = jnp.maximum(lo[self.s_mass], 0.0)
            floor = 2*self.eps.density*(positive_mass/(positive_mass+2*self.eps.density))
            bounds = self._margin_coefficient(lo[self.s_mass]-floor, hi[self.s_mass]-floor)
            theta_density *= jnp.prod(bounds, axis=0)
        theta_density = jnp.where(finite, theta_density, 0.0)
        density_flux = self._blend(low, high, theta_density)
        density_velocity = self._blend(velocity_low, velocity, theta_density)
        density_states = self.integrate_positivity(
            conservatives, primitives, lambda_pos, density_flux, density_velocity, axis)

        def energy_margin(state):
            rho = jnp.sum(state[self.s_mass], axis=0)
            safe_rho = jnp.where(rho > 0.0, rho, 1.0)
            return (state[self.ids_energy]
                    - jnp.sum(state[self.vel_slices]**2, axis=0)/(2*safe_rho)
                    - self.internal_energy_floor)

        theta_energy = jnp.ones_like(velocity)
        for lo, hi in zip(low_states, density_states):
            theta_energy *= self._margin_coefficient(energy_margin(lo), energy_margin(hi))
        return (self._blend(low, density_flux, theta_energy),
                self._blend(velocity_low, density_velocity, theta_energy),
                theta_density < 1.0, theta_energy < 1.0)

    def compute_positivity_preserving_sharpening_flux(
            self,
            flux_xi_convective: Array,
            u_hat_xi: Array,
            interface_regularization_flux_xi: Array,
            primitives: Array,
            conservatives: Array,
            physical_timestep_size: float,
            axis: int
            ) -> Tuple[Array, int]:
        positivity_count = 0            

        one_cell_sizes_halos = self.domain_information.get_device_one_cell_sizes_halos()
        one_cell_sizes_halos_xi = one_cell_sizes_halos[axis]
        lambda_pos = physical_timestep_size * one_cell_sizes_halos_xi * self.dim

        # TODO combine 4EQM and 5EQM
        if self.equation_type in ("DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER"):
            test_flux = flux_xi_convective - interface_regularization_flux_xi
            
            # CHECK PARTIAL DENSITIES AND VOLUME FRACTIONS
            U_minus, U_plus = self.integrate_positivity(
                conservatives=conservatives,
                primitives=primitives,
                lambda_pos=lambda_pos,
                flux_xi_convective=test_flux,
                u_hat_xi=u_hat_xi,
                axis=axis)

            theta = jnp.where(
                (jnp.minimum(U_minus[self.s_mass], U_plus[self.s_mass]) < self.eps.density        ).any(axis=0) |
                (jnp.minimum(U_minus[self.s_volume_fraction], U_plus[self.s_volume_fraction])     < self.eps.volume_fraction).any(axis=0) |
                (jnp.maximum(U_minus[self.s_volume_fraction], U_plus[self.s_volume_fraction])     > 1.0 - self.eps.volume_fraction).any(axis=0),
                1, 0)
            
            positivity_count += jnp.sum(theta)
        
            interface_regularization_flux_xi = theta * jnp.zeros_like(interface_regularization_flux_xi) \
                + (1 - theta) * interface_regularization_flux_xi
            test_flux = flux_xi_convective - interface_regularization_flux_xi

            # CHECK PSEUDO SPEED OF SOUND
            U_minus, U_plus = self.integrate_positivity(
                conservatives=conservatives,
                primitives=primitives,
                lambda_pos=lambda_pos,
                flux_xi_convective=test_flux,
                u_hat_xi=u_hat_xi,
                axis=axis)

            W_minus = self.equation_manager.get_primitives_from_conservatives(U_minus)
            W_plus = self.equation_manager.get_primitives_from_conservatives(U_plus)

            pb_minus = self.material_manager.get_background_pressure(W_minus[self.s_volume_fraction])
            pb_plus = self.material_manager.get_background_pressure(W_plus[self.s_volume_fraction])

            # OPTION 1 - CHECK PRESSURE DIRECTLY
            theta = jnp.where(
                (jnp.minimum(W_minus[self.ids_energy] + pb_minus, W_plus[self.ids_energy] + pb_plus) < self.eps.pressure),
                1, 0)

            # print("SUM THETA ALPHA/RHOALPHA = {}".format(jnp.sum(1 - theta)))

            # OPTION 2 - CHECK VIA INTERNAL ENERGY
            # rho_minus  = self.material_manager.get_density(U_minus)
            # rho_plus   = self.material_manager.get_density(U_plus)
            # rhoe_minus = rho_minus * self.material_manager.get_specific_energy(W_minus[self.ids_energy], rho=rho_minus, alpha_i=W_minus[self.s_volume_fraction])
            # rhoe_plus  = rho_plus  * self.material_manager.get_specific_energy(W_plus[self.ids_energy], rho=rho_plus, alpha_i=W_plus[self.s_volume_fraction])
            # theta   = jnp.where( 
            #     (jnp.minimum(rhoe_minus - pb_minus, rhoe_plus - pb_plus) < self.eps.pressure), 1, 0
            # )

            positivity_count += jnp.sum(theta)

            interface_regularization_flux_xi = \
                theta * jnp.zeros_like(interface_regularization_flux_xi) \
                + (1 - theta) * interface_regularization_flux_xi
        
        elif self.equation_type == "DIFFUSE-INTERFACE-4EQM":            
            test_flux = flux_xi_convective - interface_regularization_flux_xi
            
            # CHECK PARTIAL DENSITIES AND VOLUME FRACTIONS
            U_minus, U_plus = self.integrate_positivity(
                conservatives=conservatives,
                primitives=primitives,
                lambda_pos=lambda_pos,
                flux_xi_convective=test_flux,
                u_hat_xi=u_hat_xi,
                axis=axis)

            theta = jnp.where(
                (jnp.minimum(U_minus[self.s_mass], U_plus[self.s_mass]) < self.eps.density).any(axis=0),
                1, 0)
            positivity_count += jnp.sum(theta)
            interface_regularization_flux_xi = theta * jnp.zeros_like(interface_regularization_flux_xi) \
                + (1 - theta) * interface_regularization_flux_xi
            test_flux = flux_xi_convective - interface_regularization_flux_xi

            # CHECK PSEUDO SPEED OF SOUND
            U_minus, U_plus = self.integrate_positivity(
                conservatives=conservatives,
                primitives=primitives,
                lambda_pos=lambda_pos,
                flux_xi_convective=test_flux,
                u_hat_xi=u_hat_xi,
                axis=axis)

            W_minus = self.equation_manager.get_primitives_from_conservatives(U_minus)
            W_plus = self.equation_manager.get_primitives_from_conservatives(U_plus)

            pb = self.material_manager.get_phase_background_pressure()
            # OPTION 1 - CHECK PRESSURE DIRECTLY
            theta = jnp.where(
                (jnp.minimum(W_minus[self.ids_energy] + pb, W_plus[self.ids_energy] + pb) < self.eps.pressure).any(axis=0),
                1, 0)

            # OPTION 2 - CHECK VIA INTERNAL ENERGY
            # rho_minus  = self.material_manager.get_density(U_minus)
            # rho_plus   = self.material_manager.get_density(U_plus)
            # rhoe_minus = rho_minus * self.material_manager.get_specific_energy(W_minus[self.ids_energy], rho=rho_minus, alpha_i=W_minus[self.s_volume_fraction])
            # rhoe_plus  = rho_plus  * self.material_manager.get_specific_energy(W_plus[self.ids_energy], rho=rho_plus, alpha_i=W_plus[self.s_volume_fraction])
            # theta   = jnp.where( 
            #     (jnp.minimum(rhoe_minus - pb_minus, rhoe_plus - pb_plus) < self.eps.pressure), 1, 0
            # )

            positivity_count += jnp.sum(theta)
            interface_regularization_flux_xi = \
                theta * jnp.zeros_like(interface_regularization_flux_xi) \
                + (1 - theta) * interface_regularization_flux_xi
        
        else:
            raise NotImplementedError

        return interface_regularization_flux_xi, positivity_count

    def integrate_positivity(
            self,
            conservatives: Array,
            primitives: Array,
            lambda_pos: Union[int, Array],
            flux_xi_convective: Array,
            u_hat_xi: Array,
            axis: jnp.int32,
            volume_fraction: Array = None,
            apertures: Array = None,
            is_double_flux: bool = False,
            ) -> Tuple[Array, Array]:
        """Performs pseudo-integration for the positivity check.

        :param conservatives: _description_
        :type conservatives: Array
        :param primitives: _description_
        :type primitives: Array
        :param lambda_pos: _description_
        :type lambda_pos: Union[int, Array]
        :param flux_xi_convective: _description_
        :type flux_xi_convective: Array
        :param u_hat_xi: _description_
        :type u_hat_xi: Array
        :param axis: _description_
        :type axis: jnp.int32
        :return: _description_
        :rtype: Tuple[Array, Array]
        """
        slice_minus = self.cons_positivity_slices[axis][0]
        slice_plus = self.cons_positivity_slices[axis][1]

        mesh_slice_minus = self.mesh_positivity_slices[axis][0]
        mesh_slice_plus = self.mesh_positivity_slices[axis][1]

        # NOTE if is_mesh_stretching, then lambda_pos has halo cells.
        # In the case of UNIFORM partitioning, the halo cells are only
        # in the given axis direction, else halo cells are present in all
        # active directions.

        # TODO check what happens if mesh_stretching is false in a given
        # direction, but CELLSIZE or WAVESPEED are chosen
        if self.is_mesh_stretching[axis] and jnp.ndim(lambda_pos) > 0:
            if self.partition_type == "UNIFORM":
                lambda_pos_minus = lambda_pos[mesh_slice_minus]
                lambda_pos_plus = lambda_pos[mesh_slice_plus]
            elif self.partition_type in ("CELLSIZE", "WAVESPEED"):
                lambda_pos_minus = lambda_pos[slice_minus]
                lambda_pos_plus = lambda_pos[slice_plus]
            else:
                raise NotImplementedError
        else:
            lambda_pos_minus = lambda_pos_plus = lambda_pos

        # DETERMINE U_MINUS AND U_PLUS STATES
        
        if self.equation_information.levelset_model:
            # NOTE transform volume-averaged conservatives to conservatives
            alpha_cons = volume_fraction * conservatives[...,self.nhx__,self.nhy__,self.nhz__]
            conservatives_minus = alpha_cons[slice_minus]
            conservatives_plus = alpha_cons[slice_plus]

        else:
            conservatives_minus = conservatives[slice_minus]
            conservatives_plus = conservatives[slice_plus]

        if self.positivity_flux_limiter == "SIMPLE":
            if self.equation_information.levelset_model:
                conservatives_minus = conservatives_minus + 2.0 * apertures * lambda_pos_minus * flux_xi_convective
                conservatives_plus = conservatives_plus - 2.0 * apertures * lambda_pos_plus * flux_xi_convective
            else:
                conservatives_minus = conservatives_minus + 2.0 * lambda_pos_minus * flux_xi_convective
                conservatives_plus = conservatives_plus - 2.0 * lambda_pos_plus * flux_xi_convective

        elif self.positivity_flux_limiter in ("NASA", "NASA-SMOOTH"):
            flux_xi_simple = self.equation_manager.get_fluxes_xi(primitives, conservatives, axis)
            if self.equation_type in ("DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER"):
                # NOTE Set volume fraction flux in the simple flux to zero
                flux_xi_simple = flux_xi_simple.at[self.s_volume_fraction].set(0.0)

            if self.equation_information.levelset_model:
                flux_xi_simple = flux_xi_simple[...,self.nhx__,self.nhy__,self.nhz__]

            if self.equation_information.levelset_model:
                conservatives_minus = conservatives_minus \
                    + 2.0 * lambda_pos_minus * apertures * (flux_xi_convective - flux_xi_simple[slice_minus])
                conservatives_plus = conservatives_plus \
                    - 2.0 * lambda_pos_plus * apertures * (flux_xi_convective - flux_xi_simple[slice_plus])
            else:
                flux_minus = flux_plus = flux_xi_convective
                if is_double_flux:
                    # The minus update belongs to the cell on the right.
                    flux_plus = flux_xi_convective[:-1]
                    flux_minus = flux_plus.at[self.ids_energy].set(flux_xi_convective[-1])
                conservatives_minus = conservatives_minus \
                    + 2.0 * lambda_pos_minus * (flux_minus - flux_xi_simple[slice_minus])
                conservatives_plus = conservatives_plus \
                    - 2.0 * lambda_pos_plus * (flux_plus - flux_xi_simple[slice_plus])
        
        else:
            raise NotImplementedError

        if self.equation_type in ("DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER"):
            # NOTE
            conservatives_minus = conservatives_minus.at[self.s_volume_fraction].add(
                -2.0 * lambda_pos_minus * conservatives[(self.s_volume_fraction,)+(slice_minus)] * u_hat_xi)
            conservatives_plus = conservatives_plus.at[self.s_volume_fraction].add(
                2.0 * lambda_pos_plus * conservatives[(self.s_volume_fraction,)+(slice_plus)] * u_hat_xi)

        if self.equation_information.levelset_model:
            # NOTE transform back to volume-averaged conservatives 
            conservatives_minus /= (volume_fraction[slice_minus] + 1e-10)
            conservatives_plus /= (volume_fraction[slice_plus] + 1e-10)


        return conservatives_minus, conservatives_plus

    def check_admissibility_for_density_and_volume_fraction(
            self,
            U_minus: Array,
            U_plus: Array,
            apertures: Array = None,
            allow_boundary: bool = False,
            ) -> Array:
        
        if self.equation_type == "SINGLE-PHASE":
            # Check density > eps_density
            theta = jnp.where(
                jnp.minimum(U_minus[self.ids_mass], U_plus[self.ids_mass]) < self.eps.density, 
                1, 0)

        elif self.equation_type == "TWO-PHASE-LS":
            # Check density > eps_density at all cell faces
            # with apertures > 0. Here, apertures are wrt
            # to each fluid phase, i.e., apertures have shape
            # (2,Nx,Ny,Nz)
            theta = jnp.where(
                (apertures > 0.0) & (jnp.minimum(U_minus[self.ids_mass], U_plus[self.ids_mass]) < self.eps.density), 
                1, 0)

        elif self.equation_type == "DIFFUSE-INTERFACE-4EQM":
            # Check partial densities (rho_i alpha_i) > eps_density
            # Pure phases lie on the boundary: the final low-order check
            # accepts zero traces and roundoff, never a negative total density.
            tolerance = 100*jnp.finfo(U_minus.dtype).eps*jnp.maximum(
                1.0, jnp.maximum(jnp.sum(jnp.abs(U_minus[self.s_mass]), axis=0),
                                  jnp.sum(jnp.abs(U_plus[self.s_mass]), axis=0)))
            floor = -tolerance if allow_boundary else self.eps.density
            theta = jnp.where(
                (jnp.minimum(U_minus[self.s_mass], U_plus[self.s_mass]) < floor).any(axis=0)
                | (jnp.minimum(jnp.sum(U_minus[self.s_mass], axis=0),
                               jnp.sum(U_plus[self.s_mass], axis=0)) < self.eps.density),
                1, 0)

        elif self.equation_type in ("DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER"):
            # Check partial densities and volume fractions
            tolerance = 100*jnp.finfo(U_minus.dtype).eps*jnp.maximum(
                1.0, jnp.maximum(jnp.sum(jnp.abs(U_minus[self.s_mass]), axis=0),
                                  jnp.sum(jnp.abs(U_plus[self.s_mass]), axis=0)))
            mass_floor = -tolerance if allow_boundary else self.eps.density
            alpha_floor = -100*jnp.finfo(U_minus.dtype).eps if allow_boundary else self.eps.volume_fraction
            theta = jnp.where(
                (jnp.minimum(U_minus[self.s_mass], U_plus[self.s_mass]) < mass_floor).any(axis=0) |
                (jnp.minimum(U_minus[self.s_volume_fraction], U_plus[self.s_volume_fraction]) < alpha_floor).any(axis=0) |
                (jnp.maximum(U_minus[self.s_volume_fraction], U_plus[self.s_volume_fraction]) > 1.0-alpha_floor).any(axis=0) |
                (jnp.minimum(jnp.sum(U_minus[self.s_mass], axis=0), jnp.sum(U_plus[self.s_mass], axis=0)) < self.eps.density),
                1, 0)

        else:
            raise NotImplementedError

        theta = theta.astype(bool) | ~jnp.all(jnp.isfinite(U_minus), axis=0) | ~jnp.all(jnp.isfinite(U_plus), axis=0)
        if self.equation_information.is_solid_levelset:
            # If solid level-set is active, check admissibility only where apertures > 0, i.e., all fluid cell faces.
            theta = jnp.where(apertures > 0.0, theta, 0)  

        return theta

    def check_admissibility_pressure_speed_of_sound(
            self,
            U_minus: Array,
            U_plus: Array,
            apertures: Array = None,
            face_eos: Tuple[Array, Array] = (None, None),
            ) -> Array:
        W_minus = self.equation_manager.get_primitives_from_conservatives(U_minus, frozen_eos=face_eos[0])
        W_plus = self.equation_manager.get_primitives_from_conservatives(U_plus, frozen_eos=face_eos[1])
        pressure_minus = W_minus[self.ids_energy]
        pressure_plus = W_plus[self.ids_energy]

        if self.equation_type == "SINGLE-PHASE":
            # Check speed of sound via 1) pressure or 2) internal energy
            pb_minus = self.material_manager.get_background_pressure(W_minus[self.s_volume_fraction])
            pb_plus = self.material_manager.get_background_pressure(W_plus[self.s_volume_fraction])

            # Option 1 - check PRESSURE DIRECTLY
            theta = jnp.where(
                (jnp.minimum(pressure_minus + pb_minus, pressure_plus + pb_plus) < self.eps.pressure),
                1, 0)

            # OPTION 2 - CHECK VIA INTERNAL ENERGY
            # rho_minus  = self.material_manager.get_density(U_minus)
            # rho_plus   = self.material_manager.get_density(U_plus)
            # rhoe_minus = rho_minus * self.material_manager.get_specific_energy(pressure_minus, rho=rho_minus, alpha_i=W_minus[self.s_volume_fraction])
            # rhoe_plus  = rho_plus  * self.material_manager.get_specific_energy(pressure_plus, rho=rho_plus, alpha_i=W_plus[self.s_volume_fraction])

            # theta   = jnp.where( 
            #     (jnp.minimum(rhoe_minus - pb_minus, rhoe_plus - pb_plus) < self.eps.pressure), 1, 0
            # )

        elif self.equation_type == "TWO-PHASE-LS":
            pb_minus = self.material_manager.get_background_pressure(W_minus[self.s_volume_fraction])
            pb_plus = self.material_manager.get_background_pressure(W_plus[self.s_volume_fraction])

            theta = jnp.where( 
                (apertures > 0.0) & (jnp.minimum(pressure_minus + pb_minus, pressure_plus + pb_plus) < self.eps.pressure),
                1, 0)

        elif self.equation_type == "DIFFUSE-INTERFACE-4EQM":
            # CHECK PSEUDO SPEED OF SOUND
            pb = self.material_manager.get_phase_background_pressure()

            # OPTION 1 - CHECK PRESSURE DIRECTLY
            theta = jnp.where(
                (jnp.minimum(pressure_minus + pb, pressure_plus + pb) < self.eps.pressure).any(axis=0),
                1, 0)

            # OPTION 2 - CHECK VIA INTERNAL ENERGY
            # rho_minus  = self.material_manager.get_density(U_minus)
            # rho_plus   = self.material_manager.get_density(U_plus)
            # rhoe_minus = rho_minus * self.material_manager.get_specific_energy(pressure_minus, rho=rho_minus, alpha_i=W_minus[self.s_volume_fraction])
            # rhoe_plus  = rho_plus  * self.material_manager.get_specific_energy(pressure_plus, rho=rho_plus, alpha_i=W_plus[self.s_volume_fraction])
            # theta   = jnp.where( 
            #     (jnp.minimum(rhoe_minus - pb_minus, rhoe_plus - pb_plus) < self.eps.pressure), 1, 0
            # )

        elif self.equation_type in ("DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER"):
            # CHECK PSEUDO SPEED OF SOUND
            pb_minus = self.material_manager.get_background_pressure(W_minus[self.s_volume_fraction])
            pb_plus = self.material_manager.get_background_pressure(W_plus[self.s_volume_fraction])

            # OPTION 1 - CHECK PRESSURE DIRECTLY
            theta = jnp.where(
                (jnp.minimum(pressure_minus + pb_minus, pressure_plus + pb_plus) < self.eps.pressure),
                1, 0)

            # OPTION 2 - CHECK VIA INTERNAL ENERGY
            # rho_minus = self.material_manager.get_density(U_minus)
            # rho_plus = self.material_manager.get_density(U_plus)
            # rhoe_minus = rho_minus * self.material_manager.get_specific_energy(
            #     pressure_minus, rho=rho_minus, alpha_i=W_minus[self.s_volume_fraction])
            # rhoe_plus = rho_plus * self.material_manager.get_specific_energy(
            #     pressure_plus, rho=rho_plus, alpha_i=W_plus[self.s_volume_fraction])

            # theta = jnp.where( 
            #     (jnp.minimum(rhoe_minus - pb_minus, rhoe_plus - pb_plus) < self.eps.pressure), 1, 0
            # )

        else:
            raise NotImplementedError

        theta = theta.astype(bool) | ~jnp.all(jnp.isfinite(W_minus), axis=0) | ~jnp.all(jnp.isfinite(W_plus), axis=0)
        if self.equation_information.is_solid_levelset:
            # If solid level-set is active, check admissibility only where apertures > 0, i.e., all fluid cell faces.
            theta = jnp.where(apertures > 0.0, theta, 0)  

        return theta

    def compute_partition(
            self,
            primitives: Array,
            one_cell_sizes_halos: Tuple[Array],
            axis: int
        ) -> Array:
        """Computes partition of the directional contributions.

        :param primitives: _description_
        :type primitives: Array
        :param one_cell_sizes_halos: _description_
        :type one_cell_sizes_halos: Tuple[Array]
        :param axis: _description_
        :type axis: int
        :raises NotImplementedError: _description_
        :return: _description_
        :rtype: Array
        """
        if self.partition_type == "UNIFORM":
            one_sigma_axis = self.dim
        
        elif self.partition_type == "CELLSIZE":
            one_sigma_axis = sum(one_cell_sizes_halos[axis_id] for axis_id in self.active_axes_indices) / one_cell_sizes_halos[axis]

        elif self.partition_type == "WAVESPEED":
            speed_of_sound = self.material_manager.get_speed_of_sound(primitives)
            velocity = self.velocity_magnitude(primitives[self.vel_slices])
            max_wave_propagation = jnp.max(velocity + speed_of_sound, axis=(-1,-2,-3))
            if self.is_parallel and self.is_lf_godunov:
                # Gather only the directional maxima to keep the partition differentiable.
                max_wave_propagation = jnp.max(jax.lax.all_gather(max_wave_propagation, "i"), axis=0)
            elif self.is_parallel:
                max_wave_propagation = jax.lax.pmax(max_wave_propagation, axis_name="i")

            one_sigma_axis = sum(max_wave_propagation[axis_id] * one_cell_sizes_halos[axis_id] for axis_id in self.active_axes_indices) / (max_wave_propagation[axis] * one_cell_sizes_halos[axis])

        else:
            raise NotImplementedError
        
        return one_sigma_axis

    def apply_limiter_to_high_order_flux(
            self,
            flux_xi_convective: Array,
            flux_xi_convective_pos: Array,
            theta: Array,
            positivity_count: jnp.int32,
            u_hat_xi: Array = None,
            u_hat_xi_pos: Array = None,
            alpha_hat_xi: Array = None,
            alpha_hat_xi_pos: Array = None,
            ) -> Tuple[Array, Array, Array, jnp.int32]:
        """Limit high-order fluxes and corresponding cell-face values

        :param flux_xi_convective: _description_
        :type flux_xi_convective: Array
        :param flux_xi_convective_pos: _description_
        :type flux_xi_convective_pos: Array
        :param theta: _description_
        :type theta: Array
        :param positivity_count: _description_
        :type positivity_count: jnp.int32
        :param u_hat_xi: _description_, defaults to None
        :type u_hat_xi: Array, optional
        :param u_hat_xi_pos: _description_, defaults to None
        :type u_hat_xi_pos: Array, optional
        :param alpha_hat_xi: _description_, defaults to None
        :type alpha_hat_xi: Array, optional
        :param alpha_hat_xi_pos: _description_, defaults to None
        :type alpha_hat_xi_pos: Array, optional
        :return: _description_
        :rtype: Tuple[Array, Array, Array, jnp.int32]
        """
        positivity_count += jnp.sum(theta)
        # SIMPLE/NASA supply a binary mask. Select rather than multiply by
        # zero: a rejected nonfinite value must not poison a valid fallback.
        flux_xi_convective = jnp.where(theta, flux_xi_convective_pos, flux_xi_convective)

        if self.equation_type in ("DIFFUSE-INTERFACE-4EQM",
                                  "DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER"):
            u_hat_xi = jnp.where(theta, u_hat_xi_pos, u_hat_xi)

        if self.equation_type in ("DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER") and alpha_hat_xi is not None:
            alpha_hat_xi = jnp.where(theta, alpha_hat_xi_pos, alpha_hat_xi)
        
        return flux_xi_convective, u_hat_xi, alpha_hat_xi, positivity_count
