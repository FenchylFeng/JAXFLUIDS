import jax
from jax import Array
import jax.numpy as jnp

from jaxfluids.domain.domain_information import DomainInformation
from jaxfluids.equation_information import EquationInformation
from jaxfluids.materials.material_manager import MaterialManager
from jaxfluids.levelset.fluid_solid.solid_properties_manager import SolidPropertiesManager
from jaxfluids.data_types.numerical_setup import NumericalSetup

from jaxfluids.config import precision
from jaxfluids.solvers.convective_fluxes.artificial_viscosity import ArtificialViscosity
from jaxfluids.solvers.convective_fluxes.flux_splitting_scheme import (
    global_lf_speed_4eqm, make_flux_splitting_stencil)
from jaxfluids.solvers.riemann_solvers.LaxFriedrichs import LaxFriedrichs, LaxFriedrichsAD
from jaxfluids.solvers.riemann_solvers.smooth import SmoothLaxFriedrichs
from jaxfluids.materials import DICT_MATERIAL
from jaxfluids.diffuse_interface.molecular_diffusion import FickDiffusion, MolecularDiffusion
from jaxfluids.levelset.geometry.mask_functions import compute_fluid_masks, compute_cut_cell_mask_sign_change_based

def compute_time_step_size(
        primitives: Array,
        temperature: Array,
        levelset: Array,
        volume_fraction: Array,
        solid_temperature: Array,
        domain_information: DomainInformation,
        equation_information: EquationInformation,
        material_manager: MaterialManager,
        solid_properties_manager: SolidPropertiesManager,
        numerical_setup: NumericalSetup
    ) -> float:
    """Computes the physical time step size
    depending on the active physics.

    :param primitives: _description_
    :type primitives: Array
    :param levelset: _description_
    :type levelset: Array
    :param volume_fraction: _description_
    :type volume_fraction: Array
    :return: _description_
    :rtype: jnp.float32
    """

    fixed_time_step_size = numerical_setup.conservatives.time_integration.fixed_timestep

    if fixed_time_step_size:
        dt = fixed_time_step_size

    else:
        EPS = precision.get_eps()

        # DOMAIN INFORMATION
        nhx, nhy, nhz = domain_information.domain_slices_conservatives
        nhx_, nhy_, nhz_ = domain_information.domain_slices_geometry
        active_axes_indices = domain_information.active_axes_indices
        active_physics_setup = numerical_setup.active_physics

        equation_type = equation_information.equation_type
        levelset_model = equation_information.levelset_model
        solid_coupling = equation_information.solid_coupling

        # First min over cell_sizes in i direction, then min over axes.
        # Necessary for mesh stretching.
        min_cell_size = domain_information.smallest_cell_size
        min_cell_size_squared = min_cell_size * min_cell_size

        ids_mass = equation_information.ids_mass
        ids_energy = equation_information.ids_energy
        ids_volume_fraction = equation_information.ids_volume_fraction
        component_ids = equation_information.ids_species

        s_mass = equation_information.s_mass
        s_energy = equation_information.s_energy
        s_volume_fraction = equation_information.s_volume_fraction
        component_slices = equation_information.s_species

        alpha, mass_fraction = None, None
        density = material_manager.get_density(primitives[...,nhx,nhy,nhz])
        pressure = primitives[ids_energy,...,nhx,nhy,nhz]
        if equation_information.is_compute_temperature:
            temperature = temperature[...,nhx,nhy,nhz]

        if equation_type in ("DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER"):
            alpha = primitives[(s_volume_fraction,) + (...,nhx,nhy,nhz)]

        # COMPUTE MASKS
        if levelset_model:
            mask_real = compute_fluid_masks(volume_fraction, levelset_model)
            nh_offset = domain_information.nh_offset
            mask_cut_cells = compute_cut_cell_mask_sign_change_based(levelset, nh_offset)
            mask_real *= (1 - mask_cut_cells)

        # CONVECTIVE CONTRIBUTION
        if equation_information.equation_type == "SINGLE-PHASE" \
            and isinstance(material_manager.material, DICT_MATERIAL["BarotropicCavitationFluid"]):
            speed_of_sound = material_manager.get_speed_of_sound_liquid(pressure, density)

        else:
            speed_of_sound = material_manager.get_speed_of_sound(
                primitives[...,nhx,nhy,nhz],
                pressure,
                density,
                volume_fractions=alpha,
                mass_fractions=mass_fraction
            )

        abs_velocity = 0.0
        godunov = numerical_setup.conservatives.convective_fluxes.godunov
        splitting = numerical_setup.conservatives.convective_fluxes.flux_splitting
        is_global_lf_split = splitting is not None and splitting.flux_splitting == "GLF"
        is_smooth_lf = godunov is not None and godunov.riemann_solver is SmoothLaxFriedrichs
        is_ad_lf = godunov is not None and godunov.riemann_solver is LaxFriedrichsAD
        differentiable_lf = is_smooth_lf or is_ad_lf
        magnitude = LaxFriedrichsAD.velocity_magnitude if is_ad_lf else jnp.abs
        is_4eqm_glf = equation_type == "DIFFUSE-INTERFACE-4EQM" and (
            is_global_lf_split or (godunov is not None and godunov.riemann_solver is LaxFriedrichs))
        # Cover the additional smooth LLF wave speed in the cell CFL bound.
        velocity_factor = 1.0
        smooth_factor = 1.0
        if godunov is not None:
            name = godunov.riemann_solver.__name__
            if name == 'SmoothRusanov':
                smooth_factor = 1.0+1.5*godunov.smooth_eta
            elif name in ('SmoothHLL', 'SmoothHLLC'):
                # Conservative envelope for Roe/Einfeldt intermediate speeds
                # plus the smooth bounds. Fixed-dt callers must validate dt.
                velocity_factor = smooth_factor = 3.0+1.5*godunov.smooth_eta
        for i in domain_information.active_axes_indices:
            id_vel = equation_information.ids_velocity[i]
            abs_velocity += (velocity_factor*magnitude(primitives[id_vel,...,nhx,nhy,nhz]) + smooth_factor*speed_of_sound)
            if levelset_model:
                abs_velocity *= mask_real[..., nhx_,nhy_,nhz_]
        dt = min_cell_size / (jnp.max(abs_velocity) + EPS)

        advective_rate = abs_velocity / min_cell_size
        if active_physics_setup.is_convective_flux and (differentiable_lf or is_4eqm_glf):
            if is_global_lf_split:
                stencil = make_flux_splitting_stencil(
                    splitting.reconstruction_stencil, domain_information)
            advective_rate = 0.0
            for axis, min_dx in zip(active_axes_indices, domain_information.smallest_cell_sizes):
                if is_global_lf_split:
                    max_speed = global_lf_speed_4eqm(
                        primitives, axis, material_manager, equation_information,
                        domain_information, stencil._stencil_size,
                        is_double_flux=splitting.is_double_flux)
                else:
                    slices = [nhx, nhy, nhz]
                    slices[axis] = slice(None)
                    states = primitives[(..., *slices)]
                    velocity = states[equation_information.ids_velocity[axis]]
                    sound_speed = material_manager.get_speed_of_sound(states)
                    max_speed = jnp.max(magnitude(velocity) + sound_speed)
                    if is_smooth_lf:
                        # Local smoothing adds <= 1.5 eta max(c), then the
                        # global p-norm adds at most eta times the local bound.
                        eta = godunov.smooth_eta
                        max_speed *= (1.0 + 1.5*eta) * (1.0 + eta)
                    if domain_information.is_parallel and differentiable_lf:
                        max_speed = jnp.max(jax.lax.all_gather(max_speed, "i"))
                    elif domain_information.is_parallel:
                        max_speed = jax.lax.pmax(max_speed, axis_name="i")
                advective_rate += max_speed / min_dx
            dt = 1.0 / (advective_rate + EPS)

        if godunov is not None and godunov.cvisc > 0.0:
            avisc = ArtificialViscosity(
                domain_information, equation_information, godunov.cvisc,
                godunov.cvisc_smoothing_velocity)
            # Add advective and diffusive rates; min(dt_adv, dt_diff) alone
            # does not cover their combined forward-Euler restriction.
            rate = avisc.cell_diffusion_rate(primitives)
            dt = 1.0 / (jnp.max(advective_rate + rate) + EPS)

        # VISCOUS CONTRIBUTION
        if active_physics_setup.is_viscous_flux:
            const = 3.0 / 14.0
            kinematic_viscosity = material_manager.get_dynamic_viscosity(
                temperature, primitives[...,nhx,nhy,nhz],
                mass_fractions=None,
            ) / density
            if levelset_model:
                kinematic_viscosity = kinematic_viscosity * mask_real[..., nhx_,nhy_,nhz_]
            dt_viscous = const * min_cell_size_squared / (jnp.max(kinematic_viscosity) + EPS)
            dt = jnp.minimum(dt, dt_viscous)

        # HEAT TRANSFER CONTRIBUTION
        if active_physics_setup.is_heat_flux:
            const = 0.1
            cp = material_manager.get_specific_heat_capacity(
                temperature, primitives[...,nhx,nhy,nhz])
            thermal_diffusivity = material_manager.get_thermal_conductivity(
                temperature, primitives[...,nhx,nhy,nhz],
                mass_fractions=None,
            ) / (density * cp)
            if levelset_model:
                thermal_diffusivity = thermal_diffusivity * mask_real[...,nhx_,nhy_,nhz_]
            dt_thermal = const * min_cell_size_squared / (jnp.max(thermal_diffusivity) + EPS)
            dt = jnp.minimum(dt, dt_thermal)

            if solid_coupling.thermal == "TWO-WAY":
                raise NotImplementedError

        # SURFACE TENSION
        # TODO

        # DIFFUSION SHARPENING CONTRIBUTION
        # if self.numerical_setup.diffuse_interface.diffusion_sharpening.is_diffusion_sharpening:
        #     dt_diffusion_sharpening = \
        #         self.diffuse_interface_handler.compute_diffusion_sharpening_timestep(
        #             primitives)
        #     dt = jnp.minimum(dt, dt_diffusion_sharpening)

        molecular_setup = numerical_setup.diffuse_interface.molecular_diffusion
        if molecular_setup.is_active and molecular_setup.diffusivity > 0:
            diffusion_class = (FickDiffusion if equation_type == "DIFFUSE-INTERFACE-4EQM"
                               else MolecularDiffusion)
            molecular = diffusion_class(domain_information, equation_information,
                                            material_manager, molecular_setup)
            # Add rates rather than taking independent minima: number fraction
            # propagates at u + diffusion drift (paper Eqs. 44,47).
            added_rate = molecular.stability_rate(primitives)
            dt = 1.0 / (1.0/dt + jnp.max(added_rate) + EPS)

        # PARALLEL
        if domain_information.is_parallel:
            if differentiable_lf:
                dt = jnp.min(jax.lax.all_gather(dt, "i"))
            else:
                dt = jax.lax.pmin(dt, axis_name="i")

        CFL = numerical_setup.conservatives.time_integration.CFL
        dt *= CFL

    return dt
