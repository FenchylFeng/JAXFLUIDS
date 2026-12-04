from __future__ import annotations
from typing import Dict, Union, TYPE_CHECKING, Tuple

import jax
import jax.numpy as jnp

from jaxfluids.domain.domain_information import DomainInformation
from jaxfluids.materials.material_manager import MaterialManager
from jaxfluids.solvers.convective_fluxes.convective_flux_solver import ConvectiveFluxSolver
from jaxfluids.solvers.riemann_solvers.eigendecomposition import Eigendecomposition
from jaxfluids.stencils.spatial_reconstruction import SpatialReconstruction
from jaxfluids.equation_manager import EquationManager

if TYPE_CHECKING:
    from jaxfluids.data_types.ml_buffers import MachineLearningSetup
    from jaxfluids.data_types.numerical_setup.conservatives import (
        ConvectiveFluxesSetup, FluxSplittingSetup)

Array = jax.Array


def global_lf_speed_4eqm(states, axis, material_manager, equation_information, is_parallel):
    """Largest axial eigenvalue magnitude for the ideal-gas 4EQM Euler flux."""
    partials = states[equation_information.s_mass]
    beta = material_manager.get_ideal_gas_energy_coefficient(partials)
    pressure = states[equation_information.ids_energy]
    sound = jnp.sqrt((1.0 + 1.0 / beta) * pressure / jnp.sum(partials, axis=0))
    speed = jnp.max(jnp.abs(states[equation_information.ids_velocity[axis]]) + sound)
    return jax.lax.pmax(speed, axis_name="i") if is_parallel else speed


class FluxSplittingScheme(ConvectiveFluxSolver):
    """Base class for the Flux-Splitting Scheme. The flux-splitting schemes
    transforms conservative variables and physical fluxes into the characteristic
    space, performs a flux-splitting in characteristic space, and transforms
    the final flux back to physical space.

    The eigenvalues - which are used according to the user-specified flux-splitting -
    determine the numerical flux.

    Details are given in Bezgin, Buhendwa, Adams - 2022 - JAX-FLUIDS.
    """

    def __init__(
            self,
            convective_fluxes_setup: ConvectiveFluxesSetup,
            material_manager: MaterialManager,
            domain_information: DomainInformation,
            equation_manager: EquationManager,
            **kwargs
            ) -> None:

        super(FluxSplittingScheme, self).__init__(
            convective_fluxes_setup, material_manager, domain_information, equation_manager)

        flux_splitting_setup: FluxSplittingSetup = convective_fluxes_setup.flux_splitting

        reconstruction_stencil = flux_splitting_setup.reconstruction_stencil
        reconstruction_stencil: SpatialReconstruction = reconstruction_stencil(
            nh = domain_information.nh_conservatives, 
            inactive_axes = domain_information.inactive_axes,
            is_mesh_stretching = domain_information.is_mesh_stretching,
            cell_sizes = domain_information.get_global_cell_sizes_halos())

        self.reconstruction_stencil = reconstruction_stencil
        self.reconstruction_stencil.set_slices_stencil()
        self.is_global_lf_4eqm = flux_splitting_setup.flux_splitting == "GLF"

        self.eigendecomposition = Eigendecomposition(
            material_manager=self.material_manager,
            stencil_size=self.reconstruction_stencil._stencil_size, 
            domain_information=domain_information,
            equation_information=equation_manager.equation_information, 
            flux_splitting=flux_splitting_setup.flux_splitting,
            frozen_state=flux_splitting_setup.frozen_state)

    def compute_flux_xi(
            self,
            primitives: Array,
            conservatives: Array,
            axis: int,
            ml_setup: MachineLearningSetup = None,
            **kwargs,
        ) -> Tuple[Array, Array, None, None, None]:
        """Computes the numerical flux in axis direction.

        :param primitives: Buffer of primitive variables
        :type primitives: Array
        :param conservatives: Buffer of primitive variables
        :type conservatives: Array
        :param axis: Spatial direction along which flux is calculated.
        :type axis: int
        :return: Numerical flux in axis direction.
        :rtype: Array
        """
        cell_sizes = self.domain_information.get_device_cell_sizes()
        if self.is_global_lf_4eqm:
            flux, velocity = self._global_lf_flux_4eqm(primitives, conservatives, axis, cell_sizes[axis])
            return flux, velocity, None, None, None
        right_eigs, left_eigs, eigvals = self.eigendecomposition.eigendecomposition_conservatives(primitives, axis=axis)
        stencil_cons_window  = self.eigendecomposition.get_stencil_window(conservatives, axis=axis) 
        char = self.eigendecomposition.transformtochar(stencil_cons_window, left_eigs, axis=axis)
        physical_flux = self.equation_manager.get_fluxes_xi(primitives, conservatives, axis)
        physical_flux_window = self.eigendecomposition.get_stencil_window(physical_flux, axis=axis)
        char_flux = self.eigendecomposition.transformtochar(physical_flux_window, left_eigs, axis=axis)

        positive_char_flux = 0.5 * (char_flux + self.eigendecomposition.transformtochar(char, eigvals, axis))
        negative_char_flux = 0.5 * (char_flux - self.eigendecomposition.transformtochar(char, eigvals, axis))

        char_flux_xi_L = self.reconstruction_stencil.reconstruct_xi(
            positive_char_flux, 
            axis, 
            0, 
            dx=cell_sizes[axis]
        )
        char_flux_xi_R = self.reconstruction_stencil.reconstruct_xi(
            negative_char_flux, 
            axis, 
            1, 
            dx=cell_sizes[axis]
        )

        char_flux_xi = char_flux_xi_L + char_flux_xi_R

        fluxes_xi = self.eigendecomposition.transformtophysical(char_flux_xi, right_eigs)

        return fluxes_xi, None, None, None, None

    def _global_lf_flux_4eqm(self, primitives, conservatives, axis, dx):
        """Reconstruct split conservative fluxes in a face-frozen eigenbasis."""
        eig = self.eigendecomposition
        info = self.equation_information
        left, right = eig.slice_LR[axis]
        face = 0.5 * (primitives[left] + primitives[right])
        partials = face[info.s_mass]
        rho = jnp.sum(partials, axis=0)
        velocity = face[info.s_velocity]
        pressure = face[info.ids_energy]
        mixture = self.material_manager.diffuse_4eqm_mixture
        beta = mixture.get_ideal_gas_energy_coefficient(partials)
        sound_sq = (1.0 + 1.0 / beta) * pressure / rho
        sound = jnp.sqrt(sound_sq)
        rho_c_sq = rho * sound_sq
        # E = beta(q)*p + rho*|u|²/2, where q holds the partial densities.
        rho_R = jnp.sum(partials * mixture.R_vec, axis=0)
        energy_dq = (pressure / rho_R * (mixture.cv_vec - beta * mixture.R_vec)
                     + 0.5 * jnp.sum(velocity**2, axis=0))
        speed = global_lf_speed_4eqm(
            primitives[eig.slice_domain_plus_one[axis]], axis,
            self.material_manager, info, self.domain_information.is_parallel)
        flux = self.equation_manager.get_fluxes_xi(primitives, conservatives, axis)
        tangential = tuple(i for i in range(3) if i != axis)

        def expand(a):
            return jnp.expand_dims(a, axis=axis - 3)

        def project(split_flux):
            q = split_flux[info.s_mass]
            du = (split_flux[info.s_velocity] - expand(velocity) * jnp.sum(q, axis=0)) / expand(rho)
            dp = (split_flux[info.ids_energy] - jnp.sum(expand(energy_dq) * q, axis=0)
                  - expand(rho) * jnp.sum(expand(velocity) * du, axis=0)) / expand(beta)
            acoustic = dp / expand(rho_c_sq)
            normal = du[axis] / expand(sound)
            return jnp.stack((0.5 * (acoustic - normal),
                              *(q - expand(partials) * acoustic),
                              du[tangential[0]], du[tangential[1]],
                              0.5 * (acoustic + normal)))

        def reconstruct(sign, side):
            split_flux = 0.5 * flux + (0.5 * sign * speed) * conservatives
            window = eig.get_stencil_window(split_flux, axis)
            return self.reconstruction_stencil.reconstruct_xi(project(window), axis, side, dx=dx)

        char_flux = reconstruct(1, 0) + reconstruct(-1, 1)
        acoustic = char_flux[0] + char_flux[-1]
        q = char_flux[1:3] + partials * acoustic
        tangential_du = [char_flux[3], char_flux[4]]
        tangential_du.insert(axis, sound * (char_flux[-1] - char_flux[0]))
        du = jnp.stack(tangential_du)
        momentum = rho * du + velocity * jnp.sum(q, axis=0)
        energy = (beta * rho_c_sq * acoustic + jnp.sum(energy_dq * q, axis=0)
                  + rho * jnp.sum(velocity * du, axis=0))
        return jnp.stack((*q, *momentum, energy)), velocity[axis]
