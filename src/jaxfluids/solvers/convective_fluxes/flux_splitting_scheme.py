from __future__ import annotations
import os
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


def make_flux_splitting_stencil(
        stencil_type: type[SpatialReconstruction],
        domain_information: DomainInformation,
    ) -> SpatialReconstruction:
    return stencil_type(
        nh=domain_information.nh_conservatives,
        inactive_axes=domain_information.inactive_axes,
        is_mesh_stretching=domain_information.is_mesh_stretching,
        cell_sizes=domain_information.get_global_cell_sizes_halos())


def global_lf_speed_4eqm(
        primitives, axis, material_manager, equation_information,
        domain_information, stencil_size, is_double_flux=False,
    ):
    """Largest axial eigenvalue magnitude over the union of face stencils."""
    # Each face window starts half a stencil before the face. Scan their
    # contiguous union without materializing the overlapping windows.
    nh = domain_information.nh_conservatives
    left_width = stencil_size // 2
    right_width = stencil_size - left_width
    slices = list(domain_information.domain_slices_conservatives)
    slices[axis] = slice(nh - left_width, right_width - nh or None)
    states = primitives[(..., *slices)]

    partials = states[equation_information.s_mass]
    if is_double_flux:
        # A receiving cell's frozen gamma can exceed the physical gamma at
        # a stencil point. The maximum pure-species gamma bounds both.
        gamma = jnp.max(material_manager.diffuse_4eqm_mixture.gamma_vec)
    else:
        beta = material_manager.get_ideal_gas_energy_coefficient(partials)
        gamma = 1.0 + 1.0 / beta
    pressure = states[equation_information.ids_energy]
    sound = jnp.sqrt(gamma * pressure / jnp.sum(partials, axis=0))
    speed = jnp.max(jnp.abs(states[equation_information.ids_velocity[axis]]) + sound)
    return jax.lax.pmax(speed, axis_name="i") if domain_information.is_parallel else speed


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

        reconstruction_stencil = make_flux_splitting_stencil(
            flux_splitting_setup.reconstruction_stencil, domain_information)

        self.reconstruction_stencil = reconstruction_stencil
        self.reconstruction_stencil.set_slices_stencil()
        self.is_global_lf_4eqm = flux_splitting_setup.flux_splitting == "GLF"
        self.glf_tile_cells = int(os.environ.get("JAXFLUIDS_GLF_TILE_CELLS", "0"))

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
            frozen_eos: Array = None,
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
            flux, velocity = self._global_lf_flux_4eqm(
                primitives, conservatives, axis, cell_sizes[axis], frozen_eos)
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

    def _global_lf_flux_4eqm(self, primitives, conservatives, axis, dx, frozen_eos=None):
        """Reconstruct split conservative fluxes in a face-frozen eigenbasis."""
        eig = self.eigendecomposition
        info = self.equation_information
        speed = global_lf_speed_4eqm(
            primitives, axis, self.material_manager, info,
            self.domain_information, self.reconstruction_stencil._stencil_size,
            is_double_flux=frozen_eos is not None)
        active = self.domain_information.active_axes_indices
        if self.glf_tile_cells > 0 and len(active) == 2 and not any(self.domain_information.is_mesh_stretching):
            transverse, = (i + 1 for i in active if i != axis)
            halo_width = 2 * eig.nh
            count = primitives.shape[transverse] - halo_width
            tile_size = self.glf_tile_cells
            blocks, remainder = divmod(count, tile_size)
            if blocks:
                def reconstruct_tile(offset, size):
                    q = jax.lax.dynamic_slice_in_dim(primitives, offset, size + halo_width, axis=transverse)
                    u = jax.lax.dynamic_slice_in_dim(conservatives, offset, size + halo_width, axis=transverse)
                    beta = None if frozen_eos is None else jax.lax.dynamic_slice_in_dim(
                        frozen_eos, offset, size + halo_width, axis=transverse - 1)
                    return self._reconstruct_glf_4eqm(q, u, axis, dx, speed, beta)

                pieces = jax.lax.map(lambda i: reconstruct_tile(i * tile_size, tile_size), jnp.arange(blocks))
                pieces = jnp.moveaxis(pieces, 0, transverse)
                flux = pieces.reshape(pieces.shape[:transverse] + (blocks * tile_size,)
                                      + pieces.shape[transverse+2:])
                if remainder:
                    tail = reconstruct_tile(blocks * tile_size, remainder)
                    flux = jnp.concatenate((flux, tail), axis=transverse)
                left, right = eig.slice_LR[axis]
                normal_velocity = primitives[info.ids_velocity[axis]]
                return flux, 0.5 * (normal_velocity[left] + normal_velocity[right])
        flux = self._reconstruct_glf_4eqm(primitives, conservatives, axis, dx, speed, frozen_eos)
        left, right = eig.slice_LR[axis]
        normal_velocity = primitives[info.ids_velocity[axis]]
        return flux, 0.5 * (normal_velocity[left] + normal_velocity[right])

    def _reconstruct_glf_4eqm(self, primitives, conservatives, axis, dx, speed, frozen_eos=None):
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
        kinetic = 0.5 * jnp.sum(velocity**2, axis=0)
        flux = self.equation_manager.get_fluxes_xi(primitives, conservatives, axis)
        tangential = tuple(i for i in range(3) if i != axis)
        windows = tuple(eig.get_stencil_window(0.5 * (flux + sign * speed * conservatives), axis)
                        for sign in (1, -1))

        def expand(a):
            return jnp.expand_dims(a, axis=axis - 3)

        def reconstruct(coefficient, energy_dq, energy_windows):
            rho_c_sq = (1.0 + 1.0 / coefficient) * pressure
            sound = jnp.sqrt(rho_c_sq / rho)
            reconstructed = []
            for side, (window, energy) in enumerate(zip(windows, energy_windows)):
                q = window[info.s_mass]
                du = (window[info.s_velocity] - expand(velocity) * jnp.sum(q, axis=0)) / expand(rho)
                dp = (energy - jnp.sum(expand(energy_dq) * q, axis=0)
                      - expand(rho) * jnp.sum(expand(velocity) * du, axis=0)) / expand(coefficient)
                acoustic = dp / expand(rho_c_sq)
                normal = du[axis] / expand(sound)
                characteristic = jnp.stack((0.5 * (acoustic - normal),
                                            *(q - expand(partials) * acoustic),
                                            du[tangential[0]], du[tangential[1]],
                                            0.5 * (acoustic + normal)))
                reconstructed.append(self.reconstruction_stencil.reconstruct_xi(
                    characteristic, axis, side, dx=dx))

            characteristic = reconstructed[0] + reconstructed[1]
            acoustic = characteristic[0] + characteristic[-1]
            q = characteristic[1:3] + partials * acoustic
            du = [characteristic[3], characteristic[4]]
            du.insert(axis, sound * (characteristic[-1] - characteristic[0]))
            du = jnp.stack(du)
            momentum = rho * du + velocity * jnp.sum(q, axis=0)
            energy = (coefficient * rho_c_sq * acoustic + jnp.sum(energy_dq * q, axis=0)
                      + rho * jnp.sum(velocity * du, axis=0))
            return jnp.stack((*q, *momentum, energy))

        if frozen_eos is None:
            # E = beta(q)*p + rho*|u|²/2, where q holds the partial densities.
            rho_R = jnp.sum(partials * mixture.R_vec, axis=0)
            energy_dq = kinetic + pressure / rho_R * (mixture.cv_vec - beta * mixture.R_vec)
            return reconstruct(beta, energy_dq, tuple(window[info.ids_energy] for window in windows))

        # For each receiving cell, freeze beta across the entire WENO stencil.
        # Use a common face EOS for conservative species and momentum fluxes.
        p = primitives[info.ids_energy]
        u = primitives[info.ids_velocity[axis]]
        rho_k = 0.5 * jnp.sum(conservatives[info.s_mass], axis=0) * jnp.sum(
            primitives[info.s_velocity]**2, axis=0)
        kinetic_windows = tuple(eig.get_stencil_window(0.5 * ((u + sign * speed) * rho_k + u * p), axis)
                                for sign in (1, -1))
        pressure_windows = tuple(eig.get_stencil_window(0.5 * (u + sign * speed) * p, axis)
                                 for sign in (1, -1))
        energy_dq = jnp.broadcast_to(kinetic, partials.shape)

        def reconstruct_frozen(coefficient):
            energy_windows = tuple(k + expand(coefficient) * p
                                   for k, p in zip(kinetic_windows, pressure_windows))
            return reconstruct(coefficient, energy_dq, energy_windows)

        common_flux = reconstruct_frozen(beta)
        energy_left = reconstruct_frozen(frozen_eos[left])[info.ids_energy]
        energy_right = reconstruct_frozen(frozen_eos[right])[info.ids_energy]
        return jnp.concatenate((common_flux[:info.ids_energy], jnp.stack((energy_left, energy_right))))
