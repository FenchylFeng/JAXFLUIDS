from functools import partial
import math
from typing import Callable, Tuple

import jax
import jax.numpy as jnp

from jaxfluids.materials.material_manager import MaterialManager
from jaxfluids.solvers.riemann_solvers.riemann_solver import RiemannSolver
from jaxfluids.equation_manager import EquationManager

Array = jax.Array

class LaxFriedrichs(RiemannSolver):

    def __init__(
            self,
            material_manager: MaterialManager, 
            equation_manager: EquationManager,
            signal_speed: Callable,
            *,
            is_parallel: bool = False,
            split_factors=None,
            **kwargs
            ) -> None:
        super().__init__(material_manager, equation_manager, signal_speed)
        self.is_parallel = is_parallel
        self.split_factors = split_factors

    def _global_speed(self, u_L, u_R, c_L, c_R, axis):
        if self.equation_type == "DIFFUSE-INTERFACE-4EQM":
            alpha = jnp.max(jnp.maximum(jnp.abs(u_L) + c_L, jnp.abs(u_R) + c_R))
            if self.is_parallel:
                alpha = jax.lax.pmax(alpha, axis_name="i")
            return alpha
        return jnp.maximum(jnp.max(jnp.abs(u_L) + c_L), jnp.max(jnp.abs(u_R) + c_R))

    def _exclude_shared_faces(self, speeds, axis, fill_value):
        """Return masked speeds and the number of scalar candidates removed globally."""
        if not self.is_parallel or self.split_factors is None or self.split_factors[axis] == 1:
            return speeds, 0
        # The next partition owns the shared face. Keep the outer boundary.
        parts = self.split_factors[axis]
        stride = math.prod(self.split_factors[axis + 1:])
        last = (jax.lax.axis_index("i") // stride) % parts == parts - 1
        faces = jnp.moveaxis(speeds, axis - 3, 0)
        removed = (parts - 1) * (jax.lax.axis_size("i") // parts) * faces[-1].size
        faces = faces.at[-1].set(jnp.where(last, faces[-1], fill_value))
        return jnp.moveaxis(faces, 0, axis - 3), removed

    def _solve_riemann_problem_xi_single_phase(
            self, 
            primitives_L: Array,
            primitives_R: Array, 
            conservatives_L: Array,
            conservatives_R: Array, 
            axis: int,
            **kwargs
            ) -> Tuple[Array, Array, Array]:

        fluxes_L = self.equation_manager.get_fluxes_xi(primitives_L, conservatives_L, axis)
        fluxes_R = self.equation_manager.get_fluxes_xi(primitives_R, conservatives_R, axis)

        speed_of_sound_L = self.material_manager.get_speed_of_sound(primitives_L)
        speed_of_sound_R = self.material_manager.get_speed_of_sound(primitives_R)
        
        alpha = self._global_speed(
            primitives_L[self.ids_velocity[axis]], primitives_R[self.ids_velocity[axis]],
            speed_of_sound_L, speed_of_sound_R, axis)

        fluxes_xi = 0.5 * (fluxes_L + fluxes_R) - 0.5 * alpha * (conservatives_R - conservatives_L)
            
        return fluxes_xi, None, None

    def _solve_riemann_problem_xi_diffuse_four_equation(
            self,
            primitives_L: Array,
            primitives_R: Array,
            conservatives_L: Array,
            conservatives_R: Array,
            axis: int,
            frozen_eos: Array = None,
            dissipation_speed: Array = None,
            **kwargs
        ) -> Tuple[Array, Array, None]:
        """Use a supplied global speed or estimate it from the adjacent states."""
        if self.is_surface_tension:
            raise NotImplementedError("4EQM Lax-Friedrichs does not support surface tension.")

        u_L = primitives_L[self.ids_velocity[axis]]
        u_R = primitives_R[self.ids_velocity[axis]]
        alpha = dissipation_speed
        if alpha is None:
            c_L = self.material_manager.get_speed_of_sound(primitives_L)
            c_R = self.material_manager.get_speed_of_sound(primitives_R)
            alpha = self._global_speed(u_L, u_R, c_L, c_R, axis)

        flux_L = self.equation_manager.get_fluxes_xi(primitives_L, conservatives_L, axis)
        flux_R = self.equation_manager.get_fluxes_xi(primitives_R, conservatives_R, axis)
        flux = 0.5 * flux_L + 0.5 * flux_R - (0.5 * alpha) * (conservatives_R - conservatives_L)
        if frozen_eos is not None:
            shift_L = self._frozen_energy_shift_4eqm(primitives_L, frozen_eos)
            shift_R = self._frozen_energy_shift_4eqm(primitives_R, frozen_eos)
            energy = (flux[self.ids_energy] + (0.5 * u_L) * shift_L
                      + (0.5 * u_R) * shift_R - (0.5 * alpha) * (shift_R - shift_L))
            flux = jnp.concatenate((flux[:self.ids_energy], energy), axis=0)
        return flux, 0.5 * u_L + 0.5 * u_R, None

    def _solve_riemann_problem_xi_diffuse_five_equation(
            self, 
            primitives_L: Array, 
            primitives_R: Array, 
            conservatives_L: Array, 
            conservatives_R: Array, 
            axis: int, 
            curvature_L: Array,
            curvature_R: Array,
            **kwargs
            ) -> Tuple[Array, Array, Array]:
        rho_L = self.material_manager.get_density(primitives_L)
        rho_R = self.material_manager.get_density(primitives_R)
        u_L = primitives_L[self.ids_velocity[axis]]
        u_R = primitives_R[self.ids_velocity[axis]]
        p_L = primitives_L[self.ids_energy]
        p_R = primitives_R[self.ids_energy]

        speed_of_sound_L = self.material_manager.get_speed_of_sound(
            pressure=p_L, density=rho_L, volume_fractions=primitives_L[self.s_volume_fraction])
        speed_of_sound_R = self.material_manager.get_speed_of_sound(
            pressure=p_R, density=rho_R, volume_fractions=primitives_R[self.s_volume_fraction])

        alpha = self._global_speed(u_L, u_R, speed_of_sound_L, speed_of_sound_R, axis)

        fluxes_L = self.equation_manager.get_fluxes_xi(primitives_L, conservatives_L, axis)
        fluxes_R = self.equation_manager.get_fluxes_xi(primitives_R, conservatives_R, axis)

        fluxes_xi = 0.5 * (fluxes_L + fluxes_R) - 0.5 * alpha * (conservatives_R - conservatives_L)

        u_hat = 0.5 * (u_L + u_R)

        if self.is_surface_tension:
            raise NotImplementedError
        else:
            alpha_hat = None

        return fluxes_xi, u_hat, alpha_hat


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _global_maximum(speeds, is_parallel):
    maximum = jnp.max(speeds)
    if is_parallel:
        maximum = jax.lax.pmax(maximum, "i")
    return maximum


@_global_maximum.defjvp
def _global_maximum_jvp(is_parallel, primals, tangents):
    (speeds,), (speed_dot,) = primals, tangents
    maximum = _global_maximum(speeds, is_parallel)
    winners = speeds == maximum
    count = jnp.sum(winners)
    if is_parallel:
        count = jax.lax.psum(count, "i")
    # Invalid states can produce a NaN maximum with no winners before rejection.
    count = jnp.maximum(count, 1)
    # Divide before summing to avoid overflowing on large, tied tangents.
    maximum_dot = jnp.sum(jnp.where(winners, speed_dot / count, 0.0))
    if is_parallel:
        maximum_dot = jax.lax.psum(maximum_dot, "i")
    return maximum, maximum_dot


class LaxFriedrichsAD(LaxFriedrichs):
    """Hard global LF with symmetric derivatives at zero velocity and tied speeds."""

    @staticmethod
    def velocity_magnitude(velocity):
        return jnp.where(velocity == 0, 0.0, jnp.abs(velocity))

    def _global_speed(self, u_L, u_R, c_L, c_R, axis):
        speeds = jnp.stack((self.velocity_magnitude(u_L) + c_L,
                            self.velocity_magnitude(u_R) + c_R))
        speeds, _ = self._exclude_shared_faces(speeds, axis, -jnp.inf)
        return _global_maximum(speeds, self.is_parallel)
