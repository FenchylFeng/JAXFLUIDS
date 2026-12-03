from typing import Callable, Tuple

import jax
import jax.numpy as jnp

from jaxfluids.materials.material_manager import MaterialManager
from jaxfluids.solvers.riemann_solvers.riemann_solver import RiemannSolver
from jaxfluids.equation_manager import EquationManager

Array = jax.Array


@jax.custom_jvp
def _normalized_ratio(numerator: Array, denominator: Array) -> Array:
    """Division with a quotient rule that does not square the denominator.

    Used only after the zero-denominator guard below. This is the exact
    derivative of division, evaluated without avoidable under/overflow.
    """
    return numerator / denominator


@_normalized_ratio.defjvp
def _normalized_ratio_jvp(primals, tangents):
    numerator, denominator = primals
    d_numerator, d_denominator = tangents
    ratio = _normalized_ratio(numerator, denominator)
    return ratio, (d_numerator - ratio * d_denominator) / denominator


class HLL(RiemannSolver):
    """HLL Riemann Solver by Harten, Lax and van Leer
    Harten et al. 1983
    """

    def __init__(
            self,
            material_manager: MaterialManager, 
            equation_manager: EquationManager,
            signal_speed: Callable,
            **kwargs
            ) -> None:
        super().__init__(material_manager, equation_manager, signal_speed)

    @staticmethod
    def _wave_weights(wave_speed_L: Array, wave_speed_R: Array):
        """Bounded HLL weights, without a dimensional epsilon bias.

        Normalize before forming the wave-speed difference. The all-zero
        case uses a symmetric central extension; guard denominators BEFORE
        division so an inactive 0/0 cannot contaminate reverse AD.
        """
        scale = jnp.maximum(-wave_speed_L, wave_speed_R)
        safe_scale = jnp.where(scale > 0.0, scale, 1.0)
        left = _normalized_ratio(wave_speed_L, safe_scale)
        right = _normalized_ratio(wave_speed_R, safe_scale)
        denominator = jnp.where(scale > 0.0, right - left, 1.0)
        weight_L = jnp.where(scale > 0.0, right / denominator, 0.5)
        weight_R = jnp.where(scale > 0.0, -left / denominator, 0.5)
        return weight_L, weight_R

    @staticmethod
    def _combine_fluxes(flux_L, flux_R, cons_L, cons_R, speed_L, weight_L, weight_R):
        # Avoid the intermediate S_L*S_R and S_R*F_L-S_L*F_R.
        return (weight_L * flux_L + weight_R * flux_R
                + (speed_L * weight_L) * (cons_R - cons_L))

    def _solve_riemann_problem_xi_single_phase(
            self, 
            primitives_L: Array,
            primitives_R: Array, 
            conservatives_L: Array,
            conservatives_R: Array, 
            axis: int,
            **kwargs
            ) -> Tuple[Array, Array, Array]:

        speed_of_sound_L = self.material_manager.get_speed_of_sound(primitives_L)
        speed_of_sound_R = self.material_manager.get_speed_of_sound(primitives_R)
        
        gamma = self.material_manager.get_gamma() 

        wave_speed_simple_L, wave_speed_simple_R = self.signal_speed(
            primitives_L[self.ids_velocity[axis]], 
            primitives_R[self.ids_velocity[axis]], 
            speed_of_sound_L, speed_of_sound_R, 
            rho_L=primitives_L[self.ids_mass], 
            rho_R=primitives_R[self.ids_mass], 
            p_L=primitives_L[self.ids_energy], 
            p_R=primitives_R[self.ids_energy], 
            gamma=gamma)
        wave_speed_L = jnp.minimum(wave_speed_simple_L, 0.0)
        wave_speed_R = jnp.maximum(wave_speed_simple_R, 0.0)

        fluxes_L  = self.equation_manager.get_fluxes_xi(
            primitives_L, conservatives_L, axis)
        fluxes_R = self.equation_manager.get_fluxes_xi(
            primitives_R, conservatives_R, axis)

        weight_L, weight_R = self._wave_weights(wave_speed_L, wave_speed_R)
        fluxes_xi = self._combine_fluxes(
            fluxes_L, fluxes_R, conservatives_L, conservatives_R,
            wave_speed_L, weight_L, weight_R)
            
        return fluxes_xi, None, None

    def _solve_riemann_problem_xi_diffuse_four_equation(
            self,
            primitives_L: Array,
            primitives_R: Array,
            conservatives_L: Array,
            conservatives_R: Array,
            axis: int,
            frozen_eos: Array = None,
            **kwargs
        ) -> Tuple[Array, Array, None]:
        """HLL flux for the four-equation mixture, including unequal phase R.

        Sound speeds use the partial densities and the mixture EOS. The
        interface velocity follows the five-equation HLL convention and is
        also required by the diffuse-interface positivity flux limiter.
        """
        if self.is_surface_tension:
            raise NotImplementedError("4EQM HLL does not support surface tension.")

        rho_L = self.material_manager.get_density(primitives_L)
        rho_R = self.material_manager.get_density(primitives_R)
        u_L = primitives_L[self.ids_velocity[axis]]
        u_R = primitives_R[self.ids_velocity[axis]]
        p_L = primitives_L[self.ids_energy]
        p_R = primitives_R[self.ids_energy]

        speed_of_sound_L = self.material_manager.get_speed_of_sound(
            pressure=p_L, partial_densities=primitives_L[self.s_mass])
        speed_of_sound_R = self.material_manager.get_speed_of_sound(
            pressure=p_R, partial_densities=primitives_R[self.s_mass])

        wave_speed_simple_L, wave_speed_simple_R = self.signal_speed(
            u_L, u_R, speed_of_sound_L, speed_of_sound_R,
            rho_L=rho_L, rho_R=rho_R, p_L=p_L, p_R=p_R,
            gamma=None)
        wave_speed_L = jnp.minimum(wave_speed_simple_L, 0.0)
        wave_speed_R = jnp.maximum(wave_speed_simple_R, 0.0)

        fluxes_L = self.equation_manager.get_fluxes_xi(primitives_L, conservatives_L, axis)
        fluxes_R = self.equation_manager.get_fluxes_xi(primitives_R, conservatives_R, axis)
        weight_L, weight_R = self._wave_weights(wave_speed_L, wave_speed_R)
        fluxes_xi = self._combine_fluxes(
            fluxes_L, fluxes_R, conservatives_L, conservatives_R,
            wave_speed_L, weight_L, weight_R)
        if frozen_eos is not None:
            shift_L = self._frozen_energy_shift_4eqm(primitives_L, frozen_eos)
            shift_R = self._frozen_energy_shift_4eqm(primitives_R, frozen_eos)
            energy = fluxes_xi[self.ids_energy] + self._combine_fluxes(
                u_L * shift_L, u_R * shift_R, shift_L, shift_R,
                wave_speed_L, weight_L, weight_R)
            fluxes_xi = jnp.concatenate((fluxes_xi[:self.ids_energy], energy), axis=0)
        u_hat = weight_L * u_L + weight_R * u_R

        return fluxes_xi, u_hat, None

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

        wave_speed_simple_L, wave_speed_simple_R = self.signal_speed(
            u_L, u_R,
            speed_of_sound_L, speed_of_sound_R,
            rho_L=rho_L, rho_R=rho_R,
            p_L=p_L, p_R=p_R,
            gamma=None)
        wave_speed_L = jnp.minimum(wave_speed_simple_L, 0.0)
        wave_speed_R = jnp.maximum(wave_speed_simple_R, 0.0)

        fluxes_L = self.equation_manager.get_fluxes_xi(primitives_L, conservatives_L, axis)
        fluxes_R = self.equation_manager.get_fluxes_xi(primitives_R, conservatives_R, axis)

        weight_L, weight_R = self._wave_weights(wave_speed_L, wave_speed_R)
        fluxes_xi = self._combine_fluxes(
            fluxes_L, fluxes_R, conservatives_L, conservatives_R,
            wave_speed_L, weight_L, weight_R)
        u_hat = weight_L * u_L + weight_R * u_R

        if self.is_surface_tension:
            alpha_L = primitives_L[self.s_volume_fraction]
            alpha_R = primitives_R[self.s_volume_fraction]
            alpha_hat = weight_L * alpha_L + weight_R * alpha_R
        else:
            alpha_hat = None

        return fluxes_xi, u_hat, alpha_hat
