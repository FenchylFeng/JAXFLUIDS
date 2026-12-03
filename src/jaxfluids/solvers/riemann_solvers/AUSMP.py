from typing import Callable, Tuple, Union

import jax
import jax.numpy as jnp

from jaxfluids.materials.material_manager import MaterialManager
from jaxfluids.solvers.riemann_solvers.riemann_solver import RiemannSolver
from jaxfluids.equation_manager import EquationManager

Array = jax.Array

class AUSMP(RiemannSolver):
    """AUSM+ Scheme - M Liou - 1996
    Advetion-Upstream Method Plus according to Liou.
    """

    def __init__(
            self,
            material_manager: MaterialManager, 
            equation_manager: EquationManager,
            signal_speed: Callable,
            **kwargs
            ) -> None:
        super().__init__(material_manager, equation_manager, signal_speed)

        self.interface_speed_of_sound = "ARITHMETIC" 
        self.alpha = 3.0 / 16.0
        self.beta  = 1.0 / 8.0

    def _interface_transport(self, u_L, u_R, p_L, p_R, sound_speed):
        """Evaluate AUSM+ directly, retaining the original upwind derivative.

        Polynomial branches only need Mach numbers in [-1,1]. Bounding their
        inactive inputs prevents overflow in a branch rejected by where.
        In subsonic flow, factor polynomial differences before evaluating
        them, rather than subtracting O(1) quantities to recover tiny speeds.
        """
        M_L, M_R = u_L / sound_speed, u_R / sound_speed
        sub_L, sub_R = jnp.abs(M_L) < 1.0, jnp.abs(M_R) < 1.0
        m_L, m_R = jnp.clip(M_L, -1.0, 1.0), jnp.clip(M_R, -1.0, 1.0)
        both_subsonic = sub_L & sub_R

        plus = jnp.where(sub_L,
            0.25 * (m_L + 1.0)**2 + self.beta * (m_L*m_L - 1.0)**2,
            jnp.maximum(M_L, 0.0))
        minus = jnp.where(sub_R,
            -0.25 * (m_R - 1.0)**2 - self.beta * (m_R*m_R - 1.0)**2,
            jnp.minimum(M_R, 0.0))
        # a*(M_L+M_R)/2 plus the factored difference of the even
        # polynomials. Equal velocities recover u exactly, including u~0.
        even_factor = (m_L + m_R) * (
            0.25 + self.beta * (m_L*m_L + m_R*m_R - 2.0))
        # Do not evaluate a huge velocity difference in the inactive branch.
        sub_u_L = jnp.where(both_subsonic, u_L, 0.0)
        sub_u_R = jnp.where(both_subsonic, u_R, 0.0)
        velocity_subsonic = (0.5*sub_u_L + 0.5*sub_u_R
                             + (0.5*sub_u_L - 0.5*sub_u_R) * (2.0*even_factor))
        velocity = jnp.where(both_subsonic, velocity_subsonic,
                             sound_speed * (plus + minus))

        # P_plus = 1/2 + g(M), P_minus = 1/2 - g(M).
        c1, c3, c5 = 0.75 + self.alpha, -0.25 - 2*self.alpha, self.alpha
        def g(m):
            return m * (c1 + m*m * (c3 + c5*m*m))
        g_L = jnp.where(sub_L, g(m_L), 0.5*jnp.sign(M_L))
        g_R = jnp.where(sub_R, g(m_R), 0.5*jnp.sign(M_R))
        quadratic_sum = m_L*m_L + m_L*m_R + m_R*m_R
        quartic_sum = (m_L**4 + m_L**3*m_R + m_L*m_L*m_R*m_R
                       + m_L*m_R**3 + m_R**4)
        delta_g = jnp.where(both_subsonic,
            (m_L - m_R) * (c1 + c3*quadratic_sum + c5*quartic_sum),
            g_L - g_R)
        mean_pressure = 0.5*p_L + 0.5*p_R
        pressure_subsonic = (mean_pressure + (0.5*g_L + 0.5*g_R)*(p_L - p_R)
                              + delta_g * mean_pressure)
        # Outside the two-subsonic branch, retain direct pressure splitting.
        # The mean/difference form can lose the entire upwind pressure when
        # the (irrelevant) downstream pressure is much larger.
        pressure_split = (0.5 + g_L)*p_L + (0.5 - g_R)*p_R
        pressure = jnp.where(both_subsonic, pressure_subsonic, pressure_split)
        return velocity, pressure

    @staticmethod
    def _transport_flux(velocity, phi_L, phi_R):
        # At exactly zero use the left branch, matching the previous JAX
        # abs derivative convention. A contact jump still has a genuine kink.
        return velocity * jnp.where(velocity >= 0.0, phi_L, phi_R)

    def _solve_riemann_problem_xi_single_phase(
            self,
            primitives_L: Array, 
            primitives_R: Array,
            conservatives_L: Array,
            conservatives_R: Array,
            axis: int,
            **kwargs
        ) -> Array:
        phi_L = self.get_phi(primitives_L, conservatives_L)
        phi_R = self.get_phi(primitives_R, conservatives_R)

        speed_of_sound_L = self.material_manager.get_speed_of_sound(primitives_L)
        speed_of_sound_R = self.material_manager.get_speed_of_sound(primitives_R)
        
        gamma = self.material_manager.get_gamma()

        if self.interface_speed_of_sound == "CRITICAL": # Eq. 40
            a_star_L  = jnp.sqrt(2.0 * (gamma - 1.0) / (gamma + 1.0) * phi_L[self.ids_energy] / phi_L[self.ids_mass])
            a_star_R  = jnp.sqrt(2.0 * (gamma - 1.0) / (gamma + 1.0) * phi_R[self.ids_energy] / phi_R[self.ids_mass])
            # Keep the existing CRITICAL definition, but remove inactive 1/0.
            denominator_L = jnp.where(a_star_L > jnp.abs(primitives_L[self.ids_velocity[axis]]),
                                      1.0, jnp.abs(primitives_L[self.ids_velocity[axis]]))
            denominator_R = jnp.where(a_star_R > jnp.abs(primitives_R[self.ids_velocity[axis]]),
                                      1.0, jnp.abs(primitives_R[self.ids_velocity[axis]]))
            a_tilde_L = a_star_L / denominator_L
            a_tilde_R = a_star_R / denominator_R
            speed_of_sound_ausm = jnp.minimum(a_tilde_L, a_tilde_R)
        
        if self.interface_speed_of_sound == "ARITHMETIC":   # Eq. 41a
            speed_of_sound_ausm = 0.5 * speed_of_sound_L + 0.5 * speed_of_sound_R
        
        if self.interface_speed_of_sound == "SQRT": # Eq. 41b
            speed_of_sound_ausm = jnp.sqrt(speed_of_sound_L) * jnp.sqrt(speed_of_sound_R)

        velocity_id = self.ids_velocity[axis]
        velocity, pressure = self._interface_transport(
            primitives_L[velocity_id], primitives_R[velocity_id],
            primitives_L[self.ids_energy], primitives_R[self.ids_energy],
            speed_of_sound_ausm)
        fluxes_xi = self._transport_flux(velocity, phi_L, phi_R)
        fluxes_xi = fluxes_xi.at[velocity_id].add(pressure)

        return fluxes_xi, None, None

    def get_phi(self, primitives: Array, conservatives: Array) -> Array:
        """Computes the phi vector from primitive and conservative variables
        in which energy is replaced by enthalpy.
        phi = [rho, rho * velX, rho * velY, rho * velZ, H]

        :param primitives: Buffer of primitive variables.
        :type primitives: Array
        :param conservatives: Buffer of conservative variables.
        :type conservatives: Array
        :return: Buffer of phi variable.
        :rtype: Array
        """
        rho =  conservatives[self.ids_mass] 
        rhou = conservatives[self.ids_velocity[0]] 
        rhov = conservatives[self.ids_velocity[1]] 
        rhow = conservatives[self.ids_velocity[2]] 
        ht   = conservatives[self.ids_energy] + primitives[self.ids_energy]
        phi = jnp.stack([rho, rhou, rhov, rhow, ht], axis=0)
        return phi

    def _solve_riemann_problem_xi_diffuse_four_equation(
            self,
            primitives_L: Array,
            primitives_R: Array,
            conservatives_L: Array,
            conservatives_R: Array,
            axis: int,
            frozen_eos: Array = None,
            **kwargs
        ) -> Tuple[Array, Union[Array, None], Union[Array, None]]:
        """AUSM+ flux with all partial densities and the mixture EOS.

        The common interface transport velocity is a_face * M_face; each
        species, momentum and total enthalpy use the same upwind side.
        """
        if self.is_surface_tension:
            raise NotImplementedError("4EQM AUSMP does not support surface tension.")

        speed_of_sound_L = self.material_manager.get_speed_of_sound(
            pressure=primitives_L[self.ids_energy],
            partial_densities=primitives_L[self.s_mass])
        speed_of_sound_R = self.material_manager.get_speed_of_sound(
            pressure=primitives_R[self.ids_energy],
            partial_densities=primitives_R[self.s_mass])
        if self.interface_speed_of_sound == "ARITHMETIC":
            speed_of_sound_ausm = 0.5 * speed_of_sound_L + 0.5 * speed_of_sound_R
        elif self.interface_speed_of_sound == "SQRT":
            speed_of_sound_ausm = jnp.sqrt(speed_of_sound_L) * jnp.sqrt(speed_of_sound_R)
        else:
            raise NotImplementedError(
                "4EQM AUSMP supports ARITHMETIC or SQRT interface sound speed; "
                "the single-gamma CRITICAL formula is not implemented for mixtures.")

        # Preserve every species density; replace total energy by E + p.
        phi_L = conservatives_L.at[self.ids_energy].add(primitives_L[self.ids_energy])
        phi_R = conservatives_R.at[self.ids_energy].add(primitives_R[self.ids_energy])
        velocity_id = self.ids_velocity[axis]
        u_hat, pressure_ausm = self._interface_transport(
            primitives_L[velocity_id], primitives_R[velocity_id],
            primitives_L[self.ids_energy], primitives_R[self.ids_energy],
            speed_of_sound_ausm)
        fluxes_xi = self._transport_flux(u_hat, phi_L, phi_R)
        fluxes_xi = fluxes_xi.at[velocity_id].add(pressure_ausm)
        if frozen_eos is not None:
            shift_L = self._frozen_energy_shift_4eqm(primitives_L, frozen_eos)
            shift_R = self._frozen_energy_shift_4eqm(primitives_R, frozen_eos)
            # AUSM+ transports E + p with its shared upwind velocity.
            energy = fluxes_xi[self.ids_energy] + self._transport_flux(u_hat, shift_L, shift_R)
            fluxes_xi = jnp.concatenate((fluxes_xi[:self.ids_energy], energy), axis=0)

        return fluxes_xi, u_hat, None

    def _solve_riemann_problem_xi_diffuse_five_equation(
            self,
            primitives_L: Array,
            primitives_R: Array,
            conservatives_L: Array,
            conservatives_R: Array,
            axis: int,
            **kwargs
        ) -> Tuple[Array, Union[Array, None], Union[Array, None]]:
        raise NotImplementedError
