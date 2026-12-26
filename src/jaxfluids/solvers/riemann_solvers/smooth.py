"""Optional smooth Riemann fluxes retaining state derivatives."""
import math

import jax
import jax.numpy as jnp

from jaxfluids.solvers.riemann_solvers.LaxFriedrichs import LaxFriedrichs
from jaxfluids.solvers.riemann_solvers.Rusanov import Rusanov
from jaxfluids.solvers.riemann_solvers.HLL import _normalized_ratio


def smooth_abs(value, delta):
    return jnp.hypot(value, delta)


def smooth_max(left, right, delta):
    return 0.5*left + 0.5*right + 0.5*jnp.hypot(left-right, delta)


def smooth_speed(u_l, u_r, c_l, c_r, eta):
    """Upper bound on the LLF speed, with excess at most 1.5*delta."""
    delta = eta*(0.5*c_l + 0.5*c_r)
    return smooth_max(smooth_abs(u_l, delta)+c_l,
                      smooth_abs(u_r, delta)+c_r, delta)


class SmoothLaxFriedrichs(LaxFriedrichs):
    """One smooth spectral bound per direction over all reconstructed faces.

    For N faces, max(s) <= ||s||_p <= N**(1/p) max(s). Choosing p from
    smooth_eta bounds the global excess by eta even as the grid grows.
    """

    def __init__(self, *args, smooth_eta=0.01, split_factors=None, **kwargs):
        super().__init__(*args, split_factors=split_factors, **kwargs)
        if not math.isfinite(smooth_eta) or smooth_eta <= 0:
            raise ValueError("smooth_eta must be finite and positive")
        self.smooth_eta = smooth_eta

    def _global_speed(self, u_L, u_R, c_L, c_R, axis):
        speed = smooth_speed(u_L, u_R, c_L, c_R, self.smooth_eta)
        count = speed.size
        if self.is_parallel:
            speed, removed = self._exclude_shared_faces(speed, axis, 0.0)
            count = count * jax.lax.axis_size("i") - removed

        # The scale cancels algebraically. Keep the hard maximum out of AD
        # while differentiating every term of the normalized power sum.
        scale = jax.lax.stop_gradient(jnp.max(speed))
        if self.is_parallel:
            scale = jax.lax.pmax(scale, "i")
        power = 2.0 + math.log(count) / math.log1p(self.smooth_eta)
        total = jnp.sum((speed / scale)**power)
        if self.is_parallel:
            total = jax.lax.psum(total, "i")
        return scale * total**(1.0 / power)


class SmoothRusanov(Rusanov):
    supported_equations = ("DIFFUSE-INTERFACE-4EQM", "DIFFUSE-INTERFACE-5EQM")

    def __init__(self, material_manager, equation_manager, signal_speed,
                 smooth_eta=0.01, **kwargs):
        super().__init__(material_manager, equation_manager, signal_speed, **kwargs)
        if not math.isfinite(smooth_eta) or smooth_eta <= 0:
            raise ValueError("smooth_eta must be finite and positive")
        if self.equation_type not in self.supported_equations or self.is_surface_tension:
            raise NotImplementedError(f"{type(self).__name__} supports {self.supported_equations} without surface tension")
        self.smooth_eta = smooth_eta

    def _states(self, left, right, cons_l, cons_r, axis):
        u_l, u_r = left[self.ids_velocity[axis]], right[self.ids_velocity[axis]]
        if self.equation_type == "DIFFUSE-INTERFACE-4EQM":
            c_l = self.material_manager.get_speed_of_sound(
                pressure=left[self.ids_energy], partial_densities=left[self.s_mass])
            c_r = self.material_manager.get_speed_of_sound(
                pressure=right[self.ids_energy], partial_densities=right[self.s_mass])
        else:
            c_l = self.material_manager.get_speed_of_sound(primitives=left)
            c_r = self.material_manager.get_speed_of_sound(primitives=right)
        fl = self.equation_manager.get_fluxes_xi(left, cons_l, axis)
        fr = self.equation_manager.get_fluxes_xi(right, cons_r, axis)
        delta = self.smooth_eta*(0.5*c_l + 0.5*c_r)
        return u_l, u_r, c_l, c_r, fl, fr, delta

    def _solve_riemann_problem_xi_diffuse_four_equation(
            self, primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kwargs):
        u_l, u_r, c_l, c_r, fl, fr, _ = self._states(
            primitives_L, primitives_R, conservatives_L, conservatives_R, axis)
        alpha = smooth_speed(u_l, u_r, c_l, c_r, self.smooth_eta)
        return (0.5*fl + 0.5*fr - (0.5*alpha)*(conservatives_R-conservatives_L),
                0.5*u_l + 0.5*u_r, None)

    # Both models diffuse every conservative component, including alpha in 5EQM.
    _solve_riemann_problem_xi_diffuse_five_equation = _solve_riemann_problem_xi_diffuse_four_equation


class SmoothHLL(SmoothRusanov):
    """HLL with smooth Einfeldt bounds, including the sonic transitions."""
    supported_equations = ("DIFFUSE-INTERFACE-4EQM",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.signal_speed.__name__ != 'signal_speed_Einfeldt':
            raise ValueError('Smooth HLL/HLLC currently require EINFELDT signal speeds')

    def _waves(self, left, right, u_l, u_r, c_l, c_r, delta):
        rho_l = self.material_manager.get_density(left)
        rho_r = self.material_manager.get_density(right)
        root_l, root_r = jnp.sqrt(rho_l), jnp.sqrt(rho_r)
        weight = root_r/(root_l+root_r)
        mean_u = u_l + weight*(u_r-u_l)
        mean_c = jnp.sqrt((1-weight)*c_l*c_l + weight*c_r*c_r
                          + 0.5*weight*(1-weight)*(u_r-u_l)**2)
        raw_l = -smooth_max(-(mean_u-mean_c), -(u_l-c_l), delta)
        raw_r = smooth_max(mean_u+mean_c, u_r+c_r, delta)
        bound_l = -smooth_max(-raw_l, 0.0, delta)
        bound_r = smooth_max(raw_r, 0.0, delta)
        return raw_l, raw_r, bound_l, bound_r

    def _solve_riemann_problem_xi_diffuse_four_equation(
            self, primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kwargs):
        u_l, u_r, c_l, c_r, fl, fr, delta = self._states(
            primitives_L, primitives_R, conservatives_L, conservatives_R, axis)
        _, _, sl, sr = self._waves(primitives_L, primitives_R, u_l, u_r, c_l, c_r, delta)
        # Smooth normalization avoids a max-based scale selection as well as
        # the intermediate product S_L*S_R.
        scale = jnp.hypot(sl, sr)
        normalized_l = _normalized_ratio(sl, scale)
        normalized_r = _normalized_ratio(sr, scale)
        wl = normalized_r/(normalized_r-normalized_l)
        wr = 1.0-wl
        flux = wl*fl + wr*fr + (sl*wl)*(conservatives_R-conservatives_L)
        return flux, wl*u_l+wr*u_r, None


class SmoothHLLC(SmoothHLL):
    """Experimental regularized HLLC; no global positivity claim.

    Both star regions are evaluated with a smooth bounded reciprocal.
    Smooth contact blending is supplemented with positive contact diffusion:
    simply smoothing the upwind selector would introduce a downwind component
    at a moving material contact. Equal states retain the physical flux.
    """
    supported_equations = SmoothRusanov.supported_equations

    def _solve_riemann_problem_xi_diffuse_four_equation(
            self, primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kwargs):
        u_l, u_r, c_l, c_r, fl, fr, delta = self._states(
            primitives_L, primitives_R, conservatives_L, conservatives_R, axis)
        sl_raw, sr_raw, sl, sr = self._waves(
            primitives_L, primitives_R, u_l, u_r, c_l, c_r, delta)
        rho_l = self.material_manager.get_density(primitives_L)
        rho_r = self.material_manager.get_density(primitives_R)
        a_l, a_r = rho_l*(u_l-sl_raw), rho_r*(sr_raw-u_r)
        denominator = a_l+a_r
        contact = (u_l + (a_r/denominator)*(u_r-u_l)
                   + (primitives_L[self.ids_energy]-primitives_R[self.ids_energy])/denominator)

        def star(primitives, cons, rho, u, raw_speed, bound, physical_flux):
            gap = raw_speed-contact
            norm = jnp.hypot(gap, delta)
            reciprocal = (gap/norm)/norm
            factor = (contact-u)*reciprocal
            correction = [*primitives[self.s_mass], rho, rho, rho,
                cons[self.ids_energy]+primitives[self.ids_energy]+rho*contact*(raw_speed-u)]
            correction[self.ids_velocity[axis]] *= raw_speed
            for index in self.velocity_minor[axis]:
                correction[index] *= primitives[index]
            if self.equation_type == "DIFFUSE-INTERFACE-5EQM":
                # Match alpha's star compression to the face velocity used by its source.
                correction.extend(primitives[self.s_volume_fraction])
            return physical_flux + (bound*factor)*jnp.stack(correction), u+bound*factor

        fl_star, vl = star(primitives_L, conservatives_L, rho_l, u_l, sl_raw, sl, fl)
        fr_star, vr = star(primitives_R, conservatives_R, rho_r, u_r, sr_raw, sr, fr)
        norm_contact = jnp.hypot(contact, delta)
        wl = 0.5 + 0.5*(contact/norm_contact)
        wr = 1.0-wl
        # For a material contact this restores the LLF coefficient
        # hypot(u,delta), rather than the non-monotone u^2/hypot(u,delta).
        contact_diffusion = 0.5*delta*(delta/norm_contact)
        flux = (wl*fl_star + wr*fr_star
                - contact_diffusion*(conservatives_R-conservatives_L))
        return flux, wl*vl+wr*vr, None

    _solve_riemann_problem_xi_diffuse_five_equation = _solve_riemann_problem_xi_diffuse_four_equation
