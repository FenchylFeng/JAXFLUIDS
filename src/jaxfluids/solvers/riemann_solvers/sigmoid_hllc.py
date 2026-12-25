"""Experimental sigmoid HLLC for positive-density/pressure 4EQM and 5EQM states.

Original HLLC and HLLC-SMOOTH are unchanged. This changes the numerical flux,
including contact diffusion, and is not a global positivity guarantee.
"""
import jax
import jax.numpy as jnp

from jaxfluids.solvers.riemann_solvers.smooth import SmoothHLL


def silu_abs(value, h):
    """h*(silu(value/h)+silu(-value/h)); same units as value."""
    return value*jnp.tanh(0.5*(value/h))


def softplus_max(left, right, h):
    """Smooth upper envelope; unlike SiLU blending, never below max(left,right)."""
    return h*jnp.logaddexp(left/h, right/h)


class SigmoidHLLC(SmoothHLL):
    default_smooth_eta = 0.2
    supported_equations = ("DIFFUSE-INTERFACE-4EQM", "DIFFUSE-INTERFACE-5EQM")

    def __init__(self, *args, smooth_eta=0.2, **kwargs):
        super().__init__(*args, smooth_eta=smooth_eta, **kwargs)

    def _waves(self, left, right, u_l, u_r, c_l, c_r, h):
        rho_l = self.material_manager.get_density(left)
        rho_r = self.material_manager.get_density(right)
        root_l, root_r = jnp.sqrt(rho_l), jnp.sqrt(rho_r)
        weight = root_r/(root_l+root_r)
        mean_u = u_l + weight*(u_r-u_l)
        mean_c = jnp.sqrt((1-weight)*c_l*c_l + weight*c_r*c_r
                          + 0.5*weight*(1-weight)*(u_r-u_l)**2)
        sl = -softplus_max(-(mean_u-mean_c), -(u_l-c_l), h)
        sr = softplus_max(mean_u+mean_c, u_r+c_r, h)
        bl = -softplus_max(-sl, 0.0, h)
        br = softplus_max(sr, 0.0, h)
        return sl, sr, bl, br

    def _solve_diffuse(self, primitives_L, primitives_R, conservatives_L, conservatives_R, axis):
        ul, ur, cl, cr, fl, fr, h = self._states(
            primitives_L, primitives_R, conservatives_L, conservatives_R, axis)
        sl, sr, bl, br = self._waves(primitives_L, primitives_R, ul, ur, cl, cr, h)
        rhol = self.material_manager.get_density(primitives_L)
        rhor = self.material_manager.get_density(primitives_R)
        al, ar = rhol*(ul-sl), rhor*(sr-ur)
        denominator = al+ar
        contact = (ul + (ar/denominator)*(ur-ul)
                   + (primitives_L[self.ids_energy]-primitives_R[self.ids_energy])/denominator)

        def star(p, cons, rho, u, speed, bound, physical_flux):
            gap = speed-contact
            # Smooth bounded reciprocal avoids singular unselected star states.
            norm = jnp.hypot(gap, h)
            factor = (contact-u)*((gap/norm)/norm)
            correction = [*p[self.s_mass], rho, rho, rho,
                cons[self.ids_energy]+p[self.ids_energy]+rho*contact*(speed-u)]
            correction[self.ids_velocity[axis]] *= speed
            for index in self.velocity_minor[axis]:
                correction[index] *= p[index]
            if self.equation_type == "DIFFUSE-INTERFACE-5EQM":
                # The HLLC alpha star state uses the same compression
                # factor as the partial densities. u_hat supplies its source.
                correction.extend(p[self.s_volume_fraction])
            return physical_flux + (bound*factor)*jnp.stack(correction), u+bound*factor

        fls, vl = star(primitives_L, conservatives_L, rhol, ul, sl, bl, fl)
        frs, vr = star(primitives_R, conservatives_R, rhor, ur, sr, br, fr)
        wl = jax.nn.sigmoid(contact/h)
        wr = jax.nn.sigmoid(-contact/h)
        # Sigmoid contact blending alone has diffusion u*tanh(u/(2h)),
        # which is smaller than |u|. Restore the positive LLF contact coefficient
        # hypot(u,h), including nonzero diffusion at a stationary contact.
        diffusion = 0.5*(jnp.hypot(contact, h)-silu_abs(contact, h))
        flux = wl*fls + wr*frs - diffusion*(conservatives_R-conservatives_L)
        return flux, wl*vl+wr*vr, None

    def _solve_riemann_problem_xi_diffuse_four_equation(
            self, primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kwargs):
        return self._solve_diffuse(primitives_L, primitives_R, conservatives_L, conservatives_R, axis)

    def _solve_riemann_problem_xi_diffuse_five_equation(
            self, primitives_L, primitives_R, conservatives_L, conservatives_R, axis, **kwargs):
        return self._solve_diffuse(primitives_L, primitives_R, conservatives_L, conservatives_R, axis)
