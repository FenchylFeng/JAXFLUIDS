"""Optional JS reconstructions with stable, differentiable normalization.

JS indicators have no state-dependent hard branches. These optional versions
retain log-softmax weights independently of the explicit-weight JS baselines.
"""
import jax
import jax.numpy as jnp

Array = jax.Array

from jaxfluids.stencils.reconstruction.shock_capturing.weno.weno3_js import WENO3JS
from jaxfluids.stencils.reconstruction.shock_capturing.weno.weno5_js import WENO5JS


class WENO3JSSmooth(WENO3JS):
    def reconstruct_xi(self, buffer, axis, j, dx=None, is_use_s_mesh=False, **kwargs):
        slices = (self.s_mesh if is_use_s_mesh else self.s_)[j][axis]
        left, center, right = (buffer[s] for s in slices)
        dm, dp = center-left, right-center
        beta = jnp.stack([dm*dm, dp*dp])
        weights = jax.nn.softmax(jnp.stack([
            jnp.log(self._dr[k]) - jnp.log(beta[k]*beta[k] + self.eps)
            for k in range(2)]), axis=0)
        return center + 0.5*(weights[0]*dm + weights[1]*dp)


class WENO5JSSmooth(WENO5JS):
    """Log-softmax and difference reconstruction, independent of baseline method."""

    def reconstruct_xi(self, buffer: Array, axis: int, j: int, dx: float = None,
                       is_use_s_mesh: bool = False, **kwargs) -> Array:

        if is_use_s_mesh:
            s1_ = self.s_mesh[j][axis]
        else:
            s1_ = self.s_[j][axis]

        u_imm = buffer[s1_[0]]
        u_im  = buffer[s1_[1]]
        u_i   = buffer[s1_[2]]
        u_ip  = buffer[s1_[3]]
        u_ipp = buffer[s1_[4]]

        # Work with differences so uniform states have exactly zero corrections.
        # This also avoids subtracting large, nearly equal polynomial values.
        delta_mm = u_im - u_imm
        delta_m = u_i - u_im
        delta_p = u_ip - u_i
        delta_pp = u_ipp - u_ip
        beta_0 = 13.0 / 12.0 * (delta_m - delta_mm)**2 + 0.25 * (3*delta_m - delta_mm)**2
        beta_1 = 13.0 / 12.0 * (delta_p - delta_m)**2 + 0.25 * (delta_m + delta_p)**2
        beta_2 = 13.0 / 12.0 * (delta_pp - delta_p)**2 + 0.25 * (delta_pp - 3*delta_p)**2

        # Evaluate alpha_k = d_k / (beta_k + eps)**2 in log space.
        logits = jnp.stack([
            jnp.log(self._dr[0]) - 2.0 * jnp.log(beta_0 + self.eps),
            jnp.log(self._dr[1]) - 2.0 * jnp.log(beta_1 + self.eps),
            jnp.log(self._dr[2]) - 2.0 * jnp.log(beta_2 + self.eps),
        ])
        omega_0, omega_1, omega_2 = jax.nn.softmax(logits, axis=0)

        correction_0 = (5*delta_m - 2*delta_mm) / 6.0
        correction_1 = (delta_m + 2*delta_p) / 6.0
        correction_2 = (4*delta_p - delta_pp) / 6.0
        cell_state_xi_j = u_i + (omega_0 * correction_0
                                + omega_1 * correction_1
                                + omega_2 * correction_2)

        if self.debug:
            omega = jnp.stack([omega_0, omega_1, omega_2], axis=-1)
            debug_out = {"omega": omega}
            return cell_state_xi_j, debug_out

        return cell_state_xi_j
