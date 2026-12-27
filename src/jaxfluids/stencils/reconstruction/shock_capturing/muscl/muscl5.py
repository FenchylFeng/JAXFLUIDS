"""Uniform-grid MUSCL5 state reconstruction from CFD2 DfDx.f90."""
import jax.numpy as jnp

from jaxfluids.stencils.spatial_reconstruction import SpatialReconstruction


def _minmod(a, b, c):
    """Select one linear branch, with zero slope at sign changes."""
    lo = jnp.where(a < b, a, b)
    hi = jnp.where(a > b, a, b)
    lo = jnp.where(c < lo, c, lo)
    hi = jnp.where(c > hi, c, hi)
    return jnp.where(lo > 0, lo, jnp.where(hi < 0, hi, 0.))


def _smooth_min(a, b, width):
    # C2 lower envelope. The even quartic bounds |t| from above on [-1,1]
    # and joins it through second order at both endpoints.
    t = jnp.clip((a-b)/width, -1., 1.)
    t2 = t*t
    rounded = .5*(a+b) - width*(3. + t2*(6. - t2))/16.
    return jnp.where(jnp.abs(a-b) < width, rounded, jnp.minimum(a, b))


def _positive(x, width):
    """C2 positive part, never larger than max(x, 0)."""
    t = jnp.clip(x/width, 0., 1.)
    return jnp.where(x >= width, x, width*t**3*(6. + t*(-8. + 3.*t)))


class MUSCL5(SpatialReconstruction):
    """CFD2 MUSCL5FluxPos/Neg applied to mirrored five-cell state stencils.

    Multiply the limiter by the upwind difference before taking extrema.
    This cancels 1/R even on plateaus. The two sides together need six cells.
    """
    required_halos = 3

    def __init__(self, nh, inactive_axes, offset=0, is_mesh_stretching=None, **kwargs):
        if is_mesh_stretching is not None and any(is_mesh_stretching):
            raise NotImplementedError("MUSCL5 requires a uniform mesh")
        super().__init__(nh, inactive_axes, offset)
        self._stencil_size = 6
        self.array_slices([range(-3, 2), range(2, -3, -1)])
        self.stencil_slices([range(5), range(5, 0, -1)])

    def reconstruct_xi(self, buffer, axis, j, dx=None, is_use_s_mesh=False, **kwargs):
        slices = (self.s_mesh if is_use_s_mesh else self.s_)[j][axis]
        ll, l, q, r, rr = (buffer[s] for s in slices)
        return q + .5*self._slope(l-ll, q-l, r-q, rr-r, j, dx)

    def _slope(self, a, b, c, d, j, dx):
        # CFD2 uses +eps for zero in physical x, hence -eps when mirrored.
        def floor(x):
            sign = jnp.where((x < 0) | ((x == 0) & (j == 1)), -1., 1.)
            return jnp.where(jnp.abs(x) > 1.e-12, x, sign*1.e-12)

        rb, rc = b/floor(b), c/floor(c)
        fifth = (-2.*floor(a) + 11.*b + rb*(24.*c - 3.*rc*d))/30.
        return _minmod(2.*b, 2.*rb*c, fifth)


class MUSCL5AD(MUSCL5):
    """Ratio-free extension without the CFD2 signed denominator floors."""

    def _slope(self, a, b, c, d, j, dx):
        fifth = (-2.*a + 11.*b + 24.*c - 3.*d)/30.
        return _minmod(2.*b, 2.*c, fifth)


class SmoothMUSCL5(MUSCL5):
    """C2 minmod with compact transitions and the same slope bounds."""
    slope_floor = 1.e-2

    def _slope(self, a, b, c, d, j, dx):
        if dx is None:
            raise ValueError("MUSCL5-SMOOTH requires the cell spacing dx")
        width = self.slope_floor * dx**1.5
        fifth = (-2.*a + 11.*b + 24.*c - 3.*d)/30.

        def limited(sign):
            cap = _smooth_min(sign*2.*b, sign*2.*c, width)
            return _positive(_smooth_min(cap, sign*fifth, width), width)

        return limited(1.) - limited(-1.)
