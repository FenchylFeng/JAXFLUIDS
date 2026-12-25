from typing import List

import jax
import jax.numpy as jnp

from jaxfluids.stencils.spatial_reconstruction import SpatialReconstruction
from jaxfluids.stencils.limiter import LIMITER_DICT

Array = jax.Array

class MUSCL3(SpatialReconstruction):
    """MUSCL-type reconstruction with different limiters.

    psi_{i+1/2}^L = psi_i     + 0.5 * phi(r_L) * (psi_{i} - psi_{i-1})
    psi_{i+1/2}^R = psi_{i+1} - 0.5 * phi(r_R) * (psi_{i+2} - psi_{i+1})

    r_L = (phi_{i+1} - phi_{i}) / (phi_{i} - phi_{i-1})
    r_R = (phi_{i+1} - phi_{i}) / (phi_{i+2} - phi_{i+1})

    """
    
    required_halos = 2
    
    def __init__(self, 
            nh: int, 
            inactive_axes: List, 
            limiter: str, 
            offset: int = 0,
            **kwargs) -> None:
        super(MUSCL3, self).__init__(nh=nh, inactive_axes=inactive_axes, offset=offset)
        
        self._stencil_size = 4

        self.array_slices([range(-2, 1, 1), range(1, -2, -1)])
        self.stencil_slices([range(0, 3, 1), range(3, 0, -1)])

        self.limiter = LIMITER_DICT[limiter]

    def reconstruct_xi(self, 
            buffer: Array, 
            axis: int, 
            j: int, 
            dx: float = None, 
            **kwargs
        ) -> Array:
        s_ = self.s_[j][axis]

        # r = (buffer[s_[1]] - buffer[s_[0]]) / (self.eps + (buffer[s_[2]] - buffer[s_[1]])) #2.28
        # limiter = self.limiter(r)
        # cell_state_xi_j = buffer[s_[1]] + 0.5 * limiter * (buffer[s_[2]] - buffer[s_[1]]) #2.31

        # TODO
        # 1e-100 added to prevent getting nan gradients
        eps_ad = 1e-10
        if j == 0:
            delta_central = buffer[s_[2]] - buffer[s_[1]]
            delta_upwind = buffer[s_[1]] - buffer[s_[0]]
            r = jnp.where(
                delta_upwind >= self.eps,
                delta_central / (delta_upwind + eps_ad), 
                (delta_central + self.eps) / (delta_upwind + self.eps))
            limiter = self.limiter(r)
            cell_state_xi_j = buffer[s_[1]] + 0.5 * limiter * delta_upwind     #2.31
        if j == 1:
            delta_central = buffer[s_[1]] - buffer[s_[2]]
            delta_upwind = buffer[s_[0]] - buffer[s_[1]]
            r = jnp.where(
                delta_upwind >= self.eps, 
                delta_central / (delta_upwind + eps_ad), 
                (delta_central + self.eps) / (delta_upwind + self.eps))
            limiter = self.limiter(r)
            cell_state_xi_j = buffer[s_[1]] - 0.5 * limiter * delta_upwind     #2.31


        return cell_state_xi_j

class KOREN(MUSCL3):

    def __init__(self, nh: int, inactive_axes: List, **kwargs) -> None:
        super().__init__(nh, inactive_axes, limiter="KOREN", **kwargs)

class MC(MUSCL3):

    def __init__(self, nh: int, inactive_axes: List, **kwargs) -> None:
        super().__init__(nh, inactive_axes, limiter="MC", **kwargs)

class MINMOD(MUSCL3):

    def __init__(self, nh: int, inactive_axes: List, **kwargs) -> None:
        super().__init__(nh, inactive_axes, limiter="MINMOD", **kwargs)

class SUPERBEE(MUSCL3):

    def __init__(self, nh: int, inactive_axes: List, **kwargs) -> None:
        super().__init__(nh, inactive_axes, limiter="SUPERBEE", **kwargs)

class VANALBADA(MUSCL3):

    def __init__(self, nh: int, inactive_axes: List, **kwargs) -> None:
        super().__init__(nh, inactive_axes, limiter="VANALBADA", **kwargs)


class SmoothVanAlbada(VANALBADA):
    """Symmetric Van Albada slope with a C2 same-sign gate on uniform grids."""

    slope_floor = 1e-4

    def __init__(self, nh, inactive_axes, slope_floor_exponent=1.5,
                 is_mesh_stretching=None, **kwargs):
        if is_mesh_stretching is not None and any(is_mesh_stretching):
            raise NotImplementedError("VANALBADA-SMOOTH requires a uniform mesh")
        super().__init__(nh, inactive_axes, **kwargs)
        self.slope_floor_exponent = slope_floor_exponent

    def reconstruct_xi(self, buffer, axis, j, dx=None, **kwargs):
        if dx is None:
            raise ValueError("VANALBADA-SMOOTH requires the cell spacing dx")
        outer, center, inner = (buffer[s] for s in self.s_[j][axis])
        # Both sides use differences oriented toward the face.
        upwind, central = center - outer, inner - center
        delta = self.slope_floor * dx**self.slope_floor_exponent

        # The common scale cancels analytically. Removing its tangent keeps
        # the max/abs tie out of AD and the normalized denominator at least 1.
        scale = jax.lax.stop_gradient(jnp.maximum(delta, jnp.maximum(abs(upwind), abs(central))))
        a, b, d = upwind / scale, central / scale, delta / scale
        slope = scale * (a * b) * (a + b) / (a**2 + b**2 + d**2)

        fraction = jnp.clip((upwind / delta) * (central / delta), 0., 1.)
        gate = fraction**3 * (10. + fraction * (-15. + 6. * fraction))
        return center + .5 * gate * slope


class VANLEER(MUSCL3):

    def __init__(self, nh: int, inactive_axes: List, **kwargs) -> None:
        super().__init__(nh, inactive_axes, limiter="VANLEER", **kwargs)
