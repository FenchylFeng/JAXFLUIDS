"""FLASH Cartesian compression viscosity for uniform finite-volume grids.

The jump is between cell centers, never reconstructed interface states.
For mixtures the same coefficient diffuses every partial density, so their
sum equals the total mass correction. This is an explicit mixture extension
of the supplied Euler reference. Volume fractions and u_hat are untouched.
"""
import math

import jax.numpy as jnp

from jaxfluids.math.sum_consistent import sum3_consistent


def compression_speed(speed, smoothing_velocity=0.0):
    """Positive compression speed, with an inactive-branch derivative at zero.

    Like MINMOD-AD, differentiate the selected expression directly rather than
    a max/min composition. Width zero preserves FLASH values exactly; the
    mathematical kink remains and its chosen derivative is zero (not 1/2).

    Optional width d>0 replaces only 0<speed<d by a C2 quintic ramp:
        d * (6*t**3 - 8*t**4 + 3*t**5), t=speed/d.
    It is nonnegative, monotone, <=max(speed,0), and matches speed at d
    through second derivatives. Expansion stays exactly zero. Bounding the
    numerator BEFORE division keeps inactive branches safe for AD as well.
    """
    if smoothing_velocity == 0.0:
        return jnp.where(speed > 0.0, speed, jnp.zeros_like(speed))
    # Fail at trace time rather than silently underflow a positive width to 0.
    if smoothing_velocity < jnp.finfo(speed.dtype).tiny:
        raise ValueError("cvisc_smoothing_velocity is below the dtype's normal range")
    bounded = jnp.where(speed > 0.0,
                        jnp.where(speed < smoothing_velocity, speed, smoothing_velocity),
                        jnp.zeros_like(speed))
    t = bounded / smoothing_velocity
    ramp = smoothing_velocity * (t*t*t * (6.0 + t * (-8.0 + 3.0*t)))
    return jnp.where(speed >= smoothing_velocity, speed, ramp)


class ArtificialViscosity:
    def __init__(self, domain_information, equation_information, cvisc, smoothing_velocity=0.0):
        if not math.isfinite(cvisc) or cvisc < 0.0:
            raise ValueError("cvisc must be finite and nonnegative")
        if not math.isfinite(smoothing_velocity) or smoothing_velocity < 0.0:
            raise ValueError("cvisc_smoothing_velocity must be finite and nonnegative")
        self.smoothing_velocity = smoothing_velocity
        if any(domain_information.is_mesh_stretching):
            raise NotImplementedError("FLASH artificial viscosity requires a uniform Cartesian grid")
        if (equation_information.equation_type not in
                ("SINGLE-PHASE", "DIFFUSE-INTERFACE-4EQM", "DIFFUSE-INTERFACE-5EQM", "DIFFUSE-INTERFACE-THORNBER")
                or equation_information.levelset_model):
            raise NotImplementedError("FLASH artificial viscosity does not support level-set models")
        self.domain = domain_information
        self.info = equation_information
        self.cvisc = cvisc
        self.axes = tuple(domain_information.active_axes_indices)
        self.nh = domain_information.nh_conservatives
        if self.nh < 1:
            raise ValueError("FLASH artificial viscosity requires at least one halo cell")
        # All partial masses, three momenta and total energy; no auxiliary slots.
        self.euler_slice = slice(0, equation_information.ids_energy + 1)

    def face_slices(self, axis, side, transverse=None, offset=0):
        slices = [slice(None)] * 3
        for d in self.axes:
            if d == axis:
                start, stop = self.nh - 1 + side, -self.nh + side
            else:
                shift = offset if d == transverse else 0
                start, stop = self.nh + shift, -self.nh + shift
            slices[d] = slice(start, stop if stop else None)
        return (Ellipsis, *slices)

    def coefficient(self, primitives, axis):
        if axis not in self.axes:
            raise ValueError("Face axis must be active")
        sizes = self.domain.get_device_cell_sizes()
        left, right = (self.face_slices(axis, s) for s in (0, 1))
        velocity = primitives[self.info.ids_velocity[axis]]
        # Work with h_normal * div directly (units of speed).
        compression = velocity[right] - velocity[left]
        for d in self.axes:
            if d == axis:
                continue
            v = primitives[self.info.ids_velocity[d]]
            transverse = sum(
                v[self.face_slices(axis, s, d, 1)]
                - v[self.face_slices(axis, s, d, -1)] for s in (0, 1))
            compression = compression + sizes[axis] / (4.0 * sizes[d]) * transverse
        return self.cvisc * compression_speed(-compression, self.smoothing_velocity)

    def correct_flux(self, flux, primitives, conservatives, axis, frozen_eos=None):
        a = self.coefficient(primitives, axis)
        left, right = (self.face_slices(axis, s) for s in (0, 1))
        q = conservatives[self.euler_slice]
        if frozen_eos is None:
            return flux.at[self.euler_slice].add(-a * (q[right] - q[left]))

        # For ideal-gas 4EQM, use a single receiving-cell beta for both
        # states in the energy jump, separately for each side of the face.
        energy_id = self.info.ids_energy
        pressure = primitives[energy_id]
        rho = jnp.sum(primitives[self.info.s_mass], axis=0)
        velocity = primitives[self.info.s_velocity]
        kinetic = rho * (0.5 * sum3_consistent(*jnp.square(velocity)))
        beta_face = jnp.stack((frozen_eos[left], frozen_eos[right]))
        energy_jump = (kinetic[right] - kinetic[left]
                       + beta_face * (pressure[right] - pressure[left]))
        shared = q[:energy_id]
        jump = jnp.concatenate((shared[right] - shared[left], energy_jump), axis=0)
        return flux - a * jump

    def cell_diffusion_rate(self, primitives):
        """sum_d (a_left + a_right)/h_d on interior cells."""
        sizes = self.domain.get_device_cell_sizes()
        rate = 0.0
        for d in self.axes:
            a = self.coefficient(primitives, d)
            lower, upper = [slice(None)] * 3, [slice(None)] * 3
            lower[d], upper[d] = slice(None, -1), slice(1, None)
            rate = rate + (a[(Ellipsis, *lower)] + a[(Ellipsis, *upper)]) / sizes[d]
        return rate
