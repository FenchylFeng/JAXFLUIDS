"""Binary ideal-gas number-fraction transport of Thornber et al. (2018).

Under model="Thornber", the shared alpha_0 buffer slot stores the averaged number fraction
X_0 (paper Eq. 34); it must not be reset from mass fractions after a step.
Central face differences are second order. Eq. 48 enforces local Avogadro
equilibrium for the diffusive mass/enthalpy flux, independently of the
cell-averaged mass fraction. Eq. 47 changes ONLY the X advection velocity.
"""
import jax.numpy as jnp


class BinaryDiffusion:
    """Shared face indexing and thermodynamic data for binary gas diffusion."""

    def __init__(self, domain, info, mixture, setup):
        if info.no_fluids != 2:
            raise ValueError("Molecular diffusion requires two gases")
        if any(domain.is_mesh_stretching):
            raise NotImplementedError("Molecular diffusion requires uniform Cartesian grids")
        materials = tuple(mixture.materials.values())
        if any(type(m).__name__ not in ("IdealGas", "SafeIdealGas") for m in materials):
            raise ValueError("Molecular diffusion requires calorically perfect ideal gases")
        self.domain, self.info, self.setup = domain, info, setup
        self.axes, self.nh = domain.active_axes_indices, domain.nh_conservatives
        self.R = tuple(m.R for m in materials)
        self.cp = tuple(m.cp for m in materials)

    def face_slice(self, axis, side):
        slices = [slice(None)] * 3
        for d in self.axes:
            start, stop = (self.nh-1+side, -self.nh+side) if d == axis else (self.nh, -self.nh)
            slices[d] = slice(start, stop or None)
        return (Ellipsis, *slices)

    @staticmethod
    def adjacent_faces(axis):
        left, right = [slice(None)] * 3, [slice(None)] * 3
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        return (Ellipsis, *left), (Ellipsis, *right)


class FickDiffusion(BinaryDiffusion):
    """Conservative mass-fraction diffusion with the 4EQM equilibrium EOS."""

    def __init__(self, domain, info, material_manager, setup):
        super().__init__(domain, info, material_manager.diffuse_4eqm_mixture, setup)

    def temperature(self, primitives):
        partial = primitives[self.info.s_mass]
        return primitives[self.info.ids_energy] / (partial[0]*self.R[0] + partial[1]*self.R[1])

    def diffusivity(self, pressure, temperature):
        setup = self.setup
        return (setup.diffusivity
                * (temperature/setup.temperature_reference)**setup.temperature_exponent
                * (pressure/setup.pressure_reference)**setup.pressure_exponent)

    def face_coefficient(self, rho, pressure, temperature, left, right):
        rho_face = 0.5 * (rho[left] + rho[right])
        if not (self.setup.temperature_exponent or self.setup.pressure_exponent):
            return rho_face * self.setup.diffusivity
        return rho_face * self.diffusivity(
            0.5 * (pressure[left] + pressure[right]),
            0.5 * (temperature[left] + temperature[right]))

    def add_flux(self, flux, primitives, axis):
        left, right = (self.face_slice(axis, side) for side in (0, 1))
        partial = primitives[self.info.s_mass]
        rho = jnp.sum(partial, axis=0)
        Y = partial[0] / rho
        T = self.temperature(primitives)
        T_face = 0.5 * (T[left] + T[right])
        dx = self.domain.get_device_cell_sizes()[axis]
        coefficient = self.face_coefficient(rho, primitives[self.info.ids_energy], T, left, right)
        j0 = -coefficient * (Y[right] - Y[left]) / dx
        return (flux.at[0].add(j0).at[1].add(-j0)
                .at[self.info.ids_energy].add((self.cp[0] - self.cp[1]) * T_face * j0))

    def stability_rate(self, primitives):
        rho = jnp.sum(primitives[self.info.s_mass], axis=0)
        rho_cell = rho[self.domain.domain_slices_conservatives]
        pressure = primitives[self.info.ids_energy]
        T = self.temperature(primitives)
        rate = 0.
        for axis in self.axes:
            left, right = (self.face_slice(axis, side) for side in (0, 1))
            lo, hi = self.adjacent_faces(axis)
            coefficient = self.face_coefficient(rho, pressure, T, left, right)
            dx = self.domain.get_device_cell_sizes()[axis]
            rate += (coefficient[lo] + coefficient[hi]) / (rho_cell * dx**2)
        return rate


class MolecularDiffusion(BinaryDiffusion):
    def __init__(self, domain, info, material_manager, setup):
        if info.equation_type != "DIFFUSE-INTERFACE-THORNBER":
            raise ValueError("Number-fraction diffusion requires the Thornber model")
        super().__init__(domain, info, material_manager.diffuse_5eqm_mixture, setup)
        self.xid = info.ids_volume_fraction[0]

    def fields(self, primitives):
        partial = primitives[self.info.s_mass]
        rho = jnp.sum(partial, axis=0)
        X = primitives[self.xid]
        # N proportional to p/T = sum(rho Y_k R_k). No division by X or Y,
        # so pure species limits are finite, including under autodiff.
        N = partial[0]*self.R[0] + partial[1]*self.R[1]
        T = primitives[self.info.ids_energy] / N
        D = self.setup.diffusivity * (T/self.setup.temperature_reference)**self.setup.temperature_exponent
        D = D * (primitives[self.info.ids_energy]/self.setup.pressure_reference)**self.setup.pressure_exponent
        return rho, X, N, D

    def mass_fraction(self, X):
        w0, w1 = 1/self.R[0], 1/self.R[1]
        return X*w0 / (X*w0+(1-X)*w1)

    def face_data(self, primitives, axis):
        left, right = self.face_slice(axis, 0), self.face_slice(axis, 1)
        rho, X, N, D = self.fields(primitives)
        dx = self.domain.get_device_cell_sizes()[axis]
        average = lambda q: .5*(q[left]+q[right])
        gradient = lambda q: (q[right]-q[left])/dx
        Xf, Nf, Df, rhof = average(X), average(N), average(D), average(rho)
        w0, w1 = 1/self.R[0], 1/self.R[1]
        M = (w0-w1)/(Xf*w0+(1-Xf)*w1)
        drift = Df*(M*gradient(X)-gradient(N)/Nf)
        # Eq. 48: form the mass-fraction gradient from X, not stored rhoY/rho.
        mass = rhof*Df*gradient(self.mass_fraction(X))
        Yf = self.mass_fraction(Xf)
        Rf = Yf*self.R[0]+(1-Yf)*self.R[1]
        Tf = average(primitives[self.info.ids_energy])/(rhof*Rf)
        enthalpy = (self.cp[0]-self.cp[1])*Tf*mass
        return Df, gradient(X), drift, mass, enthalpy

    def correct_flux(self, flux, primitives, u_hat, axis, reconstruction):
        D, grad_X, drift, mass, enthalpy = self.face_data(primitives, axis)
        X = primitives[self.xid]
        dx = self.domain.get_device_cell_sizes()[axis]
        XL, XR = [reconstruction.reconstruct_xi(X, axis=axis, j=j, dx=dx) for j in (0, 1)]
        # Limit reconstructed faces, never clip conserved species states.
        XL, XR = jnp.clip(XL, 0., 1.), jnp.clip(XR, 0., 1.)
        U = u_hat + drift
        # Scalar contact characteristic is U, hydro contact remains u_hat.
        X_upwind = jnp.where(U >= 0., XL, XR)
        flux = flux.at[0].add(-mass).at[1].add(mass)
        # j_k=-rho D grad(Y_k), hence physical energy flux is sum(h_k j_k).
        flux = flux.at[self.info.ids_energy].add(-enthalpy)
        flux = flux.at[self.xid].set(U*X_upwind-D*grad_X)
        return flux, U

    def diffusion_only_flux(self, flux, primitives, axis):
        D, grad_X, drift, mass, enthalpy = self.face_data(primitives, axis)
        left, right = self.face_slice(axis, 0), self.face_slice(axis, 1)
        X = primitives[self.xid]
        # Also supported when hydrodynamic convection is disabled for tests.
        Xf = jnp.where(drift >= 0., X[left], X[right])
        flux = flux.at[0].add(-mass).at[1].add(mass)
        flux = flux.at[self.info.ids_energy].add(-enthalpy)
        return flux.at[self.xid].set(drift*Xf-D*grad_X), drift

    def number_source(self, primitives, U, axis):
        lo, hi = self.adjacent_faces(axis)
        interior = self.domain.domain_slices_conservatives
        return primitives[self.xid][interior]*(U[hi]-U[lo])/self.domain.get_device_cell_sizes()[axis]

    def stability_rate(self, primitives):
        """Conservative bound for added diffusion and number-fraction drift."""
        rate = 0.
        for axis in self.axes:
            D, _, drift, _, _ = self.face_data(primitives, axis)
            lo, hi = self.adjacent_faces(axis)
            dx = self.domain.get_device_cell_sizes()[axis]
            rate = rate + (D[lo]+D[hi])/dx**2 + jnp.maximum(jnp.abs(drift[lo]), jnp.abs(drift[hi]))/dx
        return rate
