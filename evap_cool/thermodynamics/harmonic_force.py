"""Harmonic trap with a uniform force (new in v0.2.0; no v0.1.0 legacy).

Potential (book sec:linear)
---------------------------
    U(r) = (m/2)(omega_x^2 x^2 + omega_y^2 y^2 + omega_z^2 z^2) - F z
         = (m/2)(omega_x^2 x^2 + omega_y^2 y^2 + omega_z^2 (z - z0)^2) - Delta_U,

    z0 = F / (m omega_z^2)        (the sag),
    Delta_U = F^2 / (2 m omega_z^2)   (self.delta_U, in J).

The force lowers the minimum of U to -Delta_U.  Energies (E, mu, the cut
eps_c = kB Q) are measured from the ORIGINAL zero of U, as in the book.
force=None gives gravity on Na-23, F = m * 9.81 N; only F^2 enters.

Primed variables
----------------
Measured from the bottom of the tilted trap,
    alpha' = alpha + Delta_U / (kB T) = (mu + Delta_U) / (kB T),
    eta'   = eta   + Delta_U / (kB T),      E' = E + N Delta_U.
Every spatial integral is the harmonic one (sec:harmonic) at alpha', so
with k = g (BE), f (FD), e^alpha (MB) and N_T = (kB T / hbar omega_bar)^3:

    N     = N_T k_3(alpha'),
    E     = 3 kB T N_T k_4(alpha') - N Delta_U,
    Omega = -kB T N_T k_4(alpha') = -(E + N Delta_U)/3   (not -E/s),
    S     = N kB [4 r'_+ - alpha'],   r'_+ = k_4(alpha')/k_3(alpha'),
    H = E - Omega,  F = Omega + mu N,  G = mu N,
and C_V, C_P, kappa_T, B_P are the harmonic ones at alpha'.

Evaporation model (energy cut only)
-----------------------------------
The cut removes every atom with H = p^2/2m + U(r) > eps_c.  The step is the
harmonic one at (alpha0', eta'), `energy_cut_recurrences(3)`, except for
the energy:
    N1 = N0 G_3/g_3,   E1 = (E0 + N0 Delta_U) G_4/g_4 - N1 Delta_U,
    Omega_cut = Omega0 * [Omega ratio].
N and E' are conserved by the rethermalization, so the harmonic equations
hold in primed variables; mu1 = alpha1' kB T1 - Delta_U.

The momentum cut (v0.1.0 model) is not defined for this trap:
cut_model="momentum" raises NotImplementedError.  `recurrences` is set to
`pure_geometry_recurrences(3.0)` only because the base class needs it.

Bose-Einstein condensation happens at alpha' = 0, i.e. mu = -Delta_U
(`condensation_mu`); the peak phase-space density is k_{3/2}(alpha').

Validity: the RF-knife caveat (book sec:linear)
------------------------------------------------
An RF knife at fixed frequency selects a surface of constant MAGNETIC
energy, centred at the magnetic minimum; the cut used here is a surface of
constant TOTAL energy, centred at the sag position z0.  The two coincide
only when the sag is small compared with the cloud, Delta_U << kB T.  For
gravity on Na-23 and omega = 2 pi x 100 Hz, Delta_U / kB = 3.4e-7 K, i.e.
0.0067 kB T0 at T0 = 5e-5 K, growing as T drops; the sag is z0 = 25 um.
When the sag is large, atoms leave mainly through the lower part of the
resonance surface (one-dimensional evaporation) and the energy-cut model
overestimates the evaporation rate.

Generalized volume
------------------
V_g = omega_bar^-3 (book convention: V_g varies at fixed Delta_U), so
Omega is proportional to V_g and P = -Omega / V_g.

Units: SI (ConstantsSI).
"""

from __future__ import annotations

from dataclasses import dataclass

import mpmath as mp

from ..constants import ConstantsSI
from ..polylog import g_full
from ..recurrences import evaluate_fused, pure_geometry_recurrences
from .base import Trap
from .equilibrium import (
    equilibrium_state_functions_pure_geometry,
    equilibrium_thermal_coefficients_pure_geometry,
)
from .maxwell_boltzmann import (
    mb_particle_number_energy_cut as _mb_particle_number_energy_cut_kernel,
    mb_temperature_energy_cut as _mb_temperature_energy_cut_kernel,
    mb_state_functions_pure_geometry,
)

#: Standard gravity used for force=None [m/s^2].
G_STANDARD = 9.81


@dataclass
class HarmonicForceTrap(Trap):
    omega: float | None = None
    force: float | None = None
    omega_x: float | None = None
    omega_y: float | None = None
    omega_z: float | None = None
    m: float = 0.0
    hbar: float = 0.0
    delta_U: float = 0.0

    def __init__(
        self,
        omega: float | None = None,
        force: float | None = None,
        *,
        omega_x: float | None = None,
        omega_y: float | None = None,
        omega_z: float | None = None,
        m: float = ConstantsSI.m_Na23,
        hbar: float = ConstantsSI.hbar,
        kB: float = ConstantsSI.kB,
        cut_model: str = "energy",
    ):
        """Harmonic trap plus uniform force F along z (SI).

        Frequencies: either `omega` alone (isotropic) or all three of
        `omega_x`, `omega_y`, `omega_z`.  `force` in N; None -> gravity,
        F = m * 9.81.

        Raises
        ------
        ValueError
            Neither or both frequency forms given, or only some of the
            three frequencies.
        NotImplementedError
            cut_model="momentum" (the momentum cut is not defined for this
            trap).
        """
        axes = (omega_x, omega_y, omega_z)
        n_axes = sum(w is not None for w in axes)
        if not ((omega is not None and n_axes == 0)
                or (omega is None and n_axes == 3)):
            raise ValueError(
                "HarmonicForceTrap needs either `omega` alone (isotropic) or "
                "all three of `omega_x`, `omega_y`, `omega_z`; got "
                f"omega={omega!r}, omega_x={omega_x!r}, omega_y={omega_y!r}, "
                f"omega_z={omega_z!r}."
            )
        if cut_model == "momentum":
            raise NotImplementedError(self._MOMENTUM_MESSAGE)
        super().__init__(
            name="harmonic_force",
            s=3.0,
            recurrences=pure_geometry_recurrences(3.0),
            kB=kB,
            cut_model=cut_model,
        )
        self.omega = omega
        self.omega_x = omega_x
        self.omega_y = omega_y
        self.omega_z = omega_z
        self.m = m
        self.hbar = hbar
        self.force = m * G_STANDARD if force is None else force
        w_z = omega if omega is not None else omega_z
        self.delta_U = float(mp.mpf(self.force) ** 2 / (2 * mp.mpf(m) * mp.mpf(w_z) ** 2))

    _MOMENTUM_MESSAGE = (
        "HarmonicForceTrap supports only the energy cut (cut_model='energy'). "
        "The momentum cut |p| <= q_c is the v0.1.0 legacy model; it was never "
        "defined for the harmonic trap with a uniform force (book sec:linear)."
    )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def isotropic(self) -> bool:
        """True if built from `omega` alone."""
        return self.omega is not None

    @property
    def omega_bar(self):
        """Geometric-mean frequency (omega_x omega_y omega_z)^(1/3); `omega` if isotropic."""
        if self.isotropic:
            return self.omega
        return float(mp.cbrt(self._omega_bar_cubed()))

    def _omega_bar_cubed(self):
        """omega_bar^3 = omega_x omega_y omega_z (anisotropic only)."""
        return mp.mpf(self.omega_x) * self.omega_y * self.omega_z

    @property
    def sag(self):
        """Displacement of the trap minimum z0 = F / (m omega_z^2) [m]."""
        w_z = self.omega if self.isotropic else self.omega_z
        return float(mp.mpf(self.force) / (mp.mpf(self.m) * mp.mpf(w_z) ** 2))

    def _prefactor_N(self, T):
        """N_T(T) = (kB T / (hbar omega_bar))^3 in N_eq = N_T k_3(alpha').  Scales as T^3."""
        if self.isotropic:
            return (self.kB * mp.mpf(T) / (self.hbar * self.omega)) ** 3
        return (self.kB * mp.mpf(T) / self.hbar) ** 3 / self._omega_bar_cubed()

    def alpha_prime(self, T, mu):
        """alpha' = (mu + Delta_U) / (kB T), the fugacity from the trap bottom."""
        return (mp.mpf(mu) + mp.mpf(self.delta_U)) / (self.kB * mp.mpf(T))

    def _require_energy_cut(self, cut_model):
        if self._resolve_cut_model(cut_model) != "energy":
            raise NotImplementedError(self._MOMENTUM_MESSAGE)

    # ------------------------------------------------------------------
    # Equilibrium equations of state
    # ------------------------------------------------------------------
    def equilibrium_N(self, T, mu, sign):
        return self._prefactor_N(T) * g_full(3, self.alpha_prime(T, mu), sign)

    def equilibrium_E(self, T, mu, sign):
        """E = 3 kB T N_T k_4(alpha') - Delta_U N."""
        T = mp.mpf(T)
        a_p = self.alpha_prime(T, mu)
        A = self._prefactor_N(T)
        return (3 * self.kB * T * A * g_full(4, a_p, sign)
                - mp.mpf(self.delta_U) * A * g_full(3, a_p, sign))

    def equilibrium_Omega(self, T, mu, sign):
        """Omega = -kB T N_T k_4(alpha') = -(E + N Delta_U)/3 (not -E/s)."""
        T = mp.mpf(T)
        return -self.kB * T * self._prefactor_N(T) * g_full(4, self.alpha_prime(T, mu), sign)

    def peak_phase_space_density(self, T, mu, sign):
        """D = k_{3/2}(alpha'): the density peaks at the bottom of the tilted trap."""
        a_p = self.alpha_prime(T, mu)
        if sign == 0:
            return mp.exp(a_p)
        return g_full(mp.mpf(3) / 2, a_p, sign)

    def condensation_mu(self, T):
        """BE condensation at alpha' = 0, i.e. mu = -Delta_U (independent of T)."""
        return -self.delta_U

    def condenses_after_cut(self, N1, E1, T_hint, *, rtol: float = 1e-14,
                            max_iter: int = 400) -> bool:
        """True if a Bose gas with post-cut (N1, E1) rethermalizes below T_c.

        The two-phase branch is the harmonic one in primed variables (book
        sec:linear): the condensate sits at the trap bottom, U = -Delta_U,
        so the conserved energy measured from the bottom is
        E1' = E1 + N1 Delta_U, carried by the thermal cloud alone.  At
        alpha' = 0, E'(T) = 3 kB T N_T(T) zeta(4) ~ T^4 fixes T*, and the
        gas ends condensed iff N1 >= N_T(T*) zeta(3).  Closed form, no
        bisection (`rtol`, `max_iter` are accepted for signature
        compatibility with `Trap.condenses_after_cut` and ignored).

        The generic base-class method compares E(T, mu_c) = E1 with the
        unprimed energy (condensate energy taken as 0); it gives the same
        decision while E(T, mu_c) increases with T, but needs E1 > 0 and
        Delta_U < 2.7 kB T, so it is not used here.

        Raises
        ------
        ArithmeticError
            Non-finite N1, or E1' <= 0.
        """
        N1 = mp.mpf(N1)
        E1p = mp.mpf(E1) + N1 * mp.mpf(self.delta_U)
        if not (mp.isfinite(E1p) and E1p > 0 and mp.isfinite(N1)):
            raise ArithmeticError(
                f"condenses_after_cut: invalid post-cut state N1={N1}, E1={E1}"
            )
        T_h = mp.mpf(T_hint)
        A_h = self._prefactor_N(T_h)
        # E'(T) = 3 kB T A(T) zeta(4), A ~ T^3  =>  (T*/T_h)^4 = E1' / E'(T_h)
        x = (E1p / (3 * self.kB * T_h * A_h * mp.zeta(4))) ** (mp.mpf(1) / 4)
        N_star = A_h * x**3 * mp.zeta(3)
        return bool(N1 >= N_star)

    # ------------------------------------------------------------------
    # Truncation step: harmonic energy cut at (alpha0', eta')
    # ------------------------------------------------------------------
    def truncated_NEO(self, N, T, mu, E, Omega, Q, sign, cut_model=None):
        """Energy cut at Q: return (N1, E1, Omega_cut) before rethermalization.

        Ratios from `energy_cut_recurrences(3)` at
        alpha0' = (mu + Delta_U)/(kB T), eta' = Q/T + Delta_U/(kB T);
            N1 = N rN,   E1 = (E + N Delta_U) rE - N1 Delta_U,
            Omega_cut = Omega rOmega.

        Raises
        ------
        NotImplementedError
            cut_model (or self.cut_model) is "momentum".
        """
        self._require_energy_cut(cut_model)
        T = mp.mpf(T)
        dU = mp.mpf(self.delta_U)
        kT = self.kB * T
        alpha_p = (mp.mpf(mu) + dU) / kT
        eta_p = mp.mpf(Q) / T + dU / kT
        ratios = evaluate_fused(self._recurrences_for("energy"), alpha_p, eta_p, sign)
        N1 = ratios["N"] * N
        E1 = (mp.mpf(E) + mp.mpf(N) * dU) * ratios["E"] - N1 * dU
        return (N1, E1, ratios["Omega"] * Omega)

    # ------------------------------------------------------------------
    # Fused Jacobian for the (T, mu) Newton-Raphson rethermalization
    #
    #   f = N_eq - N_t = A k3 - N_t
    #   g = E_eq - E_t = 3 kB T A k4 - Delta_U A k3 - E_t
    # with A = N_T(T) ~ T^3, alpha' = (mu + Delta_U)/(kB T):
    #   d alpha'/d mu = 1/(kB T),  d alpha'/dT = -alpha'/T,  dk_n/dalpha' = k_{n-1}
    #   df/dmu = A k2 / (kB T)
    #   df/dT  = A (3 k3 - alpha' k2) / T
    #   dg/dmu = 3 A k3 - Delta_U A k2 / (kB T)
    #   dg/dT  = 12 kB A k4 - 3 kB alpha' A k3 - Delta_U df/dT
    # Unlike the per-trap versions, g uses N_eq (not N_target): it is the
    # exact E_eq - E_t at every (T, mu).  The root is the same.
    # ------------------------------------------------------------------
    def fused_jacobian(self, T, mu, N_target, E_target, sign):
        T = mp.mpf(T)
        dU = mp.mpf(self.delta_U)
        kT = self.kB * T
        a_p = (mp.mpf(mu) + dU) / kT

        k2 = g_full(2, a_p, sign)
        k3 = g_full(3, a_p, sign)
        k4 = g_full(4, a_p, sign)

        A = self._prefactor_N(T)

        f_val = A * k3 - N_target
        g_val = 3 * kT * A * k4 - dU * A * k3 - E_target

        f_y_val = A * k2 / kT
        f_x_val = A * (3 * k3 - a_p * k2) / T

        g_y_val = 3 * A * k3 - dU * A * k2 / kT
        g_x_val = 12 * self.kB * A * k4 - 3 * self.kB * a_p * A * k3 - dU * f_x_val

        return (f_val, g_val, f_x_val, f_y_val, g_x_val, g_y_val)

    # ------------------------------------------------------------------
    # Equilibrium thermodynamics: harmonic at (mu', E'), then shift
    # ------------------------------------------------------------------
    def equilibrium_state_functions(self, N, T, mu, E, sign):
        """Omega, S, P, H, F, G at (T, mu): harmonic kernel at mu' = mu + Delta_U.

        The generic power-law kernel is evaluated at mu' and
        E' = E + N Delta_U; then H, F, G are shifted by -N Delta_U
        (Omega, S, P are unchanged).  Keys as the base class; "alpha" is
        alpha = mu/(kB T), and the extra key "alpha_prime" holds alpha'.
        """
        dU = mp.mpf(self.delta_U)
        shift = mp.mpf(N) * dU
        out = equilibrium_state_functions_pure_geometry(
            self.s, N, T, mp.mpf(mu) + dU, mp.mpf(E) + shift,
            self.volume_global, self.kB, sign,
        )
        for key in ("H", "F", "G"):
            out[key] = out[key] - shift
        out["alpha_prime"] = out["alpha"]
        out["alpha"] = mp.mpf(mu) / (self.kB * mp.mpf(T))
        return out

    def equilibrium_thermal_coefficients(self, N, T, mu, sign):
        """C_V, C_P, kappa_T, B_P: the harmonic ones at alpha' (book sec:linear)."""
        return equilibrium_thermal_coefficients_pure_geometry(
            self.s, N, T, mp.mpf(mu) + mp.mpf(self.delta_U),
            self.volume_global, self.kB, sign,
        )

    # ------------------------------------------------------------------
    # Maxwell-Boltzmann limit
    # ------------------------------------------------------------------
    def mb_alpha_prime(self, N, T):
        """MB alpha' = ln(N / N_T(T))."""
        return mp.log(mp.mpf(N) / self._prefactor_N(T))

    def mb_alpha(self, N, T):
        """MB alpha = mu/(kB T) = alpha' - Delta_U/(kB T)."""
        return self.mb_alpha_prime(N, T) - mp.mpf(self.delta_U) / (self.kB * mp.mpf(T))

    def mb_peak_phase_space_density(self, N, T):
        """MB D = e^alpha' = N / N_T(T)."""
        return mp.exp(self.mb_alpha_prime(N, T))

    def mb_state_functions(self, N, T, f_convention="book"):
        """MB Omega, S, P, H, F, G, alpha, Mu, E at (N, T).

        Generic power-law kernel at alpha' = ln(N/N_T), then
            alpha = alpha' - Delta_U/(kB T),  Mu = mu' - Delta_U,
            E = 3NkT - N Delta_U,  H = E - Omega = 4NkT - N Delta_U,
            F = NkT(alpha - 1),  G = NkT alpha,
        and Omega = -NkT, S = Nk(4 - alpha'), P unchanged.  The extra key
        "alpha_prime" holds alpha'.  `f_convention="v0.1.0"` is accepted for
        signature compatibility (F = NkT(alpha + 1)); this trap has no
        v0.1.0 data.
        """
        dU = mp.mpf(self.delta_U)
        alpha_p = self.mb_alpha_prime(N, T)
        out = mb_state_functions_pure_geometry(
            self.s, N, T, alpha_p, self.volume_global, self.kB,
            f_convention=f_convention,
        )
        shift = mp.mpf(N) * dU
        for key in ("H", "F", "G", "E"):
            out[key] = out[key] - shift
        out["Mu"] = out["Mu"] - dU
        out["alpha_prime"] = alpha_p
        out["alpha"] = alpha_p - dU / (self.kB * mp.mpf(T))
        return out

    def mb_particle_number(self, N, Q, T, cut_model=None):
        """MB energy cut: N1 = N P(3, eta'),  eta' = (Q + Delta_U/kB) / T."""
        self._require_energy_cut(cut_model)
        Q_p = mp.mpf(Q) + mp.mpf(self.delta_U) / self.kB
        return _mb_particle_number_energy_cut_kernel(N, Q_p, T, s=self.s)

    def mb_temperature(self, Q, T, cut_model=None):
        """MB energy cut: T1 = T P(4, eta') / P(3, eta'),  eta' = (Q + Delta_U/kB) / T."""
        self._require_energy_cut(cut_model)
        Q_p = mp.mpf(Q) + mp.mpf(self.delta_U) / self.kB
        return _mb_temperature_energy_cut_kernel(self.s, Q_p, T)

    # ------------------------------------------------------------------
    # Storage / debugging
    # ------------------------------------------------------------------
    def describe(self):
        """Constructor arguments plus the derived omega_bar, delta_U and sag."""
        return {**super().describe(),
                "omega": self.omega, "force": self.force,
                "omega_x": self.omega_x, "omega_y": self.omega_y,
                "omega_z": self.omega_z, "m": self.m, "hbar": self.hbar,
                "omega_bar": float(self.omega_bar),
                "delta_U": self.delta_U, "sag": self.sag}

    @property
    def volume_global(self):
        """V_g = omega_bar^-3 (book convention: V_g varies at fixed Delta_U)."""
        if self.isotropic:
            return 1 / self.omega ** 3
        return float(1 / self._omega_bar_cubed())
