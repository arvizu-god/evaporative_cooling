"""3D harmonic oscillator trap (isotropic or anisotropic).

Potential  U(r) = (1/2) m (omega_x^2 x^2 + omega_y^2 y^2 + omega_z^2 z^2),
density of states  g(eps) ~ eps^2,  so  s = 3.  Book sec:harmonic,
Table 2.1, with  omega_bar = (omega_x omega_y omega_z)^(1/3):

    N_T = (kB T / (hbar omega_bar))^3,     V_g = omega_bar^-3.

Construction: either `omega` alone (isotropic, omega_bar = omega; the
v0.1.0 form, positional `OscillatorTrap(omega)` keeps working with
identical numbers) or all three of `omega_x`, `omega_y`, `omega_z`
(keyword-only).  In the anisotropic case N_T and V_g are evaluated with
the product omega_x omega_y omega_z = omega_bar^3, never a cube root.

Equilibrium:
    N = N_T(T) * g_3(alpha)
    E = 3 * N * kB * T * g_4(alpha) / g_3(alpha)

Evaporation model: the energy cut (cut_model="energy", the default since
v0.2.0; book sec:harmonic) removes every atom with p^2/2m + U(r) > eps_c,
so N1/N0 = G_3(alpha0, eta) / g_3(alpha0) (`energy_cut_recurrences(3.0)`,
built lazily on first use).  The momentum cut of v0.1.0
(cut_model="momentum", see evap_cool.legacy) uses the specs produced by
`pure_geometry_recurrences(3.0)` in __init__.  Both are consumed by
`truncated_NEO`, inherited from the Trap base class.

Note on the recurrences:
    `pure_geometry_recurrences(3.0)` returns the corrected formula with
    half-integer bar-polylog orders (g_bar_{5/2} for the N term, g_bar_{7/2}
    and g_bar_{5/2} for the E term), per eqs. (48) and (50) of the paper.
    The legacy notebook implementation used integer orders (g_bar_2,
    g_bar_3) which is incorrect — see the refactor regression notes.
"""

from __future__ import annotations

from dataclasses import dataclass

import mpmath as mp

from ..constants import ConstantsEV
from ..polylog import g_full
from ..recurrences import pure_geometry_recurrences
from .base import Trap


@dataclass
class OscillatorTrap(Trap):
    omega: float | None = None
    hbar: float = 0.0
    m: float = 0.0
    omega_x: float | None = None
    omega_y: float | None = None
    omega_z: float | None = None

    def __init__(
        self,
        omega: float | None = None,
        m: float = ConstantsEV.m_Na23,
        hbar: float = ConstantsEV.hbar,
        kB: float = ConstantsEV.kB,
        cut_model: str = "energy",
        *,
        omega_x: float | None = None,
        omega_y: float | None = None,
        omega_z: float | None = None,
    ):
        """Harmonic trap from `omega` (isotropic) or `omega_x, omega_y, omega_z`.

        Raises
        ------
        ValueError
            Neither or both forms given, or only some of the three
            frequencies.
        """
        axes = (omega_x, omega_y, omega_z)
        n_axes = sum(w is not None for w in axes)
        if omega is not None and n_axes == 0:
            pass                                   # isotropic (v0.1.0 form)
        elif omega is None and n_axes == 3:
            pass                                   # anisotropic
        else:
            raise ValueError(
                "OscillatorTrap needs either `omega` alone (isotropic) or all "
                "three of `omega_x`, `omega_y`, `omega_z`; got "
                f"omega={omega!r}, omega_x={omega_x!r}, omega_y={omega_y!r}, "
                f"omega_z={omega_z!r}."
            )
        super().__init__(
            name="oscillator",
            s=3.0,
            recurrences=pure_geometry_recurrences(3.0),
            kB=kB,
            cut_model=cut_model,
        )
        self.omega = omega
        self.omega_x = omega_x
        self.omega_y = omega_y
        self.omega_z = omega_z
        self.hbar = hbar
        self.m = m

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
        return float(mp.cbrt(mp.mpf(self.omega_x) * self.omega_y * self.omega_z))

    def _omega_bar_cubed(self):
        """omega_bar^3 = omega_x omega_y omega_z (anisotropic only)."""
        return mp.mpf(self.omega_x) * self.omega_y * self.omega_z

    def _prefactor_N(self, T):
        """N_T(T) = (kB T / (hbar omega_bar))^3 in  N_eq = N_T * g_3(alpha).  Scales as T^3."""
        if self.isotropic:
            return (self.kB * mp.mpf(T) / (self.hbar * self.omega)) ** 3
        return (self.kB * mp.mpf(T) / self.hbar) ** 3 / self._omega_bar_cubed()

    # ------------------------------------------------------------------
    # Equilibrium equations of state
    # ------------------------------------------------------------------
    def equilibrium_N(self, T, mu, sign):
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        return self._prefactor_N(T) * g_full(3, alpha, sign)

    def equilibrium_E(self, T, mu, sign):
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        N = self.equilibrium_N(T, mu, sign)
        return (
            3 * N * self.kB * mp.mpf(T)
            * g_full(4, alpha, sign) / g_full(3, alpha, sign)
        )

    # ------------------------------------------------------------------
    # Fused Jacobian for the (T, mu) Newton-Raphson rethermalization
    #
    # Same structure as box.py with s = 3:
    #   A(T) ~ T^3, so dA/dT = 3 A / T
    #   u(alpha)  = g_4 / g_3
    #   u'(alpha) = 1 - g_2 g_4 / g_3^2
    # ------------------------------------------------------------------
    def fused_jacobian(self, T, mu, N_target, E_target, sign):
        T = mp.mpf(T)
        mu = mp.mpf(mu)
        alpha = mu / (self.kB * T)

        # Three polylog orders: s-1, s, s+1  (i.e. 2, 3, 4)
        g2 = g_full(2, alpha, sign)
        g3 = g_full(3, alpha, sign)
        g4 = g_full(4, alpha, sign)

        A = self._prefactor_N(T)

        u  = g4 / g3
        up = 1 - g2 * g4 / g3**2

        f_val = A * g3 - N_target
        g_val = 3 * N_target * self.kB * T * u - E_target

        f_y_val = (A / (self.kB * T)) * g2
        f_x_val = A * ((3 / T) * g3 - (alpha / T) * g2)

        g_y_val = 3 * N_target * up
        g_x_val = 3 * N_target * self.kB * (u - alpha * up)

        return (f_val, g_val, f_x_val, f_y_val, g_x_val, g_y_val)

    # ------------------------------------------------------------------
    # Maxwell–Boltzmann temperature: d/2 = 3  →  factor 4/(6 sqrt(pi)) = 2/(3 sqrt(pi))
    # ------------------------------------------------------------------
    #def mb_temperature(self, Q, T):
        #eta = mp.sqrt(Q / T)
        #exp_term = mp.exp(-Q / T)
        #erf_term = ss.erf(float(eta))
        #c1 = 2 / mp.sqrt(mp.pi)
        #c2 = 4 / (6 * mp.sqrt(mp.pi))
        #num = (3 / 2) * erf_term - c1 * eta * exp_term - c2 * (Q / T) ** 1.5 * exp_term
        #den = erf_term - c1 * eta * exp_term
        #return float(T * num / den)

    # ------------------------------------------------------------------
    # Storage / debugging
    # ------------------------------------------------------------------
    def describe(self):
        """Constructor arguments plus the derived `omega_bar`.

        Isotropic traps record omega_x = omega_y = omega_z = None (the
        constructor form), anisotropic ones omega = None, so the dict
        (minus `omega_bar`) rebuilds the same trap.
        """
        return {**super().describe(),
                "omega": self.omega, "m": self.m, "hbar": self.hbar,
                "omega_x": self.omega_x, "omega_y": self.omega_y,
                "omega_z": self.omega_z, "omega_bar": float(self.omega_bar)}

    @property
    def volume_global(self):
        """V_g = omega_bar^-3."""
        if self.isotropic:
            return 1 / self.omega ** 3
        return 1 / self._omega_bar_cubed()