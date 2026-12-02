"""3D quadrupole trap.

Linear potential, density of states  g(eps) ~ eps^(7/2),  so  s = 9/2.

Geometry (book sec:quadrupole, Table 2.1)
-----------------------------------------
geometry="anisotropic" (default, book):
    U = A_bar r~,   r~ = sqrt(x^2/4 + y^2/4 + z^2)
    (axial gradient twice the radial one).  With x = 2x~, y = 2y~ the
    spatial integral carries d^3r = 4 d^3r~, so
        N_T = 32 pi (kB T / A_bar)^3 / lambda^3 = 8 pi (kB T)^3 V_g / lambda^3,
        V_g = 4 / A_bar^3.
geometry="spherical" (v0.1.0, see evap_cool.legacy):
    U = A_bar r,
        N_T = 8 pi (kB T / A_bar)^3 / lambda^3,     V_g = 1 / A_bar^3.

The two differ only by the constant factor 4 in N_T and V_g: at fixed
(N0, T0) the anisotropic alpha_0 is lower by ln 4; at fixed alpha the
energy ratios and every V_g-normalized quantity are identical.

Equilibrium:
    N = N_T(T) * g_{9/2}(alpha)
    E = (9/2) * N * kB * T * g_{11/2}(alpha) / g_{9/2}(alpha)

Evaporation model: the energy cut (cut_model="energy", the default since
v0.2.0; book sec:quadrupole) removes every atom with p^2/2m + U(r) > eps_c,
so N1/N0 = G_{9/2}(alpha0, eta) / g_{9/2}(alpha0)
(`energy_cut_recurrences(4.5)`, built lazily on first use).  The momentum
cut of v0.1.0 (cut_model="momentum", see evap_cool.legacy) uses the specs
produced by `pure_geometry_recurrences(4.5)` in __init__.  Both are
consumed by `truncated_NEO`, inherited from the Trap base class.
"""

from dataclasses import dataclass

import mpmath as mp

from ..constants import ConstantsEV
from ..polylog import g_full
from ..recurrences import pure_geometry_recurrences
from .base import Trap


# Accepted values of QuadrupoleTrap.geometry and the factor c of
# N_T = c pi (kB T / A_bar)^3 / lambda^3 (V_g = (c/8) / A_bar^3).
_GEOMETRY_FACTOR = {"anisotropic": 32, "spherical": 8}


@dataclass
class QuadrupoleTrap(Trap):
    A_bar: float = 0.0
    h: float = 0.0
    m: float = 0.0
    geometry: str = "anisotropic"

    def __init__(
        self,
        A_bar: float,
        m: float = ConstantsEV.m_Na23,
        h: float = ConstantsEV.h,
        kB: float = ConstantsEV.kB,
        cut_model: str = "energy",
        geometry: str = "anisotropic",
    ):
        """Quadrupole trap U = A_bar r~ ("anisotropic", book) or A_bar r ("spherical", v0.1.0).

        Raises
        ------
        ValueError
            `geometry` is not "anisotropic" or "spherical".
        """
        if geometry not in _GEOMETRY_FACTOR:
            raise ValueError(
                f"geometry must be one of {tuple(_GEOMETRY_FACTOR)}, got {geometry!r}."
            )
        super().__init__(
            name="quadrupole",
            s=4.5,
            recurrences=pure_geometry_recurrences(4.5),
            kB=kB,
            cut_model=cut_model,
        )
        self.A_bar = A_bar
        self.h = h
        self.m = m
        self.geometry = geometry

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def thermal_wavelength(self, T):
        return self.h / mp.sqrt(2 * mp.pi * self.m * self.kB * mp.mpf(T))

    def _prefactor_N(self, T):
        """N_T(T) in  N_eq = N_T(T) * g_{9/2}(alpha).  Scales as T^{9/2}.

        32 pi (kB T/A_bar)^3 / lambda^3 ("anisotropic") or
        8 pi (kB T/A_bar)^3 / lambda^3 ("spherical", v0.1.0).
        """
        lam = self.thermal_wavelength(T)
        c = _GEOMETRY_FACTOR[self.geometry]
        return c * mp.pi * (self.kB * mp.mpf(T) / self.A_bar) ** 3 / lam**3

    # ------------------------------------------------------------------
    # Equilibrium equations of state
    # ------------------------------------------------------------------
    def equilibrium_N(self, T, mu, sign):
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        return self._prefactor_N(T) * g_full(4.5, alpha, sign)

    def equilibrium_E(self, T, mu, sign):
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        N = self.equilibrium_N(T, mu, sign)
        return (
            4.5 * N * self.kB * mp.mpf(T)
            * g_full(5.5, alpha, sign) / g_full(4.5, alpha, sign)
        )

    # ------------------------------------------------------------------
    # Fused Jacobian for the (T, mu) Newton-Raphson rethermalization
    #
    # Same structure as box.py with s = 9/2:
    #   A(T) ~ T^{9/2}, so dA/dT = (9/2) A / T
    #   u(alpha)  = g_{s+1} / g_s          = g_{11/2} / g_{9/2}
    #   u'(alpha) = 1 - g_{s-1} g_{s+1}/g_s^2  with s-1 = 7/2
    # ------------------------------------------------------------------
    def fused_jacobian(self, T, mu, N_target, E_target, sign):
        T = mp.mpf(T)
        mu = mp.mpf(mu)
        alpha = mu / (self.kB * T)

        # Three polylog orders: s-1, s, s+1  (i.e. 7/2, 9/2, 11/2)
        g_72  = g_full(3.5, alpha, sign)
        g_92  = g_full(4.5, alpha, sign)
        g_112 = g_full(5.5, alpha, sign)

        A = self._prefactor_N(T)

        u  = g_112 / g_92
        up = 1 - g_72 * g_112 / g_92**2

        f_val = A * g_92 - N_target
        g_val = 4.5 * N_target * self.kB * T * u - E_target

        f_y_val = (A / (self.kB * T)) * g_72
        f_x_val = A * ((4.5 / T) * g_92 - (alpha / T) * g_72)

        g_y_val = 4.5 * N_target * up
        g_x_val = 4.5 * N_target * self.kB * (u - alpha * up)

        return (f_val, g_val, f_x_val, f_y_val, g_x_val, g_y_val)

    # ------------------------------------------------------------------
    # Maxwell–Boltzmann temperature: d/2 = 9/2  →  factor 4/(9 sqrt(pi))
    # ------------------------------------------------------------------
    #def mb_temperature(self, Q, T):
        #eta = mp.sqrt(Q / T)
        #exp_term = mp.exp(-Q / T)
        #erf_term = ss.erf(float(eta))
        #c1 = 2 / mp.sqrt(mp.pi)
        #c2 = 4 / (9 * mp.sqrt(mp.pi))
        #num = (4/3) * erf_term - c1 * eta * exp_term - c2 * (Q / T) ** 1.5 * exp_term
        #den = erf_term - c1 * eta * exp_term
        #return float(T * num / den)

    # ------------------------------------------------------------------
    # Storage / debugging
    # ------------------------------------------------------------------
    def describe(self):
        return {**super().describe(),
                "A_bar": self.A_bar, "m": self.m, "h": self.h,
                "geometry": self.geometry}

    @property
    def volume_global(self):
        """V_g = 4 / A_bar^3 ("anisotropic") or 1 / A_bar^3 ("spherical", v0.1.0)."""
        if self.geometry == "spherical":
            return 1 / self.A_bar ** 3
        return 4 / self.A_bar ** 3