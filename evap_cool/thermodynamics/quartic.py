"""3D pure quartic trap (new in v0.2.0; no v0.1.0 legacy).

Potential (book sec:quartic, Table 2.1)
---------------------------------------
    U(r) = m (zeta_x^2 x^4 + zeta_y^2 y^4 + zeta_z^2 z^4),

zeta_v in 1/(m s), so that m zeta^2 x^4 is an energy.  With
int dx exp(-a x^4) = 2 Gamma(5/4) a^(-1/4) the spatial integral gives
tau = 3/4, so the density of states is g(eps) ~ eps^(5/4) and

    s = delta = 9/4,
    N_T = 8 Gamma(5/4)^3 (kB T / m)^(3/4) V_g / lambda^3,
    V_g = zeta_bar^(-3/2) = (zeta_x zeta_y zeta_z)^(-1/2),
    zeta_bar = (zeta_x zeta_y zeta_z)^(1/3).

V_g is evaluated from the product zeta_x zeta_y zeta_z, never a cube root.
Missing zeta_y / zeta_z default to zeta_x (isotropic trap).

Equilibrium
-----------
    N = N_T(T) k_{9/4}(alpha),
    E = (9/4) N kB T k_{13/4}(alpha) / k_{9/4}(alpha),
    Omega = -E / (9/4)     (Trap.equilibrium_Omega default),
with k = g (BE), f (FD), e^alpha (MB).  State functions and response
functions are the generic power-law ones (Trap.equilibrium_state_functions,
Trap.equilibrium_thermal_coefficients, Trap.mb_*) with s = 9/4.

Evaporation model
-----------------
The energy cut (cut_model="energy", default): every atom with
p^2/2m + U(r) > eps_c is removed; the cut region is the "superellipsoid"
U <= eps_c.  N1/N0 = G_{9/4}(alpha0, eta) / g_{9/4}(alpha0), etc.
(`energy_cut_recurrences(2.25)`, consumed by `Trap.truncated_NEO`).
`recurrences = pure_geometry_recurrences(2.25)` is set only because the
base class needs it; the momentum cut is a v0.1.0 legacy model that was
never used for this trap and is not part of its validation.

Rethermalization: `fused_jacobian` is the generic power-law Jacobian of
the base class (`Trap._power_law_fused_jacobian`) with s = 9/4.

Units
-----
SI (ConstantsSI), like BoxTrap and the mixed traps.  zeta_x = 4.6e6
1/(m s) with N0 = 1e7, T0 = 5e-5 K gives a classical alpha0 close to -10
for Na-23.
"""

from __future__ import annotations

from dataclasses import dataclass

import mpmath as mp

from ..constants import ConstantsSI
from ..polylog import g_full
from ..recurrences import pure_geometry_recurrences
from .base import Trap


@dataclass
class QuarticTrap(Trap):
    zeta_x: float = 0.0
    zeta_y: float | None = None
    zeta_z: float | None = None
    h: float = 0.0
    m: float = 0.0

    def __init__(
        self,
        zeta_x: float,
        zeta_y: float | None = None,
        zeta_z: float | None = None,
        m: float = ConstantsSI.m_Na23,
        h: float = ConstantsSI.h,
        kB: float = ConstantsSI.kB,
        cut_model: str = "energy",
    ):
        """Quartic trap U = m sum_v zeta_v^2 x_v^4 (zeta in 1/(m s), SI).

        `zeta_y` and `zeta_z` default to `zeta_x`.

        Raises
        ------
        ValueError
            A non-positive zeta.
        """
        zeta_y = zeta_x if zeta_y is None else zeta_y
        zeta_z = zeta_x if zeta_z is None else zeta_z
        for label, z in (("zeta_x", zeta_x), ("zeta_y", zeta_y), ("zeta_z", zeta_z)):
            if not (z > 0):
                raise ValueError(f"QuarticTrap: {label} must be positive, got {z!r}.")
        super().__init__(
            name="quartic",
            s=2.25,
            recurrences=pure_geometry_recurrences(2.25),
            kB=kB,
            cut_model=cut_model,
        )
        self.zeta_x = zeta_x
        self.zeta_y = zeta_y
        self.zeta_z = zeta_z
        self.h = h
        self.m = m

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @property
    def zeta_bar(self):
        """Geometric mean (zeta_x zeta_y zeta_z)^(1/3)."""
        return float(mp.cbrt(self._zeta_product()))

    def _zeta_product(self):
        """zeta_x zeta_y zeta_z = zeta_bar^3."""
        return mp.mpf(self.zeta_x) * self.zeta_y * self.zeta_z

    def thermal_wavelength(self, T):
        """De Broglie thermal wavelength lambda(T) = h / sqrt(2 pi m kB T)."""
        return self.h / mp.sqrt(2 * mp.pi * self.m * self.kB * mp.mpf(T))

    def _prefactor_N(self, T):
        """N_T(T) = 8 Gamma(5/4)^3 (kB T/m)^(3/4) V_g / lambda^3.  Scales as T^(9/4)."""
        T = mp.mpf(T)
        return (8 * mp.gamma(mp.mpf(5) / 4) ** 3
                * (self.kB * T / self.m) ** (mp.mpf(3) / 4)
                / mp.sqrt(self._zeta_product())
                / self.thermal_wavelength(T) ** 3)

    # ------------------------------------------------------------------
    # Equilibrium equations of state
    # ------------------------------------------------------------------
    def equilibrium_N(self, T, mu, sign):
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        return self._prefactor_N(T) * g_full(2.25, alpha, sign)

    def equilibrium_E(self, T, mu, sign):
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        N = self.equilibrium_N(T, mu, sign)
        return (
            mp.mpf(9) / 4 * N * self.kB * mp.mpf(T)
            * g_full(3.25, alpha, sign) / g_full(2.25, alpha, sign)
        )

    # ------------------------------------------------------------------
    # Fused Jacobian: the generic power-law one with s = 9/4
    # (orders k_{5/4}, k_{9/4}, k_{13/4}).
    # ------------------------------------------------------------------
    def fused_jacobian(self, T, mu, N_target, E_target, sign):
        return self._power_law_fused_jacobian(T, mu, N_target, E_target, sign)

    # ------------------------------------------------------------------
    # Storage / debugging
    # ------------------------------------------------------------------
    def describe(self):
        """Constructor arguments plus the derived `zeta_bar`."""
        return {**super().describe(),
                "zeta_x": self.zeta_x, "zeta_y": self.zeta_y,
                "zeta_z": self.zeta_z, "m": self.m, "h": self.h,
                "zeta_bar": self.zeta_bar}

    @property
    def volume_global(self):
        """V_g = zeta_bar^(-3/2) = (zeta_x zeta_y zeta_z)^(-1/2)."""
        return float(1 / mp.sqrt(self._zeta_product()))
