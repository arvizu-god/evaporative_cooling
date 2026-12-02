"""Numerical semiclassical density of states for separable trapping potentials.

Nothing here assumes a power law.  The density of states is built from the
potential itself, in three steps:

1. One-dimensional DOS of each Cartesian direction, from the semiclassical
   phase-space count

       rho_1(e) = (sqrt(2m)/h) * integral_{U(z) < e} dz / sqrt(e - U(z))
                = (sqrt(2m)/h) * integral_0^e w(u) du / sqrt(e - u),

   where w(u) = sum over branches |dz/dU| is the 1D measure of the potential
   (U inverted by root finding).  The endpoint singularities are integrated
   exactly by QUADPACK's QAWS rule and e - u carries no cancellation.

2. Three-dimensional DOS of a separable potential U = U_x + U_y + U_z as the
   convolution rho = rho_x * rho_y * rho_z, done by adaptive quadrature.

3. Tabulation of ln(rho) against ln(eps) on a dense logarithmic grid and a
   cubic spline, plus the integrated count Phi(eps) = int_0^eps rho, which
   gives the grand potential for any statistics as Omega = -int Phi f.

Units
-----
Energies are in units of k_B T_0 and lengths in units of a length scale
`ell` chosen per direction.  With lambda_0 = h / sqrt(2 pi m k_B T_0),

    rho_1(e) [per k_B T_0] = (ell / (sqrt(pi) lambda_0)) * I(e),
    I(e) = integral dz~ / sqrt(e - U~(z~)).

The energy origin is the bottom of the trap: every potential below is
written with min U = 0, so the evaporation cut-off eps_c = k_B Q is measured
from the trap bottom, as for the power-law traps of the article.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

# SI constants, identical to evap_cool.constants.ConstantsSI
H_SI = 6.62607004e-34
HBAR_SI = H_SI / (2 * np.pi)
KB_SI = 1.38064852e-23
KB_EV = 8.617333262e-5
M_NA23 = 3.817545e-26


def thermal_wavelength(m: float, T0: float) -> float:
    """lambda_0 = h / sqrt(2 pi m k_B T_0) in metres."""
    return H_SI / np.sqrt(2 * np.pi * m * KB_SI * T0)


# ---------------------------------------------------------------------------
# 1D potentials in reduced units (energy / k_B T_0, length / ell), min U = 0
# ---------------------------------------------------------------------------
@dataclass
class Potential1D:
    """A single-well 1D potential U~(z~) >= 0 with U~(z_min) = 0.

    Attributes
    ----------
    name : str
    U : callable
        Reduced potential, vectorized.
    z_min : float
        Position of the minimum.
    z_lo, z_hi : float or None
        Hard walls of the domain (None = unbounded, U -> infinity).
    ell : float
        Length unit in metres.
    crossover : float or None
        Energy (units of k_B T_0) where the shape of U changes character.
        Used only to place quadrature breakpoints.
    params : dict
        Physical parameters, for metadata.
    """
    name: str
    U: Callable[[np.ndarray], np.ndarray]
    dU: Callable[[np.ndarray], np.ndarray]
    z_min: float
    z_lo: Optional[float]
    z_hi: Optional[float]
    ell: float
    crossover: Optional[float] = None
    params: dict = field(default_factory=dict)
    even: bool = True          # U(z_min + d) = U(z_min - d)

    def _bracket_hi(self, e: float) -> float:
        if self.z_hi is not None:
            return self.z_hi
        b = 1.0
        while self.U(self.z_min + b) <= e:
            b *= 2.0
        return self.z_min + b

    def _bracket_lo(self, e: float) -> float:
        if self.z_lo is not None:
            return self.z_lo
        b = 1.0
        while self.U(self.z_min - b) <= e:
            b *= 2.0
        return self.z_min - b

    def z_of_U(self, u: float, branch: int) -> float:
        """Inverse of U on the right (+1) or left (-1) branch of the well."""
        if u <= 0.0:
            return self.z_min
        f = lambda z: float(self.U(z)) - u
        if branch > 0:
            hi = self._bracket_hi(u)
            if self.z_hi is not None:
                hi = self.z_hi - abs(self.z_hi) * 1e-15
            return brentq(f, self.z_min, hi, xtol=1e-300, rtol=1e-15, maxiter=500)
        lo = self._bracket_lo(u)
        if self.z_lo is not None:
            lo = self.z_lo + abs(self.z_lo) * 1e-15
        return brentq(f, lo, self.z_min, xtol=1e-300, rtol=1e-15, maxiter=500)

    def measure(self, u: float) -> float:
        """w(u) = sum over branches of |dz/dU| at U = u (the 1D measure)."""
        branches = (+1,) if self.even else (+1, -1)
        tot = 0.0
        for b in branches:
            z = self.z_of_U(u, b)
            tot += 1.0 / abs(float(self.dU(z)))
        return 2.0 * tot if self.even else tot

    def I(self, e: float) -> float:
        """integral dz / sqrt(e - U) over the allowed region, in Abel form

            I(e) = int_0^e w(u) du / sqrt(e - u),

        with w = dz/dU summed over branches.  Near the harmonic bottom
        w ~ u^(-1/2), so sqrt(u) w(u) is smooth and the two endpoint
        singularities u^(-1/2) (e-u)^(-1/2) are integrated exactly by
        QUADPACK's QAWS rule.  e - u is exact: no cancellation at the
        turning points.
        """
        g = lambda u: np.sqrt(u) * self.measure(u) if u > 0 else self._g0
        val, _ = quad(g, 0.0, e, weight="alg", wvar=(-0.5, -0.5),
                      epsabs=0.0, epsrel=1e-13, limit=400)
        return val

    @property
    def _g0(self) -> float:
        """lim_{u->0} sqrt(u) w(u) = 2 / sqrt(2 U''(z_min)) * (2 branches)."""
        u = 1e-30
        return np.sqrt(u) * self.measure(u)


def harmonic_1d(omega: float, m: float, T0: float) -> Potential1D:
    """(1/2) m omega^2 z^2 ; ell = sqrt(2 k_B T0 / (m omega^2)) so U~ = z~^2."""
    ell = np.sqrt(2 * KB_SI * T0 / (m * omega ** 2))
    return Potential1D("harmonic", lambda z: np.asarray(z) ** 2,
                       lambda z: 2 * np.asarray(z), 0.0, None, None,
                       ell, None, {"omega": omega})


def anharmonic_1d(omega: float, sigma0: float, m: float, T0: float) -> Potential1D:
    """(1/2) m omega^2 x^2 + zeta x^4 with zeta set by sigma0 = eps_zeta / k_B T0.

    eps_zeta = (m omega^2)^2 / (32 zeta) is the argument scale of the Bessel
    K_{1/4} in the configuration integral, so sigma = eps_zeta / k_B T is the
    same sigma as in the anharmonic notes.  In reduced units
    U~ = x~^2 + x~^4 / (8 sigma0).
    """
    ell = np.sqrt(2 * KB_SI * T0 / (m * omega ** 2))
    zeta = (m * omega ** 2) ** 2 / (32 * sigma0 * KB_SI * T0)
    c4 = 1.0 / (8.0 * sigma0)
    U = lambda x: np.asarray(x) ** 2 + c4 * np.asarray(x) ** 4
    dU = lambda x: 2 * np.asarray(x) + 4 * c4 * np.asarray(x) ** 3
    return Potential1D("anharmonic", U, dU, 0.0, None, None, ell, sigma0,
                       {"omega": omega, "zeta_SI": zeta, "sigma0": sigma0})


def poschl_teller_1d(L: float, u0: float, m: float, T0: float) -> Potential1D:
    """Symmetric trigonometric Poschl-Teller well, shifted so its minimum is 0.

    A/sin^2(az) + A/cos^2(az) - U_0 with U_0 = 4A and L = pi/(2a).  In the
    centred coordinate z' = z - L/2 this is exactly U_0 tan^2(pi z'/L), which
    is the form used here (no cancellation near the bottom).  ell = L and
    U~ = u0 tan^2(pi z~), z~ in (-1/2, 1/2), u0 = U_0 / k_B T0.
    """
    U = lambda z: u0 * np.tan(np.pi * np.asarray(z)) ** 2
    dU = lambda z: 2 * np.pi * u0 * np.tan(np.pi * np.asarray(z)) / np.cos(np.pi * np.asarray(z)) ** 2
    hbar_omega_z = HBAR_SI * (np.pi / L) * np.sqrt(2 * u0 * KB_SI * T0 / m)
    eps_a = HBAR_SI ** 2 * (np.pi / (2 * L)) ** 2 / (2 * m)
    chi = 0.5 * (1 + np.sqrt(1 + u0 * KB_SI * T0 / eps_a))   # U0 = 4 eps_a chi(chi-1)
    return Potential1D("poschl_teller", U, dU, 0.0, -0.5, 0.5, L, u0,
                       {"L": L, "u0": u0, "U0_K": u0 * T0,
                        "omega_z_bottom": hbar_omega_z / HBAR_SI, "chi": chi})


# ---------------------------------------------------------------------------
# Tabulated DOS with a log-log cubic spline
# ---------------------------------------------------------------------------
class DOSTable:
    """ln rho(ln e) spline on [e_min, e_max] with power-law extrapolation."""

    def __init__(self, e_grid: np.ndarray, rho: np.ndarray, name: str = ""):
        self.name = name
        self.e = np.asarray(e_grid, float)
        self.rho = np.asarray(rho, float)
        self.le = np.log(self.e)
        self.lr = np.log(self.rho)
        self.spline = CubicSpline(self.le, self.lr)
        # End slopes for power-law extrapolation.
        self.p_lo = (self.lr[1] - self.lr[0]) / (self.le[1] - self.le[0])
        self.p_hi = (self.lr[-1] - self.lr[-2]) / (self.le[-1] - self.le[-2])
        self._build_Phi()

    def __call__(self, e):
        e = np.asarray(e, float)
        out = np.empty_like(e)
        le = np.log(np.maximum(e, 1e-300))
        lo = le < self.le[0]
        hi = le > self.le[-1]
        mid = ~(lo | hi)
        out[mid] = np.exp(self.spline(le[mid]))
        out[lo] = np.exp(self.lr[0] + self.p_lo * (le[lo] - self.le[0]))
        out[hi] = np.exp(self.lr[-1] + self.p_hi * (le[hi] - self.le[-1]))
        out[e <= 0] = 0.0
        return out

    def _build_Phi(self):
        """Phi(e) = int_0^e rho, cumulative Gauss-Legendre in ln e."""
        xg, wg = np.polynomial.legendre.leggauss(12)
        Phi = np.empty_like(self.e)
        Phi[0] = self.e[0] * self.rho[0] / (self.p_lo + 1.0)
        for i in range(1, len(self.e)):
            a, b = self.le[i - 1], self.le[i]
            t = 0.5 * (b - a) * xg + 0.5 * (b + a)
            Phi[i] = Phi[i - 1] + 0.5 * (b - a) * np.sum(wg * np.exp(self.spline(t) + t))
        self.Phi_tab = Phi
        self.Phi_spline = CubicSpline(self.le, np.log(Phi))
        self.q_lo = (np.log(Phi[1]) - np.log(Phi[0])) / (self.le[1] - self.le[0])
        self.q_hi = (np.log(Phi[-1]) - np.log(Phi[-2])) / (self.le[-1] - self.le[-2])

    def Phi(self, e):
        e = np.asarray(e, float)
        out = np.empty_like(e)
        le = np.log(np.maximum(e, 1e-300))
        lo = le < self.le[0]
        hi = le > self.le[-1]
        mid = ~(lo | hi)
        lP = np.log(self.Phi_tab)
        out[mid] = np.exp(self.Phi_spline(le[mid]))
        out[lo] = np.exp(lP[0] + self.q_lo * (le[lo] - self.le[0]))
        out[hi] = np.exp(lP[-1] + self.q_hi * (le[hi] - self.le[-1]))
        out[e <= 0] = 0.0
        return out

    def to_dict(self) -> dict:
        return {"e": self.e.tolist(), "rho": self.rho.tolist(), "name": self.name}


def default_grid(e_min=1e-13, e_max=1e5, per_decade=96) -> np.ndarray:
    n = int(round(np.log10(e_max / e_min) * per_decade)) + 1
    return np.logspace(np.log10(e_min), np.log10(e_max), n)


def table_1d(pot: Potential1D, m: float, T0: float, grid=None) -> DOSTable:
    """Tabulate rho_1 for one direction (units: per k_B T0)."""
    grid = default_grid() if grid is None else grid
    pref = pot.ell / (np.sqrt(np.pi) * thermal_wavelength(m, T0))
    rho = np.array([pref * pot.I(e) for e in grid])
    return DOSTable(grid, rho, name=f"{pot.name}_1d")


def convolve(ta: DOSTable, tb: DOSTable, grid=None, crossovers=(),
             symmetric: bool = False, name: str = "") -> DOSTable:
    """Tabulate (rho_a * rho_b)(e) = int_0^e rho_a(t) rho_b(e - t) dt.

    `crossovers` are energies where either factor changes shape; they are
    passed to QUADPACK as breakpoints (from both ends of [0, e]).
    """
    grid = default_grid() if grid is None else grid
    out = np.array([_conv_point(ta, tb, e, crossovers, symmetric) for e in grid])
    return DOSTable(grid, out, name=name)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def _conv_breakpoints(e, crossovers, upper):
    """Panel edges on [0, upper]: geometric toward both ends + crossovers."""
    pts = {0.0, upper}
    fr = 10.0 ** -np.arange(1, 15, 0.5)
    pts.update(e * fr)                 # toward t = 0
    pts.update(e - e * fr)             # toward t = e (argument of rho_b -> 0)
    for c in crossovers:
        for k in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
            pts.update((c * k, e - c * k))
    p = np.array(sorted(x for x in pts if 0.0 <= x <= upper))
    return p


def _conv_point(ta, tb, e, crossovers, symmetric, edges=None):
    upper = 0.5 * e if symmetric else e
    p = _conv_breakpoints(e, crossovers, upper) if edges is None else edges
    a, b = p[:-1], p[1:]
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    t = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
    w = (half[:, None] * _GL_W[None, :]).ravel()
    # e - t evaluated as (e - mid) - half*x to limit cancellation near t = e
    et = ((e - mid)[:, None] - half[:, None] * _GL_X[None, :]).ravel()
    val = np.sum(w * ta(t) * tb(et))
    return 2 * val if symmetric else val


# ---------------------------------------------------------------------------
# 3D separable traps
# ---------------------------------------------------------------------------
@dataclass
class NumericalTrap:
    """A separable 3D trap described only by its numerical DOS table."""
    key: str
    name: str
    dos: DOSTable
    V_g: float                 # generalized volume (dilation convention)
    description: dict

    def describe(self) -> dict:
        return {"name": self.key, "trap_class": "NumericalTrap",
                "cut_model": "energy", **self.description}


def build_anharmonic_trap(key, name, omega, sigma0, m, T0, grid=None) -> NumericalTrap:
    """Isotropic Cartesian anharmonic trap sum_nu [m w^2 x_nu^2/2 + zeta x_nu^4]."""
    grid = default_grid() if grid is None else grid
    p = anharmonic_1d(omega, sigma0, m, T0)
    t1 = table_1d(p, m, T0, grid)
    t2 = convolve(t1, t1, grid, crossovers=(sigma0,), symmetric=True, name="anh_2d")
    t3 = convolve(t2, t1, grid, crossovers=(sigma0,), name="anh_3d")
    desc = {"potential": "sum_nu (m w^2 x^2/2 + zeta x^4)", **p.params,
            "m": m, "T0": T0, "V_g_convention": "1/omega^3 (spatial dilation)"}
    return NumericalTrap(key, name, t3, 1.0 / omega ** 3, desc)


def build_poschl_teller_trap(key, name, omega_perp, L, u0, m, T0, grid=None) -> NumericalTrap:
    """2D isotropic oscillator (x, y) plus symmetric Poschl-Teller well along z."""
    grid = default_grid() if grid is None else grid
    ph = harmonic_1d(omega_perp, m, T0)
    pz = poschl_teller_1d(L, u0, m, T0)
    th = table_1d(ph, m, T0, grid)
    tz = table_1d(pz, m, T0, grid)
    t2 = convolve(th, th, grid, symmetric=True, name="ho_2d")
    t3 = convolve(t2, tz, grid, crossovers=(u0,), name="pt_3d")
    desc = {"potential": "m w^2 (x^2+y^2)/2 + U0 tan^2(pi z/L)",
            "omega_perp": omega_perp, **pz.params, "m": m, "T0": T0,
            "V_g_convention": "L/omega_perp^2 (spatial dilation)"}
    return NumericalTrap(key, name, t3, L / omega_perp ** 2, desc)


def build_power_law_trap(key, name, coeff, s, V_g, desc) -> NumericalTrap:
    """Reference trap with rho = coeff * e^(s-1) (for validation only)."""
    grid = default_grid()
    return NumericalTrap(key, name, DOSTable(grid, coeff * grid ** (s - 1), key), V_g, desc)
