"""Maxwell–Boltzmann (classical) limit of the evaporation recurrences.

Evaporation kernels (used by the MB loop)
-----------------------------------------
  - `mb_particle_number_energy_cut`, `mb_temperature_energy_cut` : the
    kernels of the evaporation model (energy cut, book sec:MB); both
    depend on the density-of-states exponent `s`.  Trap classes dispatch
    to them for cut_model="energy", the default since v0.2.0.
  - `mb_particle_number`, `mb_temperature` : the v0.1.0 momentum-cut
    kernels (cut_model="momentum", legacy).  `mb_particle_number` is
    trap-independent; `mb_temperature` is parameterized by `s`.

Energy cut vs momentum cut
--------------------------
With η = Q/T and P(s, x) = γ(s, x)/Γ(s) the regularized lower incomplete
gamma function:

  - energy cut (the model; every atom with p²/2m + U(r) > ε_c leaves):
        N1/N0 = P(s, η),    T1/T0 = P(s+1, η) / P(s, η)
    Both depend on s.
  - momentum cut (v0.1.0 legacy, |p| <= q_c at every r):
        N1/N0 = erf(√η) − (2/√π) √η e^{−η} = P(3/2, η)
    for EVERY trap.  The particle loss is independent of s; the geometry
    enters only through the energy ratio.  That is the classical-limit
    signature of the momentum cut.
  - The two are identical at s = 3/2 (the box).

Equilibrium kernels (used by post-processing)
---------------------------------------------
In the classical limit every k_s(α) = e^α, so the ratios r_± of the book
(sec:thermo-general, Eq. MB-thermo) are 1 and the equilibrium functions of
a power-law trap with exponent s (book δ) are closed forms in (s, N, T, α):

    N      = N_T(T) e^α                     (defines α = ln(N/N_T(T)))
    E      = s N kB T
    Ω      = -N kB T
    P      = N kB T / V_g                   (generalized pressure, -Ω/V_g)
    S      = N kB (s + 1 - α)               (= (E - µN - Ω)/T)
    H      = (s+1) N kB T                   (= E - Ω)
    F      = N kB T (α - 1)                 (= Ω + µN)
    G      = N kB T α                       (= µN)
    C_V    = s N kB
    C_P    = (s+1) N kB
    κ_T    = V_g / (N kB T)
    B_P    = 1 / T

These are the classical limits of the quantum kernels in `equilibrium.py`
(F = NkT[α - r_+] -> NkT(α - 1), etc.).  α is taken from the trap's own
N_T(T) = `_prefactor_N`, so the kernel never forms λ or V_g/λ³ (V_g is not
a volume except for the box) and is unit-safe for every trap.

Legacy free energy (v0.1.0)
---------------------------
v0.1.0 returned F = N kB T (α + 1), which does not satisfy F = Ω + µN and is
not the classical limit of the quantum F (audit finding H4).  It stays
reachable through ``f_convention="v0.1.0"`` (recorded in
`evap_cool.legacy.LEGACY_MB_F_CONVENTION`); the default is
``f_convention="book"``.  S and G of v0.1.0 already equal the book forms.

In contrast to the quantum case, µ and E are not independent state
variables: given (N, T) and the trap-specific A(T), both are fixed. The
state-functions kernel therefore returns Mu and E alongside Ω, S, …, so
the MB post-processing output is self-contained.

The kernels are statistics-independent — there is no `sign` argument.
This file contains no trap-specific logic. Per-trap MB boilerplate is
avoided exactly as it is for the quantum equilibrium kernel.
"""

import mpmath as mp
import scipy.special as ss
from ..constants import ConstantsSI, ConstantsEV

# Free-energy conventions accepted by mb_state_functions_pure_geometry.
# "book": F = NkT(alpha - 1) (default); "v0.1.0": F = NkT(alpha + 1) (legacy, H4).
_F_CONVENTIONS = ("book", "v0.1.0")


def thermal_wavelength(T):
    """De Broglie thermal wavelength λ(T) = h / sqrt(2 π m kB T).

    .. deprecated::
        No longer used by any kernel in this module.  The equilibrium
        state-functions kernel now expresses ln(V/Nλ³) as -α (see module
        docstring), so it never forms λ explicitly.  Each trap class
        carries its own `thermal_wavelength` in a *consistent* unit system
        (BoxTrap/mixed: SI; QuadrupoleTrap: its own constants); use those
        if you need λ.  This module-level helper mixes ConstantsEV energy
        units with a kg mass and is therefore numerically inconsistent —
        retained only so existing imports do not break.
    """
    return ConstantsEV.h / mp.sqrt(2 * mp.pi * ConstantsEV.m_Na23 * ConstantsEV.kB * mp.mpf(T))


def mb_particle_number(N0, Q, T):
    """Remaining particle number after evaporation cut at Q (classical MB).

    Trap-independent: depends only on the dimensionless ratio  eta = Q/T.

        N_1 / N_0 = erf(sqrt(eta)) - (2/sqrt(pi)) * sqrt(eta) * exp(-eta)

    Parameters
    ----------
    N0 : float
        Particle number before the cut.
    Q : float
        Cut-off temperature [same units as T].
    T : float
        Sample temperature.

    Returns
    -------
    float
        Particle number after the cut.
    """
    if not (Q > 0):
        raise ValueError(
            f"mb_temperature requires Q > 0, got Q = {Q!r}. "
            f"The classical MB cut is only defined for a positive cut-off "
            f"temperature; consider clipping the cut-off schedule before this point."
        )
    if not (T > 0):
        raise ValueError(f"mb_temperature requires T > 0, got T = {T!r}.")

    eta = Q / T
    sqrt_eta = float(mp.sqrt(eta))
    return float(N0 * (ss.erf(sqrt_eta) - (2 / mp.sqrt(mp.pi)) * sqrt_eta * mp.exp(-eta)))


def mb_temperature(s, Q, T):
    """Post-cut MB temperature for any pure-geometry trap with exponent `s`.

    Density of states  g(eps) ~ eps^(s-1),  so  d/2 = s.  The energy ratio
    in the MB cut acquires a coefficient  c2 = 2/(s sqrt(pi)) * eta^(3/2)
    [equivalently  4/(2s sqrt(pi)) = 4/(d sqrt(pi)) ].

    Parameters
    ----------
    s : float
        Density-of-states exponent. 1.5 = box, 3 = harmonic, 4.5 = quadrupole.
    Q : float
        Cut-off temperature.
    T : float
        Sample temperature.

    Returns
    -------
    float
        New sample temperature after the cut.
    """

    if not (Q > 0):
        raise ValueError(
            f"mb_temperature requires Q > 0, got Q = {Q!r}. "
            f"The classical MB cut is only defined for a positive cut-off "
            f"temperature; consider clipping the cut-off schedule before this point."
        )
    if not (T > 0):
        raise ValueError(f"mb_temperature requires T > 0, got T = {T!r}.")

    eta = Q / T
    sqrt_eta = mp.sqrt(eta)
    sqrt_pi = mp.sqrt(mp.pi)

    exp_term = mp.exp(-eta)
    erf_term = ss.erf(float(sqrt_eta))

    c1 = 2 / sqrt_pi
    c2 = 2 / (s * sqrt_pi)        # 4 / (d sqrt(pi)) with d = 2s

    num = erf_term - c1 * sqrt_eta * exp_term - c2 * eta ** mp.mpf("1.5") * exp_term
    den = erf_term - c1 * sqrt_eta * exp_term
    return float(T * num / den)


def mb_particle_number_energy_cut(N0, Q, T, s):
    """Remaining particle number after an energy cut at Q (classical MB).

    An atom escapes iff its total energy exceeds the cut-off.  With density
    of states  g(eps) ~ eps^(s-1)  and  eta = Q/T:

        N_1 / N_0 = P(s, eta)

    with P the regularized lower incomplete gamma function.  At s = 3/2 this
    coincides with `mb_particle_number` (momentum cut).

    Parameters
    ----------
    N0 : float
        Particle number before the cut.
    Q : float
        Cut-off temperature [same units as T].
    T : float
        Sample temperature.
    s : float
        Density-of-states exponent. 1.5 = box, 2 = box2d_osc1d,
        2.5 = osc2d_box1d, 3 = oscillator, 4.5 = quadrupole.

    Returns
    -------
    float
        Particle number after the cut.
    """
    if not (Q > 0):
        raise ValueError(
            f"mb_particle_number_energy_cut requires Q > 0, got Q = {Q!r}. "
            f"The classical MB cut is only defined for a positive cut-off "
            f"temperature; consider clipping the cut-off schedule before this point."
        )
    if not (T > 0):
        raise ValueError(f"mb_particle_number_energy_cut requires T > 0, got T = {T!r}.")

    eta = Q / T
    return float(N0 * mp.gammainc(s, 0, eta, regularized=True))


def mb_temperature_energy_cut(s, Q, T):
    """Post-cut MB temperature after an energy cut, for any trap with exponent `s`.

    In the classical limit  E = s N kB T,  so  T_1/T_0 = (E_1/E_0) / (N_1/N_0)
    with  E_1/E_0 = P(s+1, eta)  and  N_1/N_0 = P(s, eta):

        T_1 / T_0 = P(s+1, eta) / P(s, eta),    eta = Q/T

    At s = 3/2 this coincides with `mb_temperature` (momentum cut).

    Parameters
    ----------
    s : float
        Density-of-states exponent. 1.5 = box, 2 = box2d_osc1d,
        2.5 = osc2d_box1d, 3 = oscillator, 4.5 = quadrupole.
    Q : float
        Cut-off temperature.
    T : float
        Sample temperature.

    Returns
    -------
    float
        New sample temperature after the cut.
    """
    if not (Q > 0):
        raise ValueError(
            f"mb_temperature_energy_cut requires Q > 0, got Q = {Q!r}. "
            f"The classical MB cut is only defined for a positive cut-off "
            f"temperature; consider clipping the cut-off schedule before this point."
        )
    if not (T > 0):
        raise ValueError(f"mb_temperature_energy_cut requires T > 0, got T = {T!r}.")

    eta = Q / T
    P_s  = mp.gammainc(s,     0, eta, regularized=True)
    P_s1 = mp.gammainc(s + 1, 0, eta, regularized=True)
    return float(T * P_s1 / P_s)

# ---------------------------------------------------------------------------
# Equilibrium thermodynamics — Maxwell-Boltzmann limit
# ---------------------------------------------------------------------------
def mb_state_functions_pure_geometry(s, N, T, alpha, V_g, kB, f_convention="book"):
    """Closed-form MB state functions for any pure-geometry trap.

    Maxwell-Boltzmann is statistics-independent (no `sign` argument), and
    every polylog ratio collapses to unity.  The returned dict carries
    Mu and E in addition to the six state functions, since in the MB
    limit these are determined by (N, T) rather than supplied as inputs.

    Book forms (sec:thermo-general, Eq. MB-thermo), with NkT = N kB T:

        Ω = -NkT,          E = s NkT,         P = NkT / V_g,
        S = N kB (s+1-α),  H = (s+1) NkT,
        F = NkT (α - 1)  = Ω + µN,            G = NkT α = µN.

    Legacy: ``f_convention="v0.1.0"`` returns the v0.1.0 free energy
    F = NkT (α + 1) (audit finding H4); every other key is the same in
    both conventions.

    Parameters
    ----------
    s : float
        Density-of-states exponent (book δ). 1.5 = box, 2 = box2d_osc1d,
        2.5 = osc2d_box1d, 3 = oscillator, 4.5 = quadrupole.
    N, T : float
        Particle number and temperature.
    alpha : float
        Reduced chemical potential α = µ/(kB T) = ln(N / N_T(T)).  The
        caller computes this from (N, T) via the trap-specific N_T(T)
        (see `Trap.mb_alpha`); this kernel does not know about N_T.
    V_g : float
        Generalized volume of the trap (book V, Table 2.1).  Enters only
        the pressure P = N kB T / V_g.
    kB : float
        Boltzmann constant in the trap's unit system.
    f_convention : {"book", "v0.1.0"}
        Free-energy convention.  "book" (default): F = NkT(α - 1);
        "v0.1.0": F = NkT(α + 1).

    Returns
    -------
    dict
        Keys: Omega, S, P, H, F, G, alpha, Mu, E. Values are mpf.

    Raises
    ------
    ValueError
        Unknown `f_convention`.
    """
    if f_convention not in _F_CONVENTIONS:
        raise ValueError(
            f"f_convention must be one of {_F_CONVENTIONS}, got {f_convention!r}."
        )
    T = mp.mpf(T)
    N = mp.mpf(N)
    alpha = mp.mpf(alpha)

    NkT = N * kB * T              # appears in nearly every formula
    Mu = alpha * kB * T

    # ln(N_T/N) = -α for every trap (N_T = _prefactor_N).  For the box this
    # is ln(V/Nλ³); the expressions below keep the v0.1.0 operation order,
    # so legacy results stay bit-identical.
    log_term = -alpha

    Omega = -NkT
    P     = NkT / V_g                                  # = -Omega / V_g
    S     = N * kB * (log_term + (s + 1))              # Nk(s + 1 - α)
    H     = (s + 1) * NkT
    if f_convention == "book":
        F = NkT * (alpha - 1)                          # Ω + µN
    else:                                              # "v0.1.0" (H4)
        F = -NkT * (log_term - 1)                      # NkT(α + 1)
    G     = -NkT * log_term                            # NkT α = µN
    E     = s * NkT

    return {
        "Omega": Omega,
        "S": S,
        "P": P,
        "H": H,
        "F": F,
        "G": G,
        "alpha": alpha,
        "Mu": Mu,
        "E": E,
    }


def mb_thermal_coefficients_pure_geometry(s, N, T, V_g, kB):
    """Closed-form MB thermal coefficients for any pure-geometry trap.

    No polylog evaluations; no `alpha` needed (it cancels out of the
    classical-limit expressions). Statistics-independent.

    Parameters
    ----------
    s, N, T, V_g, kB
        Same conventions as `mb_state_functions_pure_geometry`.

    Returns
    -------
    dict
        Keys: CV, CP, kappa_T, B_P. Values are mpf.
    """
    T = mp.mpf(T)
    N = mp.mpf(N)
    NkB = N * kB

    CV      = s * NkB
    CP      = (s + 1) * NkB
    kappa_T = V_g / (NkB * T)
    B_P     = 1 / T

    return {
        "CV": CV,
        "CP": CP,
        "kappa_T": kappa_T,
        "B_P": B_P,
    }