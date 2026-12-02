"""Book reference values for one evaporation step in a power-law trap.

REFERENCE ONLY.  This module evaluates one energy-cut evaporation step
directly from the dimensionless formulas of the book (Poveda-Cuevas &
Arvizu Velazquez, "Semiclassical Evaporative Cooling of Ideal Gases in
External Potentials", sec:step, sec:MB, sec:BE, sec:FD, sec:compare).  It
uses no trap class and no evaporation loop, so it is an independent check
of both: every ratio depends on the trap only through the power-law index
delta (book Eq. NT; code ``Trap.s``), and the trap constants N_T0 cancel.

Notation (book sec:tools, sec:compare)
--------------------------------------
    k_s(alpha)       full functions:  e^alpha (MB), g_s (BE), f_s (FD)
    K_s(alpha, eta)  truncated:       e^alpha P(s, eta), G_s, F_s
                     (``polylog.g_inc`` for BE / FD)
    kbar_1           k_1(alpha0 - eta): e^(alpha0 - eta) (MB), ``g_bar(1, ...)``
    P(a, x)          regularized lower incomplete gamma function
    alpha = mu / kB T,  eta = eps_c / kB T0

All quantities are evaluated at (alpha0, eta) unless stated.

One step (book Eqs. BE-ratios, FD-ratios, MB-ratios)
----------------------------------------------------
    N1/N0            = K_delta / k_delta(alpha0)
    E1/E0            = K_{delta+1} / k_{delta+1}(alpha0)
    Omega_cut/Omega0 = [K_{delta+1} + eta^delta / Gamma(delta+1) kbar_1]
                       / k_{delta+1}(alpha0)

Rethermalization (book Eqs. MB-retherm, BE-alpha1, FD-alpha1)
-------------------------------------------------------------
N and E are conserved.  Eliminating T1,

    k_delta(alpha1)^(delta+1) / k_{delta+1}(alpha1)^delta
        = K_delta^(delta+1) / K_{delta+1}^delta,
    T1/T0 = [K_delta / k_delta(alpha1)]^(1/delta).

The left-hand side increases monotonically with alpha1.  MB has the closed
forms T1/T0 = P(delta+1, eta) / P(delta, eta) and
e^(alpha1 - alpha0) = P(delta, eta)^(delta+1) / P(delta+1, eta)^delta.
A Bose gas ends condensed iff the right-hand side reaches the value of the
left-hand side at alpha1 = 0, zeta(delta)^(delta+1) / zeta(delta+1)^delta
(`condensation_threshold`); it then follows the two-phase formulas
(book Eq. BE-twophase)

    (T1/T0)^(delta+1) = K_{delta+1} / zeta(delta+1),
    N_c1 = N1 - N_T0 (T1/T0)^delta zeta(delta).

The evaporation loop of the package STOPS at T_c (``StepSettings.
stop_at_condensation``); the condensed results here are reference values
only.

Entropy and efficiencies (book Eqs. Scut, DeltaS, eff-all)
----------------------------------------------------------
In units of N_T0 kB (T0 for energies):

    T0 S_cut = E1 - mu0 N1 - Omega_cut
        -> S_cut = (delta+1) K_{delta+1} - alpha0 K_delta
                   + eta^delta / Gamma(delta+1) kbar_1,
    S1 = N1 kB [(delta+1) k_{delta+1}(alpha1)/k_delta(alpha1) - alpha1]
        -> S1 = (delta+1) K_{delta+1} / (T1/T0) - alpha1 K_delta,
    Delta S / (N1 kB) = (S1 - S_cut) / K_delta  (>= 0).

The condensed S1 = (delta+1) kB N_T1 zeta(delta+1) is the same expression
with alpha1 = 0.  Efficiencies of one step, with D = k_{3/2}(alpha) the
peak phase-space density of a trap whose minimum is at U = 0:

    nu    = ln(T1/T0) / ln(N1/N0),
    gamma = -ln(D1/D0) / ln(N1/N0),
    eps_ev / kB T0 = delta [k_{delta+1}(alpha0) - K_{delta+1}]
                           / [k_delta(alpha0) - K_delta].

The differences k_s - K_s are summed directly as the complement series
sum_l c_l e^(l alpha0) / l^s Q(s, l eta) (Q = 1 - P), so eps_ev keeps full
precision when the cut removes few atoms.

Precision
---------
Every function works at the caller's ``mp.mp.dps`` plus guard digits and
returns mpf values rounded to the caller's precision.
"""

from __future__ import annotations

import mpmath as mp

from .polylog import g_bar, g_full, g_inc

__all__ = [
    "truncated_ratios",
    "condensation_threshold",
    "rethermalize_power_law",
    "two_phase_step",
]

#: Statistics labels accepted by this module and their sign
#: (+1 bosons, -1 fermions, 0 Maxwell-Boltzmann, as in saved runs).
_STATISTICS = {"MB": 0, "BE": +1, "FD": -1}

#: Extra decimal digits carried internally.
_GUARD_DPS = 15


# ---------------------------------------------------------------------------
# Function families k_s, K_s, kbar_1 and the complement k_s - K_s
# ---------------------------------------------------------------------------
def _sign_of(statistics: str) -> int:
    try:
        return _STATISTICS[statistics]
    except KeyError:
        raise ValueError(
            f"statistics must be one of {sorted(_STATISTICS)}, got {statistics!r}."
        ) from None


def _k_full(s, alpha, sign):
    """k_s(alpha): e^alpha (MB), g_s(alpha) (BE), f_s(alpha) (FD)."""
    if sign == 0:
        return mp.exp(alpha)
    return mp.re(g_full(s, alpha, sign))


def _K_trunc(s, alpha, eta, sign):
    """K_s(alpha, eta): e^alpha P(s, eta) (MB), G_s (BE), F_s (FD)."""
    if sign == 0:
        return mp.exp(alpha) * mp.gammainc(s, 0, eta, regularized=True)
    return mp.re(g_inc(s, alpha, eta, sign))


def _k_bar1(alpha, eta, sign):
    """kbar_1 = k_1(alpha - eta), the occupation at the cut."""
    if sign == 0:
        return mp.exp(alpha - eta)
    return mp.re(g_bar(1, alpha, eta, sign))


def _K_removed(s, alpha, eta, sign, k_full, K_trunc):
    """k_s(alpha) - K_s(alpha, eta), the part removed by the cut.

    MB: e^alpha Q(s, eta).  BE / FD with alpha < eta - 1: the complement
    series sum_l c_l e^(l alpha) / l^s Q(s, l eta), c_l = (+-1)^(l+1),
    which converges like e^(l (alpha - eta)).  Otherwise the plain
    difference of the two arguments (computed at the guarded precision).
    """
    if sign == 0:
        return mp.exp(alpha) * mp.gammainc(s, eta, mp.inf, regularized=True)
    if eta - alpha < 1:
        return k_full - K_trunc

    def term(j):
        return ((sign ** (j + 1)) * mp.exp(j * alpha) / mp.power(j, s)
                * mp.gammainc(s, j * eta, mp.inf, regularized=True))

    return mp.nsum(term, [1, mp.inf])


def _step_functions(delta, alpha0, eta, sign) -> dict:
    """Every function of (alpha0, eta) one step needs (guarded precision)."""
    d = mp.mpf(delta)
    a0 = mp.mpf(alpha0)
    eta = mp.mpf(eta)
    if not d > 0:
        raise ValueError(f"delta must be positive, got {delta}.")
    if not eta > 0:
        raise ValueError(f"eta must be positive, got {eta}.")
    if sign == +1 and a0 > 0:
        raise ValueError(f"bosons need alpha0 <= 0, got {alpha0}.")

    k_d = _k_full(d, a0, sign)
    k_d1 = _k_full(d + 1, a0, sign)
    K_d = _K_trunc(d, a0, eta, sign)
    K_d1 = _K_trunc(d + 1, a0, eta, sign)
    kb1 = _k_bar1(a0, eta, sign)
    surface = mp.power(eta, d) / mp.gamma(d + 1) * kb1
    return {
        "d": d, "alpha0": a0, "eta": eta,
        "k_d": k_d, "k_d1": k_d1, "K_d": K_d, "K_d1": K_d1,
        "kbar1": kb1, "surface": surface,
        "removed_d": _K_removed(d, a0, eta, sign, k_d, K_d),
        "removed_d1": _K_removed(d + 1, a0, eta, sign, k_d1, K_d1),
    }


def _round(x):
    """Round an mpf to the caller's precision (None passes through)."""
    return None if x is None else +x


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def truncated_ratios(delta, alpha0, eta, statistics) -> dict:
    """Ratios of the truncated cloud to the equilibrium state before the cut.

    Book Eqs. (MB-ratios), (BE-ratios), (FD-ratios):

        N         = K_delta / k_delta(alpha0)
        E         = K_{delta+1} / k_{delta+1}(alpha0)
        Omega_cut = [K_{delta+1} + eta^delta / Gamma(delta+1) kbar_1]
                    / k_{delta+1}(alpha0)

    For MB, K_s = e^alpha0 P(s, eta), so N = Omega_cut = P(delta, eta) and
    E = P(delta+1, eta), independent of alpha0.

    Parameters
    ----------
    delta : number
        Power-law index of the trap (book delta, code ``Trap.s``).
    alpha0 : number
        mu0 / kB T0 before the cut (bosons: <= 0).
    eta : number
        eps_c / kB T0 (> 0).
    statistics : {"MB", "BE", "FD"}

    Returns
    -------
    dict
        Keys N, E, Omega_cut (mpf).
    """
    sign = _sign_of(statistics)
    with mp.extradps(_GUARD_DPS):
        f = _step_functions(delta, alpha0, eta, sign)
        out = {
            "N": f["K_d"] / f["k_d"],
            "E": f["K_d1"] / f["k_d1"],
            "Omega_cut": (f["K_d1"] + f["surface"]) / f["k_d1"],
        }
    return {k: _round(v) for k, v in out.items()}


def condensation_threshold(delta):
    """zeta(delta)^(delta+1) / zeta(delta+1)^delta.

    Value of k_delta(alpha)^(delta+1) / k_{delta+1}(alpha)^delta for bosons
    at alpha = 0 (book, after Eq. BE-alpha1).  A Bose gas with no
    condensate ends condensed after a step iff
    K_delta^(delta+1) / K_{delta+1}^delta reaches this value.  Returns
    +inf for delta <= 1 (no condensation: zeta(delta) diverges).
    """
    d = mp.mpf(delta)
    if d <= 1:
        return mp.inf
    with mp.extradps(_GUARD_DPS):
        value = mp.power(mp.zeta(d), d + 1) / mp.power(mp.zeta(d + 1), d)
    return +value


def _log_lhs(d, alpha, sign):
    """ln of k_d(alpha)^(d+1) / k_{d+1}(alpha)^d (left-hand side, increasing)."""
    return (d + 1) * mp.log(_k_full(d, alpha, sign)) - d * mp.log(_k_full(d + 1, alpha, sign))


def _solve_alpha1(d, log_rhs, sign, max_expand=200):
    """Root of _log_lhs(alpha1) = log_rhs by a bracketed 1-D solver.

    The left-hand side increases monotonically with alpha1 and tends to
    alpha1 as alpha1 -> -inf (classical limit), so the bracket starts
    around alpha1 = log_rhs and is widened by doubling steps.  Bosons:
    upper end alpha1 = 0 (the caller has checked that the gas does not
    condense, so the left-hand side at 0 exceeds the target).
    """
    def f(a):
        return _log_lhs(d, a, sign) - log_rhs

    guess = log_rhs
    step = mp.mpf(1)
    if sign == +1:
        hi = mp.mpf(0)
        lo = min(guess, mp.mpf(0)) - step
        n = 0
        while f(lo) > 0:
            step *= 2
            lo -= step
            n += 1
            if n > max_expand:
                raise ArithmeticError("rethermalize_power_law: no lower bracket for alpha1")
    else:
        lo, hi = guess - step, guess + step
        n = 0
        while f(lo) > 0:
            step *= 2
            lo -= step
            n += 1
            if n > max_expand:
                raise ArithmeticError("rethermalize_power_law: no lower bracket for alpha1")
        step = mp.mpf(1)
        while f(hi) < 0:
            step *= 2
            hi += step
            n += 1
            if n > max_expand:
                raise ArithmeticError("rethermalize_power_law: no upper bracket for alpha1")

    if f(hi) == 0:
        return hi
    root = mp.findroot(f, (lo, hi), solver="anderson")
    return mp.re(root)


def rethermalize_power_law(delta, alpha0, eta, statistics) -> dict:
    """One evaporation step (cut + rethermalization) from the book formulas.

    REFERENCE ONLY: the evaporation loop of the package stops at T_c; the
    condensed (two-phase) results returned here for BE are reference
    values that the loop never produces.

    Above T_c the single-equation rethermalization (book Eq. MB-retherm,
    BE-alpha1, FD-alpha1) is solved for alpha1 by a bracketed 1-D root
    finder (bosons alpha1 < 0, fermions any sign); MB uses the closed
    forms.  For BE the gas ends condensed iff
    K_delta^(delta+1) / K_{delta+1}^delta >= `condensation_threshold`
    (delta); then alpha1 = 0 and the two-phase formulas
    (book Eq. BE-twophase) give T_ratio and Nc1_over_N1.  See the module
    docstring for every formula.

    Parameters
    ----------
    delta : number
        Power-law index (book delta, code ``Trap.s``).
    alpha0 : number
        mu0 / kB T0 before the cut.  Bosons: <= 0, no condensate before
        the cut.
    eta : number
        eps_c / kB T0 (> 0).
    statistics : {"MB", "BE", "FD"}

    Returns
    -------
    dict
        alpha1           mu1 / kB T1 (0 if condensed)
        T_ratio          T1/T0
        N_ratio          N1/N0
        E_ratio          E1/E0
        Omega_cut_ratio  Omega_cut/Omega0
        Omega1_ratio     Omega_1/Omega0 = E1/E0 (Omega_1 = -E1/delta)
        condensed        bool (always False for MB and FD)
        Nc1_over_N1      condensate fraction after the step (BE condensed
                         only, else None)
        D_ratio          D1/D0, D = k_{3/2}(alpha) (None if condensed)
        nu               ln(T1/T0) / ln(N1/N0)
        gamma            -ln(D1/D0) / ln(N1/N0) (None if condensed)
        eps_ev_over_kT0  mean energy of the evaporated atoms / kB T0
        dS_over_N1k      (S1 - S_cut) / (N1 kB)
        Numbers are mpf.

    Raises
    ------
    ValueError
        Unknown statistics, delta <= 0, eta <= 0, or bosons with alpha0 > 0.
    ArithmeticError
        No bracket for alpha1 (should not happen for valid input).
    """
    sign = _sign_of(statistics)
    with mp.extradps(_GUARD_DPS):
        f = _step_functions(delta, alpha0, eta, sign)
        d, a0, eta_ = f["d"], f["alpha0"], f["eta"]
        K_d, K_d1 = f["K_d"], f["K_d1"]

        N_ratio = K_d / f["k_d"]
        E_ratio = K_d1 / f["k_d1"]
        Omega_cut_ratio = (K_d1 + f["surface"]) / f["k_d1"]
        eps_ev = d * f["removed_d1"] / f["removed_d"]

        condensed = False
        Nc1_over_N1 = None
        if sign == 0:
            P_d = mp.gammainc(d, 0, eta_, regularized=True)
            P_d1 = mp.gammainc(d + 1, 0, eta_, regularized=True)
            T_ratio = P_d1 / P_d
            alpha1 = a0 + (d + 1) * mp.log(P_d) - d * mp.log(P_d1)
        else:
            log_rhs = (d + 1) * mp.log(K_d) - d * mp.log(K_d1)
            if sign == +1 and log_rhs >= mp.log(condensation_threshold(d)):
                condensed = True
                alpha1 = mp.mpf(0)
                T_ratio = mp.power(K_d1 / mp.zeta(d + 1), 1 / (d + 1))
                Nc1_over_N1 = 1 - mp.power(T_ratio, d) * mp.zeta(d) / K_d
            else:
                alpha1 = _solve_alpha1(d, log_rhs, sign)
                T_ratio = mp.power(K_d / _k_full(d, alpha1, sign), 1 / d)

        ln_N = mp.log(N_ratio)
        nu = mp.log(T_ratio) / ln_N
        if condensed:
            D_ratio = None
            gamma = None
        else:
            three_halves = mp.mpf(3) / 2
            D_ratio = _k_full(three_halves, alpha1, sign) / _k_full(three_halves, a0, sign)
            gamma = -mp.log(D_ratio) / ln_N

        S_cut = (d + 1) * K_d1 - a0 * K_d + f["surface"]
        S_1 = (d + 1) * K_d1 / T_ratio - alpha1 * K_d
        dS_over_N1k = (S_1 - S_cut) / K_d

        out = {
            "alpha1": alpha1,
            "T_ratio": T_ratio,
            "N_ratio": N_ratio,
            "E_ratio": E_ratio,
            "Omega_cut_ratio": Omega_cut_ratio,
            "Omega1_ratio": E_ratio,
            "condensed": condensed,
            "Nc1_over_N1": Nc1_over_N1,
            "D_ratio": D_ratio,
            "nu": nu,
            "gamma": gamma,
            "eps_ev_over_kT0": eps_ev,
            "dS_over_N1k": dS_over_N1k,
        }
    return {k: (v if isinstance(v, bool) else _round(v)) for k, v in out.items()}


def two_phase_step(delta, eta) -> dict:
    """One BE step of a condensed gas, from alpha0 = 0 (book Eq. BE-twophase).

    REFERENCE ONLY: the evaporation loop stops at T_c.

    The thermal cloud is cut with alpha0 = 0; the condensate (energy 0 <
    eps_c) is untouched.  If the gas stays condensed, alpha1 = 0 and

        (T1/T0)^(delta+1) = G_{delta+1}(0, eta) / zeta(delta+1),
        (N_c1 - N_c0) / N_T0 = G_delta(0, eta) - (T1/T0)^delta zeta(delta).

    Neither depends on the condensate N_c0 already present.  The gas stays
    condensed iff N_c1 >= 0, i.e. dNc_over_NT0 >= -N_c0 / N_T0; starting
    exactly at T_c (N_c0 = 0) this needs dNc_over_NT0 >= 0.  The caller
    checks it.

    Parameters
    ----------
    delta : number
        Power-law index (> 1).
    eta : number
        eps_c / kB T0 (> 0).

    Returns
    -------
    dict
        T_ratio (T1/T0) and dNc_over_NT0 ((N_c1 - N_c0) / N_T0), mpf.
    """
    d = mp.mpf(delta)
    if d <= 1:
        raise ValueError(f"Bose condensation needs delta > 1, got {delta}.")
    with mp.extradps(_GUARD_DPS):
        f = _step_functions(d, 0, eta, +1)
        T_ratio = mp.power(f["K_d1"] / mp.zeta(d + 1), 1 / (d + 1))
        dNc = f["K_d"] - mp.power(T_ratio, d) * mp.zeta(d)
    return {"T_ratio": +T_ratio, "dNc_over_NT0": +dNc}
