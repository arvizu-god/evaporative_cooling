"""Grand-canonical thermodynamics and energy-cut evaporation from a numerical DOS.

Everything is an integral over energy of the tabulated density of states,
so no power law (and no polylogarithm) is assumed anywhere.

Reduced units
-------------
Energies in k_B T0, temperature t = T/T0, alpha = mu / (k_B T), and the
integration variable x = eps / (k_B T) = e / t.  With
f_kappa(x) = 1 / (e^{x - alpha} - kappa), kappa = +1 (BE), -1 (FD), and the
Maxwell-Boltzmann case handled separately (f = e^{alpha - x}):

    N      = t   int rho(t x) f dx
    E      = t^2 int x rho(t x) f dx
    Omega  = -t  int Phi(t x) f dx          (Phi = int_0^eps rho; any statistics)
    J_k    = int x^k rho(t x) f (1 + kappa f) dx,  k = 0, 1, 2

    dN/dalpha|_t = t J0,     dN/dln t|_alpha = t J1
    dE/dalpha|_t = t^2 J1,   dE/dln t|_alpha = t^2 J2

Energy cut: an atom leaves iff its total energy exceeds eps_c = k_B Q, so the
post-cut N_1, E_1 are the same integrals truncated at x = eta = Q/T.

Thermal coefficients (generalized volume V_g defined by a spatial dilation of
the trap, rho -> (V/V_g) rho, so that Omega = -P V_g exactly):

    S     = (E - Omega - mu N) / T
    C_V   = (dE/dT)_mu - (dE/dmu)_T (dN/dT)_mu / (dN/dmu)_T
    kappa_T = V_g (dN/dmu)_T / N^2
    B_P   = -(1/N) [ (dN/dT)_mu - (dN/dmu)_T S/N ]
    C_P   = C_V + V_g T B_P^2 / kappa_T

For a power-law DOS these reduce identically to the closed forms in
evap_cool.thermodynamics.equilibrium (checked in validate_numerical.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import expit

from numdos import KB_EV, NumericalTrap

_XG, _WG = np.polynomial.legendre.leggauss(16)
_X_TAIL = 60.0       # integrate to max(alpha, 0) + _X_TAIL


# ---------------------------------------------------------------------------
# Quadrature nodes in x
# ---------------------------------------------------------------------------
def _nodes(alpha: float, upper: Optional[float] = None):
    """Composite Gauss-Legendre nodes/weights on [0, X] (X = upper if given).

    Decade panels on [0, 1] (rho ~ x^2 near 0); geometric panels (ratio 1.25)
    deep inside a Fermi sea, where f ~ 1 and the integrand is as smooth as
    rho; unit panels within 40 of the Fermi edge and in the thermal tail; an
    edge exactly at alpha and at the cut.
    """
    if not np.isfinite(alpha):
        raise ValueError(f"non-finite alpha = {alpha}")
    X = max(alpha, 0.0) + _X_TAIL
    if upper is not None:
        X = min(X, upper)
    edges = [0.0] + [10.0 ** k for k in range(-10, 1)]
    x_sea = alpha - 40.0
    if x_sea > 1.0:
        n_geo = int(np.ceil(np.log(x_sea) / np.log(1.25)))
        edges += list(np.geomspace(1.0, x_sea, n_geo + 1)[1:])
        start = x_sea
    else:
        start = 1.0
    edges += list(np.arange(start + 1.0, X, 1.0))
    if 0.0 < alpha < X:
        edges.append(alpha)
    edges = np.unique(np.array([e for e in edges if e < X] + [X]))
    a, b = edges[:-1], edges[1:]
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    x = (mid[:, None] + half[:, None] * _XG[None, :]).ravel()
    w = (half[:, None] * _WG[None, :]).ravel()
    return x, w


def _occupation(x, alpha, kappa):
    """f and f(1 + kappa f) for kappa = +1 (BE), -1 (FD)."""
    y = x - alpha
    if kappa == +1:
        em1 = np.expm1(y)
        f = 1.0 / em1
        g = (em1 + 1.0) / em1 ** 2
    elif kappa == -1:
        f = expit(-y)
        g = f * expit(y)
    else:
        raise ValueError("kappa must be +1 or -1 here")
    return f, g


# ---------------------------------------------------------------------------
# Quantum (BE / FD) integrals
# ---------------------------------------------------------------------------
@dataclass
class Moments:
    N: float
    E: float
    Omega: float
    J0: float
    J1: float
    J2: float


def quantum_moments(trap: NumericalTrap, t: float, alpha: float, kappa: int,
                    upper: Optional[float] = None, need_omega: bool = True) -> Moments:
    x, w = _nodes(alpha, upper)
    e = t * x
    rho = trap.dos(e)
    f, g = _occupation(x, alpha, kappa)
    wr = w * rho
    N = t * np.sum(wr * f)
    E = t * t * np.sum(wr * x * f)
    Om = -t * np.sum(w * trap.dos.Phi(e) * f) if need_omega else np.nan
    J0 = np.sum(wr * g)
    J1 = np.sum(wr * x * g)
    J2 = np.sum(wr * x * x * g)
    return Moments(N, E, Om, J0, J1, J2)


def solve_equilibrium(trap, N_target, E_target, kappa, t_guess, a_guess,
                      tol=1e-13, maxit=60):
    """Newton-Raphson for (ln t, alpha) with N(t, a) = N_target, E = E_target."""
    lt, a = np.log(t_guess), a_guess
    lnN, lnE = np.log(N_target), np.log(E_target)
    best = (np.inf, None)
    for _ in range(maxit):
        t = np.exp(lt)
        mo = quantum_moments(trap, t, a, kappa, need_omega=False)
        r = np.array([np.log(mo.N) - lnN, np.log(mo.E) - lnE])
        res = np.max(np.abs(r))
        if not np.isfinite(res):
            raise ArithmeticError("non-finite residual in NR")
        if res < best[0]:
            best = (res, (t, a))
        if res < tol:
            return t, a
        J = np.array([[t * mo.J1 / mo.N, t * mo.J0 / mo.N],
                      [t * t * mo.J2 / mo.E, t * t * mo.J1 / mo.E]])
        d_lt, d_a = np.linalg.solve(J, -r)
        lam = 1.0
        # Bosons: keep alpha < 0 (stay off the condensation boundary).
        while kappa == +1 and a + lam * d_a >= 0.0:
            lam *= 0.5
            if lam < 1e-12:
                raise ArithmeticError("condensation boundary: the cut state "
                                      "needs alpha >= 0 (BEC reached)")
        lt += lam * d_lt
        a += lam * d_a
    if best[0] < 1e-11:                 # converged to round-off
        return best[1]
    raise ArithmeticError(f"NR did not converge (residual {best[0]:.2e})")


def solve_alpha0(trap, N0, t0, kappa):
    """alpha such that N(t0, alpha) = N0 (Newton in alpha, bracket-safe)."""
    lo, hi = -60.0, (-1e-14 if kappa == +1 else 200.0)
    a = -5.0
    for _ in range(200):
        mo = quantum_moments(trap, t0, a, kappa, need_omega=False)
        r = np.log(mo.N / N0)
        if abs(r) < 1e-14:
            return a
        if r > 0:
            hi = a
        else:
            lo = a
        step = -r / (t0 * mo.J0 / mo.N)
        a_new = a + step
        if not (lo < a_new < hi):
            a_new = 0.5 * (lo + hi)
        a = a_new
    raise ArithmeticError("alpha0 did not converge")


# ---------------------------------------------------------------------------
# Maxwell-Boltzmann integrals (alpha factored out)
# ---------------------------------------------------------------------------
def mb_integrals(trap, t, upper=None):
    """I_k = int x^k rho(t x) e^{-x} dx, k = 0..2, and the Phi integral."""
    x, w = _nodes(0.0, upper)
    e = t * x
    wr = w * trap.dos(e) * np.exp(-x)
    return (np.sum(wr), np.sum(wr * x), np.sum(wr * x * x),
            np.sum(w * trap.dos.Phi(e) * np.exp(-x)))


def mb_new_temperature(trap, eps_target, t_guess, tol=1e-13):
    """Solve <eps>(t) = eps_target (reduced units) for t, Newton in ln t."""
    lt = np.log(t_guess)
    best = (np.inf, None)
    for _ in range(60):
        t = np.exp(lt)
        I0, I1, I2, _ = mb_integrals(trap, t)
        mean = t * I1 / I0
        var = t * t * (I2 / I0 - (I1 / I0) ** 2)
        r = np.log(mean / eps_target)
        if abs(r) < best[0]:
            best = (abs(r), t)
        if abs(r) < tol:
            return t
        lt -= r / (var / (t * mean))    # d ln<eps> / d ln t = Var / (k_B T <eps>)
    if best[0] < 1e-12:                 # converged to round-off
        return best[1]
    raise ArithmeticError(f"MB temperature did not converge (residual {best[0]:.1e})")


# ---------------------------------------------------------------------------
# Equilibrium thermodynamics (reduced units -> package units at the end)
# ---------------------------------------------------------------------------
def _coefficients(N, E, Om, t, alpha, J0, J1, J2, V_g, T0):
    mu = alpha * t
    S = (E - Om) / t - alpha * N                  # units of k_B
    n_mu, n_T = J0, J1 - alpha * J0               # dN/dmu~, dN/dt
    e_mu, e_T = t * J1, t * (J2 - alpha * J1)     # dE~/dmu~, dE~/dt
    CV = e_T - e_mu * n_T / n_mu                  # units of k_B
    kappa_T = V_g * n_mu / N ** 2                 # V_g / (k_B T0)
    B_P = -(n_T - n_mu * S / N) / N               # 1 / T0
    CP = CV + t * B_P ** 2 * N ** 2 / n_mu        # = CV + V_g t B_P^2 / kappa_T
    eu = KB_EV * T0                               # energy unit in eV
    return {
        "Omega": Om * eu, "S": S * KB_EV, "P": -Om * eu / V_g,
        "H": (E - Om) * eu, "F": (Om + mu * N) * eu, "G": mu * N * eu,
        "alpha": alpha,
        "CV": CV * KB_EV, "CP": CP * KB_EV,
        "kappa_T": kappa_T / eu, "B_P": B_P / T0,
    }


def quantum_thermo(trap, N, T, mu_eV, kappa, T0):
    t = T / T0
    alpha = mu_eV / (KB_EV * T)
    mo = quantum_moments(trap, t, alpha, kappa)
    return _coefficients(mo.N, mo.E, mo.Omega, t, alpha, mo.J0, mo.J1, mo.J2,
                         trap.V_g, T0)


def mb_thermo(trap, N, T, T0):
    t = T / T0
    I0, I1, I2, IPhi = mb_integrals(trap, t)
    alpha = np.log(N / (t * I0))                  # N = A(T) e^alpha, A = t I0
    z = np.exp(alpha)
    E = t * t * I1 * z
    Om = -t * IPhi * z                            # = -N k_B T
    out = _coefficients(N, E, Om, t, alpha, I0 * z, I1 * z, I2 * z, trap.V_g, T0)
    out["Mu"] = alpha * t * KB_EV * T0
    out["E"] = E * KB_EV * T0
    return out


# ---------------------------------------------------------------------------
# Evaporation loops (energy cut)
# ---------------------------------------------------------------------------
@dataclass
class Outcome:
    n_completed: int
    n_steps_requested: int
    halted_early: bool
    halt_reason: Optional[str]


def _new_quantum_results():
    return {"N": [], "T": [], "Mu": [], "E": [], "Omega": [], "Q": [], "Nf": [], "Tf": []}


def run_quantum(trap, N0, T0, Q_schedule, kappa, state0, alpha_floor=-1e-3):
    """One quantum evaporation pass along `Q_schedule`, from `state0`.

    state0 = (N, T, alpha).  Returns (results, Outcome).  results follows the
    layout of evap_cool.evaporation.create_result_dict (first entry = state0).
    """
    res = _new_quantum_results()
    res["Q"] = list(Q_schedule)
    N, T, a = state0
    t = T / T0

    def commit(N, t, a, Nf_prev, Tf_prev):
        mo = quantum_moments(trap, t, a, kappa)
        eu = KB_EV * T0
        res["N"].append(float(N)); res["T"].append(float(t * T0))
        res["Mu"].append(float(a * t * eu)); res["E"].append(float(mo.E * eu))
        res["Omega"].append(float(mo.Omega * eu))
        if Nf_prev is not None:
            res["Nf"].append(Nf_prev); res["Tf"].append(Tf_prev)

    commit(N, t, a, None, None)
    reason, done = None, len(Q_schedule)
    for i, Q in enumerate(Q_schedule):
        if kappa == +1 and a > alpha_floor:
            reason, done = f"BEC proximity: alpha = {a:.3e} exceeds floor {alpha_floor:.1e}", i
            break
        try:
            eta = Q / (t * T0)
            if not eta > 0:
                raise ValueError(f"non-positive cut-off Q = {Q:.3e}")
            cut = quantum_moments(trap, t, a, kappa, upper=eta, need_omega=False)
            t_new, a_new = solve_equilibrium(trap, cut.N, cut.E, kappa, t, a)
            if not t_new > 0:
                raise ValueError(f"non-positive T = {t_new}")
        except (ValueError, ArithmeticError, np.linalg.LinAlgError, FloatingPointError) as exc:
            reason, done = f"{type(exc).__name__}: {exc}", i
            break
        Nf_prev, Tf_prev = N / N0, t
        N, t, a = cut.N, t_new, a_new
        commit(N, t, a, Nf_prev, Tf_prev)
    return res, Outcome(done, len(Q_schedule), reason is not None, reason)


def run_bosons_with_zoom(trap, N0, T0, Q0, dQ, n_steps, dQ_fine, n_fine,
                         alpha0, floor_coarse=-1e-3, floor_fine=-1e-9, backoff=5):
    """Coarse pass, then a fine pass re-seeded `backoff` steps before the halt.

    Same protocol as evap_cool.zoom.run_with_bec_zoom (without the precision
    switch, which the integral form does not need).
    """
    sched = [Q0 - i * dQ for i in range(1, n_steps + 1)]
    coarse, oc = run_quantum(trap, N0, T0, sched, +1, (N0, T0, alpha0), floor_coarse)
    if not oc.halted_early:
        return coarse, oc, None
    seed = max(1, oc.n_completed - backoff)
    st = (coarse["N"][seed], coarse["T"][seed], coarse["Mu"][seed] / (KB_EV * coarse["T"][seed]))
    seed_Q = coarse["Q"][seed - 1]
    fine_sched = [seed_Q - j * dQ_fine for j in range(1, n_fine + 1)]
    fine, of = run_quantum(trap, N0, T0, fine_sched, +1, st, floor_fine)
    # Stitch: coarse entries 0..seed, then fine entries 1..
    out = {}
    for k in ("N", "T", "Mu", "E", "Omega"):
        out[k] = coarse[k][: seed + 1] + fine[k][1:]
    out["Q"] = coarse["Q"][:seed] + fine["Q"][: of.n_completed]
    out["Nf"] = coarse["Nf"][:seed] + fine["Nf"]
    out["Tf"] = coarse["Tf"][:seed] + fine["Tf"]
    n_tot = seed + of.n_completed
    outcome = Outcome(n_tot, n_steps, of.halted_early, of.halt_reason)
    zoom = {"seed_index": seed, "coarse": oc.__dict__, "fine": of.__dict__,
            "n_total_committed": n_tot}
    return out, outcome, zoom


def run_mb(trap, N0, T0, Q_schedule):
    res = {"N": [N0], "T": [T0], "Q": list(Q_schedule), "Nf": [], "Tf": []}
    N, t = N0, 1.0
    reason, done = None, len(Q_schedule)
    for i, Q in enumerate(Q_schedule):
        if not Q > 0:
            reason, done = f"non-positive cut-off Q = {Q:.3e}", i
            break
        try:
            eta = Q / (t * T0)
            I0c, I1c, _, _ = mb_integrals(trap, t, upper=eta)
            I0, _, _, _ = mb_integrals(trap, t)
            N_new = N * I0c / I0
            t_new = mb_new_temperature(trap, t * I1c / I0c, t)
        except (ValueError, ArithmeticError, FloatingPointError) as exc:
            reason, done = f"{type(exc).__name__}: {exc}", i
            break
        res["Nf"].append(N / N0); res["Tf"].append(t)
        N, t = N_new, t_new
        res["N"].append(float(N)); res["T"].append(float(t * T0))
    return res, Outcome(done, len(Q_schedule), reason is not None, reason)
