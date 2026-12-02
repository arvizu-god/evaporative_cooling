"""Evaporation simulation loops for quantum and classical (MB) gases.

This module orchestrates the recursive evaporation protocol. It does not
contain trap-specific physics — that lives in `evap_cool.thermodynamics`.
A simulation is parameterized by a `Trap` instance (which provides the
truncation, equilibrium, and Jacobian machinery) and the statistics sign.

The loops are deliberately decoupled from I/O: they return information
about completion (how many steps ran, why they halted), and the caller
is responsible for persisting results via `evap_cool.storage` if desired.

One evaporation step (cut + rethermalization) is `evaporation_step`; how
the rethermalization is solved is set by a `StepSettings` object.  The
default solves N(T, mu) = N1, E(T, mu) = E1 to convergence;
`StepSettings.legacy()` reproduces the single Newton correction of v0.1.0.

Grand potential bookkeeping (book sec:step, subsec:conserved)
-------------------------------------------------------------
Two different grand potentials belong to a step:

  * Omega_cut, the grand-potential integral of the truncated cloud with the
    pre-cut parameters (mu0, T0), Eq. (Scut).  It gives the entropy of the
    truncated cloud, T0 S_cut = E1 - mu0 N1 - Omega_cut, and hence the
    entropy produced, Delta S = S1 - S_cut >= 0.
  * Omega_1 = Omega(mu1, T1), the equilibrium grand potential after
    rethermalization (= -E1/delta for a power-law trap).  This is the
    grand potential of the state.

Omega_1 != Omega_cut.  By default (``StepSettings.omega_record =
"equilibrium"``) results["Omega"] holds Omega_1 and results["Omega_cut"]
holds Omega_cut (None at index 0, where no cut has been applied).
v0.1.0 instead chained the truncation ratio on the previously stored
value, which is neither (audit finding H3); ``omega_record="chained"``
reproduces it.

Bose-Einstein runs and T_c (book subsec:BE-cond)
------------------------------------------------
There is no condensed branch in the evaporation loop.  With
``StepSettings.stop_at_condensation`` (default True) a BE step whose
post-cut gas would rethermalize below T_c (`Trap.condenses_after_cut`)
raises `CondensationReached` before the Newton solve; the loop records it
as the halt reason and the step is not committed.
"""

from dataclasses import dataclass
from typing import Any, Literal, Optional

import mpmath as mp

from .solvers import (
    newton_raphson_2var_fused,
    newton_raphson_2var_fused_real,
    newton_raphson_2var_solve,
)
from .thermodynamics.base import Trap
from .thermodynamics.maxwell_boltzmann import mb_particle_number


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class CondensationReached(ArithmeticError):
    """A BE step would rethermalize below T_c (book subsec:BE-cond).

    Raised by `evaporation_step` (bosons, ``stop_at_condensation=True``)
    after the cut and before the rethermalization solve, when
    `Trap.condenses_after_cut` reports that the post-cut (N1, E1) has no
    equilibrium with mu below the condensation value.  The step is not
    committed.  Subclasses ArithmeticError, so `run_quantum_evaporation`
    halts on it and records it as the halt reason.
    """


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------
def create_result_dict() -> dict:
    """Empty results dictionary for one quantum-statistics run.

    Keys
    ----
    N, T, Mu, E, Omega : list
        Dimensional thermodynamic state at each step.  With the default
        ``StepSettings.omega_record = "equilibrium"`` Omega is the
        equilibrium grand potential Omega(mu, T) of each state; with
        "chained" (v0.1.0) it is the chained truncation value.
    Omega_cut : list
        Grand potential of the truncated cloud produced by the cut of each
        step (book Eq. Scut), aligned with N: Omega_cut[i] belongs to the
        cut that produced state i, and Omega_cut[0] is None.
    Q : list
        Cut-off schedule (populated externally before the run starts).
    Nf, Tf : list
        Normalized N / N0 and T / T0 for plotting.
    """
    return {"N": [], "T": [], "Mu": [], "E": [], "Omega": [],
            "Omega_cut": [], "Q": [], "Nf": [], "Tf": []}


def create_mb_result_dict() -> dict:
    """Empty results dictionary for a Maxwell-Boltzmann run."""
    return {"N": [], "T": [], "Q": [], "Nf": [], "Tf": []}


def build_cutoff_schedule(Q0: float, dQ: float, n_steps: int) -> list:
    """Linearly decreasing cut-off temperature schedule.

    Returns Q values for steps 1..n_steps (i.e. Q0 - dQ, Q0 - 2*dQ, ...).
    """
    return [Q0 - i * dQ for i in range(1, n_steps + 1)]


def initialize_quantum_state(results: dict, N0, T0, mu0, E0, Omega0) -> None:
    """Append the initial state to a quantum results dict.

    Identical for bosons and fermions — the statistics sign enters only
    through the truncation and equilibrium calculations, not through the
    state vector itself.

    `Omega0` should be the equilibrium grand potential
    ``trap.equilibrium_Omega(T0, mu0, sign)``.  ``results["Omega_cut"]``
    receives None (no cut has produced the initial state), so every list
    stays aligned with N; the key is created if the dict lacks it.
    """
    results["N"].append(N0)
    results["T"].append(T0)
    results["Mu"].append(mu0)
    results["E"].append(E0)
    results["Omega"].append(Omega0)
    if "Omega_cut" not in results:
        results["Omega_cut"] = [None] * (len(results["N"]) - 1)
    results["Omega_cut"].append(None)


def initialize_mb_state(results: dict, N0, T0) -> None:
    """Append the initial (N0, T0) to a MB results dict."""
    results["N"].append(N0)
    results["T"].append(T0)


# ---------------------------------------------------------------------------
# Run summary
# ---------------------------------------------------------------------------
@dataclass
class RunOutcome:
    """Why and where a quantum evaporation run ended.

    Attributes
    ----------
    n_completed : int
        Number of evaporation steps successfully committed. Equals
        `n_steps_requested` if the run finished cleanly.
    n_steps_requested : int
        Number of steps the caller asked for.
    halted_early : bool
        True if the loop terminated before completing all requested steps.
    halt_reason : str or None
        Human-readable description of the early halt (None if completed).
    max_nr_iter : int or None
        Largest number of Newton-Raphson iterations used by a committed
        step of a quantum run (1 per step in "single" mode).  None if no
        step was committed, and for Maxwell-Boltzmann runs.
    """
    n_completed: int
    n_steps_requested: int
    halted_early: bool
    halt_reason: Optional[str]
    max_nr_iter: Optional[int] = None


# ---------------------------------------------------------------------------
# One evaporation step
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StepSettings:
    """How one evaporation step solves the rethermalization.

    Attributes
    ----------
    retherm : {"converged", "single"}
        "converged" (default): iterate Newton on (T, mu) from the previous
        equilibrium state, with no offsets, until N(T, mu) = N1 and
        E(T, mu) = E1 to `rtol` (`newton_raphson_2var_solve`).
        "single": the v0.1.0 behaviour -- one Newton correction from the
        offset point (T + dT, mu - dmu) (`newton_raphson_2var_fused_real`).
    rtol : float
        Relative residual tolerance of the converged solve.
    max_iter : int
        Maximum Newton iterations of the converged solve.
    omega_record : {"equilibrium", "chained"}
        What `StepResult.Omega` (results["Omega"]) holds.
        "equilibrium" (default): the equilibrium grand potential after
        rethermalization, Omega_1 = trap.equilibrium_Omega(T1, mu1, sign).
        The stored Omega of the current state is then the equilibrium one,
        so the truncation ratio applied to it gives Omega_cut.
        "chained": the v0.1.0 behaviour -- the truncation ratio times the
        previously stored value (audit finding H3), which after the first
        step is neither Omega_cut nor Omega_1.
        Both modes record the truncated value in `StepResult.Omega_cut`.
    stop_at_condensation : bool
        Bosons only.  True (default): before the rethermalization solve,
        ask `trap.condenses_after_cut(N1, E1, T)` and raise
        `CondensationReached` if the post-cut gas would end below T_c
        (book subsec:BE-cond).  False (v0.1.0): no check; the run is
        stopped only by alpha_floor and the mu >= 0 guard.
    """
    retherm: Literal["converged", "single"] = "converged"
    rtol: float = 1e-12
    max_iter: int = 60
    omega_record: Literal["equilibrium", "chained"] = "equilibrium"
    stop_at_condensation: bool = True

    def __post_init__(self):
        if self.retherm not in ("converged", "single"):
            raise ValueError(
                f"retherm must be 'converged' or 'single', got {self.retherm!r}."
            )
        if self.omega_record not in ("equilibrium", "chained"):
            raise ValueError(
                "omega_record must be 'equilibrium' or 'chained', "
                f"got {self.omega_record!r}."
            )

    @classmethod
    def legacy(cls) -> "StepSettings":
        """Settings of v0.1.0: a single (not converged) Newton correction,
        chained Omega, no condensation check."""
        return cls(retherm="single", omega_record="chained",
                   stop_at_condensation=False)

    def to_metadata(self) -> dict:
        """JSON-serializable description, e.g. for `save_run(extra_metadata=...)`."""
        return {"retherm": self.retherm, "rtol": self.rtol,
                "max_iter": self.max_iter,
                "omega_record": self.omega_record,
                "stop_at_condensation": self.stop_at_condensation}


@dataclass
class StepResult:
    """State after one evaporation step.

    N, E are the post-cut values (conserved by the rethermalization; floats
    in practice); T and Mu the rethermalized temperature and chemical
    potential; n_iter the number of Newton iterations used (1 in "single"
    mode).  Omega is the grand potential recorded for the new state:
    Omega_1 = Omega(mu1, T1) with ``omega_record="equilibrium"`` (default),
    the chained truncation value with "chained" (v0.1.0).  Omega_cut is the
    truncation ratio times the stored Omega of the pre-cut state: the
    grand potential of the truncated cloud when that stored value is the
    equilibrium one (book Eq. Scut).
    """
    N: Any
    E: Any
    Omega: Any
    T: float
    Mu: float
    n_iter: int
    Omega_cut: Any = None


def evaporation_step(
    trap: Trap,
    N, T, mu, E, Omega, Q,
    sign: int,
    *,
    settings: StepSettings,
    dT: float = 0.0,
    dmu: float = 0.0,
    real_part_on_mpc: bool = False,
) -> StepResult:
    """Apply one evaporation cut at `Q` and rethermalize.

      1. Truncation via `trap.truncated_NEO` -> post-cut (N1, E1) and the
         truncated grand potential (Omega ratio times `Omega`).
      2. Bosons with ``settings.stop_at_condensation``: if
         `trap.condenses_after_cut(N1, E1, T)`, raise `CondensationReached`.
      3. Rethermalization: solve N(T, mu) = N1, E(T, mu) = E1 with
         `trap.fused_jacobian`, starting from the current (T, mu).
      4. Validation: T > 0, and mu < 0 for bosons.
      5. Omega of the new state: trap.equilibrium_Omega(T1, mu1, sign)
         ("equilibrium") or the truncated value ("chained").

    Parameters
    ----------
    trap : Trap
    N, T, mu, E, Omega : float
        Current (equilibrium) state.  With ``omega_record="equilibrium"``,
        Omega must be the equilibrium grand potential of (T, mu); the
        truncated value is then Omega_cut.
    Q : float
        Cut-off for this step (same units as T).
    sign : int
        +1 bosons, -1 fermions.
    settings : StepSettings
        Rethermalization solver settings.
    dT, dmu : float
        Starting-point offsets (T + dT, mu - dmu) of the "single" mode
        (v0.1.0).  Ignored in "converged" mode.
    real_part_on_mpc : bool
        Take mp.re of the truncation outputs before casting to float (see
        `run_quantum_evaporation`).

    Raises
    ------
    CondensationReached
        Bosons with ``settings.stop_at_condensation``: the post-cut gas
        would rethermalize below T_c.  An ArithmeticError subclass.
    ZeroDivisionError, ValueError, ArithmeticError, TypeError
        On a failed step; `run_quantum_evaporation` catches these and halts.
    """
    # 1. Truncation step.  Omega_new is the truncation ratio times the
    # stored Omega: Omega_cut when the stored value is the equilibrium one.
    N_new, E_new, Omega_new = trap.truncated_NEO(N, T, mu, E, Omega, Q, sign)

    # Optionally strip imaginary parts before casting to float.
    # mpmath's analytic continuation of polylog through the z = -1
    # branch can introduce small mpc residues for fermions in the
    # degenerate regime (alpha > 0); float(mpc) raises TypeError
    # and would otherwise halt the loop unconditionally.
    if real_part_on_mpc:
        N_new     = float(mp.re(N_new))
        E_new     = float(mp.re(E_new))
        Omega_new = float(mp.re(Omega_new))
    else:
        N_new     = float(N_new)
        E_new     = float(E_new)
        Omega_new = float(Omega_new)

    # 2. Stop before the solve if the post-cut gas would condense.
    if (sign == +1 and settings.stop_at_condensation
            and trap.condenses_after_cut(N_new, E_new, T)):
        raise CondensationReached(
            "BE condensation: the post-cut gas rethermalizes below T_c; "
            "step not committed"
        )

    # 3. Rethermalization NR.
    def jac(T_, mu_):
        return trap.fused_jacobian(T_, mu_, N_new, E_new, sign)

    if settings.retherm == "single":
        T_mu = newton_raphson_2var_fused_real(jac, T, mu, dT, dmu)
        T_new = float(T_mu[0])
        mu_new = float(T_mu[1])
        n_iter = 1
    else:
        T_new, mu_new, n_iter = newton_raphson_2var_solve(
            jac, T, mu,
            N_scale=N_new, E_scale=E_new,
            rtol=settings.rtol, max_iter=settings.max_iter,
            keep_mu_negative=(sign == +1),
        )

    # 4. Validate.
    if not (T_new > 0):
        raise ValueError(f"non-positive or NaN T = {T_new}")
    if sign == +1 and not (mu_new < 0):
        raise ValueError(
            f"mu = {mu_new} >= 0 (crossed BEC boundary or NaN)"
        )

    # 5. Grand potential of the new state.
    if settings.omega_record == "chained":
        Omega_state = Omega_new
    else:
        # Omega_1 = Omega(mu1, T1).  The real part is taken unconditionally,
        # as the converged solver does for every Jacobian entry at this same
        # point: a spurious imaginary residue (fermions, alpha1 > 0) must
        # not halt the run here, one step before the truncation of the next
        # step would (the fermion halt of v0.1.0).
        Omega_state = float(mp.re(trap.equilibrium_Omega(T_new, mu_new, sign)))

    return StepResult(N=N_new, E=E_new, Omega=Omega_state,
                      T=T_new, Mu=mu_new, n_iter=n_iter,
                      Omega_cut=Omega_new)


# ---------------------------------------------------------------------------
# Quantum evaporation loop
# ---------------------------------------------------------------------------
def run_quantum_evaporation(
    results: dict,
    trap: Trap,
    N0: float,
    n_steps: int,
    dT: float = 0.0,
    dmu: float = 0.0,
    sign: int = +1,
    alpha_floor: float = -1e-3,
    real_part_on_mpc: bool = False,
    verbose: bool = True,
    settings: Optional[StepSettings] = None,
) -> RunOutcome:
    """Run the recursive evaporation protocol for a quantum gas.

    For each step (`evaporation_step`):
      1. Apply the evaporation cut via `trap.truncated_NEO`, producing
         post-cut (N, E) and Omega_cut before rethermalization.
      2. Solve the (T, mu) Newton-Raphson rethermalization using
         `trap.fused_jacobian`, recovering the new equilibrium state
         (to convergence by default; see `StepSettings`).
      3. Append the result (N, T, Mu, E, Omega, Omega_cut) and update
         normalized arrays.

    The loop halts early (returning a `RunOutcome` flagged accordingly) if:
      - For bosons: alpha = mu / (kB T) approaches 0 from below (BEC
        proximity), specifically alpha > `alpha_floor`.
      - For bosons with ``settings.stop_at_condensation`` (default): the
        next step would rethermalize below T_c; the halt reason starts
        with "CondensationReached".
      - The NR solver produces non-positive T, or non-negative mu for
        bosons, or raises an arithmetic exception.

    Parameters
    ----------
    results : dict
        Pre-initialized results dict with the initial state appended and
        the `Q` schedule pre-populated. See `create_result_dict` and
        `initialize_quantum_state`.  A dict without "Omega_cut" gets one
        (None for the states already present).
    trap : Trap
        Trap object providing `truncated_NEO`, `fused_jacobian`, and `kB`.
    N0 : float
        Initial particle number (used for normalized N/N0 plotting).
    n_steps : int
        Number of evaporation steps to attempt.
    dT, dmu : float
        Starting-point offsets (T + dT, mu - dmu) of the single-correction
        solver (``settings.retherm == "single"``, v0.1.0: 1e-20, 1e-30).
        Ignored by the converged solver (the default).
    sign : int
        +1 for bosons, -1 for fermions.
    alpha_floor : float
        Boson-only safety threshold. Loop halts before step `i` if the
        current alpha exceeds this value (i.e. approaches 0 from below).
        Ignored for fermions.
    real_part_on_mpc : bool
        If True, take the real part (`mp.re`) of the truncation-step
        outputs (N, E, Omega) before casting to float. This rescues
        runs in which `mp.polylog` produces `mpc` values with tiny
        imaginary residues — typical for fermions deep in the degenerate
        regime (alpha > 0 → polylog argument crosses below z = -1) —
        which would otherwise raise `TypeError` and halt the loop.
        The NR solver itself is already mpc-tolerant via
        `newton_raphson_2var_fused_real`. Default False keeps the
        original strict behavior, which is appropriate for the first
        (coarse) zoom stage; the second (fine) stage of `run_with_fermi_zoom`
        sets this to True.
    verbose : bool
        If True, print a message when the loop halts early.
    settings : StepSettings or None
        Rethermalization solver settings; None -> ``StepSettings()``
        (converged).  ``StepSettings.legacy()`` (with dT=1e-20, dmu=1e-30)
        reproduces v0.1.0.

    Returns
    -------
    RunOutcome
        Information about how the run terminated.
    """
    if settings is None:
        settings = StepSettings()
    if "Omega_cut" not in results:
        results["Omega_cut"] = [None] * len(results["N"])
    T0 = results["T"][0]
    kB = trap.kB
    halt_reason: Optional[str] = None
    halt_step = n_steps
    max_nr_iter: Optional[int] = None

    for i in range(n_steps):
        Ni     = results["N"][i]
        Ti     = results["T"][i]
        Mui    = results["Mu"][i]
        Ei     = results["E"][i]
        Omegai = results["Omega"][i]
        Qi     = results["Q"][i]

        # Boson safety check: halt before stepping if too close to BEC.
        if sign == +1:
            alpha_i = Mui / (kB * Ti)
            if alpha_i > alpha_floor:
                halt_reason = (f"BEC proximity: alpha = {float(alpha_i):.3e} "
                               f"exceeds floor {alpha_floor:.1e}")
                halt_step = i
                break

        try:
            # 1-3. Truncation, rethermalization, validation.
            step = evaporation_step(
                trap, Ni, Ti, Mui, Ei, Omegai, Qi, sign,
                settings=settings, dT=dT, dmu=dmu,
                real_part_on_mpc=real_part_on_mpc,
            )

        except (ZeroDivisionError, ValueError, ArithmeticError, TypeError) as e:
            halt_reason = f"{type(e).__name__}: {e}"
            halt_step = i
            break

        # Commit step.
        results["N"].append(step.N)
        results["E"].append(step.E)
        results["Omega"].append(step.Omega)
        results["Omega_cut"].append(step.Omega_cut)
        results["T"].append(step.T)
        results["Mu"].append(step.Mu)
        results["Nf"].append(Ni / N0)
        results["Tf"].append(Ti / T0)
        max_nr_iter = (step.n_iter if max_nr_iter is None
                       else max(max_nr_iter, step.n_iter))

    halted_early = halt_reason is not None
    if halted_early and verbose:
        print(f"  [halt @ step {halt_step}] {halt_reason}")

    return RunOutcome(
        n_completed=halt_step,
        n_steps_requested=n_steps,
        halted_early=halted_early,
        halt_reason=halt_reason,
        max_nr_iter=max_nr_iter,
    )


# ---------------------------------------------------------------------------
# Maxwell-Boltzmann evaporation loop
# ---------------------------------------------------------------------------
def run_mb_evaporation(
    results: dict,
    trap: Trap,
    N0: float,
    n_steps: int,
    verbose: bool = True,
) -> RunOutcome:
    """Run the classical Maxwell-Boltzmann evaporation protocol.

    Halts early (returning a `RunOutcome` flagged accordingly) if:
      - Q_i becomes non-positive (cut-off out of the physical range), or
      - the MB kernel raises an arithmetic exception, or
      - the new temperature is non-positive / NaN.

    Both MB kernels are taken from the trap (`trap.mb_particle_number`,
    `trap.mb_temperature`), so the loop follows `trap.cut_model`.

    Parameters mirror `run_quantum_evaporation`.
    """
    T0 = results["T"][0]
    halt_reason: Optional[str] = None
    halt_step = n_steps

    for i in range(n_steps):
        Ni = results["N"][i]
        Ti = results["T"][i]
        Qi = results["Q"][i]

        # Physical guard: cut-off temperature must be strictly positive.
        if not (Qi > 0):
            halt_reason = f"non-positive cut-off Q = {Qi:.3e}"
            halt_step = i
            break

        try:
            N_new = trap.mb_particle_number(Ni, Qi, Ti)
            T_new = trap.mb_temperature(Qi, Ti)

            if not (T_new > 0):
                raise ValueError(f"non-positive or NaN T = {T_new}")

        except (ZeroDivisionError, ValueError, ArithmeticError, TypeError) as e:
            halt_reason = f"{type(e).__name__}: {e}"
            halt_step = i
            break

        # Commit step.
        results["N"].append(N_new)
        results["T"].append(T_new)
        results["Nf"].append(Ni / N0)
        results["Tf"].append(Ti / T0)

    halted_early = halt_reason is not None
    if halted_early and verbose:
        print(f"  [halt @ step {halt_step}] {halt_reason}")

    return RunOutcome(
        n_completed=halt_step,
        n_steps_requested=n_steps,
        halted_early=halted_early,
        halt_reason=halt_reason,
    )