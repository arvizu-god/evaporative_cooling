#!/usr/bin/env python3
"""Stage 1 of the evap_cool pipeline: generate the run + thermo data.

Terminal equivalent of the data-producing half of ``evap_cool_usage.ipynb``.
For every trap in the roster it:

  1. solves the initial (mu0, E0, Omega0) consistent with (N0, T0) for BE / FD,
  2. builds the cut-off schedule and runs BE, FD and MB evaporation (with the
     tested two-stage BEC / Fermi zoom by default),
  3. saves the three runs as ``<key>_bosons.json`` / ``<key>_fermions.json`` /
     ``<key>_mb.json`` (storage schema 2: self-describing, with the package
     version, the cut model and the step settings),
  4. post-processes each run into its ``*_thermo.json`` sibling.

The model is the v0.2.0 book model: energy cut, converged rethermalization
(StepSettings), BE runs that stop at T_c, book trap conventions (anisotropic
quadrupole, book generalized volumes), MB F = NkT(alpha - 1).  The v0.1.0
schedule (N0, T0, Q0, dQ, steps, zoom, precision) is kept unchanged.

Cut model and sessions (CONFIG block)
-------------------------------------
CUT_MODEL = "energy"    the v0.2.0 model;
CUT_MODEL = "momentum"  the v0.1.0 truncation with v0.2.0 numerics and trap
                        conventions -- the reference for the momentum-vs-
                        energy comparison figure.  This is NOT the v0.1.0
                        reproduction: that is ``reproduce_figures.py`` /
                        ``check_legacy_v010.py`` (evap_cool/legacy.py).
RUN_BOTH = True         one pass per model with a shared timestamp.

Every session is labeled: ``runs/<date>/<time>_energy/`` and
``runs/<date>/<time>_momentum/``.  With OUTPUT_DIR set the runs go there
instead (under RUN_BOTH the momentum pass goes to the sibling folder
``<OUTPUT_DIR>_momentum``).  Nothing here ever writes into data/paper_run/
(the archived v0.1.0 dataset): such an OUTPUT_DIR is refused.

The two traps new in v0.2.0 (quartic, harmonic_force) run in the energy pass
only (INCLUDE_NEW_TRAPS); they have no validated momentum-cut model.

It produces DATA ONLY -- no figures. The figures are stage 2:
``generate_dimensionless_plots.py``.  ``run_pipeline.py`` chains the two and
hands this session straight to stage 2.

Usage
-----
    python evap_cool_data.py                 # all traps
    python evap_cool_data.py --only box      # one trap (or: --only box,quadrupole)
    python evap_cool_data.py --no-zoom        # single coarse pass, faster

Edit the CONFIG block to change the physical initial state, the cut-off
schedule, the zoom depth, the precision, the model or the output folder.
"""

from __future__ import annotations

import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

# Import the package, falling back to the script's own folder (mirrors the
# notebooks' behaviour when evap_cool isn't installed on the path).
try:
    import evap_cool  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evap_cool  # noqa: F401

from evap_cool import (
    BoxTrap, QuadrupoleTrap, OscillatorTrap, OscBoxTrap, BoxOscTrap,
    QuarticTrap, HarmonicForceTrap, StepSettings,
    create_result_dict, create_mb_result_dict, build_cutoff_schedule,
    initialize_quantum_state, initialize_mb_state,
    run_quantum_evaporation, run_mb_evaporation,
    run_with_bec_zoom, run_with_fermi_zoom,
    make_session_dir, save_run, list_runs,
    process_and_save_run, process_and_save_mb_run,
)

# =============================================================================
# CONFIG  -- edit these, then rerun
# =============================================================================
RUNS_DIR = Path("runs")

# Physical initial state and evaporation schedule (the v0.1.0 schedule).
#
# The two knobs that trade speed for trajectory depth are N_STEPS_COARSE (how
# far the coarse evaporation sweeps) and the precision pair DPS_COARSE /
# DPS_FINE.
#
# NOTE: the coarse schedule bottoms out at Q = 0 after Q0/DQ_COARSE steps
# (= 10000 with the values below). Keep N_STEPS_COARSE <= Q0/DQ_COARSE - 1
# (i.e. <= 9999) to use the whole schedule without a wasted final step; the
# MB run halts gracefully at Q = 0 regardless.
N0 = 1.0e7          # initial particle number
T0 = 5.0e-5         # initial temperature

Q0             = 5e-4      # initial cut-off temperature
DQ_COARSE      = 5e-8      # coarse cut-off decrement
N_STEPS_COARSE = 9999      # coarse steps  (publication: ~9999)
DQ_FINE        = 5e-25     # fine-pass cut-off decrement (zoom)
N_STEPS_FINE   = 200       # fine steps    (publication: ~200)

# Maxwell-Boltzmann reference length -- INDEPENDENT of the quantum runs.
#   N_STEPS_MB : number of MB steps   (None -> match N_STEPS_COARSE).
#   DQ_MB      : MB cut-off decrement (None -> match DQ_COARSE).
# Two regimes when N_STEPS_MB < N_STEPS_COARSE:
#   * DQ_MB = DQ_COARSE (or None): MB stops earlier -> warmer, SHORTER T-reach
#     than the quantum curves (fewer points, same temperatures).
#   * DQ_MB larger: MB spans the SAME Q range with coarser sampling. Keep
#     N_STEPS_MB * DQ_MB ~ N_STEPS_COARSE * DQ_COARSE to match the quantum
#     coarse T-reach with fewer points.
N_STEPS_MB = None          # e.g. 2000  (None -> N_STEPS_COARSE)
DQ_MB      = None          # e.g. 2.5e-7 (None -> DQ_COARSE)

ZOOM = True            # two-stage BEC/Fermi zoom; False = single coarse pass

ALPHA_FLOOR_COARSE = -1.0e-3
ALPHA_FLOOR_FINE   = -1.0e-9

DPS_COARSE = 20            # mpmath precision, coarse pass (publication: ~30)
DPS_FINE   = 40            # mpmath precision, fine pass   (publication: ~80)
BACKOFF    = 5            # steps to re-seed before the fine pass

DT_NR  = 1e-20            # Newton-Raphson offset in T  (used only by the
DMU_NR = 1e-30            # v0.1.0 single-correction solver; the converged
                          # solver of StepSettings ignores both)

# Truncation model (see evap_cool.recurrences).
CUT_MODEL = "energy"             # "energy" | "momentum" (momentum = v0.1.0 cut
                                 #  with v0.2.0 numerics, for the comparison figure)
RUN_BOTH = False                 # True: one pass per model, shared timestamp;
                                 #  CUT_MODEL is then ignored and the energy
                                 #  session is the one handed on to stage 2
INCLUDE_NEW_TRAPS = True         # quartic + harmonic_force (energy pass only)

# Output folder.  None -> runs/<date>/<time>_<label>/ (label = cut model).
# A path -> the runs are written there (created if missing); under RUN_BOTH the
# momentum pass writes to the sibling <OUTPUT_DIR>_momentum.  data/paper_run
# (the archived v0.1.0 dataset) is refused.  Existing run files of a trap are
# not overwritten unless OVERWRITE is True (the trap is reported as failed).
OUTPUT_DIR = None
OVERWRITE  = False

# Rethermalization solver (evap_cool.StepSettings): converged Newton on
# (T, mu) to relative residual NR_RTOL; BE runs stop when the next step would
# rethermalize below T_c (book subsec:BE-cond).
NR_RTOL = 1e-12
NR_MAX_ITER = 60
STOP_AT_CONDENSATION = True

# MB free-energy convention of the MB thermo files: "book", F = NkT(alpha - 1).
MB_F_CONVENTION = "book"

# Which traps to run by default (keys). None -> the full roster below.
# The --only CLI flag overrides this.
ONLY = None


# -----------------------------------------------------------------------------
# Trap roster -- the single source of truth for stage 1.
# Keys are the filename stems shared with stage 2 (generate_dimensionless_plots).
# -----------------------------------------------------------------------------
#: Keys of the traps new in v0.2.0 (energy pass only).
NEW_TRAP_KEYS = ("quartic", "harmonic_force")


def build_roster(cut_model: str | None = None,
                 include_new: bool | None = None) -> list[dict]:
    """Instantiate the roster with book conventions. Edit parameters here.

    `cut_model` is passed to every trap; None -> CUT_MODEL.  The two traps
    new in v0.2.0 are appended when `include_new` (None -> INCLUDE_NEW_TRAPS)
    and the cut model is "energy".
    """
    cut = CUT_MODEL if cut_model is None else cut_model
    include_new = INCLUDE_NEW_TRAPS if include_new is None else include_new
    roster = [
        dict(key="box",         name="Box",
             trap=BoxTrap(V=1e-11, cut_model=cut)),
        dict(key="box2d_osc1d", name="2D box + 1D HO",
             trap=BoxOscTrap(omega_z=2 * np.pi * 100, Sigma=1e-8, V_g=None,
                             cut_model=cut)),
        dict(key="osc2d_box1d", name="2D HO + 1D box",
             trap=OscBoxTrap(omega_x=2 * np.pi * 100, omega_y=2 * np.pi * 100, L=1e-4,
                             V_g=None, cut_model=cut)),
        dict(key="oscillator",  name="Oscillator",
             trap=OscillatorTrap(omega=2 * np.pi * 100, cut_model=cut)),
        dict(key="quadrupole",  name="Quadrupole",
             trap=QuadrupoleTrap(A_bar=1e-15, geometry="anisotropic", cut_model=cut)),
    ]
    if include_new and cut == "energy":
        roster += [
            dict(key="quartic",        name="Quartic",
                 trap=QuarticTrap(zeta_x=4.6e6, cut_model=cut)),
            dict(key="harmonic_force", name="Harmonic + gravity",
                 trap=HarmonicForceTrap(omega=2 * np.pi * 100, cut_model=cut)),
        ]
    return roster


def step_settings() -> StepSettings:
    """StepSettings of this run, from the CONFIG values (read at call time)."""
    return StepSettings(rtol=NR_RTOL, max_iter=NR_MAX_ITER,
                        stop_at_condensation=STOP_AT_CONDENSATION)


# =============================================================================
# Core run logic
# =============================================================================
def solve_initial_quantum_state(trap, N0, T0, sign, **kw):
    """Return (mu0, E0, Omega0) consistent with (N0, T0) for the given statistics."""
    alpha0 = trap.solve_alpha0(N0, T0, sign=sign, **kw)
    mu0    = alpha0 * trap.kB * T0
    E0     = float(trap.equilibrium_E(T0, mu0, sign).real)
    Omega0 = float(trap.equilibrium_Omega(T0, mu0, sign).real)
    return mu0, E0, Omega0


def _stat_summary(trap, results: dict, outcome, sign: int) -> dict:
    """Steps, halt reason and final N/N0, T/T0, alpha of one saved run."""
    N, T = results["N"], results["T"]
    out = {
        "steps": outcome.n_completed,
        "halt": outcome.halt_reason,
        "N_ratio": float(N[-1]) / float(N[0]),
        "T_ratio": float(T[-1]) / float(T[0]),
        "alpha": None,
    }
    try:
        if sign == 0:
            out["alpha"] = float(trap.mb_alpha(N[-1], T[-1]))
        else:
            out["alpha"] = float(results["Mu"][-1]) / (trap.kB * float(T[-1]))
    except (ZeroDivisionError, ValueError, ArithmeticError, TypeError):
        pass
    return out


def run_and_save_trap(trap, name, stem, session) -> dict:
    """Run BE / FD / MB on `trap` and save the three runs into `session`.

    Returns {"bosons": ..., "fermions": ..., "mb": ...}, each a dict with
    steps, halt, N_ratio, T_ratio, alpha (see `_stat_summary`).
    Raises on failure (the caller decides whether to continue).
    """
    print(f"\n=== {name}  ({stem}) ===")
    settings = step_settings()

    paths = {stat: session / f"{stem}_{stat}.json"
             for stat in ("bosons", "fermions", "mb")}
    if not OVERWRITE:
        existing = [p.name for p in paths.values() if p.exists()]
        if existing:
            raise FileExistsError(
                f"{session} already holds {', '.join(existing)}; refusing to "
                f"overwrite (set OVERWRITE = True to replace them)."
            )

    # 1. Initial states for the two quantum statistics.  alpha_lo = -40 for
    #    bosons: the anisotropic quadrupole has alpha0 ~ -19.75, next to the
    #    default scan floor -20.
    mu0_b, E0_b, Omega0_b = solve_initial_quantum_state(trap, N0, T0, sign=+1,
                                                        alpha_lo=-40.0)
    mu0_f, E0_f, Omega0_f = solve_initial_quantum_state(trap, N0, T0, sign=-1,
                                                        alpha_hi=20.0)
    print(f"  alpha0 (bosons)   = {mu0_b/(trap.kB*T0):+.4f}")
    print(f"  alpha0 (fermions) = {mu0_f/(trap.kB*T0):+.4f}")

    # 2. Coarse Q-schedule. Used by the no-zoom BE/FD passes and by the MB run.
    #    (In zoom mode the BE/FD passes build their own internal schedules.)
    Q_schedule = build_cutoff_schedule(Q0=Q0, dQ=DQ_COARSE, n_steps=N_STEPS_COARSE)

    # 3a. Bosons.
    if ZOOM:
        res_b, zoom_b = run_with_bec_zoom(
            trap, N0=N0, T0=T0, mu0=mu0_b, E0=E0_b, Omega0=Omega0_b,
            Q0=Q0, dQ_coarse=DQ_COARSE, n_steps_coarse=N_STEPS_COARSE,
            dQ_fine=DQ_FINE, n_steps_fine=N_STEPS_FINE,
            dT=DT_NR, dmu=DMU_NR, sign=+1,
            alpha_floor_coarse=ALPHA_FLOOR_COARSE, alpha_floor_fine=ALPHA_FLOOR_FINE,
            dps_coarse=DPS_COARSE, dps_fine=DPS_FINE, backoff=BACKOFF, verbose=False,
            settings=settings,
        )
        out_b = zoom_b
    else:
        res_b = create_result_dict(); res_b["Q"] = list(Q_schedule)
        initialize_quantum_state(res_b, N0, T0, mu0_b, E0_b, Omega0_b)
        out_b = run_quantum_evaporation(
            res_b, trap, N0, n_steps=N_STEPS_COARSE, dT=DT_NR, dmu=DMU_NR, sign=+1,
            alpha_floor=ALPHA_FLOOR_COARSE, verbose=False, settings=settings,
        )
        zoom_b = None

    # 3b. Fermions.
    if ZOOM:
        res_f, zoom_f = run_with_fermi_zoom(
            trap, N0=N0, T0=T0, mu0=mu0_f, E0=E0_f, Omega0=Omega0_f,
            Q0=Q0, dQ_coarse=DQ_COARSE, n_steps_coarse=N_STEPS_COARSE,
            dQ_fine=DQ_FINE, n_steps_fine=N_STEPS_FINE,
            dT=DT_NR, dmu=DMU_NR, sign=-1,
            dps_coarse=DPS_COARSE, dps_fine=DPS_FINE, backoff=BACKOFF, verbose=False,
            settings=settings,
        )
        out_f = zoom_f
    else:
        res_f = create_result_dict(); res_f["Q"] = list(Q_schedule)
        initialize_quantum_state(res_f, N0, T0, mu0_f, E0_f, Omega0_f)
        out_f = run_quantum_evaporation(
            res_f, trap, N0, n_steps=N_STEPS_COARSE, dT=DT_NR, dmu=DMU_NR, sign=-1,
            verbose=False, settings=settings,
        )
        zoom_f = None

    # 3c. Maxwell-Boltzmann reference. Independent of the quantum runs: its
    #     length is set by N_STEPS_MB / DQ_MB (each falling back to the coarse
    #     value), so MB can run shorter than the quantum case. run_mb_evaporation
    #     halts gracefully if Q reaches 0.
    n_steps_mb = N_STEPS_MB if N_STEPS_MB is not None else N_STEPS_COARSE
    dq_mb      = DQ_MB if DQ_MB is not None else DQ_COARSE
    Q_schedule_mb = build_cutoff_schedule(Q0=Q0, dQ=dq_mb, n_steps=n_steps_mb)
    res_mb = create_mb_result_dict(); res_mb["Q"] = list(Q_schedule_mb)
    initialize_mb_state(res_mb, N0, T0)
    out_mb = run_mb_evaporation(res_mb, trap, N0, n_steps=n_steps_mb, verbose=False)

    stats = {
        "bosons":   _stat_summary(trap, res_b, out_b, +1),
        "fermions": _stat_summary(trap, res_f, out_f, -1),
        "mb":       _stat_summary(trap, res_mb, out_mb, 0),
    }
    print(f"  committed : bosons={stats['bosons']['steps']}  "
          f"fermions={stats['fermions']['steps']}  mb={stats['mb']['steps']}")

    # 4. Save all three runs into the session, stems == key.  Schema 2: the
    #    cut model and the step settings make each file self-describing.
    common = dict(
        N0=N0, T0=T0, Q0=Q0, dQ=DQ_COARSE, n_steps=N_STEPS_COARSE,
        dQ_fine=DQ_FINE, n_steps_fine=N_STEPS_FINE,
        alpha_floor_coarse=ALPHA_FLOOR_COARSE, alpha_floor_fine=ALPHA_FLOOR_FINE,
        dps_coarse=DPS_COARSE, dps_fine=DPS_FINE, backoff=BACKOFF, zoom=ZOOM,
        dT_NR=DT_NR, dmu_NR=DMU_NR,
        cut_model=trap.cut_model,
    )
    quantum = {**common, "step_settings": settings.to_metadata()}
    boson_extra   = {"zoom": zoom_b.to_metadata()} if zoom_b is not None else None
    fermion_extra = {"zoom": zoom_f.to_metadata()} if zoom_f is not None else None
    save_run(res_b, paths["bosons"], trap=trap,
             parameters={**quantum, "mu0": mu0_b, "E0": E0_b, "Omega0": Omega0_b, "sign": +1},
             outcome=out_b, extra_metadata=boson_extra)
    save_run(res_f, paths["fermions"], trap=trap,
             parameters={**quantum, "mu0": mu0_f, "E0": E0_f, "Omega0": Omega0_f, "sign": -1},
             outcome=out_f, extra_metadata=fermion_extra)
    # MB: no rethermalization solve, hence no step settings.
    save_run(res_mb, paths["mb"], trap=trap,
             parameters={**common, "step_settings": None, "sign": 0,
                         "n_steps_mb": n_steps_mb, "dQ_mb": dq_mb},
             outcome=out_mb)

    return stats


def post_process_trap(trap, stem, session) -> None:
    """Write the three *_thermo.json siblings for one trap's saved runs."""
    process_and_save_run(session / f"{stem}_bosons.json",   trap, sign=+1)
    process_and_save_run(session / f"{stem}_fermions.json", trap, sign=-1)
    process_and_save_mb_run(session / f"{stem}_mb.json",    trap,
                            f_convention=MB_F_CONVENTION)


# =============================================================================
def _wanted_keys(only) -> set[str] | None:
    """Parse --only / ONLY into a set of keys (None -> everything)."""
    if not only:
        return None
    if isinstance(only, str):
        return {k.strip() for k in only.split(",") if k.strip()}
    return {k.strip() for k in only}


def _select_roster(only, cut_model: str | None = None) -> list[dict]:
    """Filter the roster by a set/list of keys (None -> everything).

    May return an empty list (e.g. --only quartic in a momentum pass); the
    caller skips such a pass.  Unknown keys (not in the full roster with the
    new traps) are reported; no known key at all is an error.
    """
    roster = build_roster(cut_model)
    wanted = _wanted_keys(only)
    if wanted is None:
        return roster
    known = {t["key"] for t in build_roster("energy", include_new=True)}
    unknown = wanted - known
    if unknown:
        print(f"  warning: unknown trap key(s) ignored: {sorted(unknown)}")
    if not (wanted & known):
        raise SystemExit(f"No matching traps for --only {sorted(wanted)}. "
                         f"Available: {sorted(known)}")
    return [t for t in roster if t["key"] in wanted]


def _cut_models() -> list[str]:
    """Cut models to run, in order: both under RUN_BOTH, else just CUT_MODEL."""
    models = ["momentum", "energy"] if RUN_BOTH else [CUT_MODEL]
    for m in models:
        if m not in ("momentum", "energy"):
            raise SystemExit(f"CUT_MODEL must be 'momentum' or 'energy', got {m!r}.")
    return models


def _session_label(cut_model: str) -> str:
    """Session-folder label: always the model name (<time>_energy/, <time>_momentum/)."""
    return cut_model


_ARCHIVE_DIR = Path(__file__).resolve().parent / "data" / "paper_run"


def _is_archive(path: Path) -> bool:
    """True if `path` is data/paper_run (the archived v0.1.0 dataset) or inside it."""
    p = path.resolve()
    for archive in {_ARCHIVE_DIR, (Path.cwd() / "data" / "paper_run").resolve()}:
        if p == archive or archive in p.parents:
            return True
    return False


def _output_dir(cut_model: str) -> Path | None:
    """Explicit output folder of a pass, or None for a timestamped session.

    OUTPUT_DIR for a single pass; under RUN_BOTH the energy pass writes to
    OUTPUT_DIR and the momentum pass to the sibling <OUTPUT_DIR>_momentum.
    Refuses data/paper_run.
    """
    if OUTPUT_DIR is None:
        return None
    out = Path(OUTPUT_DIR)
    if RUN_BOTH and cut_model == "momentum":
        out = out.with_name(out.name + "_momentum")
    if _is_archive(out):
        raise SystemExit(
            f"OUTPUT_DIR {out} is the archived v0.1.0 dataset (data/paper_run); "
            f"stage 1 never writes there."
        )
    return out


def _run_pass(roster, session) -> list[tuple[str, str, object]]:
    """Run and post-process every trap of `roster` into `session`.

    Continues past a failing trap; returns (key, status, detail) per trap
    for the end-of-run summary.  `detail` is the per-statistics dict of
    `run_and_save_trap` when the runs were saved, else the error text.
    """
    summary: list[tuple[str, str, object]] = []
    for t in roster:
        key, name, trap = t["key"], t["name"], t["trap"]
        try:
            stats = run_and_save_trap(trap, name, key, session)
        except Exception as exc:                       # run/save stage failed
            print(f"  [FAIL] {key}: run/save raised {type(exc).__name__}: {exc}")
            traceback.print_exc()
            summary.append((key, "run-failed", f"{type(exc).__name__}: {exc}"))
            continue
        try:
            post_process_trap(trap, key, session)
        except Exception as exc:                       # thermo stage failed
            print(f"  [WARN] {key}: runs saved but thermo failed "
                  f"({type(exc).__name__}: {exc})")
            traceback.print_exc()
            summary.append((key, "thermo-failed", stats))
            continue
        summary.append((key, "ok", stats))
        print(f"  thermo    -> {key}_*_thermo.json written")
    return summary


def _fmt_stat(stat: str, s: dict) -> str:
    """One summary line: steps, final N/N0, T/T0, alpha, halt reason."""
    alpha = "      n/a" if s["alpha"] is None else f"{s['alpha']:+.3e}"
    halt = s["halt"] or "completed"
    if len(halt) > 70:
        halt = halt[:67] + "..."
    return (f"      {stat:<8} steps={s['steps']:<6} N/N0={s['N_ratio']:.4e}  "
            f"T/T0={s['T_ratio']:.4e}  alpha={alpha}  | {halt}")


def _print_summary(session, summary, cut_model: str) -> int:
    """Print the end-of-run block for one session; return the count of completed traps."""
    print("\n" + "=" * 68)
    print(f"SUMMARY  [{cut_model} cut]  ({session})")
    print("=" * 68)
    ok = sum(1 for _, st, _ in summary if st == "ok")
    for key, status, detail in summary:
        flag = {"ok": "  ok ", "run-failed": "FAIL", "thermo-failed": "WARN"}[status]
        if isinstance(detail, dict):
            note = "" if status == "ok" else "  (runs saved, thermo failed)"
            print(f"  [{flag}] {key}{note}")
            for stat in ("bosons", "fermions", "mb"):
                print(_fmt_stat(stat, detail[stat]))
        else:
            print(f"  [{flag}] {key:<14} {detail}")
    print(f"\n{ok}/{len(summary)} trap(s) fully completed.")

    # Show what landed on disk.
    thermo = [p.name for p in list_runs(session) if p.stem.endswith("_thermo")]
    print(f"{len(thermo)} thermo file(s) in session.")
    return ok


def main(only=None) -> Path:
    """Generate runs + thermo for the selected traps. Returns the session path.

    One pass per cut model (see CUT_MODEL / RUN_BOTH), each into its own
    session.  Under RUN_BOTH the energy session is returned.
    """
    models = _cut_models()
    only = only if only is not None else ONLY
    rosters = {m: _select_roster(only, m) for m in models}
    outputs = {m: _output_dir(m) for m in models}       # refuses data/paper_run
    started = datetime.now()                  # shared by sibling sessions under RUN_BOTH
    settings = step_settings()

    passes: list[tuple[str, Path, list]] = []  # (cut_model, session, summary)
    for cut_model in models:
        roster = rosters[cut_model]
        if cut_model == "momentum" and INCLUDE_NEW_TRAPS:
            wanted = _wanted_keys(only)
            skipped = [k for k in NEW_TRAP_KEYS if wanted is None or k in wanted]
            if skipped:
                print(f"Note: {', '.join(skipped)} skipped in the momentum pass "
                      f"(new in v0.2.0, energy cut only).")
        if not roster:
            print(f"No trap to run in the {cut_model} pass; pass skipped.")
            continue
        out = outputs[cut_model]
        if out is None:
            session = make_session_dir(base=str(RUNS_DIR), when=started,
                                       label=_session_label(cut_model))
        else:
            session = out
            session.mkdir(parents=True, exist_ok=True)
        print(f"Session folder : {session}")
        print(f"Cut model      : {cut_model}")
        print(f"Traps to run   : {', '.join(t['key'] for t in roster)}")
        print(f"Zoom           : {ZOOM}   (coarse steps={N_STEPS_COARSE}, "
              f"fine steps={N_STEPS_FINE}, dps {DPS_COARSE}/{DPS_FINE})")
        print(f"Step settings  : {settings.to_metadata()}")
        passes.append((cut_model, session, _run_pass(roster, session)))

    if not passes:
        raise SystemExit("No trap selected in any pass; nothing to run.")

    # ---- End-of-run summary, one block per pass -----------------------------
    ok_by_model = {m: _print_summary(session, summary, m) for m, session, summary in passes}

    run_models = [m for m, _, _ in passes]
    returned_model = "energy" if "energy" in run_models else run_models[0]
    returned = next(session for m, session, _ in passes if m == returned_model)
    if len(passes) > 1:
        print("\nRUN_BOTH sessions:")
        for m, session, _ in passes:
            tag = "   <- returned for stage 2" if m == returned_model else ""
            print(f"  {m:<8} ({ok_by_model[m]} ok) : {session}{tag}")

    if ok_by_model[returned_model] == 0:
        raise SystemExit("No trap completed end-to-end; nothing for stage 2 to plot.")
    return returned


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Stage 1: generate evap_cool run + thermo JSON data (no figures)."
    )
    p.add_argument(
        "--only", type=str, default=None,
        help="Comma-separated trap keys to run (e.g. 'box,quadrupole'). "
             "Default: the full roster.",
    )
    p.add_argument(
        "--no-zoom", action="store_true",
        help="Single coarse pass instead of the two-stage BEC/Fermi zoom (faster).",
    )
    return p.parse_args()


if __name__ == "__main__":
    _args = _parse_args()
    if _args.no_zoom:
        ZOOM = False
    main(only=_args.only)
