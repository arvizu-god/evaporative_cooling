#!/usr/bin/env python3
"""run_pipeline.py — the whole evap_cool pipeline, end to end.

Chains the two stages and hands the freshly generated session straight from
stage 1 to stage 2 (no "guess the newest folder" in between):

    stage 1   evap_cool_data.py               runs + thermo JSON  (data only)
    stage 2   generate_dimensionless_plots.py normalize + dimensionless figures

Run from the repository root (the folder containing the ``evap_cool`` package,
``runs/`` and ``figures_v2/``):

    python run_pipeline.py                      # full roster
    python run_pipeline.py --only box           # one trap end to end
    python run_pipeline.py --only box,quadrupole --no-zoom

Per-stage configuration still lives in each stage's own CONFIG block; this
orchestrator only forwards --only / --no-zoom and pins the session.

Figure routing
--------------
Stage 2 routes by the session's model (generate_dimensionless_plots.py):
energy sessions -> ``figures_v2/``, momentum sessions with v0.2.0 numerics
-> ``figures_v2/momentum/``.  The pipeline NEVER writes ``figures/``: that
folder holds the archived v0.1.0 figures, which only ``reproduce_figures.py``
regenerates (from ``data/paper_run/``); stage 2 refuses it for any v0.2.0
session.

Under stage 1's RUN_BOTH the energy session is plotted and its momentum
sibling (``<time>_momentum/``, or ``<OUTPUT_DIR>_momentum``) is passed to
stage 2 as the compare session, which adds
``figures_v2/fig5_cut_comparison.png``.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Make the two stage modules importable regardless of the current directory.
sys.path.insert(0, str(ROOT))

import evap_cool_data as data_stage              # noqa: E402
import generate_dimensionless_plots as plot_stage  # noqa: E402
from evap_cool.storage import list_runs, load_run, run_cut_model  # noqa: E402

#: Stage-2 output of the pipeline (v0.2.0 figures).  Kept for reference;
#: stage 2's own FIG_DIR_V2 is the one used.
FIG_DIR_V2 = Path("figures_v2")
#: Archived v0.1.0 figures; never written by the pipeline.
_ARCHIVED_FIG_DIR = ROOT / "figures"


def _session_cut_models(session: Path) -> set[str]:
    """Cut models of the source runs in `session` (legacy runs read as "momentum")."""
    return {
        run_cut_model(load_run(p))
        for p in list_runs(session, include_thermo=False)
        if not p.stem.endswith("_norm")
    }


def _route_stage2(session: Path | None = None) -> Path:
    """Folder stage 2 will write for `session`; refuse anything that is figures/.

    Stage 2 routes by itself (energy -> figures_v2/, momentum ->
    figures_v2/momentum/); this only mirrors that choice for the report and
    keeps the guard against the archived folder.  Stage 2's FIG_DIR is no
    longer touched.
    """
    fig_dir = Path(plot_stage.FIG_DIR_V2)
    if session is not None and _session_cut_models(session) == {"momentum"}:
        fig_dir = fig_dir / "momentum"
    if fig_dir.resolve() == _ARCHIVED_FIG_DIR.resolve():
        raise SystemExit(f"Refusing to write the archived figures in {_ARCHIVED_FIG_DIR}.")
    return fig_dir


def _momentum_sibling(session: Path) -> Path | None:
    """The momentum session written next to `session` by a RUN_BOTH pass, or None.

    Stage 1 names the pair ``<time>_energy`` / ``<time>_momentum`` (timestamped
    sessions) or ``<OUTPUT_DIR>`` / ``<OUTPUT_DIR>_momentum``.  A candidate is
    accepted only if every source run in it is a momentum-cut run.
    """
    name = session.name
    candidates = []
    if name.endswith("_energy"):
        candidates.append(session.with_name(name[: -len("_energy")] + "_momentum"))
    candidates.append(session.with_name(name + "_momentum"))
    for c in candidates:
        if c.is_dir():
            try:
                if _session_cut_models(c) == {"momentum"}:
                    return c
            except Exception:                       # unreadable sibling: skip it
                continue
    return None


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Run the full evap_cool pipeline (data -> dimensionless figures)."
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


def main() -> None:
    args = _parse_args()

    # Forward the run-scope knobs into stage 1's module-level config.
    if args.no_zoom:
        data_stage.ZOOM = False

    print("#" * 68)
    print("# evap_cool pipeline — stage 1/2: data generation")
    print("#" * 68)
    session = data_stage.main(only=args.only)      # raises SystemExit if nothing completed

    fig_dir = _route_stage2(session)
    cut_models = _session_cut_models(session)
    compare = None
    if data_stage.RUN_BOTH:
        compare = _momentum_sibling(session)

    print("\n" + "#" * 68)
    print("# evap_cool pipeline — stage 2/2: dimensionless figures")
    print("#" * 68)
    print(f"  Cut model(s) in session : {', '.join(sorted(cut_models)) or 'none'}")
    print(f"  Figures                 : {fig_dir.resolve()}")
    if data_stage.RUN_BOTH:
        print(f"  Compare (momentum)      : {compare if compare else 'not found; fig5 skipped'}")
    try:
        report = plot_stage.main(session_override=session,   # pinned to the session above
                                 compare_override=compare)
    except BaseException as exc:                    # data is safe; report and stop
        if isinstance(exc, KeyboardInterrupt):
            raise
        print(f"\n  [FAIL] stage 2 raised {type(exc).__name__}: {exc}")
        traceback.print_exc()
        print(f"  Data (complete) : {session}")
        return

    print("\n" + "=" * 68)
    print("Pipeline complete.")
    print(f"  Session : {session}")
    if compare is not None:
        print(f"  Compare : {compare}")
    print(f"  Figures : {Path(report['fig_dir']).resolve()}")
    if report["failed"]:
        print(f"  Figure failures ({len(report['failed'])}):")
        for name, err in report["failed"]:
            print(f"    [FAIL] {name}: {err}")
    print("=" * 68)


if __name__ == "__main__":
    main()
