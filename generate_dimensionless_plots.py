#!/usr/bin/env python3
"""Generate every dimensionless (self-normalized) figure from a run.

Terminal equivalent of ``dimensionless_plots.ipynb``. Run it from the repo
root (the folder that contains the ``evap_cool`` package and ``runs/``):

    python make_dimensionless_plots.py

It takes a session under ``runs/`` (the most recent by default), (re)writes
the ``*_norm.json`` files, builds the normalized trap structure, and saves
the four figures:

    fig1_energies_per_particle.png
    fig2_compressibility.png        <- plain or BE/FD-shaded per TEXTURES
    fig3_heat_capacities.png        <- plain or BE/FD-shaded per TEXTURES
    fig4_N_vs_T.png

Figure routing (by what the session's run files say about their model)
----------------------------------------------------------------------
* schema-1 sessions (v0.1.0, momentum cut; data/paper_run) -> FIG_DIR
  (``figures/``, the archived v0.1.0 figures).  Only reproduce_figures.py
  reaches this.
* energy-cut sessions (v0.2.0)                              -> FIG_DIR_V2
  (``figures_v2/``).
* momentum-cut sessions with v0.2.0 numerics (schema 2)     -> FIG_DIR_V2 /
  "momentum".
Same four file names in each.  A non-schema-1 session is never written into
``figures/`` (refused).  ``main(fig_dir_override=...)`` bypasses the routing
(but not that refusal).

Comparison figure: with a momentum session given (SESSION_DIR_COMPARE or
``main(compare_override=...)``) and MAKE_CUT_COMPARISON on, the energy
session being plotted is drawn against it in
``FIG_DIR_V2 / "fig5_cut_comparison.png"`` (in the override folder instead
when ``fig_dir_override`` is given).

Trap selection: EXCLUDE_TRAPS (or ``main(exclude_traps=...)``) hides traps,
by session-file stem (e.g. "quartic"), from every figure (fig1-fig5).  It is
applied to the loaded trap lists before any figure is drawn, so legends and
autoscaled limits only see the plotted traps.  The data (run, thermo and
norm files) is untouched and keeps every trap; ``()`` plots all of them.

Adjust the CONFIG block below to change scales, appearance (LABELING /
TEXTURES / GRID), the session, or the output folders.  Only ``--session``,
``--fig-dir`` and ``--compare`` are parsed; edit the constants and rerun.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")          # headless/batch-safe: save to disk, no popups
import matplotlib.pyplot as plt

# Import the package, falling back to the script's own folder (mirrors the
# notebook's behaviour when evap_cool isn't installed on the path).
try:
    import evap_cool  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evap_cool  # noqa: F401

from evap_cool import (
    list_sessions, list_runs,
    normalize_session, load_normalized, build_normalized_traps,
    plot_dimensionless_overview, plot_cp_minus_cv,
    plot_energies_per_particle, plot_compressibility,
    plot_heat_capacities, plot_n_vs_t,
    plot_compressibility_regions, plot_heat_capacities_regions,
    load_run, run_cut_model,
    load_cut_comparison, plot_cut_comparison,
)
from evap_cool.plots_dimensionless import TRAP_COLORS

# =============================================================================
# CONFIG  -- edit these, then rerun
# =============================================================================
RUNS_DIR = Path("runs")
FIG_DIR = Path("figures")          # archived v0.1.0 figures (reproduce_figures.py)
FIG_DIR_V2 = Path("figures_v2")    # v0.2.0 figures (energy; momentum -> /momentum)
SESSION_DIR_COMPARE = None         # momentum session for the comparison figure
MAKE_CUT_COMPARISON = True         # draw fig5 when a compare session is given

# Traps hidden from every figure (fig1-fig5), by session-file stem.  Figures
# only: the data keeps them.  () -> all traps.  Overridden by
# main(exclude_traps=...).
EXCLUDE_TRAPS = ("quartic", "harmonic_force")   # hidden from figures only;
                                                # data keeps them. () -> all traps.

# Which session to plot.
#   None  -> auto: the most recent session that actually contains source runs
#            (empty / aborted session folders are skipped). Recommended.
#   int   -> an explicit index into list_sessions() (sorted oldest-first), e.g.
#            -1 for the newest folder regardless of contents, -7 to step back.
SESSION_INDEX = None

# Explicit session directory, taking precedence over SESSION_INDEX. Use this
# (or the equivalent --session CLI flag, or the session_override argument to
# main()) to pin a specific session — this is how run_pipeline.py hands the
# freshly generated session straight to the plotting stage.
#   None  -> fall back to SESSION_INDEX / newest-with-source-runs (default).
#   Path  -> plot exactly this folder.
SESSION_DIR = None

# Axis scaling for every figure (any matplotlib scale name: "linear", "log",
# "symlog", "asinh", "logit", ...).
XSCALE = "log"
YSCALE = "log"

# Dimensionless-figure appearance toggles (apply to fig1-fig4).
#   LABELING : "old" -> per-panel "Statistic" box + bottom "Trap" legend;
#              "new" -> single combined Trap x Statistic block. Both box-less.
#   TEXTURES : "yes" -> draw the BE/FD region stipple (dots/triangles) on the
#              compressibility & heat-capacity figures; "no" -> plain curves.
#              (No effect on the energies and N-vs-T figures, which have no
#              regions.)
#   GRID     : True -> background grid behind the curves; False -> no grid.
#              The y=1 / x=1 reference lines are drawn regardless.
LABELING = "old"     # "old" | "new"
TEXTURES = "no"      # "yes" | "no"
GRID     = False     # True  | False

# Overview / Cp-Cv knobs (these were referenced but never set in the notebook).
YLIM_PCT  = 99.0
TRIM_TAIL = 0
STRIDE    = 1

# Per-figure DPI (matches the notebook's settings).
DPI_ENERGIES = 500
DPI_DEFAULT  = 500

# Comparison figure (fig5): statistics (one panel each) and axis scales.
CUT_COMPARISON_STATS  = ("mb", "bosons", "fermions")
CUT_COMPARISON_XSCALE = "log"
CUT_COMPARISON_YSCALE = "linear"

#: The archived v0.1.0 figures, resolved next to this script.  Only schema-1
#: sessions may be written here (reproduce_figures.py).
_ARCHIVED_FIG_DIR = Path(__file__).resolve().parent / "figures"


# =============================================================================
def _has_source_runs(session: Path) -> bool:
    """True if `session` contains at least one source run JSON.

    Source runs exclude the post-processed ``*_thermo.json`` and the
    normalized ``*_norm.json`` siblings.
    """
    return any(
        not p.stem.endswith("_norm")
        for p in list_runs(session, include_thermo=False)
    )


def _select_session(sessions: list[Path], override: "Path | None" = None) -> Path:
    """Resolve the session to plot.

    Precedence (highest first):
      1. `override` argument  (run_pipeline hand-off, or the --session CLI flag)
      2. SESSION_DIR config    (explicit path)
      3. SESSION_INDEX config  (index into the sorted session list)
      4. newest session that actually contains source runs
    """
    explicit = override if override is not None else SESSION_DIR
    if explicit is not None:
        sess = Path(explicit)
        if not sess.is_dir():
            raise SystemExit(f"Requested session is not a directory: {sess.resolve()}")
        return sess
    if SESSION_INDEX is not None:
        return sessions[SESSION_INDEX]
    # auto: newest-first, first session that actually has source runs
    for s in reversed(sessions):
        if _has_source_runs(s):
            return s
    raise SystemExit(
        f"None of the {len(sessions)} session(s) under {RUNS_DIR.resolve()} "
        "contain source run files (all empty?). Set SESSION_INDEX explicitly."
    )


def _session_model(session: Path) -> str:
    """Classify a session from its source runs: "legacy", "energy" or "momentum".

    "legacy"   : any run is schema 1 (or pre-versioned) -- the v0.1.0 record.
    "energy"   : every run is schema 2 with cut_model "energy".
    "momentum" : every run is schema 2 with cut_model "momentum" (v0.1.0 cut,
                 v0.2.0 numerics and trap conventions).
    Raises SystemExit on a session that mixes cut models or schemas.
    """
    runs = [p for p in list_runs(session, include_thermo=False)
            if not p.stem.endswith("_norm")]
    if not runs:
        raise SystemExit(f"No source run files in {session}.")
    schemas, models = set(), set()
    for p in runs:
        payload = load_run(p)
        schemas.add((payload.get("metadata") or {}).get("schema_version"))
        models.add(run_cut_model(payload))
    legacy = {s for s in schemas if s is None or s == 1}
    if legacy:
        if legacy != schemas:
            raise SystemExit(
                f"{session} mixes schema-1 and schema-{sorted(schemas - legacy)} "
                f"runs; cannot route its figures.")
        return "legacy"
    if len(models) != 1:
        raise SystemExit(
            f"{session} mixes cut models {sorted(models)}; cannot route its figures.")
    return models.pop()


def _route_fig_dir(model: str, override: "Path | None") -> Path:
    """Output folder of the four figures for a session of kind `model`.

    Reads FIG_DIR / FIG_DIR_V2 at call time (reproduce_figures.py and the
    in-session checks repoint them).  A non-legacy session is never written
    into the archived figures/ folder, override or not.
    """
    if override is not None:
        fig_dir = Path(override)
    elif model == "legacy":
        fig_dir = Path(FIG_DIR)
    elif model == "energy":
        fig_dir = Path(FIG_DIR_V2)
    else:                                   # "momentum", v0.2.0 numerics
        fig_dir = Path(FIG_DIR_V2) / "momentum"
    if model != "legacy" and fig_dir.resolve() == _ARCHIVED_FIG_DIR.resolve():
        raise SystemExit(
            f"Refusing to write a {model}-cut v0.2.0 session into the archived "
            f"v0.1.0 figures ({_ARCHIVED_FIG_DIR}).")
    return fig_dir


def _resolve_exclusions(exclude_traps, session_keys) -> frozenset:
    """Normalize the exclusion list; warn on names that are not trap stems.

    A name is known if it is a trap of the plotting palette (TRAP_COLORS) or
    a trap found in the session.  Unknown names are reported and ignored
    (no failure).
    """
    names = frozenset(str(n).lower() for n in (exclude_traps or ()))
    known = set(TRAP_COLORS) | set(session_keys)
    for n in sorted(names - known):
        print(f"WARNING: EXCLUDE_TRAPS entry {n!r} is not a known trap name "
              f"(known: {', '.join(sorted(known))}); ignored.")
    return names


def _filter_traps(traps: list, exclude: frozenset) -> list:
    """`traps` without the entries whose key is in `exclude` (order kept)."""
    return [t for t in traps if t["key"] not in exclude]


def main(session_override: "Path | None" = None,
         fig_dir_override: "Path | None" = None,
         compare_override: "Path | None" = None,
         exclude_traps: "tuple | list | None" = None) -> dict:
    """Normalize a session and write its figures.

    Parameters
    ----------
    session_override : Path, optional
        Session to plot (else SESSION_DIR / SESSION_INDEX / newest).
    fig_dir_override : Path, optional
        Output folder, bypassing the routing (see the module docstring).
    compare_override : Path, optional
        Momentum-cut session for fig5 (else SESSION_DIR_COMPARE).
    exclude_traps : sequence of str, optional
        Trap stems hidden from every figure (else EXCLUDE_TRAPS; ``()``
        plots all traps).  Figures only; the data is not changed.

    Returns
    -------
    dict
        ``{"session", "model", "fig_dir", "saved": [paths], "failed":
        [(name, error)], "plotted": [keys], "excluded": [keys]}`` --
        figures are drawn continue-on-failure.
    """
    # --- 1. Locate the session -------------------------------------------
    sessions = list_sessions(RUNS_DIR)
    have_explicit = (session_override is not None) or (SESSION_DIR is not None)
    if not sessions and not have_explicit:
        raise SystemExit(f"No sessions under {RUNS_DIR.resolve()}; set RUNS_DIR.")
    session = _select_session(sessions, override=session_override)
    print(f"Selected session: {session}")

    model = _session_model(session)
    fig_dir = _route_fig_dir(model, fig_dir_override)
    fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"Session model   : {model}"
          + ("  (v0.1.0 record)" if model == "legacy" else "  (v0.2.0)"))
    print(f"Figures folder  : {fig_dir}")

    source_runs = [p for p in list_runs(session, include_thermo=False)
                   if not p.stem.endswith("_norm")]
    print(f"\nSource run files ({len(source_runs)}):")
    for p in source_runs:
        thermo = p.with_name(p.stem + "_thermo.json")
        tag = "  + thermo" if thermo.exists() else "  (no thermo)"
        print(f"  {p.name}{tag}")

    # --- 2. Generate the normalized data ---------------------------------
    norm_files = normalize_session(session, verbose=True)
    print(f"\nWrote {len(norm_files)} normalized files")

    # --- 3. Sanity check (first norm file should start at 1.0) ------------
    if norm_files:
        res = load_normalized(sorted(norm_files)[0])["results"]
        print("available series:",
              ", ".join(k for k in res if res[k] is not None))
        print("first value (should be 1.0 where defined):")
        for k in ("T", "N", "Omega", "kappa_T", "B_P",
                  "Omega_over_N", "S_over_N", "CV_over_N", "CP_minus_CV_over_N"):
            v = res.get(k)
            if v:
                print(f"  {k:>20}: {v[0]}")

    # --- 4. Build the trap structure -------------------------------------
    traps = build_normalized_traps(session)
    if not traps:
        raise SystemExit("No normalized traps found; nothing to plot.")
    print("\nTraps:")
    for t in traps:
        stats = [s for s in ("mb", "bosons", "fermions") if s in t]
        print(f"  {t['name']:<14} (key={t['key']}): {', '.join(stats)}")

    # --- 4b. Trap selection (figures only; the data keeps every trap) ------
    # The single seam: every figure below draws from `traps` (fig1-fig4) or
    # from the fig5 lists filtered with the same set.
    exclude = _resolve_exclusions(
        EXCLUDE_TRAPS if exclude_traps is None else exclude_traps,
        [t["key"] for t in traps])
    excluded = [t["key"] for t in traps if t["key"] in exclude]
    traps = _filter_traps(traps, exclude)
    plotted = [t["key"] for t in traps]
    absent = sorted(n for n in exclude & set(TRAP_COLORS) if n not in excluded)
    print(f"\nPlotted traps   : {', '.join(plotted) or 'none'}")
    print(f"Excluded traps  : {', '.join(excluded) or 'none'}"
          + (f"  (not in session: {', '.join(absent)})" if absent else ""))
    if not traps:
        raise SystemExit("Every trap of the session is excluded; nothing to plot.")

    # --- 5. Figures ------------------------------------------------------
    saved: list[Path] = []
    failed: list[tuple[str, str]] = []

    def save(build, name, dpi=DPI_DEFAULT, out_dir=None):
        """Build and save one figure; record a failure and carry on."""
        path = (fig_dir if out_dir is None else out_dir) / name
        try:
            fig = build()
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        except Exception as exc:
            plt.close("all")
            failed.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
            return
        saved.append(path)
        print(f"  saved {path}")

    print("\nRendering figures:")

    use_regions = TEXTURES.lower() == "yes"

    save(lambda: plot_energies_per_particle(
             traps, xscale=XSCALE, yscale=YSCALE, labeling=LABELING, grid=GRID,
             cut_mb_at_sign_change=True, cut_buffer=2),
         "fig1_energies_per_particle.png", dpi=DPI_ENERGIES)

    # fig2 / fig3: TEXTURES picks the region-shaded variant vs the plain one.
    if use_regions:
        save(lambda: plot_compressibility_regions(
                 traps, xscale=XSCALE, yscale=YSCALE, labeling=LABELING, grid=GRID),
             "fig2_compressibility.png")
        save(lambda: plot_heat_capacities_regions(
                 traps, xscale=XSCALE, yscale=YSCALE, labeling=LABELING, grid=GRID),
             "fig3_heat_capacities.png")
    else:
        save(lambda: plot_compressibility(
                 traps, xscale=XSCALE, yscale=YSCALE, divide_be_fd=True,
                 labeling=LABELING, grid=GRID),
             "fig2_compressibility.png")
        save(lambda: plot_heat_capacities(
                 traps, xscale=XSCALE, yscale=YSCALE, labeling=LABELING, grid=GRID),
             "fig3_heat_capacities.png")

    save(lambda: plot_n_vs_t(traps, xscale=XSCALE, yscale="linear",
                             labeling=LABELING, grid=GRID),
         "fig4_N_vs_T.png")

    # --- 6. Momentum-vs-energy comparison (fig5) --------------------------
    compare = compare_override if compare_override is not None else SESSION_DIR_COMPARE
    if compare is not None and not MAKE_CUT_COMPARISON:
        print(f"\nComparison session given ({compare}) but MAKE_CUT_COMPARISON "
              f"is False; fig5 skipped.")
    elif compare is not None and model == "legacy":
        print("\nComparison figure skipped: the session is the v0.1.0 record "
              "(schema 1); fig5 compares two v0.2.0 sessions.")
    elif compare is not None:
        cmp_dir = Path(fig_dir_override) if fig_dir_override is not None \
            else Path(FIG_DIR_V2)
        if cmp_dir.resolve() == _ARCHIVED_FIG_DIR.resolve():
            raise SystemExit(f"Refusing to write fig5 into {_ARCHIVED_FIG_DIR}.")
        cmp_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nComparison figure: energy {session}  vs  momentum {compare}")
        try:
            both = load_cut_comparison(session, Path(compare), verbose=True)
        except Exception as exc:
            failed.append(("fig5_cut_comparison.png", f"{type(exc).__name__}: {exc}"))
            print(f"  [FAIL] fig5_cut_comparison.png: {type(exc).__name__}: {exc}")
        else:
            both = {m: _filter_traps(ts, exclude) for m, ts in both.items()}
            common = sorted({t["key"] for t in both["energy"]}
                            & {t["key"] for t in both["momentum"]})
            print(f"  traps in both sessions: {', '.join(common) or 'none'}")
            save(lambda: plot_cut_comparison(
                     both["energy"], both["momentum"],
                     stats=CUT_COMPARISON_STATS,
                     xscale=CUT_COMPARISON_XSCALE, yscale=CUT_COMPARISON_YSCALE,
                     labeling=LABELING, grid=GRID),
                 "fig5_cut_comparison.png", out_dir=cmp_dir)

    # --- Summary ------------------------------------------------------------
    print(f"\n{len(saved)} figure(s) written, {len(failed)} failed.")
    for name, err in failed:
        print(f"  [FAIL] {name}: {err}")
    print(f"Done. Figures in {fig_dir.resolve()}")
    return {"session": session, "model": model, "fig_dir": fig_dir,
            "saved": saved, "failed": failed,
            "plotted": plotted, "excluded": excluded}


def _parse_args():
    import argparse
    p = argparse.ArgumentParser(
        description="Generate the dimensionless (self-normalized) figures from a session."
    )
    p.add_argument(
        "--session", type=Path, default=None,
        help="Explicit session directory to plot. Overrides SESSION_DIR / "
             "SESSION_INDEX. When omitted, falls back to the CONFIG block.",
    )
    p.add_argument(
        "--fig-dir", type=Path, default=None,
        help="Output folder, bypassing the routing (never figures/ for a "
             "v0.2.0 session).",
    )
    p.add_argument(
        "--compare", type=Path, default=None,
        help="Momentum-cut session for the comparison figure (fig5). "
             "Overrides SESSION_DIR_COMPARE.",
    )
    return p.parse_args()


if __name__ == "__main__":
    _args = _parse_args()
    main(session_override=_args.session, fig_dir_override=_args.fig_dir,
         compare_override=_args.compare)