#!/usr/bin/env python3
"""Regression guard: re-run the archived v0.1.0 dataset with the legacy settings.

For each of the 15 run files in ``data/paper_run/`` (5 traps x bosons /
fermions / mb) this script

  * rebuilds the trap from ``metadata["trap"]`` with
    ``evap_cool.legacy.legacy_trap_from_metadata``;
  * MB: re-runs the full schedule from ``parameters`` (``dQ_mb`` /
    ``n_steps_mb`` when present) with ``run_mb_evaporation`` and compares N
    and T elementwise;
  * BE / FD: re-runs the first ``N_QUANTUM_STEPS`` steps of the coarse pass
    from the saved initial state (``mu0``, ``E0``, ``Omega0``; Q schedule from
    ``Q0``, ``dQ``) at ``DPS`` and compares N, T, Mu, E, Omega elementwise;
  * if ``CHECK_THERMO``: recomputes the thermodynamics of the compared rows
    with the post_processing functions and compares them with the
    ``*_thermo.json`` values.  The thermo inputs are the SAVED rows of the run
    file, so a thermo deviation is never a propagated trajectory deviation.

Every v0.1.0 setting (trap keywords: momentum cut, spherical quadrupole,
literal mixed-trap V_g; loop keywords and step settings; the MB free-energy
convention; precisions of the MB loop and of the post-processing) is taken
from ``evap_cool.legacy``.  Nothing is
written to disk.

One line per file with the maximum relative deviation per key (and, when it
is non-zero, the same deviation in units in the last place, ulp), then an
overall verdict:

  PASS            every deviation exactly 0.0;
  PASS (<= k ulp) some deviation is non-zero but none exceeds ULP_TOLERANCE;
                  the offending files are listed;
  FAIL            some deviation exceeds ULP_TOLERANCE (or a file errored).

ULP_TOLERANCE exists because the archive was generated on macOS and some
platform math routines differ by 1 ulp elsewhere: on Windows, scipy's
``erf(0.92964...)`` is one ulp below the correctly rounded value used for the
last row of quadrupole_mb.json.  Set ULP_TOLERANCE = 0 for the strict check.
Failures do not stop the run; the exit code is 1 on FAIL.

    python check_legacy_v010.py
"""

from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parent
try:
    import evap_cool  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(ROOT))
    import evap_cool  # noqa: F401

from evap_cool import (
    build_cutoff_schedule,
    compute_mb_run_thermodynamics,
    compute_run_thermodynamics,
    create_mb_result_dict,
    create_result_dict,
    initialize_mb_state,
    initialize_quantum_state,
    load_run,
    run_mb_evaporation,
    run_quantum_evaporation,
)
from evap_cool import legacy

# =============================================================================
# CONFIG
# =============================================================================
CANON_DIR = Path("data/paper_run")   # relative paths resolve against this script's folder
N_QUANTUM_STEPS = 400        # steps re-run for each BE/FD file
DPS = 20                     # mpmath precision of the v0.1.0 coarse pass
TRAPS = None                 # None -> all five stems
CHECK_THERMO = True          # also recompute *_thermo.json rows
ULP_TOLERANCE = 1            # max ulp distance accepted as PASS; 0 -> strict bit-identity

ALL_STEMS = ("box", "box2d_osc1d", "osc2d_box1d", "oscillator", "quadrupole")
STATISTICS = ("bosons", "fermions", "mb")
QUANTUM_KEYS = ("N", "T", "Mu", "E", "Omega")
MB_KEYS = ("N", "T")


# =============================================================================
# Comparison helpers
# =============================================================================
_EXACT = (0.0, 0.0)
_MISMATCH = (math.inf, math.inf)


def _dev(a, b) -> tuple[float, float]:
    """(relative deviation, ulp distance) of `a` from the reference `b`.

    The relative deviation is |a - b| / |b| (absolute if b == 0); the ulp
    distance is |a - b| / ulp(b).  None/NaN aware: both missing -> exact,
    one missing -> infinite.
    """
    if a is None and b is None:
        return _EXACT
    if a is None or b is None:
        return _MISMATCH
    a, b = float(a), float(b)
    if math.isnan(a) and math.isnan(b):
        return _EXACT
    if math.isnan(a) or math.isnan(b):
        return _MISMATCH
    if a == b:
        return _EXACT
    diff = abs(a - b)
    rel = diff / abs(b) if b != 0 else diff
    return rel, diff / math.ulp(b)


def _max_dev(new: list, ref: list) -> tuple[float, float]:
    """Max elementwise (relative deviation, ulp distance); length mismatch -> inf."""
    if len(new) != len(ref):
        return _MISMATCH
    devs = [_dev(a, b) for a, b in zip(new, ref)]
    return (max((d[0] for d in devs), default=0.0),
            max((d[1] for d in devs), default=0.0))


def _fmt(devs: dict) -> str:
    parts = []
    for k, (rel, ulps) in devs.items():
        if rel == 0.0 and ulps == 0.0:
            parts.append(f"{k} 0.0")
        elif math.isinf(ulps):
            parts.append(f"{k} {rel:.1e}")
        else:
            parts.append(f"{k} {rel:.1e} ({ulps:.0f} ulp)")
    return "  ".join(parts)


def _verdict(devs: dict) -> str:
    """'exact', 'within' (<= ULP_TOLERANCE ulp) or 'fail'."""
    worst = max((ulps for _, ulps in devs.values()), default=0.0)
    if worst == 0.0:
        return "exact"
    return "within" if worst <= ULP_TOLERANCE else "fail"


_TAG = {"exact": "ok", "within": "ulp", "fail": "FAIL"}


class _dps:
    """Context manager setting mp.mp.dps, restoring it on exit."""

    def __init__(self, dps: int):
        self.dps = dps

    def __enter__(self):
        self.saved = mp.mp.dps
        mp.mp.dps = self.dps

    def __exit__(self, *exc):
        mp.mp.dps = self.saved


# =============================================================================
# Per-file checks
# =============================================================================
def check_mb(payload: dict, trap) -> tuple[dict, int]:
    """Re-run the full MB schedule; return ({key: max dev}, rows compared)."""
    p = payload["parameters"]
    saved = payload["results"]
    n_steps = p.get("n_steps_mb", p["n_steps"])
    dq = p.get("dQ_mb", p["dQ"])

    res = create_mb_result_dict()
    res["Q"] = build_cutoff_schedule(p["Q0"], dq, n_steps)
    initialize_mb_state(res, p["N0"], p["T0"])
    with _dps(legacy.LEGACY_MB_DPS):
        run_mb_evaporation(res, trap, p["N0"], n_steps=n_steps, verbose=False,
                           **legacy.LEGACY_MB_STEP_KWARGS)

    devs = {k: _max_dev([float(x) for x in res[k]], saved[k]) for k in MB_KEYS}
    return devs, len(saved["N"])


def check_quantum(payload: dict, trap) -> tuple[dict, int]:
    """Re-run the first coarse steps; return ({key: max dev}, rows compared)."""
    p = payload["parameters"]
    saved = payload["results"]
    sign = p["sign"]

    # Rows 0..seed_index of a zoomed file come from the coarse pass.
    zoom = payload["metadata"].get("zoom")
    n_coarse = zoom["seed_index"] if zoom else len(saved["N"]) - 1
    n_steps = min(N_QUANTUM_STEPS, n_coarse)

    res = create_result_dict()
    res["Q"] = build_cutoff_schedule(p["Q0"], p["dQ"], n_steps)
    initialize_quantum_state(res, p["N0"], p["T0"], p["mu0"], p["E0"], p["Omega0"])
    with _dps(DPS):
        outcome = run_quantum_evaporation(
            res, trap, p["N0"], n_steps=n_steps, sign=sign,
            alpha_floor=p["alpha_floor_coarse"], verbose=False,
            settings=legacy.LEGACY_STEP_SETTINGS,
            **legacy.LEGACY_QUANTUM_STEP_KWARGS,
        )

    rows = n_steps + 1
    devs = {k: _max_dev([float(x) for x in res[k]], saved[k][:rows])
            for k in QUANTUM_KEYS}
    if outcome.halted_early:
        devs["halt"] = _MISMATCH
    return devs, rows


def check_thermo(payload: dict, thermo_payload: dict, trap, rows: int) -> dict:
    """Recompute thermo for the first `rows` saved rows; return {key: max dev}.

    Only the keys stored in the archived ``*_thermo.json`` (the v0.1.0
    thermo keys) are compared; keys added later (the per-step diagnostics
    D, S_cut, dS, nu, gamma, eps_ev) have no v0.1.0 reference.  An archived
    key that the recomputation no longer produces counts as a mismatch.
    """
    saved = payload["results"]
    ref = thermo_payload["results"]
    is_mb = payload["parameters"]["sign"] == 0
    in_keys = MB_KEYS if is_mb else ("N", "T", "Mu", "E")
    sub = {"results": {k: saved[k][:rows] for k in in_keys}}

    with _dps(legacy.LEGACY_THERMO_DPS):
        if is_mb:
            out = compute_mb_run_thermodynamics(sub, trap, **legacy.LEGACY_MB_THERMO_KWARGS)
        else:
            out = compute_run_thermodynamics(sub, trap, payload["parameters"]["sign"],
                                             **legacy.LEGACY_THERMO_KWARGS)
    return {k: (_max_dev(out[k], ref[k][:rows]) if k in out else _MISMATCH)
            for k in ref}


# =============================================================================
def main() -> int:
    canon = CANON_DIR if CANON_DIR.is_absolute() else ROOT / CANON_DIR
    stems = ALL_STEMS if TRAPS is None else tuple(TRAPS)
    print(f"Canonical dataset : {canon}")
    print(f"Quantum steps     : {N_QUANTUM_STEPS} at dps {DPS};  MB dps "
          f"{legacy.LEGACY_MB_DPS};  thermo dps {legacy.LEGACY_THERMO_DPS};  "
          f"thermo check {CHECK_THERMO}")
    print(f"Legacy trap kwargs: {legacy.LEGACY_TRAP_KWARGS}")
    print(f"MB F convention   : {legacy.LEGACY_MB_F_CONVENTION}")
    print(f"ULP tolerance     : {ULP_TOLERANCE}"
          f"{'  (strict bit-identity)' if ULP_TOLERANCE == 0 else ''}\n")

    t_start = time.perf_counter()
    failures: list[str] = []
    within: list[str] = []          # non-zero but <= ULP_TOLERANCE

    def _record(name: str, devs: dict, rows: int, t0: float) -> None:
        verdict = _verdict(devs)
        if verdict == "fail":
            failures.append(name)
        elif verdict == "within":
            within.append(name)
        print(f"  [{_TAG[verdict]:>4}] {name:<32} rows={rows:<6} "
              f"{_fmt(devs)}   ({time.perf_counter() - t0:.1f} s)")

    for stem in stems:
        for stat in STATISTICS:
            fname = f"{stem}_{stat}.json"
            t0 = time.perf_counter()
            try:
                payload = load_run(canon / fname)
                trap = legacy.legacy_trap_from_metadata(payload["metadata"]["trap"])
                if stat == "mb":
                    devs, rows = check_mb(payload, trap)
                else:
                    devs, rows = check_quantum(payload, trap)
            except Exception as exc:                       # keep going
                print(f"  [ERROR] {fname:<28} {type(exc).__name__}: {exc}")
                traceback.print_exc()
                failures.append(fname)
                continue
            _record(fname, devs, rows, t0)

            if not CHECK_THERMO:
                continue
            tname = f"{stem}_{stat}_thermo.json"
            t0 = time.perf_counter()
            try:
                with open(canon / tname) as f:
                    thermo_payload = json.load(f)
                tdevs = check_thermo(payload, thermo_payload, trap, rows)
            except Exception as exc:
                print(f"  [ERROR] {tname:<28} {type(exc).__name__}: {exc}")
                traceback.print_exc()
                failures.append(tname)
                continue
            _record(tname, tdevs, rows, t0)

    elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 68)
    if within:
        print(f"Non-zero but <= {ULP_TOLERANCE} ulp: {', '.join(within)}")
    if failures:
        print(f"FAIL  ({len(failures)} file(s): {', '.join(failures)})   "
              f"runtime {elapsed:.1f} s")
        return 1
    if within:
        print(f"PASS (<= {ULP_TOLERANCE} ulp)  ({len(within)} file(s) not bit-identical)   "
              f"runtime {elapsed:.1f} s")
    else:
        print(f"PASS  (all deviations exactly 0.0)   runtime {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
