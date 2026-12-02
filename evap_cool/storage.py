"""Persistence for evaporation simulation results.

Writes a JSON file per run containing three top-level sections:
  - `parameters`: physical inputs (initial state, Q schedule, NR perturbations)
  - `metadata`:   bookkeeping (timestamp, trap descriptor, schema version,
                  outcome)
  - `results`:    the time-series arrays produced by the simulation loop

Session organization
--------------------
To avoid overwriting earlier runs, scripts should call `make_session_dir()`
once at startup and save all their runs into the returned folder. The
on-disk layout is:

    runs/
      2026-05-06/
        14h32m17s/
          box_bosons.json
          box_bosons_thermo.json
          quadrupole_bosons.json
          ...
        16h08m44s/
          ...

Each script invocation gets a fresh timestamped folder, so re-running a
script never clobbers earlier results. Runs from one script execution
share a folder, which makes it easy to compare across traps in a single
session.

mpmath `mpf` values are cast to `float` on write. This is lossy at the
precision used in the polylog inner loop, but the saved time series is
for plotting and downstream analysis, not for resuming computation;
callers who need bit-exact reproducibility should rerun from `parameters`.

Schema versions
---------------
* Schema 1 (v0.1.0 and the pre-release energy-cut sessions of Sept. 2026;
  the archived dataset ``data/paper_run/``).  `metadata.trap` from
  `Trap.describe()`; no package version; the truncation model is recorded
  only by the later schema-1 writers.
* Schema 2 (v0.2.0).  Every file is self-describing: `metadata` adds
  `package_version` (from ``evap_cool/_version.py``), and stage 1 writes
  `parameters.cut_model` and `parameters.step_settings`
  (`StepSettings.to_metadata()` for the quantum runs, None for MB runs,
  which have no rethermalization solve).  `results` may contain None
  entries (e.g. `Omega_cut[0]`, the initial state, which no cut produced).

`load_run` reads both.  `run_model_summary` condenses what a file says
about the model that produced it (schema, package version, cut model,
step settings, trap and trap conventions).

The truncation model of a run ("momentum" or "energy") is recorded twice:
in `metadata.trap.cut_model` (from `Trap.describe()`) and, for runs written
by stage 1, in `parameters.cut_model`.  Schema-1 runs saved before the
cut-model switch carry neither; `run_cut_model` reads them as "momentum",
the only truncation v0.1.0 had.  A schema-2 run without either field is
malformed and `run_cut_model` raises.

This module knows nothing about traps directly: it consumes whatever
`Trap.describe()` returns. That keeps storage decoupled from the
trap-class hierarchy — adding a new trap type doesn't require touching
storage code.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

from ._version import __version__ as _PACKAGE_VERSION
from .evaporation import RunOutcome
from .thermodynamics.base import Trap


#: Schema written by `save_run`.
SCHEMA_VERSION = 2

#: Schemas `load_run` accepts: 1 (v0.1.0, data/paper_run) and 2 (v0.2.0).
SUPPORTED_SCHEMA_VERSIONS = (1, 2)

# Trap.describe() fields shared by every trap (Trap.describe in base.py);
# everything else a trap records is a trap convention / parameter.
_GENERIC_TRAP_KEYS = ("name", "s", "kB", "trap_class", "cut_model")


# Date / time formats for session folders. Chosen for:
#  - lexicographic sortability (zero-padded);
#  - cross-platform safety (no colons, which Windows rejects in filenames);
#  - human readability.
_DATE_FMT = "%Y-%m-%d"
_TIME_FMT = "%Hh%Mm%Ss"

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}h\d{2}m\d{2}s")


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------
def _to_float(x: Any) -> Optional[float]:
    """Best-effort cast to a JSON-serializable float.

    mpmath mpf, numpy scalars, and python numerics all survive float().
    Anything that can't be cast becomes None — preserves list lengths so
    plotting code can index into time-series arrays consistently.
    """
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _serialize_results(results: dict) -> dict:
    """Convert a results dict (possibly containing mpf values) for JSON.

    List entries are cast with `_to_float`; None entries (e.g.
    `Omega_cut[0]`: the initial state was not produced by a cut) are kept
    as None, i.e. JSON null, so every list stays aligned with `N`.
    """
    out = {}
    for key, vals in results.items():
        if isinstance(vals, list):
            out[key] = [None if v is None else _to_float(v) for v in vals]
        else:
            out[key] = vals
    return out


def _extract_last_state(results: dict) -> dict:
    """Return the last committed thermodynamic state from a results dict.

    Produces a flat dict with `N_last`, `T_last`, `Mu_last`, `E_last`
    (a subset of which is present, depending on what the run recorded).
    A Maxwell-Boltzmann run, which has no `Mu` or `E`, yields just
    `N_last` and `T_last`.  An empty results dict yields an empty dict.

    Values are best-effort cast to float; entries whose final element
    cannot be cast are dropped, matching `_to_float`'s contract.
    """
    state: dict[str, float] = {}
    pairs = (("N", "N_last"), ("T", "T_last"),
             ("Mu", "Mu_last"), ("E", "E_last"))
    for src_key, out_key in pairs:
        seq = results.get(src_key)
        if isinstance(seq, list) and seq:
            val = _to_float(seq[-1])
            if val is not None:
                state[out_key] = val
    return state


# ---------------------------------------------------------------------------
# Session directories and filename helpers
# ---------------------------------------------------------------------------
def make_session_dir(
    base: Union[str, Path] = "runs",
    when: Optional[datetime] = None,
    label: Optional[str] = None,
) -> Path:
    """Create and return a timestamped session directory.

    Layout:
        <base>/<YYYY-MM-DD>/<HHhMMmSSs>[_<label>]/

    Each script invocation should call this once at startup; all
    `save_run` calls within that script then write to the returned
    directory, so different invocations never overwrite each other.

    Parameters
    ----------
    base : str or Path
        Root directory under which session folders are created.
        Default `"runs"`. Created if missing.
    when : datetime, optional
        Timestamp to use. Defaults to `datetime.now()`. Provided for
        reproducible tests.
    label : str, optional
        Suffix appended to the time component, e.g.
        `"14h32m17s_validation"`. Useful for annotating the purpose of
        a session or disambiguating multiple parallel runs.

    Returns
    -------
    Path
        The created session directory, ready to receive run files.

    Notes
    -----
    On collision (e.g. two scripts launched in the same second), an
    incrementing `_N` suffix is appended so directories are never
    silently shared.
    """
    when = when or datetime.now()
    date_part = when.strftime(_DATE_FMT)
    time_part = when.strftime(_TIME_FMT)
    if label:
        time_part = f"{time_part}_{label}"

    base = Path(base)
    candidate = base / date_part / time_part
    n = 1
    while candidate.exists():
        candidate = base / date_part / f"{time_part}_{n}"
        n += 1
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def make_run_filename(
    trap: Optional[Trap] = None,
    sign: Optional[int] = None,
    *,
    name: Optional[str] = None,
) -> str:
    """Build a conventional run filename.

    By default constructs `<trap_name>_<statistics>.json`, e.g.
    `box_bosons.json`, `quadrupole_fermions.json`. Pass `name` to
    override entirely (e.g. for ad-hoc labels like
    `"box_bosons_highres"`).

    Parameters
    ----------
    trap : Trap, optional
        Trap whose `name` attribute is used. Required if `name` is None.
    sign : int, optional
        +1 -> "bosons", -1 -> "fermions". Required if `name` is None.
    name : str, optional
        Custom filename stem (without extension). If provided, `trap`
        and `sign` are ignored.

    Returns
    -------
    str
        Filename including the `.json` extension.
    """
    if name:
        return f"{name}.json"
    if trap is None or sign is None:
        raise ValueError("Provide either `name`, or both `trap` and `sign`.")
    stat = {+1: "bosons", -1: "fermions"}.get(sign)
    if stat is None:
        raise ValueError(f"sign must be +1 or -1, got {sign}")
    return f"{trap.name}_{stat}.json"


# ---------------------------------------------------------------------------
# Public API: save / load
# ---------------------------------------------------------------------------
def save_run(
    results: dict,
    path: Union[str, Path],
    *,
    trap: Optional[Trap] = None,
    parameters: Optional[dict] = None,
    outcome: Optional[RunOutcome] = None,
    extra_metadata: Optional[dict] = None,
) -> Path:
    """Serialize an evaporation run to JSON.

    Safe to call on partial results (after early halt) — only what's
    present in `results` is written.

    Typical usage with session directories:

        session = make_session_dir()
        save_run(results_b, session / "box_bosons.json",
                 trap=trap, parameters={...}, outcome=outcome)
        save_run(results_f, session / "box_fermions.json",
                 trap=trap, parameters={...}, outcome=outcome)

    Parameters
    ----------
    results : dict
        Evaporation results dict (from `create_result_dict` /
        `create_mb_result_dict`, populated by a run).
    path : str or Path
        Output file path. Parent directory is created if missing.
    trap : Trap, optional
        If provided, `trap.describe()` is recorded under
        `metadata.trap` so the run can later be matched to the trap
        configuration that produced it.
    parameters : dict, optional
        Physical parameters of the run (N0, T0, mu0, E0, dT, dmu,
        Q-schedule parameters, statistics sign, etc.). Keep this small
        and structured — these are the inputs needed to reproduce.
    outcome : RunOutcome, optional
        Run-completion summary from `run_quantum_evaporation`. Recorded
        in metadata for diagnostic purposes.
    extra_metadata : dict, optional
        Free-form extra metadata (notes, git SHA, environment info).

    Notes
    -----
    The file is written with schema `SCHEMA_VERSION` (2) and records the
    package version as `metadata.package_version`.  Pass the truncation
    model and the step settings in `parameters` (`cut_model`,
    `step_settings`, as stage 1 does) so the run is self-describing; the
    trap's cut model is recorded in any case through `metadata.trap`.

    A snapshot of the final committed thermodynamic state is added to
    `metadata` automatically.  For quantum runs this populates
    `N_last`, `T_last`, `Mu_last`, `E_last`; Maxwell-Boltzmann runs
    populate only `N_last` and `T_last` (those are the only keys their
    results dicts carry).  The values are taken from the last element
    of each list, so they reflect the last *committed* step even when
    the run halted early.

    Returns
    -------
    Path
        The path that was written, for convenience in chaining.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "package_version": _PACKAGE_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    if trap is not None:
        metadata["trap"] = trap.describe()
    if outcome is not None:
        metadata["outcome"] = {
            "n_completed": outcome.n_completed,
            "n_steps_requested": outcome.n_steps_requested,
            "halted_early": outcome.halted_early,
            "halt_reason": outcome.halt_reason,
        }
    # Last committed thermodynamic state — N_last, T_last, Mu_last, E_last.
    # Only the subset that the run actually recorded is emitted (so MB
    # runs get just N_last and T_last).  These survive an early halt
    # because they always pick up the final element of each list.
    metadata.update(_extract_last_state(results))
    if extra_metadata:
        metadata.update(extra_metadata)

    payload = {
        "parameters": parameters or {},
        "metadata": metadata,
        "results": _serialize_results(results),
    }

    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

    return path


def load_run(path: Union[str, Path]) -> dict:
    """Load a run saved by `save_run`.

    Returns
    -------
    dict
        The full payload with keys `parameters`, `metadata`, `results`.
        The schema version is checked against `SUPPORTED_SCHEMA_VERSIONS`
        (1: v0.1.0 / data/paper_run, 2: v0.2.0); unknown versions raise
        rather than silently misinterpret.  The payload is returned as
        stored: schema-1 files are not upgraded.
    """
    path = Path(path)
    with open(path) as f:
        payload = json.load(f)

    schema = payload.get("metadata", {}).get("schema_version")
    if schema is None:
        # Pre-versioned files from early development. Tolerate but warn.
        import warnings
        warnings.warn(
            f"{path}: no schema_version in metadata; treating as legacy. "
            f"Re-save to upgrade.",
            stacklevel=2,
        )
    elif schema not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"{path}: schema_version {schema} not supported by this "
            f"version of evap_cool (expected one of "
            f"{SUPPORTED_SCHEMA_VERSIONS}). "
            f"Either downgrade evap_cool or migrate the file."
        )

    return payload


def _schema_of(payload: dict) -> Optional[int]:
    """`metadata.schema_version` of a payload (None for pre-versioned files)."""
    return (payload.get("metadata") or {}).get("schema_version")


def run_cut_model(payload: dict) -> str:
    """Return the truncation model a saved run was produced with.

    Looks at `parameters["cut_model"]` first, then at
    `metadata["trap"]["cut_model"]` (from `Trap.describe()`).  Schema-1 (and
    pre-versioned) runs saved before the cut-model switch carry neither and
    are read as "momentum", the only truncation v0.1.0 had.

    Parameters
    ----------
    payload : dict
        A payload as returned by `load_run`.

    Returns
    -------
    str
        "momentum" or "energy".

    Raises
    ------
    ValueError
        A schema-2 (or later) run records neither field: v0.2.0 files are
        self-describing, so a missing cut model means a malformed file,
        not a v0.1.0 one.
    """
    model = (payload.get("parameters") or {}).get("cut_model")
    if model is None:
        trap_meta = (payload.get("metadata") or {}).get("trap") or {}
        model = trap_meta.get("cut_model")
    if model is not None:
        return model
    schema = _schema_of(payload)
    if schema is None or schema == 1:
        return "momentum"
    raise ValueError(
        f"schema_version {schema} run records no cut model (neither "
        f"parameters.cut_model nor metadata.trap.cut_model); schema >= 2 "
        f"files must be self-describing."
    )


def _trap_conventions(trap_meta: dict, schema: Optional[int]) -> dict:
    """Trap-specific fields of `Trap.describe()`, plus their reading.

    Copies every non-generic field (geometry, V_g, omega, A_bar, m, h, ...)
    and adds, where it applies:

    * ``geometry`` for a QuadrupoleTrap that does not record one: schema-1
      files predate the field, and v0.1.0 had only the spherical
      U = A r ("spherical", recorded as implied).
    * ``V_g_convention`` for the mixed traps: "book" when V_g equals the
      book generalized volume (L / (omega_x omega_y) or Sigma / omega_z),
      "override" otherwise (v0.1.0 used the literal (100 um)^3).
    * ``isotropic`` for OscillatorTrap / HarmonicForceTrap.

    Only the stored fields are read; no trap object is built.
    """
    conv = {k: v for k, v in trap_meta.items() if k not in _GENERIC_TRAP_KEYS}
    cls = trap_meta.get("trap_class")

    if cls == "QuadrupoleTrap" and "geometry" not in conv:
        if schema is None or schema == 1:
            conv["geometry"] = "spherical"
            conv["geometry_source"] = "implied (schema 1: v0.1.0 had only U = A r)"
        else:
            conv["geometry"] = None

    def _close(a, b) -> bool:
        return abs(a - b) <= 1e-12 * max(abs(a), abs(b))

    V_g = conv.get("V_g")
    book_V_g = None
    try:
        if cls == "OscBoxTrap":
            book_V_g = conv["L"] / (conv["omega_x"] * conv["omega_y"])
        elif cls == "BoxOscTrap":
            book_V_g = conv["Sigma"] / conv["omega_z"]
    except (KeyError, TypeError, ZeroDivisionError):
        book_V_g = None
    if book_V_g is not None and V_g is not None:
        conv["V_g_convention"] = "book" if _close(V_g, book_V_g) else "override"
        conv["V_g_book"] = book_V_g

    if cls in ("OscillatorTrap", "HarmonicForceTrap") and "omega" in conv:
        conv["isotropic"] = conv["omega"] is not None

    return conv


def run_model_summary(payload: dict) -> dict:
    """What a saved run says about the model that produced it.

    Parameters
    ----------
    payload : dict
        A payload as returned by `load_run` (schema 1 or 2).

    Returns
    -------
    dict
        schema : int or None
            `metadata.schema_version`.
        package_version : str or None
            `metadata.package_version` (None for schema 1, which did not
            record it).
        cut_model : str
            `run_cut_model(payload)` (raises for a schema-2 file without one).
        step_settings : dict or None
            `parameters.step_settings` (`StepSettings.to_metadata()`); None
            for schema-1 runs and for MB runs.
        sign : int or None
            `parameters.sign` (+1 bosons, -1 fermions, 0 MB).
        trap_name, trap_class : str or None
            From `metadata.trap`.
        delta : float or None
            The trap's power-law index (book delta == code `s`).
        trap_conventions : dict
            Trap-specific fields of `Trap.describe()` and their reading
            (see `_trap_conventions`): quadrupole geometry, mixed-trap V_g
            and whether it is the book value, oscillator frequencies, ...
    """
    params = payload.get("parameters") or {}
    meta = payload.get("metadata") or {}
    trap_meta = meta.get("trap") or {}
    schema = _schema_of(payload)
    return {
        "schema": schema,
        "package_version": meta.get("package_version"),
        "cut_model": run_cut_model(payload),
        "step_settings": params.get("step_settings"),
        "sign": params.get("sign"),
        "trap_name": trap_meta.get("name"),
        "trap_class": trap_meta.get("trap_class"),
        "delta": trap_meta.get("s"),
        "trap_conventions": _trap_conventions(trap_meta, schema),
    }


# ---------------------------------------------------------------------------
# Listing / discovery
# ---------------------------------------------------------------------------
def list_runs(
    directory: Union[str, Path],
    pattern: str = "*.json",
    *,
    recursive: bool = True,
    include_thermo: bool = True,
) -> list[Path]:
    """Return run files under `directory`, sorted by path.

    Because the session-folder layout is date-then-time, sorting by path
    is also chronological.

    Parameters
    ----------
    directory : str or Path
        Root to search. Pass the `runs/` base to find every run across
        every session, or a specific session folder to list just that
        session.
    pattern : str
        Glob pattern. Default `"*.json"`.
    recursive : bool
        If True (default), walk subdirectories. Required for the
        nested session layout. Set False only if your runs are flat.
    include_thermo : bool
        If False, filter out `*_thermo.json` files. Useful for picking
        out source runs without their post-processed siblings.

    Returns
    -------
    list of Path
        Sorted, with thermo files optionally filtered out.
    """
    directory = Path(directory)
    paths = directory.rglob(pattern) if recursive else directory.glob(pattern)
    if not include_thermo:
        paths = (p for p in paths if not p.stem.endswith("_thermo"))
    return sorted(paths)


def list_sessions(base: Union[str, Path] = "runs") -> list[Path]:
    """Return session directories under `base`, sorted chronologically.

    A session directory is one matching the layout
    `<base>/YYYY-MM-DD/HHhMMmSSs[_label]/` written by `make_session_dir`.
    Other subdirectories (e.g. ad-hoc folders the user created) are
    ignored.

    Parameters
    ----------
    base : str or Path
        Runs root. Default `"runs"`. Returns an empty list if missing.

    Returns
    -------
    list of Path
        Sorted oldest-first by date, then by time.
    """
    base = Path(base)
    if not base.exists():
        return []

    sessions: list[Path] = []
    for date_dir in sorted(base.iterdir()):
        if not (date_dir.is_dir() and _DATE_RE.match(date_dir.name)):
            continue
        for time_dir in sorted(date_dir.iterdir()):
            if time_dir.is_dir() and _TIME_RE.match(time_dir.name):
                sessions.append(time_dir)
    return sessions