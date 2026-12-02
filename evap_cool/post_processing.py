"""Post-processing thermodynamics for saved evaporation runs.

A saved quantum run records the equilibrium state (N, T, μ, E) at each
step. This module evaluates state functions (Ω, S, P, H, F, G) and
thermal coefficients (C_V, C_P, κ_T, B_P) at every (T_i, μ_i) using the
trap's equilibrium methods, and writes the result to a sibling JSON
file linked to its source via metadata.

Saved Maxwell-Boltzmann runs (which carry only N and T) are handled by
the parallel pair `compute_mb_run_thermodynamics` /
`process_and_save_mb_run`. In the MB limit µ and E are slaved to (N, T)
via the trap-specific A(T) prefactor and are reconstructed by the trap;
no `sign` is needed.

The thermo file uses the same payload shape as a run file
(`metadata` + `results`) but with its own schema version so the two
formats can evolve independently.

Source linkage
--------------
Each thermo file's `metadata.source_run` block stores both the source
file's path AND a snapshot of its key metadata (saved_at, trap descriptor,
outcome). The path is the primary lookup; the snapshot is a content
fingerprint that lets you re-associate files even after they've been
moved or reorganized.

Quick usage
-----------
    from evap_cool import (
        BoxTrap, make_session_dir,
        compute_run_thermodynamics, save_thermodynamics,
        process_and_save_run,
        process_and_save_mb_run,
    )

    session = make_session_dir()
    trap = BoxTrap(V=6e-12)

    # Quantum run -> thermo (needs sign)
    process_and_save_run(session / "box_bosons.json", trap, sign=+1)
    # writes -> session / "box_bosons_thermo.json"

    # MB run -> thermo (no sign)
    process_and_save_mb_run(session / "box_mb.json", trap)
    # writes -> session / "box_mb_thermo.json"

Notes
-----
Per-step diagnostics (v0.2.0)
-----------------------------
Both thermo outputs also carry the diagnostics of each evaporation step
(book sec:step Eq. Scut, sec:compare Eq. eff-all).  Step i is the cut of
state i-1 followed by rethermalization to state i; index 0 is None.

    D       peak phase-space density k_{3/2}(alpha) of state i
            (`Trap.peak_phase_space_density`; MB: e^alpha)
    S_cut   entropy of the truncated cloud,
            T_{i-1} S_cut,i = E_i - mu_{i-1} N_i - Omega_cut,i
    dS      entropy produced by the rethermalization, S_i - S_cut,i (>= 0)
    nu      ln(T_i / T_{i-1}) / ln(N_i / N_{i-1})
    gamma   -ln(D_i / D_{i-1}) / ln(N_i / N_{i-1})
    eps_ev  (E_{i-1} - E_i) / (N_{i-1} - N_i), mean energy of the
            evaporated atoms

D is per state (index 0 included).  Quantum runs take Omega_cut from
``results["Omega_cut"]``.  It is the truncated grand potential only if the
run recorded Omega in "equilibrium" mode
(``parameters.step_settings.omega_record``); for v0.1.0 runs (no
Omega_cut), "chained" runs, or runs whose step settings are not recorded,
S_cut and dS are None.  MB runs use Omega_cut = -kB T_{i-1} N_i (book Eq.
MB-Ocut, valid for any truncation region in the classical limit) and take
mu and E from the MB state functions.  The new keys are additive: every
existing key keeps its value, and normalization does not read them.

Notes
-----
* Quantum and MB post-processing are separate entry points. Calling
  `compute_run_thermodynamics` on an MB run raises KeyError pointing
  to the MB function.
* Halted runs are handled transparently — the loop iterates over the
  length of the saved T array, which is whatever was committed before
  the halt.
* Per-step evaluation failures (e.g. polylog blow-up near a degeneracy
  boundary, or N <= 0 in the MB log) are recorded as None rather than
  aborting; this preserves array alignment with the source run.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import mpmath as mp

from .storage import load_run, _to_float, _serialize_results
from .thermodynamics.base import Trap


THERMO_SCHEMA_VERSION = 1

# Required keys in the source run's `results` dict.
_REQUIRED_KEYS = ("N", "T", "Mu", "E")
_MB_REQUIRED_KEYS = ("N", "T")

# Output keys, in the order they're emitted in the JSON.
_OUTPUT_KEYS = (
    "Omega", "S", "P", "H", "F", "G", "alpha",
    "CV", "CP", "kappa_T", "B_P",
)
# MB output adds Mu and E (slaved to (N, T) in the classical limit).
_MB_OUTPUT_KEYS = (
    "Omega", "S", "P", "H", "F", "G", "alpha", "Mu", "E",
    "CV", "CP", "kappa_T", "B_P",
)
# Per-step diagnostics (v0.2.0), appended to both outputs.
_STEP_KEYS = ("D", "S_cut", "dS", "nu", "gamma", "eps_ev")

_EVAL_ERRORS = (ZeroDivisionError, ValueError, ArithmeticError, TypeError)


def _omega_record(payload: dict) -> Optional[str]:
    """`omega_record` of the run's step settings, or None if not recorded."""
    params = payload.get("parameters") or {}
    settings = params.get("step_settings")
    if isinstance(settings, dict):
        return settings.get("omega_record")
    return None


def _real_log(x):
    """Natural log of a positive real; ValueError otherwise."""
    x = mp.mpf(x)
    if not x > 0:
        raise ValueError("non-positive logarithm argument")
    return mp.log(x)


def _step_diagnostics(Ns, Ts, Mus, Es, Ss, Ds, Omega_cuts) -> dict:
    """Per-step S_cut, dS, nu, gamma, eps_ev (index 0 None).

    All inputs are aligned per-state lists (mpf, float or None).
    `Omega_cuts` is None when the truncated grand potential is not
    available; S_cut and dS are then None throughout.  Each quantity is
    evaluated independently, so a failure (None input, N_i == N_{i-1},
    non-positive logarithm argument) gives None for that entry only.
    """
    n = len(Ts)
    out = {k: [None] * n for k in ("S_cut", "dS", "nu", "gamma", "eps_ev")}

    for i in range(1, n):
        try:
            ln_N = _real_log(mp.mpf(Ns[i]) / mp.mpf(Ns[i - 1]))
        except _EVAL_ERRORS:
            ln_N = None
        try:
            out["nu"][i] = _to_float(
                _real_log(mp.mpf(Ts[i]) / mp.mpf(Ts[i - 1])) / ln_N)
        except _EVAL_ERRORS:
            pass
        try:
            out["gamma"][i] = _to_float(
                -_real_log(mp.mpf(Ds[i]) / mp.mpf(Ds[i - 1])) / ln_N)
        except _EVAL_ERRORS:
            pass
        try:
            out["eps_ev"][i] = _to_float(
                (mp.mpf(Es[i - 1]) - mp.mpf(Es[i]))
                / (mp.mpf(Ns[i - 1]) - mp.mpf(Ns[i])))
        except _EVAL_ERRORS:
            pass
        if Omega_cuts is None:
            continue
        try:
            S_cut = ((mp.mpf(Es[i]) - mp.mpf(Mus[i - 1]) * mp.mpf(Ns[i])
                      - mp.mpf(Omega_cuts[i])) / mp.mpf(Ts[i - 1]))
            out["S_cut"][i] = _to_float(S_cut)
            out["dS"][i] = _to_float(mp.mpf(Ss[i]) - S_cut)
        except _EVAL_ERRORS:
            pass
    return out


# ---------------------------------------------------------------------------
# Compute
# ---------------------------------------------------------------------------
def compute_run_thermodynamics(
    source: Union[str, Path, dict],
    trap: Trap,
    sign: int,
    *,
    verbose: bool = False,
    real_part_on_mpc: bool = False,
) -> dict:
    """Evaluate equilibrium thermodynamics at every step of a saved run.

    Parameters
    ----------
    source : str, Path, or dict
        Path to a JSON run file (loaded via `storage.load_run`) or an
        already-loaded payload dict. Passing the loaded dict avoids
        re-reading the file when chained with `save_thermodynamics`.
    trap : Trap
        Trap instance compatible with the source run. The caller is
        responsible for reconstructing it with the same parameters used
        in the original run — `metadata.trap` in the source file can
        guide this.
    sign : int
        +1 for bosons, -1 for fermions.
    verbose : bool
        If True, print a progress line every 1000 steps.
    real_part_on_mpc : bool
        If True, take mp.re of every evaluated value (state functions,
        coefficients, D) before use.  For fermions with alpha > 0,
        mp.polylog of half-integer order returns mpc with a spurious
        imaginary residue; with the default False such values cannot be
        cast to float and are recorded as None (the v0.1.0 behaviour, so
        every key keeps its v0.1.0 value).  Same convention as the
        ``real_part_on_mpc`` flag of `run_quantum_evaporation`.

    Returns
    -------
    dict
        Keys Omega, S, P, H, F, G, alpha, CV, CP, kappa_T, B_P, then the
        per-step diagnostics D, S_cut, dS, nu, gamma, eps_ev (module
        docstring; index 0 of all but D is None, and S_cut, dS are None
        unless the run recorded Omega_cut in "equilibrium" mode). Each
        value is a list of floats with length equal to the source run's
        T array. Steps where evaluation failed appear as None.

    Raises
    ------
    KeyError
        If the source run is missing required state variables (e.g. a
        Maxwell-Boltzmann run, which has no Mu or E).
    """
    if isinstance(source, (str, Path)):
        payload = load_run(source)
    else:
        payload = source

    results = payload.get("results", {})
    missing = [k for k in _REQUIRED_KEYS if k not in results]
    if missing:
        raise KeyError(
            f"Source run missing required keys {missing}. "
            f"`compute_run_thermodynamics` requires a quantum run with "
            f"N, T, Mu, E populated. For Maxwell-Boltzmann runs (which "
            f"only carry N and T), use `compute_mb_run_thermodynamics` "
            f"instead — µ and E are reconstructed from the trap's A(T)."
        )

    Ns, Ts, Mus, Es = (results[k] for k in _REQUIRED_KEYS)
    n = len(Ts)

    out: dict = {k: [] for k in _OUTPUT_KEYS}
    S_raw: list = []      # unrounded S and D for the per-step diagnostics
    D_raw: list = []

    for i in range(n):
        N, T, mu, E = Ns[i], Ts[i], Mus[i], Es[i]
        try:
            sf = trap.equilibrium_state_functions(N, T, mu, E, sign)
            tc = trap.equilibrium_thermal_coefficients(N, T, mu, sign)
            row = {**sf, **tc}
            if real_part_on_mpc:
                row = {k: mp.re(v) for k, v in row.items()}
            for k in _OUTPUT_KEYS:
                out[k].append(_to_float(row[k]))
            S_raw.append(row["S"] if out["S"][-1] is not None else None)
        except (ZeroDivisionError, ValueError, ArithmeticError, TypeError):
            # Preserve list alignment with the source run on failure.
            for k in _OUTPUT_KEYS:
                out[k].append(None)
            S_raw.append(None)
        # Separate guard: a failure here must not touch the keys above.
        try:
            D = trap.peak_phase_space_density(T, mu, sign)
            if real_part_on_mpc:
                D = mp.re(D)
            D_raw.append(D if _to_float(D) is not None else None)
        except _EVAL_ERRORS:
            D_raw.append(None)

        if verbose and (i + 1) % 1000 == 0:
            print(f"  thermo: {i + 1}/{n}")

    # Per-step diagnostics.  Omega_cut is the truncated grand potential
    # only when the run recorded Omega in "equilibrium" mode.
    Omega_cuts = results.get("Omega_cut")
    if (Omega_cuts is None or len(Omega_cuts) != n
            or _omega_record(payload) != "equilibrium"):
        Omega_cuts = None
    out["D"] = [_to_float(D) for D in D_raw]
    out.update(_step_diagnostics(Ns, Ts, Mus, Es, S_raw, D_raw, Omega_cuts))

    return out


# ---------------------------------------------------------------------------
# Persist
# ---------------------------------------------------------------------------
def save_thermodynamics(
    thermo: dict,
    source_path: Union[str, Path],
    out_path: Optional[Union[str, Path]] = None,
    *,
    trap: Optional[Trap] = None,
    sign: Optional[int] = None,
    extra_metadata: Optional[dict] = None,
    source_payload: Optional[dict] = None,
) -> Path:
    """Save post-processed thermodynamics to a sibling JSON file.

    The output sits next to the source run by default, so a session
    folder ends up containing both `box_bosons.json` and
    `box_bosons_thermo.json` side by side.

    Parameters
    ----------
    thermo : dict
        Output of `compute_run_thermodynamics`.
    source_path : str or Path
        Path to the source evap run file.
    out_path : str or Path, optional
        Output path. Defaults to `<source_stem>_thermo.json` next to
        the source file.
    trap : Trap, optional
        If provided, `trap.describe()` is written under `metadata.trap`.
    sign : int, optional
        Recorded under `metadata.sign` for downstream filtering.
    extra_metadata : dict, optional
        Free-form metadata to merge in.
    source_payload : dict, optional
        Already-loaded source run payload. Provided to avoid a second
        disk read when chaining from `compute_run_thermodynamics` /
        `process_and_save_run`. If None, the source is re-loaded so
        its metadata can be snapshotted into the thermo file.

    Returns
    -------
    Path
        The path that was written.
    """
    src = Path(source_path)
    out_path = (
        Path(out_path) if out_path is not None
        else src.with_name(src.stem + "_thermo.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Snapshot the source's metadata so the link survives file moves.
    if source_payload is None:
        try:
            source_payload = load_run(src)
        except (FileNotFoundError, OSError):
            source_payload = {}
    source_meta = source_payload.get("metadata", {}) if source_payload else {}

    metadata: dict = {
        "schema_version": THERMO_SCHEMA_VERSION,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "source_run": {
            "path": str(src.resolve()),
            "filename": src.name,
            "saved_at": source_meta.get("saved_at"),
            "trap": source_meta.get("trap"),
            "outcome": source_meta.get("outcome"),
        },
    }
    if trap is not None:
        metadata["trap"] = trap.describe()
    if sign is not None:
        metadata["sign"] = sign
    if extra_metadata:
        metadata.update(extra_metadata)

    payload = {
        "metadata": metadata,
        "results": _serialize_results(thermo),
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)

    return out_path


def load_thermodynamics(path: Union[str, Path]) -> dict:
    """Load a thermo file written by `save_thermodynamics`.

    Returns
    -------
    dict
        Full payload with `metadata` and `results`. Schema version is
        checked against `THERMO_SCHEMA_VERSION`; mismatches raise rather
        than silently misinterpret.
    """
    path = Path(path)
    with open(path) as f:
        payload = json.load(f)

    schema = payload.get("metadata", {}).get("schema_version")
    if schema != THERMO_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: thermo schema_version {schema} not supported "
            f"by this version of evap_cool (expected {THERMO_SCHEMA_VERSION})."
        )
    return payload


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------
def process_and_save_run(
    source_path: Union[str, Path],
    trap: Trap,
    sign: int,
    out_path: Optional[Union[str, Path]] = None,
    *,
    verbose: bool = False,
    extra_metadata: Optional[dict] = None,
    real_part_on_mpc: bool = False,
) -> Path:
    """Compute and save in one call, loading the source only once.

    Equivalent to chaining `compute_run_thermodynamics` and
    `save_thermodynamics`. Returns the output path.  `real_part_on_mpc`
    (see `compute_run_thermodynamics`) is recorded as
    `metadata.real_part_on_mpc` when True; `extra_metadata` may override it.
    """
    source_payload = load_run(source_path)
    thermo = compute_run_thermodynamics(
        source_payload, trap, sign, verbose=verbose,
        real_part_on_mpc=real_part_on_mpc,
    )
    if real_part_on_mpc:
        extra_metadata = {"real_part_on_mpc": True, **(extra_metadata or {})}
    return save_thermodynamics(
        thermo, source_path, out_path,
        trap=trap, sign=sign,
        extra_metadata=extra_metadata,
        source_payload=source_payload,
    )

# ---------------------------------------------------------------------------
# Maxwell-Boltzmann post-processing
# ---------------------------------------------------------------------------
def compute_mb_run_thermodynamics(
    source: Union[str, Path, dict],
    trap: Trap,
    *,
    verbose: bool = False,
    f_convention: str = "book",
) -> dict:
    """Evaluate equilibrium thermodynamics at every step of a saved MB run.

    In the Maxwell-Boltzmann limit µ and E are not independent state
    variables — they are slaved to (N, T) through the trap-specific
    A(T) prefactor (`Trap._prefactor_N`). The source MB run therefore
    only needs to carry N and T; µ and E are reconstructed here and
    returned alongside the state functions.

    Statistics-independent: there is no `sign` argument.

    Parameters
    ----------
    source : str, Path, or dict
        Path to a JSON run file (loaded via `storage.load_run`) or an
        already-loaded payload dict. Passing the loaded dict avoids
        re-reading the file when chained with `save_thermodynamics`.
    trap : Trap
        Trap instance compatible with the source run. The caller is
        responsible for reconstructing it with the same parameters used
        in the original run — `metadata.trap` in the source file can
        guide this.
    verbose : bool
        If True, print a progress line every 1000 steps.
    f_convention : {"book", "v0.1.0"}
        MB free-energy convention, passed to `Trap.mb_state_functions`:
        "book" (default) F = NkT(α - 1); "v0.1.0" F = NkT(α + 1)
        (`evap_cool.legacy.LEGACY_MB_F_CONVENTION`).

    Returns
    -------
    dict
        Keys Omega, S, P, H, F, G, alpha, Mu, E, CV, CP, kappa_T, B_P,
        then the per-step diagnostics D (= e^alpha), S_cut, dS, nu,
        gamma, eps_ev with the MB forms (Omega_cut = -kB T_{i-1} N_i; mu
        and E from the MB state functions; index 0 of all but D is None).
        Each value is a list of floats with length equal to the source
        run's T array. Steps where evaluation failed appear as None.

    Raises
    ------
    KeyError
        If the source run is missing N or T.
    """
    if isinstance(source, (str, Path)):
        payload = load_run(source)
    else:
        payload = source

    results = payload.get("results", {})
    missing = [k for k in _MB_REQUIRED_KEYS if k not in results]
    if missing:
        raise KeyError(
            f"MB source run missing required keys {missing}. "
            f"`compute_mb_run_thermodynamics` requires a Maxwell-Boltzmann "
            f"run with N and T populated (see `create_mb_result_dict` / "
            f"`run_mb_evaporation`)."
        )

    Ns, Ts = results["N"], results["T"]
    n = len(Ts)

    out: dict = {k: [] for k in _MB_OUTPUT_KEYS}
    # Unrounded per-state values for the per-step diagnostics.
    raw: dict = {k: [] for k in ("Mu", "E", "S", "D")}

    for i in range(n):
        N, T = Ns[i], Ts[i]
        try:
            sf = trap.mb_state_functions(N, T, f_convention=f_convention)
            tc = trap.mb_thermal_coefficients(N, T)
            row = {**sf, **tc}
            for k in _MB_OUTPUT_KEYS:
                out[k].append(_to_float(row[k]))
            for k in ("Mu", "E", "S"):
                raw[k].append(row[k])
            # = e^alpha for every trap with U_min = 0 (the value formed
            # here before); HarmonicForceTrap returns e^alpha'.
            raw["D"].append(trap.mb_peak_phase_space_density(N, T))
        except (ZeroDivisionError, ValueError, ArithmeticError, TypeError):
            # Preserve list alignment with the source run on failure
            # (e.g. N <= 0 from a numerically degenerate step).
            for k in _MB_OUTPUT_KEYS:
                out[k].append(None)
            for k in raw:
                raw[k].append(None)

        if verbose and (i + 1) % 1000 == 0:
            print(f"  mb thermo: {i + 1}/{n}")

    # Per-step diagnostics.  MB truncated grand potential (book Eq.
    # MB-Ocut): Omega_cut,i = -kB T_{i-1} N_i, for any truncation region.
    kB = mp.mpf(trap.kB)

    def _mb_omega_cut(i):
        try:
            return -kB * mp.mpf(Ts[i - 1]) * mp.mpf(Ns[i])
        except _EVAL_ERRORS:
            return None

    Omega_cuts = [None] + [_mb_omega_cut(i) for i in range(1, n)]
    out["D"] = [_to_float(D) for D in raw["D"]]
    out.update(_step_diagnostics(Ns, Ts, raw["Mu"], raw["E"], raw["S"],
                                 raw["D"], Omega_cuts))

    return out


def process_and_save_mb_run(
    source_path: Union[str, Path],
    trap: Trap,
    out_path: Optional[Union[str, Path]] = None,
    *,
    verbose: bool = False,
    extra_metadata: Optional[dict] = None,
    f_convention: str = "book",
) -> Path:
    """Compute and save MB thermodynamics in one call.

    Equivalent to chaining `compute_mb_run_thermodynamics` and
    `save_thermodynamics`. Loads the source file once. Returns the
    output path.

    The default output is `<source_stem>_thermo.json` next to the
    source — same convention as `process_and_save_run`. `sign` is not
    written into the metadata because MB is statistics-independent.
    `f_convention` (see `compute_mb_run_thermodynamics`) is recorded as
    `metadata.f_convention`; `extra_metadata` may override it.
    """
    source_payload = load_run(source_path)
    thermo = compute_mb_run_thermodynamics(
        source_payload, trap, verbose=verbose, f_convention=f_convention,
    )
    return save_thermodynamics(
        thermo, source_path, out_path,
        trap=trap, sign=None,
        extra_metadata={"f_convention": f_convention, **(extra_metadata or {})},
        source_payload=source_payload,
    )