"""Reproduction settings for evap_cool v0.1.0 (the archived Zenodo release).

What "legacy" means
-------------------
v0.1.0 is the release archived on Zenodo; its canonical dataset is
``data/paper_run/`` and its figures are ``figures/``.  From v0.2.0 on the
package defaults follow the book model (energy cut, converged
rethermalization, book trap conventions, ...).  Every v0.1.0 behaviour must
nevertheless stay reachable, and this module is the SINGLE place that
records how: it holds the keyword arguments that select the v0.1.0
behaviour of each part of the package, and small helpers that apply them.

Rules
-----
* Nothing in the package changes behaviour silently: whenever a default
  moves away from v0.1.0, the keyword that restores the old behaviour is
  added here.
* Code that must reproduce v0.1.0 (``check_legacy_v010.py``, reproduction
  scripts) takes every such setting from this module, never from literals
  of its own, so a later change only has to extend this file.
* ``check_legacy_v010.py`` re-runs the archived dataset with these settings
  and must report zero deviation.

Contents
--------
LEGACY_TRAP_KWARGS
    Per trap class name, the constructor keywords that select v0.1.0
    behaviour: the momentum cut for every trap, the spherical quadrupole
    (U = A r, N_T with 8 pi, V_g = 1/A^3) and the literal mixed-trap
    V_g = LEGACY_V_G = (100 um)^3 (audit finding H5).  The isotropic
    ``OscillatorTrap(omega)`` of v0.1.0 needs no keyword.
LEGACY_QUANTUM_STEP_KWARGS
    Keywords for ``run_quantum_evaporation`` used by the v0.1.0 stage 1
    coarse pass (Newton offsets, strict float cast).
LEGACY_STEP_SETTINGS
    ``StepSettings`` of v0.1.0: one (not converged) Newton correction per
    step (H1/H2), the chained Omega record (H3) and no stop at BE
    condensation (D2; only alpha_floor and the mu >= 0 guard).  Pass it as ``settings=`` to ``run_quantum_evaporation``,
    ``evaporation_step`` or the zoom functions, together with
    LEGACY_QUANTUM_STEP_KWARGS (whose dT, dmu only that mode uses).
LEGACY_MB_F_CONVENTION
    MB free-energy convention of v0.1.0, F = NkT(alpha + 1) (audit finding
    H4); the default is "book", F = NkT(alpha - 1).
LEGACY_MB_STEP_KWARGS, LEGACY_THERMO_KWARGS, LEGACY_MB_THERMO_KWARGS
    Keywords for ``run_mb_evaporation``, ``compute_run_thermodynamics`` and
    ``compute_mb_run_thermodynamics`` (and ``process_and_save_mb_run``).
    The first two are empty (v0.1.0 is still their default behaviour);
    the MB thermo keywords carry ``f_convention=LEGACY_MB_F_CONVENTION``.
LEGACY_MB_DPS, LEGACY_THERMO_DPS
    mpmath precision at which v0.1.0 stage 1 ran the MB loop and the
    post-processing (mpmath's default, 15: nothing set it outside the zoom
    passes, which restore the previous precision on exit).
legacy_trap, legacy_trap_from_metadata
    Build a trap with the legacy keywords applied.

Archived files are storage schema 1
-----------------------------------
Every run file in ``data/paper_run/`` is storage schema 1
(``metadata.schema_version == 1``): no ``metadata.package_version``, no
``parameters.cut_model`` / ``parameters.step_settings``, and a
``metadata.trap`` without ``cut_model`` (or ``geometry`` for the
quadrupole).  v0.2.0 writes schema 2.  ``storage.load_run`` still reads
schema 1 unchanged, and ``storage.run_cut_model`` reads a schema-1 file
without a cut model as "momentum" (the only v0.1.0 truncation); for a
schema-2 file the same absence is an error.  ``storage.run_model_summary``
reports the implied v0.1.0 conventions (spherical quadrupole) for schema-1
files.  The archived files are never rewritten or upgraded.

Traps with no legacy (new in v0.2.0)
------------------------------------
``QuarticTrap`` (pure quartic, delta = 9/4) and ``HarmonicForceTrap``
(harmonic + uniform force, delta = 3) did not exist in v0.1.0: there is no
v0.1.0 behaviour to reproduce, so they are absent from TRAP_CLASSES and
LEGACY_TRAP_KWARGS and the legacy builders reject them.  Both default to
the energy cut.  ``QuarticTrap`` still accepts cut_model="momentum"
(generic, unvalidated); ``HarmonicForceTrap`` raises NotImplementedError for
it.  Their MB ``f_convention`` keyword exists only for signature
compatibility.

Later revisions extend this module.  Nothing here is exported from ``evap_cool/__init__.py``.
"""

from __future__ import annotations

from .evaporation import StepSettings
from .thermodynamics.base import Trap
from .thermodynamics.box import BoxTrap
from .thermodynamics.mixed import LEGACY_V_G, BoxOscTrap, OscBoxTrap
from .thermodynamics.oscillator import OscillatorTrap
from .thermodynamics.quadrupole import QuadrupoleTrap


# ---------------------------------------------------------------------------
# Traps
# ---------------------------------------------------------------------------
#: Trap classes known to the legacy helpers, by class name (the
#: ``trap_class`` field of ``Trap.describe()``).
TRAP_CLASSES: dict[str, type[Trap]] = {
    "BoxTrap": BoxTrap,
    "BoxOscTrap": BoxOscTrap,
    "OscBoxTrap": OscBoxTrap,
    "OscillatorTrap": OscillatorTrap,
    "QuadrupoleTrap": QuadrupoleTrap,
}

#: Constructor keywords that must be passed to get v0.1.0 behaviour.
#: cut_model: momentum cut.  QuadrupoleTrap geometry: U = A r (8 pi,
#: V_g = 1/A^3) instead of the book U = A r~ (32 pi, V_g = 4/A^3).  Mixed
#: traps V_g: the literal (100 um)^3 instead of L/omega_perp^2, Sigma/omega_z.
LEGACY_TRAP_KWARGS: dict[str, dict] = {
    "BoxTrap":        {"cut_model": "momentum"},
    "BoxOscTrap":     {"cut_model": "momentum", "V_g": LEGACY_V_G},
    "OscBoxTrap":     {"cut_model": "momentum", "V_g": LEGACY_V_G},
    "OscillatorTrap": {"cut_model": "momentum"},
    "QuadrupoleTrap": {"cut_model": "momentum", "geometry": "spherical"},
}

# Fields of Trap.describe() that are fixed by the class (or set from
# LEGACY_TRAP_KWARGS), or derived from other fields, rather than passed to
# the constructor.
_DESCRIBE_ONLY_KEYS = ("name", "s", "trap_class", "omega_bar")


# ---------------------------------------------------------------------------
# Evaporation loops and post-processing
# ---------------------------------------------------------------------------
#: run_quantum_evaporation keywords of the v0.1.0 stage 1 coarse pass
#: (evap_cool_data.py: DT_NR, DMU_NR; the coarse pass is strict about mpc).
LEGACY_QUANTUM_STEP_KWARGS: dict = {
    "dT": 1e-20,
    "dmu": 1e-30,
    "real_part_on_mpc": False,
}

#: Step settings of v0.1.0 (equal to StepSettings.legacy()):
#:   retherm="single"            a single Newton correction from the offset
#:                               point (T + dT, mu - dmu) per step (H1/H2);
#:   omega_record="chained"      results["Omega"] chains the truncation ratio
#:                               on the previously stored value (H3);
#:   stop_at_condensation=False  no CondensationReached check (D2).
#: The package defaults since v0.2.0 are StepSettings(): converged solve,
#: equilibrium Omega_1 (plus Omega_cut), stop at T_c.
LEGACY_STEP_SETTINGS: StepSettings = StepSettings(
    retherm="single",
    omega_record="chained",
    stop_at_condensation=False,
)

#: run_mb_evaporation keywords for v0.1.0 (none yet: the trap's cut_model
#: selects the MB kernels).
LEGACY_MB_STEP_KWARGS: dict = {}

#: compute_run_thermodynamics keywords for v0.1.0 (none yet).
LEGACY_THERMO_KWARGS: dict = {}

#: MB free-energy convention of v0.1.0: F = NkT(alpha + 1) (audit finding H4).
LEGACY_MB_F_CONVENTION: str = "v0.1.0"

#: compute_mb_run_thermodynamics / process_and_save_mb_run keywords for v0.1.0.
LEGACY_MB_THERMO_KWARGS: dict = {"f_convention": LEGACY_MB_F_CONVENTION}

#: mpmath precision of the v0.1.0 MB loop and of the post-processing.
LEGACY_MB_DPS: int = 15
LEGACY_THERMO_DPS: int = 15


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def legacy_trap(trap_class_name: str, **params) -> Trap:
    """Build a trap with `params` plus ``LEGACY_TRAP_KWARGS[trap_class_name]``.

    Parameters
    ----------
    trap_class_name : str
        One of the keys of ``TRAP_CLASSES`` (e.g. ``"BoxTrap"``).
    **params
        Physical constructor arguments (V, omega, A_bar, m, h, kB, ...).

    Raises
    ------
    KeyError
        Unknown trap class.
    ValueError
        `params` sets a legacy keyword to a non-legacy value.
    """
    if trap_class_name not in TRAP_CLASSES:
        raise KeyError(
            f"Unknown trap class {trap_class_name!r}; "
            f"expected one of {sorted(TRAP_CLASSES)}."
        )
    legacy_kwargs = LEGACY_TRAP_KWARGS[trap_class_name]
    for key, value in legacy_kwargs.items():
        if key in params and params[key] != value:
            raise ValueError(
                f"{trap_class_name}: {key}={params[key]!r} conflicts with the "
                f"v0.1.0 value {value!r}."
            )
    return TRAP_CLASSES[trap_class_name](**{**params, **legacy_kwargs})


def legacy_trap_from_metadata(trap_meta: dict) -> Trap:
    """Rebuild a v0.1.0 trap from a saved run's ``metadata["trap"]``.

    `trap_meta` is the output of ``Trap.describe()``.  v0.1.0 runs carry no
    ``cut_model`` and no ``geometry`` field (the legacy keywords supply
    them); a legacy field that is present must equal the legacy value (the
    v0.1.0 mixed-trap ``V_g`` equals LEGACY_V_G).  Derived fields
    (``omega_bar``) are dropped.  The rebuilt trap is checked against the
    class-fixed fields (``name``, ``s``).

    Raises
    ------
    KeyError
        Missing ``trap_class`` or unknown class.
    ValueError
        The metadata describes a non-legacy trap, or the rebuilt trap does
        not match it.
    """
    trap_meta = dict(trap_meta)
    if "trap_class" not in trap_meta:
        raise KeyError("trap metadata has no 'trap_class' field.")
    cls_name = trap_meta["trap_class"]
    params = {k: v for k, v in trap_meta.items() if k not in _DESCRIBE_ONLY_KEYS}
    trap = legacy_trap(cls_name, **params)

    for key in ("name", "s"):
        if key in trap_meta and trap_meta[key] != trap.describe()[key]:
            raise ValueError(
                f"{cls_name}: rebuilt trap has {key}={trap.describe()[key]!r}, "
                f"metadata says {trap_meta[key]!r}."
            )
    return trap
