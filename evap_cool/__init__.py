"""Semiclassical evaporative cooling for ideal quantum and classical gases.

Reference:
    Arvizu-Velázquez et al., "Semi-classical evaporative cooling: classical
    and quantum distributions", arXiv (2026).

Quick start
-----------
    from evap_cool import (
        ConstantsSI, BoxTrap,
        create_result_dict, create_mb_result_dict, build_cutoff_schedule,
        initialize_quantum_state, initialize_mb_state,
        run_quantum_evaporation, run_mb_evaporation,
        make_session_dir, save_run, plot_combined_overview,
        process_and_save_run,
    )

    trap = BoxTrap(V=6e-9)
    Q_schedule = build_cutoff_schedule(Q0=5e-4, dQ=1e-8, n_steps=10000)

    results_b = create_result_dict()
    results_b["Q"] = Q_schedule
    initialize_quantum_state(results_b, N0, T0, mu0_b, E0_b, Omega0_b)

    outcome = run_quantum_evaporation(
        results_b, trap, N0, n_steps=10000,
        dT=T0*1e-12, dmu=abs(mu0_b)*1e-12, sign=+1,
    )

    # One session folder per script invocation -> no overwriting.
    session = make_session_dir()                       # runs/2026-05-06/14h32m17s/
    save_run(results_b, session / "box_bosons.json",
             trap=trap, parameters={...}, outcome=outcome)

    # Post-process: equilibrium Omega, S, P, H, F, G + thermal coefficients
    process_and_save_run(session / "box_bosons.json", trap, sign=+1)
    # writes -> session / "box_bosons_thermo.json"

Package layout
--------------
    constants        Physical constants (SI, eV unit systems)
    polylog          Modified polylogarithms g_tilde, g_bar, g_full, g_inc
    solvers          Newton-Raphson root finders
    recurrences      Term-list representation of evaporation recurrences
    thermodynamics   Trap classes, Maxwell-Boltzmann kernel, equilibrium
                     thermodynamics (Omega, S, P, H, F, G + coefficients)
    evaporation      Simulation loops and result containers
    storage          JSON persistence with schema versioning and
                     timestamped session folders
    post_processing  Equilibrium thermodynamics from saved runs (sibling JSON)
                     and per-step diagnostics (S_cut, dS, nu, gamma, eps_ev, D)
    step_reference   Book reference values for one step in a power-law trap
                     (independent of the trap classes; reference only)
    plots           Matplotlib visualizations (evap overview + equilibrium
                     state functions + thermal coefficients)
"""

from ._version import __version__

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
from .constants import ConstantsSI, ConstantsEV

# ---------------------------------------------------------------------------
# Mathematical primitives
# ---------------------------------------------------------------------------
from .polylog import g_tilde, g_bar, g_full, g_inc
from .solvers import (
    newton_raphson_1var,
    newton_raphson_2var_fused,
    newton_raphson_2var_fused_real,
    newton_raphson_2var_solve,
)

# ---------------------------------------------------------------------------
# Recurrence machinery
# ---------------------------------------------------------------------------
from .recurrences import (
    PolylogTerm,
    Recurrence,
    pure_geometry_recurrences,
    energy_cut_recurrences,
    evaluate_recurrence,
    evaluate_fused,
)

# ---------------------------------------------------------------------------
# Trap classes and classical limit
# ---------------------------------------------------------------------------
from .thermodynamics import (
    Trap,
    BoxTrap,
    QuadrupoleTrap,
    OscillatorTrap,
    OscBoxTrap, BoxOscTrap,   
    QuarticTrap, HarmonicForceTrap,   # new in v0.2.0
    mb_particle_number,
    mb_temperature,
    mb_particle_number_energy_cut,
    mb_temperature_energy_cut,
    mb_state_functions_pure_geometry,
    mb_thermal_coefficients_pure_geometry,
)

# ---------------------------------------------------------------------------
# Simulation loops and result containers
# ---------------------------------------------------------------------------
from .evaporation import (
    RunOutcome,
    create_result_dict,
    create_mb_result_dict,
    build_cutoff_schedule,
    initialize_quantum_state,
    initialize_mb_state,
    run_quantum_evaporation,
    run_mb_evaporation,
    StepSettings,
    StepResult,
    evaporation_step,
    CondensationReached,
)

# ---------------------------------------------------------------------------
# Two-stage BEC-cliff zoom
# ---------------------------------------------------------------------------
from .zoom import run_with_bec_zoom, run_with_fermi_zoom, ZoomOutcome

# ---------------------------------------------------------------------------
# Persistence (with timestamped session folders)
# ---------------------------------------------------------------------------
from .storage import (
    save_run,
    load_run,
    list_runs,
    list_sessions,
    make_session_dir,
    make_run_filename,
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    run_cut_model,
    run_model_summary,
)

# ---------------------------------------------------------------------------
# Post-processing (equilibrium thermodynamics from saved runs)
# ---------------------------------------------------------------------------
from .post_processing import (
    compute_run_thermodynamics,
    save_thermodynamics,
    load_thermodynamics,
    process_and_save_run,
    compute_mb_run_thermodynamics,
    process_and_save_mb_run,
    THERMO_SCHEMA_VERSION,
)

# ---------------------------------------------------------------------------
# Book reference values for one step (power-law traps; reference only)
# ---------------------------------------------------------------------------
from .step_reference import (
    truncated_ratios,
    condensation_threshold,
    rethermalize_power_law,
    two_phase_step,
)

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
from .plots import (
    plot_combined_overview,
    plot_individual_panels,
    plot_state_functions,
    plot_thermal_coefficients,
    align_results,
    PLOT_COLORS,
    PLOT_LABELS,
)
 
# ---------------------------------------------------------------------------
# Normalization (self-normalized runs -> sibling *_norm.json)
# ---------------------------------------------------------------------------
from .normalization import (
    compute_normalized_run,
    save_normalized,
    load_normalized,
    process_and_save_normalized,
    normalize_session,
    NORM_SCHEMA_VERSION,
    load_cut_comparison,
)
 
# ---------------------------------------------------------------------------
# Dimensionless (normalized) multi-trap plotting
# ---------------------------------------------------------------------------
from .plots_dimensionless import (
    plot_dimensionless_overview,
    plot_cp_minus_cv,
    plot_energies_per_particle,
    plot_compressibility,
    plot_heat_capacities,
    plot_n_vs_t,
    plot_compressibility_regions,
    plot_heat_capacities_regions,
    build_normalized_traps,
    TRAP_COLORS,
    STAT_MARKERS,
    STAT_LINESTYLES,
    plot_cut_comparison,
    CUT_LINESTYLES,
)


__all__ = [
    # Version
    "__version__",
    # Constants
    "ConstantsSI", "ConstantsEV",
    # Polylogs
    "g_tilde", "g_bar", "g_full", "g_inc",
    # Solvers
    "newton_raphson_1var",
    "newton_raphson_2var_fused",
    "newton_raphson_2var_fused_real",
    # Recurrences
    "PolylogTerm", "Recurrence",
    "pure_geometry_recurrences", "energy_cut_recurrences",
    "evaluate_recurrence", "evaluate_fused",
    # Traps
    "Trap", "BoxTrap", "QuadrupoleTrap", "OscillatorTrap",
    "OscBoxTrap", "BoxOscTrap", 
    "QuarticTrap", "HarmonicForceTrap",
    "mb_particle_number", "mb_temperature",
    "mb_particle_number_energy_cut", "mb_temperature_energy_cut",
    "mb_state_functions_pure_geometry",
    "mb_thermal_coefficients_pure_geometry",
    # Evaporation
    "RunOutcome",
    "create_result_dict", "create_mb_result_dict",
    "build_cutoff_schedule",
    "initialize_quantum_state", "initialize_mb_state",
    "run_quantum_evaporation", "run_mb_evaporation",
    # Zoom
    "run_with_bec_zoom", "run_with_fermi_zoom" ,"ZoomOutcome",
    # Storage
    "save_run", "load_run", "list_runs", "list_sessions",
    "make_session_dir", "make_run_filename", "SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSIONS", "run_cut_model", "run_model_summary",
    # Post-processing
    "compute_run_thermodynamics", "save_thermodynamics",
    "load_thermodynamics", "process_and_save_run",
    "compute_mb_run_thermodynamics", "process_and_save_mb_run",
    "THERMO_SCHEMA_VERSION",
    # Plots
    "plot_combined_overview", "plot_individual_panels",
    "plot_state_functions", "plot_thermal_coefficients",
    "align_results",
    "PLOT_COLORS", "PLOT_LABELS",
    # Normalization
    "compute_normalized_run", "save_normalized", "load_normalized",
    "process_and_save_normalized", "normalize_session",
    "NORM_SCHEMA_VERSION", "load_cut_comparison",
    # Dimensionless (normalized) plotting
    "plot_dimensionless_overview", "plot_cp_minus_cv",
    "plot_energies_per_particle", "plot_compressibility",
    "plot_heat_capacities", "plot_n_vs_t",
    "plot_compressibility_regions", "plot_heat_capacities_regions",
    "build_normalized_traps", "TRAP_COLORS", "STAT_MARKERS", "STAT_LINESTYLES",
    "plot_cut_comparison", "CUT_LINESTYLES",
    # Converged rethermalization (v0.2.0)
    "StepSettings", "StepResult", "evaporation_step",
    "newton_raphson_2var_solve",
    # Stop at T_c (v0.2.0)
    "CondensationReached",
    # Book reference module (v0.2.0)
    "truncated_ratios", "condensation_threshold",
    "rethermalize_power_law", "two_phase_step",
]