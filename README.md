# evap_cool

Semiclassical evaporative cooling of trapped ideal gases — Maxwell–Boltzmann,
Bose–Einstein and Fermi–Dirac — in power-law and mixed trap geometries, using
arbitrary-precision arithmetic (`mpmath`) and a converged Newton–Raphson
rethermalization after every evaporation step.

> Companion code to *Arvizu-Velázquez et al., "Semi-classical evaporative
> cooling: classical and quantum distributions"* (arXiv:2603.20446, under
> revision at J. Stat. Mech.). The model follows F. J. Poveda-Cuevas &
> A. A. Arvizu Velázquez, *Semiclassical Evaporative Cooling of Ideal Gases in
> External Potentials* (working notes, 2026).

## The model (v0.2.0): energy cut

Each evaporation step removes **every atom whose total energy exceeds the
cut**, H = p²/2m + U(r) > ε_c, and the remaining gas rethermalizes at fixed
N and E. For a power-law trap of index δ the truncated quantities are
incomplete polylogarithms, e.g.

    N1/N0 = G_δ(α0, η) / g_δ(α0),   E1/E0 = G_{δ+1}(α0, η) / g_{δ+1}(α0),   η = ε_c / kB T

(e^α P(δ, η) for MB, F_δ for FD). The package records both the grand
potential of the truncated cloud, Ω_cut, and the equilibrium value after
rethermalization, Ω_1 = −E1/δ, and the entropy production ΔS = S1 − S_cut ≥ 0.

Bose–Einstein runs **stop at T_c**: a step whose post-cut gas would
rethermalize below the condensation temperature is not committed (there is no
condensed / two-phase branch in the evaporation loop yet;
`evap_cool.step_reference.two_phase_step` evaluates it as a reference only).

**Legacy: the momentum cut.** v0.1.0 truncated in momentum (|p| ≤ q_c at every
r). That model is kept, frozen, as `cut_model="momentum"`. The two cuts coincide
only in the box (δ = 3/2). Every v0.1.0 behaviour stays reachable through
keyword arguments collected in `evap_cool/legacy.py`; see
[Reproducing v0.1.0](#reproducing-v010).

## Features

- **Seven traps** (by density-of-states index δ, book Table 2.1):

  | key | class | δ | notes |
  |---|---|---|---|
  | `box` | `BoxTrap` | 3/2 | energy and momentum cut coincide |
  | `box2d_osc1d` | `BoxOscTrap` | 2 | V_g = Σ/ω_z |
  | `quartic` | `QuarticTrap` | 9/4 | **new in v0.2.0**, U = m Σ ζ_i² x_i⁴ |
  | `osc2d_box1d` | `OscBoxTrap` | 5/2 | V_g = L/ω_⊥² |
  | `oscillator` | `OscillatorTrap` | 3 | isotropic `omega` or `omega_x, omega_y, omega_z` |
  | `harmonic_force` | `HarmonicForceTrap` | 3 | **new in v0.2.0**, harmonic + uniform force (gravity by default) |
  | `quadrupole` | `QuadrupoleTrap` | 9/2 | anisotropic U = A r̃, r̃ = √(x²/4 + y²/4 + z²) |

  The two new traps have no momentum-cut model (energy cut only).
- **Three statistics:** Maxwell–Boltzmann, Bose–Einstein, Fermi–Dirac.
- Equilibrium thermodynamics (Ω, S, P, H, F, G), thermal coefficients
  (C_V, C_P, κ_T, B_P) and per-step diagnostics (peak phase-space density D,
  S_cut, ΔS, efficiencies ν and γ, energy per evaporated atom ε_ev).
- `evap_cool.step_reference`: one evaporation step evaluated directly from the
  book's dimensionless formulas, independent of the trap classes (used to
  verify the loop against the book tables).
- Self-describing run files (storage schema 2: package version, cut model,
  step settings, trap conventions).

## Installation

```bash
git clone https://github.com/arvizu-god/evaporative_cooling.git
cd evaporative_cooling
pip install -e .
```

## Quick start

```python
from evap_cool import (
    OscillatorTrap, StepSettings, build_cutoff_schedule, create_result_dict,
    initialize_quantum_state, run_quantum_evaporation,
    make_session_dir, save_run, process_and_save_run,
)
import numpy as np

N0, T0 = 1e7, 5e-5
trap = OscillatorTrap(omega=2 * np.pi * 100)            # energy cut (default)

alpha0 = trap.solve_alpha0(N0, T0, sign=+1)
mu0 = alpha0 * trap.kB * T0
E0 = float(trap.equilibrium_E(T0, mu0, +1).real)
Omega0 = float(trap.equilibrium_Omega(T0, mu0, +1).real)

results = create_result_dict()
results["Q"] = build_cutoff_schedule(Q0=5e-4, dQ=5e-8, n_steps=2000)
initialize_quantum_state(results, N0, T0, mu0, E0, Omega0)

outcome = run_quantum_evaporation(
    results, trap, N0, n_steps=2000, dT=1e-20, dmu=1e-30, sign=+1,
    settings=StepSettings(),        # converged Newton, stop at T_c
)
print(outcome.n_completed, outcome.halt_reason)

session = make_session_dir()                            # runs/<date>/<time>/
save_run(results, session / "oscillator_bosons.json", trap=trap, outcome=outcome)
process_and_save_run(session / "oscillator_bosons.json", trap, sign=+1)
```

(`dT`, `dmu` are used only by the v0.1.0 single-correction solver; the
converged solver ignores them.)

## Reproducing v0.2.0

**From the committed dataset (fast):** the v0.2.0 runs are in
`data/paper_run_v2/` (energy cut) and `data/paper_run_v2_momentum/` (momentum
cut with v0.2.0 numerics, for the comparison figure); their configuration and
endpoints are in `data/paper_run_v2/README.md`.

```bash
python generate_dimensionless_plots.py --session data/paper_run_v2 --compare data/paper_run_v2_momentum
```

writes `figures_v2/` (fig1–fig4 and `fig5_cut_comparison.png`). The figures
show the five traps of v0.1.0: `EXCLUDE_TRAPS` in
`generate_dimensionless_plots.py` hides `quartic` and `harmonic_force` from the
figures only (the data keep them; set it to `()` to plot all seven).

**Full recompute:** stage 1 (`evap_cool_data.py`, data only) and stage 2
(`generate_dimensionless_plots.py`, figures) are configured in the CONFIG block
at the top of each script.

```bash
python run_pipeline.py                      # stage 1 -> stage 2, energy cut
python run_pipeline.py --only box           # a single trap, end to end
python evap_cool_data.py --only quadrupole  # stage 1 only
```

Set `RUN_BOTH = True` in `evap_cool_data.py` to run the energy and the
momentum pass with a shared timestamp; `run_pipeline.py` then also draws the
comparison figure. `OUTPUT_DIR` selects the output folder. The run is
deterministic (fixed parameters and `mpmath` precision, no random seeds); the
full v0.1.0 schedule takes hours per trap.

## Non-power-law traps: `numerical_traps/` (v0.2.1)

`numerical_traps/` holds the code by F. J. Poveda-Cuevas behind the
anharmonic and Pöschl–Teller results of the article (Figs. 7–9 and the
supplementary figures of Sec. 5.4). It is archived here as received and is not
part of the `evap_cool` package: it builds the semiclassical density of states
numerically from U(r), does the thermodynamics by quadrature, and runs the
same energy-cut evaporation and schedule as `evap_cool_data.py`, writing run
files in the `evap_cool` storage layout.

```bash
cd numerical_traps
python run_numerical.py        # runs_numerical/<date>/<time>_energy/ (a few minutes)
python plot_article.py         # figures_article/ from the newest session
python validate_numerical.py   # checks against closed forms and evap_cool
```

The scripts import `evap_cool` from the repository root (one folder up). The
committed dataset, the provenance of the code and an independent verification
against `evap_cool` are described in `numerical_traps/PROVENANCE.md`; the
method and the regimes in `numerical_traps/README.md`.

## Reproducing v0.1.0

v0.1.0 is archived on Zenodo; its dataset is `data/paper_run/` and its figures
are `figures/`. Neither folder is ever written by stage 1 or by the v0.2.0
pipeline.

```bash
python reproduce_figures.py     # figures/ from data/paper_run/ (pixel-identical)
python check_legacy_v010.py     # re-runs the archived dataset with the v0.1.0 settings
```

`check_legacy_v010.py` rebuilds every archived run from `evap_cool/legacy.py`
(momentum cut, single Newton correction, chained Ω record, no stop at T_c,
spherical quadrupole, literal mixed-trap V_g, MB F = NkT(α + 1)) and must report
zero deviation (on Windows: `PASS (<= 1 ulp)`, one MB quadrupole row differs by
one ulp from the macOS archive through scipy's `erf`).

## Repository layout

| Path | Purpose |
|---|---|
| `evap_cool/` | the package |
| `evap_cool/legacy.py` | the keyword arguments that reproduce v0.1.0 |
| `evap_cool/step_reference.py` | one step from the book's formulas (reference) |
| `data/paper_run_v2/` | v0.2.0 dataset, energy cut |
| `data/paper_run_v2_momentum/` | v0.2.0 numerics with the momentum cut (comparison) |
| `figures_v2/` | v0.2.0 figures |
| `data/paper_run/`, `figures/` | archived v0.1.0 record (read-only) |
| `numerical_traps/` | anharmonic and Pöschl–Teller traps (F. J. Poveda-Cuevas; v0.2.1) |
| `evap_cool_data.py` | stage 1: runs + thermo JSON |
| `generate_dimensionless_plots.py` | stage 2: dimensionless figures |
| `run_pipeline.py` | stage 1 → stage 2 |
| `reproduce_figures.py`, `check_legacy_v010.py` | v0.1.0 reproduction |
| `CHANGELOG.md` | release notes |

## Citing

See `CITATION.cff`, or cite the archived release DOI (Zenodo) and the paper.

[![DOI](https://zenodo.org/badge/399955091.svg)](https://doi.org/10.5281/zenodo.20741474)

## License

BSD-3-Clause — see `LICENSE`.
