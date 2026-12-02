# Changelog

All notable changes to evap_cool. Versions follow the Zenodo releases.

## [0.2.1] — 2026-12-01

Archives the code and data behind the anharmonic and Pöschl–Teller results of
the revised article. The `evap_cool` package code is unchanged (only the
version string); `data/paper_run_v2/`, `figures_v2/` and the v0.1.0 record are
untouched.

### Added

- `numerical_traps/`: energy-cut evaporation in traps whose density of states
  is not a power law, by F. J. Poveda-Cuevas, archived as received (file
  hashes in `numerical_traps/PROVENANCE.md`). Cartesian anharmonic trap
  Σ_ν (½ m ω² x_ν² + ζ x_ν⁴) and 2D oscillator + Pöschl–Teller well
  U0 tan²(π z/L), each in three regimes, plus three power-law references
  (δ = 3, 5/2, 9/4) run with the same engine. The DOS is built numerically
  from U(r); thermodynamics by quadrature; converged Newton rethermalization;
  the paper schedule and BEC zoom of `evap_cool_data.py`. Run files use the
  `evap_cool` storage layout.
- `numerical_traps/runs_numerical/`: the dataset behind article Figs. 7–9 and
  the supplementary figures, regenerated with `run_numerical.py`.
- `numerical_traps/figures_article/`, `numerical_traps/figures_numerical/`:
  the figures as delivered by the author.
- `numerical_traps/PROVENANCE.md`: provenance, how to reproduce, and an
  independent verification against `evap_cool` v0.2.0 and the book tables.

### Known limitations (numerical_traps)

- The quartic strength of `anh_quartic` / `ref_quartic`
  (ζ = 1.03×10⁻⁹ J/m⁴) is about 1270 times that of `QuarticTrap(zeta_x=4.6e6)`
  in `data/paper_run_v2/` (8.1×10⁻¹³ J/m⁴), so the two quartic datasets
  describe different traps (α0 = −4.63 vs −9.99).
- Fermi–Dirac runs follow the coarse schedule to the end (no fine pass, unlike
  `evap_cool_data.py`) and stop when Newton fails, after a final steep drop of
  T as the cut reaches the Fermi energy. The last committed step is sensitive
  to round-off and can differ between machines.

## [0.2.0] — 2026-12-01

The energy-cut release. Referee 1 of the J. Stat. Mech. submission
(JSTAT_038P_0726) showed that v0.1.0 truncates in momentum (|p| ≤ q_c at every
r), whereas evaporation removes every atom with H = p²/2m + U(r) > ε_c. The
model, the code and the figures move to the energy cut, following the book
*Semiclassical Evaporative Cooling of Ideal Gases in External Potentials*
(Poveda-Cuevas & Arvizu Velázquez). Every v0.1.0 behaviour remains reachable
through keyword arguments collected in `evap_cool/legacy.py`;
`check_legacy_v010.py` re-runs the archived dataset with them and reports zero
deviation.

### Changed (new defaults)

- **Energy cut is the default model** (`cut_model="energy"` on `Trap` and every
  trap class). Truncated quantities use the incomplete polylogarithm
  `polylog.g_inc` and `recurrences.energy_cut_recurrences`; MB uses the
  regularized incomplete gamma P(a, x). The momentum cut of v0.1.0 stays as the
  frozen option `cut_model="momentum"`. The two coincide in the box (δ = 3/2).
- **Converged rethermalization (audit H1, H2).** `StepSettings(retherm="converged")`
  iterates Newton on (T, μ) from the previous equilibrium state, without offsets,
  until N and E match to `rtol` (default 1e-12, `max_iter` 60). v0.1.0 applied one
  Newton correction per step from an offset point (dT = 1e-20, dμ = 1e-30), which
  was not converged (harmonic BE, α0 = −0.3, η = 5: α1 = −0.0060 instead of
  −0.04911) and, in the SI traps, shifted μ by ~0.5 %. Legacy:
  `StepSettings.legacy()` / `legacy.LEGACY_STEP_SETTINGS`.
- **Ω bookkeeping (H3).** `results["Omega"]` now holds the equilibrium grand
  potential after rethermalization, Ω_1 = −E1/δ, and the new
  `results["Omega_cut"]` holds the grand potential of the truncated cloud.
  v0.1.0 chained the truncation ratio on the previous stored value, which is
  neither (`omega_record="chained"`).
- **BE runs stop at T_c (decision D2).** With `stop_at_condensation=True` a BE
  step whose post-cut gas would rethermalize below T_c is not committed
  (`CondensationReached`, recorded as the halt reason;
  `Trap.condensation_mu`, `Trap.condenses_after_cut`). There is no condensed /
  two-phase branch in the loop yet. Under the energy cut BE reaches T_c earlier
  than under the momentum cut.
- **MB free energy (H4):** F = NkT(α − 1) (book; classical limit of the quantum
  F). v0.1.0 used NkT(α + 1): `f_convention="v0.1.0"`
  (`legacy.LEGACY_MB_F_CONVENTION`).
- **Trap conventions of book Table 2.1 (H5).**
  - `QuadrupoleTrap(geometry="anisotropic")`: U = A r̃, r̃ = √(x²/4 + y²/4 + z²),
    N_T with 32π, V_g = 4/A³. v0.1.0: `geometry="spherical"` (U = A r, 8π,
    V_g = 1/A³).
  - Mixed traps with `V_g=None` use the book generalized volumes
    V_g = L/ω_⊥² (`OscBoxTrap`) and Σ/ω_z (`BoxOscTrap`); v0.1.0 used the literal
    (100 µm)³ (`legacy.LEGACY_V_G`).
  - `OscillatorTrap` accepts `omega_x, omega_y, omega_z` (ω̄ = (ω_x ω_y ω_z)^(1/3))
    besides the isotropic `omega`.

### Added

- **Two traps:** `QuarticTrap` (U = m Σ ζ_i² x_i⁴, δ = 9/4) and
  `HarmonicForceTrap` (harmonic + uniform force, gravity by default; shifted
  variables α' = α + ΔU/kT, η' = η + ΔU/kT, book sec:linear). Energy cut only.
  The anharmonic (quadratic + quartic) trap is deferred.
- **`evap_cool.step_reference`:** one step of a power-law trap from the book's
  dimensionless formulas (`truncated_ratios`, `rethermalize_power_law`,
  `condensation_threshold`, `two_phase_step`), independent of the trap classes;
  reproduces book Tables 1.1, 1.2 and the per-trap tables.
- **Per-step diagnostics** in the thermo files (additive keys): peak phase-space
  density `D` (`Trap.peak_phase_space_density`), `S_cut`, `dS` = S1 − S_cut,
  efficiencies `nu`, `gamma`, and `eps_ev`.
- **Storage schema 2:** run files record `metadata.package_version`,
  `parameters.cut_model`, `parameters.step_settings` and the trap conventions;
  `storage.run_model_summary`. Schema-1 files (`data/paper_run/`) still load and
  read as momentum-cut runs.
- **Stage 1** (`evap_cool_data.py`): `CUT_MODEL`, `RUN_BOTH`, `INCLUDE_NEW_TRAPS`,
  `OUTPUT_DIR`, `NR_RTOL`, `NR_MAX_ITER`, `STOP_AT_CONDENSATION`; labeled
  sessions (`<time>_energy/`, `<time>_momentum/`); end-of-run summary with steps,
  halt reason and final N/N0, T/T0, α. The v0.1.0 schedule (N0, T0, Q0, dQ,
  steps, zoom, precision) is unchanged.
- **Figures:** stage 2 routes energy sessions to `figures_v2/` and momentum
  sessions with v0.2.0 numerics to `figures_v2/momentum/`; colours and labels
  for the new traps; traps ordered by ascending δ; momentum-vs-energy
  comparison figure `fig5_cut_comparison.png` (`plot_cut_comparison`,
  `load_cut_comparison`).
- `evap_cool/legacy.py` (v0.1.0 reproduction settings) and
  `check_legacy_v010.py` (regression guard over `data/paper_run/`).
- `evap_cool/_version.py` (single source of the version).
- Datasets `data/paper_run_v2/` (energy) and `data/paper_run_v2_momentum/`
  (momentum cut, v0.2.0 numerics).

### Unchanged

- `data/paper_run/` and `figures/` (the archived v0.1.0 record);
  `reproduce_figures.py` regenerates `figures/` pixel-identically.
- No function, argument or class was removed or renamed.

### Known limitations

- Fermion runs that end on a complex polylog value or T ≤ 0 keep the v0.1.0
  extent; no new degenerate-regime work.
- Kinetics (collision rate, clock) is out of scope.

## [0.1.0] — 2026

First release, archived on Zenodo (momentum cut, five traps).
