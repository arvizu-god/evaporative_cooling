# numerical_traps: provenance and verification

## Origin

Code by **F. J. Poveda-Cuevas**, written for the anharmonic and Pöschl–Teller
results of the revised article (Arvizu-Velázquez et al., arXiv:2603.20446,
J. Stat. Mech. revision JSTAT_038P_0726): Figs. 7–9 and the supplementary
figures of Sec. 5.4. Received on 2026-12-01 as `numerical_traps.zip`
(SHA-256 `f4974b14d18c0e7b31459200b38649b4cf0fafebe93b7be0efddc78db8e89c5c`) and
archived in evap_cool v0.2.1. It is distributed under the repository's
BSD-3-Clause license.

The source files, `README.md`, `run_output.txt`, `validation_output.txt`,
`figures_article/` and `figures_numerical/` are **unmodified**. Their SHA-256
hashes are listed at the end of this file. `PROVENANCE.md` and
`runs_numerical/` were added at archiving. The code is not part of the
`evap_cool` package and its tests: it imports `evap_cool` (storage, normalization
and plotting helpers) from the repository root.

## Contents

| Path | Content |
|---|---|
| `numdos.py` | semiclassical DOS from U(r): Abel-form 1D DOS, convolution, log-log spline |
| `numthermo.py` | N, E, Ω, response functions by quadrature; Newton rethermalization; evaporation loops |
| `run_numerical.py` | the 9 traps × 3 statistics of the article (writes `runs_numerical/`, caches DOS in `dos_cache/`) |
| `validate_numerical.py` | DOS against closed forms; pipeline against `evap_cool.OscillatorTrap` |
| `plot_article.py`, `plot_numerical.py` | article figures (`figures_article/`) and per-quantity figures (`figures_numerical/`) |
| `runs_numerical/2026-12-01/22h42m47s_energy/` | the dataset: run and thermo JSON per trap and statistics (27 + 27 files) |
| `run_output.txt`, `validation_output.txt` | the author's console output |

## Reproducing

```bash
cd numerical_traps
python run_numerical.py      # new session in runs_numerical/<date>/<time>_energy/
python plot_article.py       # figures_article/ from the newest session
python validate_numerical.py
```

`dos_cache/` (pickled DOS tables) is not committed; `run_numerical.py`
rebuilds it in about three minutes. `plot_article.py` and `plot_numerical.py`
read the newest session, or the session folder given as their argument.

To plot the committed dataset without re-running, first regenerate its
normalized files (`*_norm.json`, git-ignored like those of
`data/paper_run_v2/`), from the repository root:

```bash
python -c "from evap_cool.normalization import normalize_session; normalize_session('numerical_traps/runs_numerical/2026-12-01/22h42m47s_energy')"
cd numerical_traps
python plot_article.py runs_numerical/2026-12-01/22h42m47s_energy
```

## Committed dataset

`runs_numerical/2026-12-01/22h42m47s_energy/` was produced on 2026-12-01 by
`run_numerical.py` from these files and evap_cool 0.2.1 (Windows 11,
Python 3.12.7, NumPy 1.26.4, SciPy 1.13.1; 3.5 min including the DOS tables).
The author's run files were not part of the delivery, so the dataset was
regenerated. Its endpoints equal `run_output.txt` to the printed digits for 26
of the 27 runs (the exception is note 2 below). `plot_article.py` and
`plot_numerical.py` run on it give curves pixel-identical to the delivered
figures; the PNGs differ only in glyph rendering of the text, so the delivered
figures (those of the article) are the ones kept.

`validate_numerical.py` re-run on the same machine with its default 3000
steps: Pöschl–Teller DOS 5.0e-10, anharmonic DOS 2.3e-11; pipeline against
`evap_cool.OscillatorTrap` N and T ≤ 7.8e-14 (BE, FD) and 1.1e-14 (MB),
Ω, S, C_V, C_P, κ_T, B_P ≤ 7.8e-12.

## Independent verification (2026-12-01)

Run outside the repository against evap_cool v0.2.0 (identical package code to
v0.2.1) and the book *Semiclassical Evaporative Cooling of Ideal Gases in
External Potentials* (Poveda-Cuevas & Arvizu Velázquez).

| Check | Result |
|---|---|
| Energy cut | `quantum_moments(..., upper=eta)` truncates the energy integral of the full DOS at η = Q/T: every state with H > ε_c is removed, ε_c measured from the trap bottom (all potentials have min U = 0) |
| Rethermalization | Newton in (ln T, α) to a residual of 1e-13 in ln N and ln E (60 iterations at most); after each step N and E of the new state match the truncated cloud to ~1e-15 |
| Ω record | equilibrium Ω after rethermalization (Ω_1); for a power law Ω1/Ω0 = E1/E0 to 1e-14 |
| One step, η = 5, vs book table C (δ = 3, 5/2, 9/4; MB, BE, FD at α0 = −0.3, FD at α0 = +2) | agrees to ≤ 2e-7, the precision of the table |
| Full schedule vs `data/paper_run_v2` | harmonic BE: N and T to ≤ 6e-8 over all 9873 rows, same halt step; pure quartic BE with the quartic strength of `QuarticTrap(zeta_x=4.6e6)`: ≤ 4e-12 over 9963 rows, same halt step |
| Initial state | α0 equal to evap_cool to 1e-14 (2D HO + 1D box, quartic) and 1e-6 (oscillator; ħ and k_B are taken from different CODATA sets in the two codes) |
| Degenerate FD tail | every step checked (δ = 5/2 and 3, including the final drop of T) agrees with an independent mpmath quadrature + root-finding to 8 digits |
| Thermodynamics | S, C_V, C_P, B_P, Ω, F against evap_cool closed forms (δ = 5/2, 9/4; BE, FD, MB): ≤ 3e-10; MB F = NkT(α − 1) as in the book |
| Limits | `pt_harmonic`, `anh_harmonic` → δ = 3 with one-step deviations ∝ T (2e-5 at T/T0 = 0.01); `pt_box` → δ = 5/2 and `anh_quartic` → δ = 9/4 only as √(U0/kT) or √(σ0 T0/T) |
| Reproduction | 26 of the 27 endpoints in `run_output.txt` reproduced to the printed digits; the exception is the last FD step of `ref_osc2d_box1d` (see below) |

## Notes for users of the data

1. **Quartic strength.** `anh_quartic` and `ref_quartic` use
   ζ = 1.03×10⁻⁹ J/m⁴ (σ0 = 10⁻⁵). `QuarticTrap(zeta_x=4.6e6)` of
   `data/paper_run_v2/` has m ζ_x² = 8.1×10⁻¹³ J/m⁴, about 1270 times weaker,
   so α0 = −4.63 here against −9.99 there, and the BE runs reach T_c at
   different steps (9059 against 9962). The two quartic datasets are different
   traps, not two computations of one trap.
2. **Fermi–Dirac end point.** The FD runs follow the coarse schedule until
   Newton fails; `evap_cool_data.py` switches to a fine pass at constant Q.
   When Q approaches the Fermi energy the cut removes the thermal tail and T
   drops steeply in the last few steps (harmonic: T/T0 from 9e-5 to 3.6e-7 in
   one step). These steps are correct solutions of the model, but the very
   last committed step is sensitive to round-off: `ref_osc2d_box1d` FD ends at
   step 9988 (T/T0 = 4.1e-11) in `run_output.txt` and at step 9987
   (T/T0 = 1.8e-7) on the archiving machine. Both lie below the T/T0 = 1e-4
   lower limit of the plotted axes.
3. **Regime names.** The bottoms of both potentials are harmonic, so every
   regime tends to δ = 3 as T → 0. "Quartic-dominated" and "box-dominated"
   hold at high T: at the end of the MB runs (T/T0 ≈ 2.4e-4) the DOS of
   `anh_quartic` is about 0.7 of the pure quartic DOS at the thermal energy,
   and the MB endpoint N/N0 differs from the power-law reference by 11 %
   (`anh_quartic`) and 5 % (`pt_box`).
4. **Validation length.** `README.md` describes the pipeline validation over
   3000 steps; the delivered `validation_output.txt` was produced with 300 (the
   3000-step re-run is reported above). Both stay in the classical part of the
   schedule (degeneracy sets in near step 9950); the full-schedule comparisons
   above cover the degenerate part.

## SHA-256 of the files as received

```
bd54aad67d120be3755ed7a94f4220fb2231731c498d2a54fd71f53bf2ba457e  README.md
fdce03e6ebdd850f983baf38a05dd5d726b0ce11b432c6dce5af23139937caac  figures_article/fig7_effective_index.pdf
068f1e064ad20f32f2feeb6af4c5a67622d6888dafe20fa5538bdf2d3499819f  figures_article/fig7_effective_index.png
7561c54a10b498ffbf32addb568b64a35d0c2c45e6dbc7eac633ba1e8700da09  figures_article/fig8_N_vs_T.pdf
b149cd40ca7167a116bff9b4042df555dc7ea251a601f237330bf6d03f4587e4  figures_article/fig8_N_vs_T.png
7294b0c482902748c4d69d8385a50e009b360b8bb398675d0e342e5ec83ac9af  figures_article/fig9_heat_capacities.pdf
81a3adc5393b281ea16f0a98458dbeaabd53786c13d858b23a67cc14fcd18d81  figures_article/fig9_heat_capacities.png
be3b500986b8359346d4b1dad07804d81f7741be3c2deb80bd5b0d7f3589d9af  figures_article/supp_anharmonic_response_functions.pdf
cb39c49b2b0cf0874475db790df5d4b5c82b74d30095c35d6553a0c3a44359f3  figures_article/supp_anharmonic_response_functions.png
07b1175ed8baddc9b78fa8493cec130ad91644b6cbb1f381b7bf90c8119c1dc4  figures_article/supp_anharmonic_thermodynamic_potentials.pdf
532af98dd4e4e980e3100129b1e8775663347301898f15cb07521ecb2299620b  figures_article/supp_anharmonic_thermodynamic_potentials.png
c5717cbb0aa95655e77cb2f8b52a9a4f15cc697d7b993aecb4a57fb058bba83d  figures_article/supp_poschl_teller_response_functions.pdf
ddcea0130388c47207b06c6694fdb4ca577697b22cfac2af828f3097fd03e82b  figures_article/supp_poschl_teller_response_functions.png
acae58938d6d5057fa3fa24678140226c3ac595fe729ab4731a3c33d3bbad49e  figures_article/supp_poschl_teller_thermodynamic_potentials.pdf
5939c068ea1ddf511966253d3e277d2ce0f263517584788eac05fd3bf43ba54a  figures_article/supp_poschl_teller_thermodynamic_potentials.png
eb015139e44160f1073e0c3906b974b56dba85cf834d4038c5d086de33fd9501  figures_numerical/anharmonic_fig1_energies_per_particle.pdf
ae8a9dd79075e71ac776d691eff07a26a781fe29d1f2e452fd6c2fdeb51ce669  figures_numerical/anharmonic_fig1_energies_per_particle.png
d107e6c8106448830031ba0089ceced3ca1a39688f8419669c26680f3bc24865  figures_numerical/anharmonic_fig2_compressibility.pdf
b804751e28d61ea230c93f89b49626c41c72b88c924c2136640246e1f40edb83  figures_numerical/anharmonic_fig2_compressibility.png
1eb2ca609bf8e1aeb8dab139fb0e0d13e8872dd7f9f89d498c3ac72559b48b05  figures_numerical/anharmonic_fig3_heat_capacities.pdf
1a22c6622463337518f96a951153c6d8442416eac8d8afbcafc0bd5ba8bea712  figures_numerical/anharmonic_fig3_heat_capacities.png
eda382c524ade6cd7abba81c64ec50cc61787ed2b71269631b75b50772692719  figures_numerical/anharmonic_fig4_N_vs_T.pdf
b3bb0cd491f829cecf5e2cd0dc6656b544687a7ac93dbfbe6a2d43fe72cfe737  figures_numerical/anharmonic_fig4_N_vs_T.png
f6684c370ecd735799567fd339bae9deac24cf9d3a20eef52b9c1e430432387c  figures_numerical/anharmonic_fig5_effective_exponent.pdf
19703d12e00400863ccf8754ad220359db80e62cd1369e98ffa6f379b96e64a2  figures_numerical/anharmonic_fig5_effective_exponent.png
587cfd708970e0bc187bf39679a1083032db54fa7afebea7023e0951c674bc8f  figures_numerical/poschl_teller_fig1_energies_per_particle.pdf
f2ec4cf6fe4ef373b741ae5cc6cc8bc9baeed98c2a466a9abe64b7180f6b7981  figures_numerical/poschl_teller_fig1_energies_per_particle.png
e342b0c62e84270b600283b65c49e01006e74ad99b5a7b41b1ef01952ad17e8b  figures_numerical/poschl_teller_fig2_compressibility.pdf
1ac0fbee83db8e71b99f9c957213ccc07100c65d2a8dc5b2e3462a248a73c5b2  figures_numerical/poschl_teller_fig2_compressibility.png
affb21c06effa3f6c4555e1643d8d09f0f23dbf1639bfe0d0ddf6b9f37ba0aca  figures_numerical/poschl_teller_fig3_heat_capacities.pdf
3853319144001a1b9974df08644071c45c13f1a4f5055209325aa5a9c70a2e39  figures_numerical/poschl_teller_fig3_heat_capacities.png
b32abcb5e8267ca269701aac155e30bf208a298710e5c1aaf0dde5a2afb437f0  figures_numerical/poschl_teller_fig4_N_vs_T.pdf
14ded8cdcb74ec12bb723f96d3c6aa9ae8c05e5addaf9c4d8a187e1381df3cf4  figures_numerical/poschl_teller_fig4_N_vs_T.png
333390b9c5d365641babfc8ec3bf5c598c3842cf4cc8889a34ba5ef2dd8a3a19  figures_numerical/poschl_teller_fig5_effective_exponent.pdf
36af305fc3c7adc0ba696ce5b74b3d4d5a89c6aefd11558ab41bcf93e8a5d21f  figures_numerical/poschl_teller_fig5_effective_exponent.png
8cb9e1558777feda9ba110cf21c20d0819e36aa5540d0ec184c55b518f6c96b5  numdos.py
60aec3100a2c71e150bbaa3569b2d9a46de863d6536865a6cafc19efb771a6b0  numthermo.py
2a4fdb5097958d73a3fe658360b5023c49ddb0edd374b346be25e35e077f1307  plot_article.py
08d132b3534e17f2cd6f4df9d79a8691da087530d77e2ec5364da958c26921ab  plot_numerical.py
009701d252bf1890cb7c6b8262920a3a87f30fafbc5cbb95c9745e2cca7e68d7  run_numerical.py
b2a81ecf2327167b902689ac9cd7ee29ef7f7afd3c1dc24625e2c5baffa0466c  run_output.txt
e8b9fb50fcd5e730d00e67114bf3c496fdfc235342976d26678947b8ee8a57fe  validate_numerical.py
479dabee65b08a4b1b304811eba1935f2fa4bbd99ae833b3f991b3fb39b3c24e  validation_output.txt
```
