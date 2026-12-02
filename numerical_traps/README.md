# numerical_traps

Energy-cut evaporative cooling in traps whose density of states is **not** a
power law, done entirely numerically. Two potentials:

* **Anharmonic (Cartesian, isotropic):** U = Σ_ν [ ½ m ω² x_ν² + ζ x_ν⁴ ],
  with ϑ₀ = Θ/T₀ and k_BΘ = m²ω⁴/(32ξ) (ξ is called ζ and ϑ₀ is called sigma0 in the code).
* **Pöschl–Teller:** U = ½ m ω⊥² (x² + y²) + W tan²(π z / L) (W is called U0 / u0
  in the code).

Energies are measured from the trap bottom, so the cut-off ε_c = k_B Q is the
height above the bottom, as for the power-law traps of the article.

## Method

1. `numdos.py` builds the semiclassical DOS from U(r) alone: the 1D DOS of
   each direction in Abel form, ρ₁(e) ∝ ∫₀ᵉ w(u) du/√(e−u), with the measure
   w = |dz/dU| from numerical inversion of U and the endpoint singularities
   integrated exactly (QUADPACK QAWS); then the 3D DOS by convolution; then a
   log-log spline of ρ and of Φ = ∫ρ.
2. `numthermo.py` computes N, E, Ω = −∫Φ f and the derivatives for BE, FD and
   MB by composite Gauss-Legendre quadrature, solves the rethermalization by
   Newton-Raphson in (ln T, α), and runs the energy-cut evaporation.
   Thermal coefficients use a generalized volume defined by a spatial dilation
   of the trap, so Ω = −P V_g holds exactly for any potential; for a power law
   all formulas reduce to those of `evap_cool.thermodynamics.equilibrium`.
3. `run_numerical.py` runs the six regimes and three power-law references
   with the article's inputs (²³Na, N₀ = 10⁷, T₀ = 50 µK, Q₀ = 500 µK,
   ΔQ = 50 nK, 9999 steps, BEC zoom) and writes run / thermo / norm JSON in
   the `evap_cool` layout.
4. `plot_article.py` draws Figs. 7, 8 and 9 of the article (v2 notation: δ_eff,
   ϑ₀ = Θ/T₀, W, c_V, c_P, K_T, B_P) as single files in `figures_article/`, plus
   the thermodynamic potentials and response functions of Sec. 5.4 as
   supplementary figures. `plot_numerical.py` holds the shared panel helpers
   and draws the older one-figure-per-quantity sets in `figures_numerical/`.

## Regimes

| key | parameters | limit |
|---|---|---|
| `anh_quartic` | σ₀ = 10⁻⁵ (ζ = 1.03×10⁻⁹ J/m⁴) | pure quartic, s = 9/4 |
| `anh_harmonic` | σ₀ = 10³ (ζ = 1.03×10⁻¹⁷ J/m⁴) | harmonic, s = 3 |
| `pt_box` | L = 100 µm, U₀ = 10⁻⁵ k_BT₀ (χ ≈ 7.4) | 2D HO + 1D box, s = 5/2 |
| `pt_harmonic` | U₀ = 10³ k_BT₀, L = 3.0 cm (ω_z at the bottom = ω⊥) | harmonic, s = 3 |
| `anh_mid` | σ₀ = 4×10⁻³ (ζ = 2.6×10⁻¹² J/m⁴) | crosses from 9/4 to 3 |
| `pt_mid` | L = 100 µm, U₀ = 1.1×10⁻² k_BT₀ (ω_z at the bottom = ω⊥) | crosses from 5/2 to 3 |

Intermediate regimes: both terms contribute equally (effective exponent half-way
between the limits) when ε_ζ = 0.153 k_BT (anharmonic) or U₀ = 0.428 k_BT
(Pöschl-Teller). `pt_mid` keeps the box length of `pt_box` and the bottom
curvature of `pt_harmonic`, which fixes U₀ and puts the half-way point at
T/T₀ = 0.026, in the middle of the evaporation and where the gas becomes
degenerate; `anh_mid` is chosen to cross at the same temperature. No single
parameter keeps the two energies comparable over the 3.5 decades of T, so the
intermediate regimes move from one limit to the other during the run
(figure 5 shows s_eff = E/(N k_B T) of the MB runs).

ω = ω⊥ = 2π × 100 Hz throughout.

## Validation (`validate_numerical.py`, output in `validation_output.txt`)

* Pöschl-Teller DOS against its closed form: 5×10⁻¹⁰.
* Anharmonic DOS through its Laplace transform against [√(2σ₀) e^{bσ₀} K₁/₄(bσ₀)]³: 2×10⁻¹¹.
* The whole pipeline on a harmonic DOS against `evap_cool.OscillatorTrap(cut_model="energy")`
  over 3000 steps: N and T to 10⁻¹⁰; Ω, S, C_V, C_P, κ_T, B_P to 10⁻¹¹; MB to 10⁻¹⁴.

## Usage

```bash
cd numerical_traps
python validate_numerical.py     # ~3 min
python run_numerical.py          # ~2 min (DOS tables are cached in dos_cache/)
python plot_article.py           # figures_article/*.pdf and *.png (article figures)
```

Requires numpy, scipy, matplotlib, mpmath and the `evap_cool` package one
folder up.
