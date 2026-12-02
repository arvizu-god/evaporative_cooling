#!/usr/bin/env python3
"""Validation of the numerical engine.

1. DOS of the Poschl-Teller trap against its closed form.
2. DOS of the anharmonic trap through its Laplace transform, which is the
   cube of the 1D configuration integral sqrt(2 sigma0) e^{b sigma0} K_{1/4}(b sigma0).
3. The full numerical pipeline (DOS table -> integrals -> NR -> energy-cut
   evaporation) run on a harmonic DOS, against evap_cool.OscillatorTrap with
   cut_model="energy" (polylog recurrences, mpmath): trajectory and every
   state function and thermal coefficient.

Run from the numerical_traps folder:  python validate_numerical.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.special import kve

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from numdos import (M_NA23, KB_SI, HBAR_SI, thermal_wavelength, NumericalTrap,
                    DOSTable, default_grid, build_anharmonic_trap,
                    build_poschl_teller_trap)
import numthermo as nt

M, T0, N0 = M_NA23, 5e-5, 1.0e7
W = 2 * np.pi * 100


def check_pt():
    print("1) Poschl-Teller DOS vs closed form")
    lam = thermal_wavelength(M, T0)
    wt = HBAR_SI * W / (KB_SI * T0)
    worst = 0.0
    for u0, L in ((1e-5, 1e-4), (1e3, np.pi * np.sqrt(2 * 1e3 * KB_SI * T0 / M) / W)):
        tr = build_poschl_teller_trap("pt", "pt", W, L, u0, M, T0)
        e = np.logspace(-12, 4, 997)               # off-grid points: tests the spline too
        d = e / (np.sqrt(e + u0) + np.sqrt(u0))    # sqrt(e+u0) - sqrt(u0), no cancellation
        ex = L / (np.sqrt(np.pi) * lam) / wt ** 2 * (2 / 3) * d ** 2 * (2 * np.sqrt(e + u0) + np.sqrt(u0))
        err = np.abs(tr.dos(e) / ex - 1).max()
        worst = max(worst, err)
        print(f"   u0 = {u0:g}: max relative error = {err:.1e}")
    return worst


def check_anh():
    print("2) Anharmonic DOS: Laplace transform vs Bessel K_1/4")
    lam = thermal_wavelength(M, T0)
    ell = np.sqrt(2 * KB_SI * T0 / (M * W ** 2))
    xg, wg = np.polynomial.legendre.leggauss(40)

    def laplace(tab, b):
        le = np.linspace(np.log(1e-13), np.log(60 / b), 4000)
        tot = 0.0
        for a, c in zip(le[:-1], le[1:]):
            x = 0.5 * (c - a) * xg + 0.5 * (c + a)
            e = np.exp(x)
            tot += 0.5 * (c - a) * np.sum(wg * tab(e) * e * np.exp(-b * e))
        return tot

    worst = 0.0
    for s0 in (1e-5, 1e3):
        tr = build_anharmonic_trap("anh", "anh", W, s0, M, T0)
        for b in (1e-2, 1.0, 10.0, 1e3, 1e4):
            Z1 = ell / (lam * np.sqrt(b)) * np.sqrt(2 * s0) * kve(0.25, b * s0)
            err = abs(laplace(tr.dos, b) / Z1 ** 3 - 1)
            worst = max(worst, err)
        print(f"   sigma0 = {s0:g}: max relative error over b = {worst:.1e}")
    return worst


def check_pipeline(n_steps=3000):
    print(f"3) Pipeline on a harmonic DOS vs evap_cool.OscillatorTrap (energy cut), {n_steps} steps")
    import mpmath as mp
    from evap_cool import (OscillatorTrap, create_result_dict, initialize_quantum_state,
                           run_quantum_evaporation, build_cutoff_schedule)
    from evap_cool.constants import ConstantsEV
    mp.mp.dps = 25
    pkg = OscillatorTrap(omega=W, cut_model="energy")
    w = ConstantsEV.hbar * W / (ConstantsEV.kB * T0)
    g = default_grid()
    ref = NumericalTrap("ho", "ho", DOSTable(g, g ** 2 / (2 * w ** 3), "ho"), 1 / W ** 3, {})
    Q0, dQ = 5e-4, 5e-8
    sched = build_cutoff_schedule(Q0, dQ, n_steps)
    worst = {}
    for kappa, label in ((+1, "bosons"), (-1, "fermions")):
        a0 = nt.solve_alpha0(ref, N0, 1.0, kappa)
        a0_pkg = pkg.solve_alpha0(N0, T0, sign=kappa, alpha_hi=(-1e-3 if kappa == 1 else 20.0))
        mu0 = a0_pkg * pkg.kB * T0
        E0 = float(pkg.equilibrium_E(T0, mu0, kappa)); O0 = float(pkg.equilibrium_Omega(T0, mu0, kappa))
        r = create_result_dict(); r["Q"] = list(sched)
        initialize_quantum_state(r, N0, T0, mu0, E0, O0)
        run_quantum_evaporation(r, pkg, N0, n_steps, dT=1e-20, dmu=1e-30, sign=kappa, verbose=False)
        mine, _ = nt.run_quantum(ref, N0, T0, sched, kappa, (N0, T0, a0))
        n = min(len(r["T"]), len(mine["T"]))
        eN = max(abs(mine["N"][i] / r["N"][i] - 1) for i in range(n))
        eT = max(abs(mine["T"][i] / r["T"][i] - 1) for i in range(n))
        # thermo at a few points
        eth = 0.0
        # Compare at equilibrium-consistent states: (T, mu) from the run,
        # N and E recomputed from them (the stored N, E carry the package's
        # NR tolerance, ~1e-6).  Includes deep-degenerate points.
        pts = [(r["T"][i], r["Mu"][i]) for i in np.linspace(0, n - 1, 4).astype(int)]
        pts += [(2e-6, a * pkg.kB * 2e-6) for a in ((-1e-4, -1e-2) if kappa == 1 else (2.0, 15.0))]
        for T_i, mu_i in pts:
            N_i = float(pkg.equilibrium_N(T_i, mu_i, kappa))
            E_i = float(pkg.equilibrium_E(T_i, mu_i, kappa))
            a = pkg.equilibrium_state_functions(N_i, T_i, mu_i, E_i, kappa)
            b = pkg.equilibrium_thermal_coefficients(N_i, T_i, mu_i, kappa)
            ours = nt.quantum_thermo(ref, N_i, T_i, mu_i, kappa, T0)
            for k in ("Omega", "S", "CV", "CP", "kappa_T", "B_P"):
                theirs = float({**a, **b}[k]) * (W ** 3 if k == "kappa_T" else 1)
                mine_k = ours[k] * (W ** 3 if k == "kappa_T" else 1)
                eth = max(eth, abs(mine_k / theirs - 1))
        worst[label] = max(eN, eT, eth)
        print(f"   {label:8s}: alpha0 {a0:+.12f} (pkg {a0_pkg:+.12f}); "
              f"max rel. diff N {eN:.1e}, T {eT:.1e} over {n} states; "
              f"Omega, S, C_V, C_P, kappa_T, B_P {eth:.1e}")
    # Maxwell-Boltzmann
    from evap_cool.thermodynamics.maxwell_boltzmann import (mb_particle_number_energy_cut,
                                                            mb_temperature_energy_cut)
    mine, _ = nt.run_mb(ref, N0, T0, sched)
    N, T, e = N0, T0, 0.0
    for i, Q in enumerate(sched):
        N, T = mb_particle_number_energy_cut(N, Q, T, 3.0), mb_temperature_energy_cut(3.0, Q, T)
        e = max(e, abs(mine["N"][i + 1] / N - 1), abs(mine["T"][i + 1] / T - 1))
    th = nt.mb_thermo(ref, mine["N"][-1], mine["T"][-1], T0)
    pk = pkg.mb_thermal_coefficients(mine["N"][-1], mine["T"][-1])
    e2 = max(abs(th[k] * (W ** 3 if k == "kappa_T" else 1) / (float(pk[k]) * (W ** 3 if k == "kappa_T" else 1)) - 1)
             for k in ("CV", "CP", "kappa_T", "B_P"))
    worst["mb"] = max(e, e2)
    print(f"   MB      : max rel. diff N, T {e:.1e}; C_V, C_P, kappa_T, B_P {e2:.1e}")
    return worst


if __name__ == "__main__":
    a = check_pt()
    b = check_anh()
    c = check_pipeline()
    print("\nSummary: PT DOS %.1e | anharmonic DOS %.1e | pipeline %s" %
          (a, b, {k: f"{v:.1e}" for k, v in c.items()}))
