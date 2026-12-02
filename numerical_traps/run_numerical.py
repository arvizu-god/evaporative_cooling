#!/usr/bin/env python3
"""Energy-cut evaporation in the anharmonic and Poschl-Teller traps (numerical).

Same physical inputs and cut-off schedule as evap_cool_data.py (23Na,
N0 = 1e7, T0 = 50 uK, Q0 = 500 uK, dQ = 50 nK, 9999 steps, BEC zoom for
bosons), with the energy cut.  Each trap is described only by its numerical
density of states (numdos.py); the thermodynamics is done by quadrature
(numthermo.py).  Output files follow the evap_cool run / thermo / norm JSON
layout, so evap_cool.normalization reads them unchanged.

Regimes (energies measured from the trap bottom):

  anh_quartic   sum_nu [m w^2 x^2/2 + zeta x^4], sigma0 = eps_zeta/k_B T0 = 1e-5
                (quartic term dominates over the whole run)
  anh_harmonic  same, sigma0 = 1e3 (harmonic term dominates)
  pt_box        m w^2 (x^2+y^2)/2 + U0 tan^2(pi z/L), L = 100 um, U0/k_B T0 = 1e-5
                (flat-bottomed well: the 2D-HO + 1D-box limit)
  pt_harmonic   same, U0/k_B T0 = 1e3, L chosen so that the bottom of the well
                has omega_z = omega_perp (the isotropic-oscillator limit)
  anh_mid       sigma0 = 4e-3: eps_zeta = 0.15 k_B T (half-way) at T/T0 = 0.026
  pt_mid        L = 100 um and omega_z(bottom) = omega_perp, so U0/k_B T0 = 0.011:
                U0 = 0.43 k_B T (half-way) at T/T0 = 0.026

Power-law references, computed with the same engine and protocol:

  ref_harmonic  3D isotropic oscillator, s = 3
  ref_quartic   pure quartic with the zeta of anh_quartic, s = 9/4
  ref_osc2d_box1d  2D HO + 1D box with L = 100 um, s = 5/2

Usage:  python run_numerical.py            (writes runs_numerical/<date>/<time>_energy/)
"""

from __future__ import annotations

import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import gamma

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from numdos import (M_NA23, KB_SI, HBAR_SI, thermal_wavelength, NumericalTrap,
                    DOSTable, default_grid, build_anharmonic_trap,
                    build_poschl_teller_trap)
import numthermo as nt

# ----------------------------------------------------------------------------
# CONFIG (same values as evap_cool_data.py)
# ----------------------------------------------------------------------------
M = M_NA23
N0 = 1.0e7
T0 = 5.0e-5
Q0 = 5e-4
DQ = 5e-8
N_STEPS = 9999
DQ_FINE = 5e-25
N_STEPS_FINE = 200
FLOOR_COARSE, FLOOR_FINE, BACKOFF = -1e-3, -1e-9, 5
OMEGA = 2 * np.pi * 100.0

SIGMA_QUARTIC, SIGMA_HARMONIC = 1e-5, 1e3      # eps_zeta / k_B T0
U0_BOX, U0_HARMONIC = 1e-5, 1e3                # U0 / k_B T0
L_BOX = 1e-4                                   # m, as osc2d_box1d in the article
L_HARMONIC = np.pi * np.sqrt(2 * U0_HARMONIC * KB_SI * T0 / M) / OMEGA   # omega_z = omega_perp

# Intermediate regimes.  Half-way crossover (effective exponent midway between
# the two limits): eps_zeta = 0.153 k_B T (anharmonic), U0 = 0.428 k_B T (PT).
# PT: same L as the box regime and omega_z(bottom) = omega_perp, which fixes
# U0 / k_B T0 = 0.0111 and puts the crossover at T/T0 = 0.026.  The anharmonic
# sigma0 puts its crossover at the same temperature.
L_MID = L_BOX
U0_MID = M * (OMEGA * L_MID / np.pi) ** 2 / 2 / (KB_SI * T0)            # = 0.0111
SIGMA_MID = 4e-3

RUNS_DIR = HERE / "runs_numerical"
CACHE = HERE / "dos_cache"


def build_traps() -> dict:
    CACHE.mkdir(exist_ok=True)
    lam = thermal_wavelength(M, T0)
    wt = HBAR_SI * OMEGA / (KB_SI * T0)
    g = default_grid()
    specs = {
        "anh_quartic": lambda: build_anharmonic_trap(
            "anh_quartic", "Anharmonic, quartic-dominated", OMEGA, SIGMA_QUARTIC, M, T0),
        "anh_harmonic": lambda: build_anharmonic_trap(
            "anh_harmonic", "Anharmonic, harmonic-dominated", OMEGA, SIGMA_HARMONIC, M, T0),
        "anh_mid": lambda: build_anharmonic_trap(
            "anh_mid", "Anharmonic, intermediate", OMEGA, SIGMA_MID, M, T0),
        "pt_mid": lambda: build_poschl_teller_trap(
            "pt_mid", "Poschl-Teller, intermediate", OMEGA, L_MID, U0_MID, M, T0),
        "pt_box": lambda: build_poschl_teller_trap(
            "pt_box", "Poschl-Teller, box-dominated", OMEGA, L_BOX, U0_BOX, M, T0),
        "pt_harmonic": lambda: build_poschl_teller_trap(
            "pt_harmonic", "Poschl-Teller, harmonic-dominated", OMEGA, L_HARMONIC, U0_HARMONIC, M, T0),
    }
    traps = {}
    for key, make in specs.items():
        f = CACHE / f"{key}.pkl"
        if f.exists():
            traps[key] = pickle.loads(f.read_bytes())
        else:
            t = time.time()
            traps[key] = make()
            f.write_bytes(pickle.dumps(traps[key]))
            print(f"  DOS {key:13s} built in {time.time() - t:5.1f} s")
    # Power-law references (exact DOS).
    ell = np.sqrt(2 * KB_SI * T0 / (M * OMEGA ** 2))
    s0 = SIGMA_QUARTIC
    # pure quartic: Z1(b) -> (ell/lam) b^(-1/2) sqrt(2 s0) (1/2) Gamma(1/4) (b s0/2)^(-1/4)
    c1 = (ell / lam) * np.sqrt(2 * s0) * 0.5 * gamma(0.25) * (s0 / 2) ** -0.25
    c_q = c1 ** 3 / gamma(9 / 4)
    traps["ref_harmonic"] = NumericalTrap(
        "ref_harmonic", "Harmonic (s = 3)", DOSTable(g, g ** 2 / (2 * wt ** 3), "ho"),
        1 / OMEGA ** 3, {"potential": "isotropic HO", "omega": OMEGA, "s": 3.0})
    traps["ref_quartic"] = NumericalTrap(
        "ref_quartic", "Pure quartic (s = 9/4)", DOSTable(g, c_q * g ** 1.25, "quartic"),
        1 / OMEGA ** 3, {"potential": "zeta sum x^4", "sigma0": s0, "s": 2.25})
    c_b = (L_BOX / (np.sqrt(np.pi) * lam)) / wt ** 2 * (4 / 3)
    traps["ref_osc2d_box1d"] = NumericalTrap(
        "ref_osc2d_box1d", "2D HO + 1D box (s = 5/2)", DOSTable(g, c_b * g ** 1.5, "osc2d_box1d"),
        L_BOX / OMEGA ** 2, {"potential": "2D HO + 1D box", "L": L_BOX, "s": 2.5})
    return traps


def _thermo_series(trap, res, kappa):
    keys = ("Omega", "S", "P", "H", "F", "G", "alpha", "CV", "CP", "kappa_T", "B_P")
    out = {k: [] for k in keys}
    if kappa == 0:
        out["Mu"], out["E"] = [], []
    for i in range(len(res["T"])):
        try:
            if kappa == 0:
                row = nt.mb_thermo(trap, res["N"][i], res["T"][i], T0)
            else:
                row = nt.quantum_thermo(trap, res["N"][i], res["T"][i], res["Mu"][i], kappa, T0)
            for k in out:
                out[k].append(float(row[k]))
        except (ValueError, ArithmeticError, FloatingPointError):
            for k in out:
                out[k].append(None)
    return out


def run_one(args):
    """Run one (trap, statistics) pair and write run + thermo JSON."""
    trap, stat, session = args
    from evap_cool.storage import save_run
    from evap_cool.post_processing import save_thermodynamics
    t = time.time()
    common = dict(N0=N0, T0=T0, Q0=Q0, dQ=DQ, n_steps=N_STEPS, cut_model="energy",
                  engine="numerical DOS + quadrature (numerical_traps)")
    sched = [Q0 - i * DQ for i in range(1, N_STEPS + 1)]
    extra = {"trap": trap.describe()}
    if stat == "mb":
        res, oc = nt.run_mb(trap, N0, T0, sched)
        kappa, params = 0, {**common, "sign": 0}
    else:
        kappa = +1 if stat == "bosons" else -1
        a0 = nt.solve_alpha0(trap, N0, 1.0, kappa)
        if kappa == +1:
            res, oc, zoom = nt.run_bosons_with_zoom(
                trap, N0, T0, Q0, DQ, N_STEPS, DQ_FINE, N_STEPS_FINE, a0,
                FLOOR_COARSE, FLOOR_FINE, BACKOFF)
            if zoom:
                extra["zoom"] = zoom
        else:
            res, oc = nt.run_quantum(trap, N0, T0, sched, -1, (N0, T0, a0))
        params = {**common, "sign": kappa, "alpha0": a0,
                  "mu0": res["Mu"][0], "E0": res["E"][0], "Omega0": res["Omega"][0]}
    path = session / f"{trap.key}_{stat}.json"
    save_run(res, path, parameters=params, outcome=oc, extra_metadata=extra)
    th = _thermo_series(trap, res, kappa)
    save_thermodynamics(th, path, sign=kappa, extra_metadata=extra)
    return (trap.key, stat, oc.n_completed, res["T"][-1] / T0, res["N"][-1] / N0,
            oc.halt_reason, time.time() - t)


def main(only=None):
    print("Building / loading numerical DOS tables ...")
    traps = build_traps()
    if only:
        traps = {k: v for k, v in traps.items() if k in only}
    now = datetime.now()
    session = RUNS_DIR / now.strftime("%Y-%m-%d") / (now.strftime("%Hh%Mm%Ss") + "_energy")
    session.mkdir(parents=True, exist_ok=True)
    jobs = [(tr, st, session) for tr in traps.values() for st in ("bosons", "fermions", "mb")]
    with ProcessPoolExecutor() as ex:
        for key, stat, n, tf, nf, why, dt in ex.map(run_one, jobs):
            print(f"  {key:16s} {stat:8s} steps={n:5d}  T/T0={tf:.3e}  N/N0={nf:.3e}"
                  f"  ({dt:4.0f} s)  {why or ''}")
    from evap_cool.normalization import normalize_session
    normalize_session(session)
    print(f"Session: {session}")
    return session


if __name__ == "__main__":
    main(sys.argv[1].split(",") if len(sys.argv) > 1 else None)
