#!/usr/bin/env python3
"""Figures 7, 8 and 9 of Semi_Classical_Evaporative_Cooling (v2), plus the
thermodynamic potentials and mechanical responses of Sec. 5.4 ("not shown").

Notation follows v2 of the article: delta / delta_eff for the index,
theta_0 = Theta/T0 for the anharmonic regime (k_B Theta = m^2 omega^4/32 xi),
W for the Poschl-Teller depth, c_V and c_P for the specific heat capacities,
K_T and B_P for the responses, "3D HO" and "1D-box + 2D-HO" for the power-law
traps of Table 1.  Each article figure is a single file with the panels in
the order of the captions:

  fig7_effective_index      delta_eff = E/(N k_B T), MB; anharmonic | Poschl-Teller
  fig8_N_vs_T               N_i/N_0 vs T_i/T_0;        anharmonic | Poschl-Teller
  fig9_heat_capacities      c_V and c_P;  top anharmonic, bottom Poschl-Teller
  supp_*                    |S/N|, |F/N|, |G/N|, |Omega/N| and K_T, B_P per potential

Usage:  python plot_article.py [session_dir]     (default: newest session)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import plot_numerical as pn
import evap_cool.plots_dimensionless as pdl
from numdos import KB_EV

OUT = HERE / "figures_article"
WIDTH = 7.0                       # inches, about the text width of the article
POT = {"anharmonic": "Anharmonic", "poschl_teller": "Pöschl–Teller"}
DELTA_LIMITS = {
    "anharmonic":    [(2.25, r"purely quartic, $\delta=9/4$"), (3.0, r"3D HO, $\delta=3$")],
    "poschl_teller": [(2.5, r"1D-box + 2D-HO, $\delta=5/2$"), (3.0, r"3D HO, $\delta=3$")],
}
T_HALF = 0.026                    # both intermediate regimes are half-way here


def _style(ax, title=None, ylabel=None):
    """Print sizes for a figure about WIDTH inches wide."""
    if title is not None:
        ax.set_title(title, fontsize=9.5)
    else:
        ax.title.set_fontsize(9.5)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.xaxis.label.set_size(9)
    ax.yaxis.label.set_size(9)
    ax.tick_params(axis="both", labelsize=7.5)
    leg = ax.get_legend()
    if leg is not None:
        for t in leg.get_texts():
            t.set_fontsize(7)
            t.set_text(t.get_text().replace("Maxwell-Boltzmann", "Maxwell–Boltzmann")
                       .replace("Bose-Einstein", "Bose–Einstein").replace("Fermi-Dirac", "Fermi–Dirac"))
        leg.get_title().set_fontsize(7)
    for ln in ax.get_lines():
        if ln.get_linewidth() >= 4.0:          # power-law bands
            ln.set_linewidth(3.6)
        elif ln.get_linewidth() >= 1.5:
            ln.set_linewidth(1.25)


def _legend_handles(traps):
    hs = []
    for t in sorted(traps, key=lambda t: pn._is_ref(t["key"])):
        c = pdl._trap_color(t["key"])
        if pn._is_ref(t["key"]):
            hs.append(plt.Line2D([], [], color=c, lw=5.0, alpha=0.3, label=t["name"]))
        else:
            hs.append(plt.Line2D([], [], ls="none", marker="s", ms=6, mfc=c, mec=c,
                                 label=t["name"]))
    return hs


def _delta_eff_panel(ax, session, keys, limits):
    from evap_cool.storage import load_run
    from evap_cool.post_processing import load_thermodynamics
    for key in keys:
        if pn._is_ref(key):
            continue
        run = load_run(session / f"{key}_mb.json")["results"]
        th = load_thermodynamics(session / f"{key}_mb_thermo.json")["results"]
        T = np.array(run["T"]); N = np.array(run["N"]); E = np.array(th["E"], float)
        ax.plot(T / T[0], E / (N * KB_EV * T), color=pdl._trap_color(key), lw=1.4,
                label=pn.LABELS[key])
    lo = min(v for v, _ in limits); hi = max(v for v, _ in limits)
    for v, lab in limits:
        ax.axhline(v, color="0.45", lw=0.9, ls="--")
        upper = v == hi
        ax.text(1.3e-4, v + (0.012 if upper else -0.02) * (hi - lo), lab,
                va="bottom" if upper else "top", ha="left", fontsize=7.5, color="0.3")
    ax.axvline(T_HALF, color="0.55", lw=0.8, ls=":")
    ax.text(T_HALF * 1.08, lo + 0.80 * (hi - lo), r"$T_i/T_0=0.026$", fontsize=7.5,
            color="0.35", ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(*pn.XLIM)
    ax.set_ylim(lo - 0.16 * (hi - lo), hi + 0.15 * (hi - lo))
    ax.set_xlabel(r"$T_i / T_0$")
    ax.set_ylabel(r"$\delta_{\mathrm{eff}} = E/(N k_B T)$")


def fig7(session):
    fig = plt.figure(figsize=(WIDTH, 3.5))
    sfs = fig.subfigures(1, 2, wspace=0.02)
    for sf, (name, keys) in zip(sfs, pn.SETS.items()):
        ax = sf.add_subplot()
        _delta_eff_panel(ax, session, keys, DELTA_LIMITS[name])
        _style(ax, title=POT[name])
        regs = [k for k in keys if not pn._is_ref(k)]
        sf.legend(handles=[plt.Line2D([], [], color=pdl._trap_color(k), lw=1.4,
                                      label=pn.LABELS[k]) for k in regs],
                  loc="lower center", ncol=1, fontsize=7, frameon=False)
        sf.subplots_adjust(left=0.16, right=0.97, top=0.91, bottom=0.37)
    return fig


def fig8(session):
    fig = plt.figure(figsize=(WIDTH, 4.6))
    sfs = fig.subfigures(1, 2, wspace=0.02)
    for sf, (name, keys) in zip(sfs, pn.SETS.items()):
        traps = pn.load(session, keys)
        ax = sf.add_subplot()
        pn._panel(ax, traps, "N", r"$N_i/N_0$", abs_value=False, yscale="linear",
                  legend_loc="upper left")
        _style(ax, title=POT[name])
        sf.legend(handles=_legend_handles(traps), loc="lower center", ncol=1,
                  fontsize=7, frameon=False)
        sf.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.36)
    return fig


def fig9(session):
    fig = plt.figure(figsize=(WIDTH, 7.4))
    sfs = fig.subfigures(2, 1, hspace=0.03)
    for sf, (name, keys) in zip(sfs, pn.SETS.items()):
        traps = pn.load(session, keys)
        axes = sf.subplots(1, 2)
        for ax, (key, lab) in zip(axes, (("CV_over_N", r"$c_{V,i}/c_{V,0}$"),
                                         ("CP_over_N", r"$c_{P,i}/c_{P,0}$"))):
            pn._panel(ax, traps, key, lab)
            _style(ax, title=f"{POT[name]}: {lab}")
        sf.legend(handles=_legend_handles(traps), loc="lower center", ncol=2,
                  fontsize=7, frameon=False)
        sf.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.30, wspace=0.28)
    return fig


def supp_potentials(session, name, keys):
    traps = pn.load(session, keys)
    fig, axd = plt.subplot_mosaic([["S_over_N", "F_over_N"], ["G_over_N", "Omega_over_N"]],
                                  figsize=(WIDTH, 7.0))
    for key, title, loc in (("S_over_N", r"$|S/N|$", "lower right"),
                            ("F_over_N", r"$|F/N|$", "lower left"),
                            ("G_over_N", r"$|G/N|$", "lower right"),
                            ("Omega_over_N", r"$|\Omega/N|$", "lower right")):
        pn._panel(axd[key], traps, key, title, legend_loc=loc)
        _style(axd[key], title=f"{POT[name]}: {title}")
    fig.legend(handles=_legend_handles(traps), loc="lower center", ncol=2, fontsize=7,
               frameon=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.17, wspace=0.3, hspace=0.38)
    return fig


def supp_responses(session, name, keys):
    traps = pn.load(session, keys)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.9))
    for ax, (key, title) in zip(axes, (("kappa_T", r"$K_{T,i}/K_{T,0}$"),
                                       ("B_P", r"$B_{P,i}/B_{P,0}$"))):
        pn._panel(ax, traps, key, title)
        _style(ax, title=f"{POT[name]}: {title}")
    fig.legend(handles=_legend_handles(traps), loc="lower center", ncol=2, fontsize=7,
               frameon=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.33, wspace=0.3)
    return fig


def main(session=None):
    if session is None:
        session = sorted((HERE / "runs_numerical").glob("*/*_energy"))[-1]
    session = Path(session)
    OUT.mkdir(exist_ok=True)
    figs = [("fig7_effective_index", fig7(session)),
            ("fig8_N_vs_T", fig8(session)),
            ("fig9_heat_capacities", fig9(session))]
    for name, keys in pn.SETS.items():
        figs.append((f"supp_{name}_thermodynamic_potentials", supp_potentials(session, name, keys)))
        figs.append((f"supp_{name}_response_functions", supp_responses(session, name, keys)))
    out = []
    for tag, fig in figs:
        p = OUT / f"{tag}.pdf"
        fig.savefig(p)
        fig.savefig(p.with_suffix(".png"), dpi=300)
        plt.close(fig)
        out.append(p)
    print("\n".join(str(p) for p in out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
