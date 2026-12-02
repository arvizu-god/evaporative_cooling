#!/usr/bin/env python3
"""Figures for the anharmonic and Poschl-Teller traps (numerical, energy cut).

One set of five figures per potential, laid out like figures 1 to 4 of the
article (per-particle state functions, kappa_T and B_P, heat capacities per
particle, N vs T) plus the effective exponent s_eff = E/(N k_B T) of the
Maxwell-Boltzmann runs; the first four as self-normalized ratios X_i / X_0 against T_i / T_0.
The style helpers (colours by trap, shades and line styles by statistics,
bottom legend) are those of evap_cool.plots_dimensionless.

Each figure shows the three regimes of the potential (one term dominant,
intermediate, the other term dominant) in colour and the two
power-law limits (same engine, same protocol) as translucent grey bands.
As in figure 1 of the article, the Maxwell-Boltzmann curve of S, F and G is
cut at its first sign change, and the T axis starts at 1e-4 T0 (below it
k_B T < hbar*omega and the semiclassical description no longer holds).

Usage:  python plot_numerical.py [session_dir]     (default: newest session)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import evap_cool.plots_dimensionless as pdl
from evap_cool.plots_dimensionless import build_normalized_traps

FIG_DIR = HERE / "figures_numerical"

# navajo_seq anchors
pdl.TRAP_COLORS.update({
    "anh_quartic":     "#2E6E8E",
    "anh_harmonic":    "#C46D3B",   # = oscillator colour of the article
    "pt_box":          "#4FA8B8",
    "pt_harmonic":     "#A0372A",
    "anh_mid":         "#6B1E1E",
    "pt_mid":          "#1B3A4B",
    "ref_harmonic":    "#7A7A7A",
    "ref_quartic":     "#3F3F3F",
    "ref_osc2d_box1d": "#3F3F3F",
})

# Notation of the article (v2): delta for the index, theta_0 = Theta/T0 for the
# anharmonic regime (k_B Theta = m^2 omega^4 / 32 xi), W for the Poschl-Teller
# depth, "3D HO" and "1D-box + 2D-HO" for the power-law traps of Table 1.
LABELS = {
    "anh_quartic":     r"Anharmonic, quartic-dominated ($\vartheta_0=10^{-5}$)",
    "anh_mid":         r"Anharmonic, intermediate ($\vartheta_0=4\times10^{-3}$)",
    "anh_harmonic":    r"Anharmonic, harmonic-dominated ($\vartheta_0=10^{3}$)",
    "pt_box":          r"Pöschl–Teller, box-dominated ($W/k_BT_0=10^{-5}$)",
    "pt_mid":          r"Pöschl–Teller, intermediate ($W/k_BT_0=1.1\times10^{-2}$)",
    "pt_harmonic":     r"Pöschl–Teller, harmonic-dominated ($W/k_BT_0=10^{3}$)",
    "ref_quartic":     r"Purely quartic ($\delta=9/4$)",
    "ref_harmonic":    r"3D HO ($\delta=3$)",
    "ref_osc2d_box1d": r"1D-box + 2D-HO ($\delta=5/2$)",
}

SETS = {
    "anharmonic":    ["anh_quartic", "anh_mid", "anh_harmonic", "ref_quartic", "ref_harmonic"],
    "poschl_teller": ["pt_box", "pt_mid", "pt_harmonic", "ref_osc2d_box1d", "ref_harmonic"],
}

_STATS = ("mb", "bosons", "fermions")


def _is_ref(key: str) -> bool:
    return key.startswith("ref_")


XLIM = (1e-4, 1.5)          # k_B T >> hbar*omega (semiclassical range), as in the article
_SIGN_CUT_KEYS = ("S_over_N", "F_over_N", "G_over_N")


def _mb_sign_cut(x, y_signed, buffer=2):
    """Index where the MB per-particle series first changes sign (article fig. 1)."""
    prev = None
    for i, v in enumerate(y_signed):
        if not np.isfinite(v) or v == 0.0:
            continue
        sg = v > 0
        if prev is not None and sg != prev:
            return max(0, i - buffer)
        prev = sg
    return len(y_signed)


def _panel(ax, traps, key, title, *, abs_value=True, xscale="log", yscale="log",
           stat_legend=True, legend_loc="best", ref_lines=True):
    """Same encoding as pdl._line_panel (colour = trap, shade + style = statistics).

    Power-law references are drawn underneath as wide translucent grey bands,
    so where a regime coincides with its limit the coloured line sits inside
    the band.
    """
    ys_visible = []
    for t in traps:
        ref = _is_ref(t["key"])
        base = pdl._trap_color(t["key"])
        for stat in _STATS:
            res = t.get(stat)
            if not res:
                continue
            x = pdl._to_float_array(res.get("T"))
            y = pdl._to_float_array(res.get(key))
            if x is None or y is None:
                continue
            n = min(len(x), len(y))
            x, y = x[:n], y[:n]
            if stat == "mb" and key in _SIGN_CUT_KEYS:
                c = _mb_sign_cut(x, y)
                x, y = x[:c], y[:c]
            if abs_value:
                y = np.abs(y)
            vis = (x >= XLIM[0]) & (x <= XLIM[1]) & np.isfinite(y)
            if yscale == "log":
                vis &= y > 0
            ys_visible.append(y[vis])
            if ref:
                ax.plot(x, y, color=base, lw=5.0, alpha=0.22, zorder=1,
                        solid_capstyle="round", solid_joinstyle="round")
            else:
                ax.plot(x, y, color=pdl._stat_color(base, stat),
                        linestyle=pdl.STAT_LINESTYLES.get(stat, "-"),
                        lw=1.6, alpha=0.95, zorder=2, solid_capstyle="round")
    if ref_lines:
        ax.axhline(1.0, color="0.6", lw=0.8, ls="--", alpha=0.55, zorder=0)
        ax.axvline(1.0, color="0.6", lw=0.8, ls="--", alpha=0.55, zorder=0)
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    ax.set_xlim(*XLIM)
    yv = np.concatenate(ys_visible) if ys_visible else np.array([])
    if yv.size:
        lo, hi = np.min(yv), np.max(yv)
        if yscale == "log":
            ax.set_ylim(lo / 2.0, hi * 2.0)
        else:
            pad = 0.05 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(r"$T_i / T_0$", fontsize=11)
    ax.set_ylabel(title, fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.tick_params(axis="both", labelsize=9)
    if stat_legend:
        ax.legend(handles=pdl._stat_line_handles(traps), loc=legend_loc, fontsize=8,
                  title="Statistic", title_fontsize=8, frameon=False,
                  handlelength=2.4, labelspacing=0.3, borderpad=0.4)


def _bottom_legend(fig, traps, top=0.97, bottom=0.10):
    handles = []
    for t in sorted(traps, key=lambda t: _is_ref(t["key"])):   # regimes first
        c = pdl._trap_color(t["key"])
        if _is_ref(t["key"]):
            handles.append(plt.Line2D([], [], color=c, lw=6.0, alpha=0.3, label=t["name"]))
        else:
            handles.append(plt.Line2D([], [], linestyle="none", marker="s", markersize=8,
                                      markerfacecolor=c, markeredgecolor=c, label=t["name"]))
    # ncol=2 fills column by column: regimes left, power-law limits right
    fig.legend(handles=handles, loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=10, frameon=False)
    fig.tight_layout(rect=[0, bottom, 1, top])


def load(session: Path, keys) -> list:
    """Normalized runs; references go first so they are drawn underneath."""
    keys = sorted(keys, key=lambda k: not _is_ref(k))
    traps = build_normalized_traps(session, traps=keys)
    for t in traps:
        t["name"] = LABELS.get(t["key"], t["key"])
    return traps


def fig_energies(traps, limits=None):
    fig, axd = plt.subplot_mosaic([["S_over_N", "F_over_N"], ["G_over_N", "Omega_over_N"]],
                                  figsize=(12, 10))
    for key, title in (("S_over_N", r"$|S/N|$"), ("F_over_N", r"$|F/N|$"),
                       ("G_over_N", r"$|G/N|$"), ("Omega_over_N", r"$|\Omega/N|$")):
        _panel(axd[key], traps, key, title)
        if limits and key in limits:
            (x0, x1), (y0, y1) = limits[key]
            axd[key].set_xlim(x0, x1)
            axd[key].set_ylim(y0, y1)
    _bottom_legend(fig, traps, bottom=0.09)
    return fig


def fig_compressibility(traps, limits=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, (key, title) in zip(axes, (("kappa_T", r"$K_{T,i}/K_{T,0}$"),
                                       ("B_P", r"$B_{P,i}/B_{P,0}$"))):
        _panel(ax, traps, key, title)
        if limits and key in limits:
            (x0, x1), (y0, y1) = limits[key]
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
    _bottom_legend(fig, traps, top=0.95, bottom=0.17)
    return fig


def fig_heat_capacities(traps, limits=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for ax, (key, title) in zip(axes, (("CV_over_N", r"$c_{V,i}/c_{V,0}$"), ("CP_over_N", r"$c_{P,i}/c_{P,0}$"))):
        _panel(ax, traps, key, title)
        if limits and key in limits:
            (x0, x1), (y0, y1) = limits[key]
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
    _bottom_legend(fig, traps, top=0.95, bottom=0.17)
    return fig


def fig_n_vs_t(traps):
    fig, ax = plt.subplots(figsize=(8, 7))
    _panel(ax, traps, "N", r"$N_i/N_0$", abs_value=False, yscale="linear")
    _bottom_legend(fig, traps, bottom=0.14)
    return fig


def fig_s_eff(session: Path, keys, limits_s):
    """Effective exponent s_eff = E / (N k_B T) of the Maxwell-Boltzmann runs.

    For a power-law trap this is exactly s; here it shows where each regime
    sits between the two limits along the evaporation.
    """
    from evap_cool.storage import load_run
    from evap_cool.post_processing import load_thermodynamics
    from numdos import KB_EV
    fig, ax = plt.subplots(figsize=(8, 6))
    for key in keys:
        if _is_ref(key):
            continue
        run = load_run(session / f"{key}_mb.json")["results"]
        th = load_thermodynamics(session / f"{key}_mb_thermo.json")["results"]
        T = np.array(run["T"]); N = np.array(run["N"]); E = np.array(th["E"], float)
        ax.plot(T / T[0], E / (N * KB_EV * T), color=pdl._trap_color(key), lw=1.8,
                label=LABELS[key])
    for sv, lab in limits_s:
        ax.axhline(sv, color="0.45", lw=1.0, ls="--")
        ax.text(1.4e-4, sv, lab, va="bottom", ha="left", fontsize=9, color="0.3")
    ax.axvline(0.026, color="0.6", lw=0.8, ls=":")
    ax.text(0.028, min(v for v, _ in limits_s) + 0.82 * (max(v for v, _ in limits_s) - min(v for v, _ in limits_s)),
            "intermediate:\nhalf-way at\n$T/T_0 = 0.026$", fontsize=8, color="0.35",
            ha="left", va="center")
    ax.set_xscale("log")
    ax.set_xlim(*XLIM)
    lo = min(v for v, _ in limits_s); hi = max(v for v, _ in limits_s)
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.15 * (hi - lo))
    ax.set_xlabel(r"$T_i / T_0$", fontsize=11)
    ax.set_ylabel(r"$s_{\mathrm{eff}} = E/(N k_B T)$  (Maxwell-Boltzmann)", fontsize=11)
    ax.set_title(r"Effective density-of-states exponent", fontsize=12)
    ax.tick_params(labelsize=9)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=1, fontsize=10, frameon=False)
    fig.tight_layout(rect=[0, 0.17, 1, 0.97])
    return fig


S_LIMITS = {
    "anharmonic":    [(2.25, r"quartic, $s=9/4$"), (3.0, r"harmonic, $s=3$")],
    "poschl_teller": [(2.5, r"2D harmonic + 1D box, $s=5/2$"), (3.0, r"harmonic, $s=3$")],
}

LIMITS = {}   # filled in after inspecting the data: {set: {panel: ((x0,x1),(y0,y1))}}


def main(session=None):
    if session is None:
        sessions = sorted((HERE / "runs_numerical").glob("*/*_energy"))
        session = sessions[-1]
    session = Path(session)
    FIG_DIR.mkdir(exist_ok=True)
    out = []
    for name, keys in SETS.items():
        traps = load(session, keys)
        lim = LIMITS.get(name, {})
        for tag, fig in (("fig1_energies_per_particle", fig_energies(traps, lim)),
                         ("fig2_compressibility", fig_compressibility(traps, lim)),
                         ("fig3_heat_capacities", fig_heat_capacities(traps, lim)),
                         ("fig4_N_vs_T", fig_n_vs_t(traps)),
                         ("fig5_effective_exponent", fig_s_eff(session, keys, S_LIMITS[name]))):
            p = FIG_DIR / f"{name}_{tag}.png"
            fig.savefig(p, dpi=300, bbox_inches="tight")
            fig.savefig(p.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(fig)
            out.append(p)
    print("\n".join(str(p) for p in out))
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
