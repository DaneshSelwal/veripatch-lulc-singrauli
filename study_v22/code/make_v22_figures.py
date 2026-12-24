#!/usr/bin/env python3
"""Generate publication-quality V2.2 result figures on Kaggle CPU (offline, zero re-scoring!).

Reads ONLY the 5 committed summary files from daneshselwal/singrauli-v22-eval-holdout:
  - v22_test_leaderboard.csv
  - v22_blind_leaderboard.csv
  - v22_test_selective_curve.csv
  - v22_uq_summary.csv
  - v22_holdout_summary.json

ZERO .npz files opened, ZERO predictions recomputed, ZERO holdout re-scoring.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working/figures")
OUT.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito inspired palette
C_V2 = "#7A869A"      # slate gray
C_V21 = "#0072B2"     # blue
C_V22 = "#D55E00"     # vermillion
C_HYP = "#CC79A7"     # muted purple (hypothesis references only)
C_TEAL = "#009E73"    # teal

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#DDDDDD",
})


def find_one(filename):
    hits = [p for p in ROOT.rglob(filename) if "v22-eval-holdout" in str(p.parent)]
    if len(hits) != 1:
        hits = list(ROOT.rglob(filename))
    if len(hits) != 1:
        raise RuntimeError(f"Expected 1 {filename} under {ROOT}, got {hits}")
    return hits[0]


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    test_df = pd.read_csv(find_one("v22_test_leaderboard.csv"))
    blind_df = pd.read_csv(find_one("v22_blind_leaderboard.csv"))
    sel_df = pd.read_csv(find_one("v22_test_selective_curve.csv"))
    uq_df = pd.read_csv(find_one("v22_uq_summary.csv"))
    summary = json.loads(find_one("v22_holdout_summary.json").read_text())

    # Assert we never read any .npz file
    t_by = {r["model"]: r for _, r in test_df.iterrows()}
    b_by = {r["model"]: r for _, r in blind_df.iterrows()}
    saved = []

    def save_fig(fig, name):
        p = OUT / name
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved.append({"file": name, "bytes": int(p.stat().st_size)})
        print(f"SAVED {name} ({p.stat().st_size:,} B)", flush=True)

    # -------------------------------------------------------------------------
    # Figure 1: V2 vs V2.1 vs V2.2 — Spatial Test & Mixed AI Blind 10-class OA
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    clean_axes(ax)
    groups = [
        "Spatial Test\n(6,486 pts, 41 blocks)",
        "AI Blind — Unweighted\n(510 mixed sites)",
        "AI Blind — Area-Weighted\n(510 mixed sites)",
    ]
    models = [
        ("v2_dynlocal",     "V2 Locked (DynamicLocal)",    C_V2),
        ("V21_ENS_PRIMARY", "V2.1 Locked (TOP5_EQ_LOGIT)", C_V21),
        ("V22_ENS_PRIMARY", "V2.2 Locked (V22_ADD_A2)",    C_V22),
    ]
    x = np.arange(len(groups))
    w = 0.24
    for i, (m, label, col) in enumerate(models):
        vals = [
            100.0 * t_by[m]["test_oa"],
            100.0 * b_by[m]["blind_oa"],
            100.0 * b_by[m]["blind_area_oa"],
        ]
        # Exact 95% block-bootstrap CIs where stored (test_oa has oa_ci_lo/hi)
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=col, edgecolor="white", linewidth=0.6, label=label)
        if m in t_by:
            lo = 100.0 * (t_by[m]["test_oa"] - t_by[m]["oa_ci_lo"])
            hi = 100.0 * (t_by[m]["oa_ci_hi"] - t_by[m]["test_oa"])
            ax.errorbar(
                x[0] + (i - 1) * w, vals[0], yerr=[[lo], [hi]],
                fmt="none", ecolor="#222222", elinewidth=1.2, capsize=3.5, zorder=5,
            )
        for bi, b in enumerate(bars):
            y_txt = vals[bi] + (1.2 if bi > 0 else (hi + 1.0))
            if bi == 0 and m == "V21_ENS_PRIMARY":
                y_txt = vals[0] + hi + 1.0
            ax.text(
                b.get_x() + b.get_width() / 2, y_txt, f"{vals[bi]:.2f}%",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#222222",
                bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.88),
            )

    ax.axhline(90.0, color="#B91C1C", linestyle="--", linewidth=1.3, label="90% 10-class target (not met)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("10-Class Overall Accuracy (%)")
    ax.set_ylim(50, 102)
    ax.set_title("Singrauli LULC: V2 vs V2.1 vs V2.2 Overall Accuracy (10 Classes)", pad=14)
    ax.legend(loc="upper right", fontsize=8.8)

    # Annotate exact paired Δ vs V2.1 CIs
    v22_t = t_by["V22_ENS_PRIMARY"]
    v22_b = b_by["V22_ENS_PRIMARY"]
    ax.text(
        0.0, 52.8,
        f"V2.2 − V2.1: {100*(v22_t['test_oa']-t_by['V21_ENS_PRIMARY']['test_oa']):+.2f} pp\n"
        f"95% CI [{100*v22_t['d_oa_vs_v21_lo']:+.2f}, {100*v22_t['d_oa_vs_v21_hi']:+.2f} pp]",
        ha="center", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#FDBA74", lw=0.8),
    )
    ax.text(
        1.0, 52.8,
        f"V2.2 − V2.1: {100*(v22_b['blind_oa']-b_by['V21_ENS_PRIMARY']['blind_oa']):+.2f} pp\n"
        f"95% CI [{100*v22_b['d_oa_vs_v21_lo']:+.2f}, {100*v22_b['d_oa_vs_v21_hi']:+.2f} pp]",
        ha="center", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#FDBA74", lw=0.8),
    )
    ax.text(
        2.0, 52.8,
        f"V2.2 − V2.1: {100*(v22_b['blind_area_oa']-b_by['V21_ENS_PRIMARY']['blind_area_oa']):+.2f} pp\n"
        f"95% CI [{100*v22_b['d_aoa_vs_v21_lo']:+.2f}, {100*v22_b['d_aoa_vs_v21_hi']:+.2f} pp]",
        ha="center", fontsize=8.0, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec="#FDBA74", lw=0.8),
    )
    fig.text(
        0.5, -0.02,
        "Note: Same Spatial Test & Blind points reused for the 2nd time after V2.1 (descriptive, not independent). "
        "Error bars on Test show 5,000-draw whole-block bootstrap 95% CIs.",
        ha="center", fontsize=8.1, color="#555555", style="italic",
    )
    save_fig(fig, "fig1_v2_v21_v22_test_blind.png")

    # -------------------------------------------------------------------------
    # Figure 2: Per-Class F1 on Spatial Test (V2 vs V2.1 vs V2.2)
    # -------------------------------------------------------------------------
    classes = [
        "Water", "Dense forest", "Open forest/Scrub", "Cropland", "Fallow/Barren",
        "Settlement", "Industrial", "Active mining", "Overburden dump", "Fly-ash pond",
    ]
    f1_v22 = np.array([100.0 * t_by["V22_ENS_PRIMARY"][f"f1_{c}"] for c in classes])
    order = np.argsort(f1_v22)  # hardest at bottom -> easiest at top
    cls_s = [classes[i] for i in order]
    y = np.arange(len(cls_s))
    bh = 0.25

    fig, ax = plt.subplots(figsize=(9.4, 6.2))
    clean_axes(ax)
    for i, (m, label, col) in enumerate(models):
        vals = [100.0 * t_by[m][f"f1_{c}"] for c in cls_s]
        bars = ax.barh(y + (i - 1) * bh, vals, height=bh * 0.92, color=col, edgecolor="white", linewidth=0.5, label=label)
        if m == "V22_ENS_PRIMARY":
            for b, v in zip(bars, vals):
                ax.text(min(v + 0.8, 101.2), b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.4, fontweight="bold", color="#222222")

    ax.axvline(90.0, color="#B91C1C", linestyle="--", linewidth=1.1, alpha=0.85, label="90% reference")
    ax.set_yticks(y)
    ax.set_yticklabels(cls_s)
    ax.set_xlabel("Spatial Test F1-Score (%)")
    ax.set_xlim(50, 109)
    ax.set_title("Spatial Test Per-Class F1-Score (6,486 pts, 41 Unseen 5 km Blocks)", pad=12)
    ax.legend(loc="lower right", fontsize=8.8)
    fig.text(
        0.5, -0.02,
        "Labels on bars show locked V2.2 (V22_ADD_A2). Macro F1: V2 83.73% | V2.1 85.41% | V2.2 85.61% "
        "(95% CI V2.2−V2.1: [-0.39, +1.07 pp]). Reused test set (2nd use after V2.1).",
        ha="center", fontsize=8.1, color="#555555", style="italic",
    )
    save_fig(fig, "fig2_v22_per_class_f1_test.png")

    # -------------------------------------------------------------------------
    # Figure 3: Clean-vs-Blind Selective Prediction & Confidence Tiers
    # -------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.28})
    clean_axes(ax1)
    clean_axes(ax2)

    # Panel A: Clean Spatial Test selective accuracy-vs-coverage curve
    for m, label, col, mk, ls in [
        ("V21_ENS_PRIMARY", "V2.1 Locked", C_V21, "o", "--"),
        ("V22_ENS_PRIMARY", "V2.2 Locked", C_V22, "s", "-"),
    ]:
        sub = sel_df[sel_df["model"] == m].sort_values("coverage")
        ax1.plot(100.0 * sub["coverage"], 100.0 * sub["accuracy"], color=col, marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5, label=label)
    s22 = sel_df[sel_df["model"] == "V22_ENS_PRIMARY"].set_index("threshold")
    for thr, dx, dy in [(0.7, -26, -2.4), (0.9, -14, -2.5)]:
        cx = 100.0 * s22.loc[thr, "coverage"]
        cy = 100.0 * s22.loc[thr, "accuracy"]
        ax1.annotate(
            f"thr={thr:.2f}\n{cy:.1f}% @ {cx:.1f}% cov",
            xy=(cx, cy), xytext=(cx + dx, cy + dy),
            fontsize=8.0, fontweight="bold", color="#9A3412",
            arrowprops=dict(arrowstyle="->", color="#9A3412", lw=0.9),
            bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85),
        )
    ax1.axhline(90.0, color="#B91C1C", linestyle=":", linewidth=1.2, label="90% target")
    ax1.set_xlabel("Coverage — Accepted Pixels (%)")
    ax1.set_ylabel("Accuracy on Accepted Pixels (%)")
    ax1.set_xlim(47, 103)
    ax1.set_ylim(84, 99.5)
    ax1.set_title("A. Clean Spatial Test Selective Curve")
    ax1.legend(loc="lower left", fontsize=8.6)

    # Panel B: Mixed AI Blind accuracy stratified by interpreter confidence
    tiers = [
        ("conf=1\n(n=286, 56%)", "conf1_oa"),
        ("All Blind\n(n=510, 100%)", "blind_oa"),
        ("conf≥2\n(n=224, 44%)", "conf23_oa"),
        ("conf=3\n(n=63, 12%)", "conf3_oa"),
    ]
    xt = np.arange(len(tiers))
    wt = 0.34
    for i, (m, label, col) in enumerate([
        ("V21_ENS_PRIMARY", "V2.1 Locked", C_V21),
        ("V22_ENS_PRIMARY", "V2.2 Locked", C_V22),
    ]):
        vs = [100.0 * b_by[m][col_k] for _, col_k in tiers]
        bars = ax2.bar(xt + (i - 0.5) * wt, vs, width=wt * 0.92, color=col, edgecolor="white", label=label)
        for b, v in zip(bars, vs):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax2.axhline(90.0, color="#B91C1C", linestyle=":", linewidth=1.2)
    ax2.set_xticks(xt)
    ax2.set_xticklabels([t[0] for t in tiers], fontsize=8.3)
    ax2.set_ylabel("10-Class Accuracy (%)")
    ax2.set_ylim(40, 107)
    ax2.set_title("B. Mixed AI Blind by Label Confidence")
    ax2.legend(loc="upper left", fontsize=8.6)

    fig.suptitle("Clean-vs-Blind Selective Prediction & Confidence Breakdown", fontsize=13, fontweight="bold", y=1.01)
    fig.text(
        0.5, -0.03,
        "Note: Panel A thresholds max(p) on clean Spatial Test (reused 2nd time). Panel B groups the 510 AI-interpreted Blind sites by label confidence.",
        ha="center", fontsize=8.1, color="#555555", style="italic",
    )
    save_fig(fig, "fig3_selective_prediction_curve.png")

    # -------------------------------------------------------------------------
    # Figure 4: 95% Conformal Shortlist Coverage — Clean Test vs Mixed Blind
    # -------------------------------------------------------------------------
    methods = ["LAC", "APS", "Block-LAC", "Block-APS"]
    uq95 = uq_df[uq_df["alpha"] == 0.05]

    fig, ax = plt.subplots(figsize=(9.8, 5.2))
    clean_axes(ax)
    xm = np.arange(len(methods))
    wm = 0.19
    series = [
        ("V21_ENS_PRIMARY", "test",  "V2.1 — Clean Test",  C_V21, ""),
        ("V22_ENS_PRIMARY", "test",  "V2.2 — Clean Test",  C_V22, ""),
        ("V21_ENS_PRIMARY", "blind", "V2.1 — Mixed Blind", "#74ADD1", "//"),
        ("V22_ENS_PRIMARY", "blind", "V2.2 — Mixed Blind", "#F4A582", "//"),
    ]
    for i, (m, sp, label, col, hatch) in enumerate(series):
        vals, sizes = [], []
        for meth in methods:
            row = uq95[(uq95["model"] == m) & (uq95["split"] == sp) & (uq95["method"] == meth)].iloc[0]
            vals.append(100.0 * row["point_coverage"])
            sizes.append(row["mean_set_size"])
        bars = ax.bar(xm + (i - 1.5) * wm, vals, width=wm * 0.92, color=col, hatch=hatch, edgecolor="#333333", linewidth=0.5, label=label)
        for b, v, sz in zip(bars, vals, sizes):
            ax.text(
                b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%\n({sz:.2f})",
                ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#222222",
            )

    ax.axhline(95.0, color="#B91C1C", linestyle="--", linewidth=1.3, label="95% nominal target")
    ax.set_xticks(xm)
    ax.set_xticklabels(methods, fontsize=10.5)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_ylim(72, 106.5)
    ax.set_title("95% Conformal Shortlist Coverage: Clean Spatial Test vs Mixed AI Blind", pad=42)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.3)
    fig.text(
        0.5, -0.02,
        "Labels show coverage % and (mean shortlist size). Thresholds calibrated strictly on 40 untouched pure-cell calibration blocks (6,453 pts).\n"
        "Calibration-block coverage is NOT guaranteed on mixed sites (e.g., LAC 95%: 95.8% clean Test vs 80.2% mixed Blind).",
        ha="center", fontsize=8.0, color="#555555", style="italic",
    )
    save_fig(fig, "fig4_shortlist_coverage_clean_vs_blind.png")

    # -------------------------------------------------------------------------
    # Figure 5: Blind Water -> Fallow Error Count (out of 70 Water sites)
    # -------------------------------------------------------------------------
    entries = [
        ("v22_a2_winner_3s", "V2.2 A2 Winner (TerraMind, single)*", C_HYP, True),
        ("v22_a1_winner_3s", "V2.2 A1 Winner (ConvNeXt, single)*",  C_HYP, True),
        ("V22_MIXED_ONLY",   "V2.2 Mixed-Only (2-model)*",          C_HYP, True),
        ("v2_dynlocal",      "V2 Locked (DynamicLocal)",            C_V2,  False),
        ("V22_ENS_PRIMARY",  "V2.2 Locked (V22_ADD_A2)",            C_V22, False),
        ("V21_ENS_PRIMARY",  "V2.1 Locked (TOP5_EQ_LOGIT)",         C_V21, False),
    ]
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    clean_axes(ax)
    ye = np.arange(len(entries))
    cnts = [int(b_by[m]["water_to_fallow_of_70"]) for m, _, _, _ in entries]
    cols = [c for _, _, c, _ in entries]
    hatches = ["//" if is_h else "" for _, _, _, is_h in entries]
    bars = ax.barh(ye, cnts, height=0.62, color=cols, edgecolor="#333333", linewidth=0.6)
    for b, h, cnt in zip(bars, hatches, cnts):
        if h:
            b.set_hatch(h)
        ax.text(cnt + 0.5, b.get_y() + b.get_height() / 2, f"{cnt} / 70 ({100*cnt/70:.1f}%)", va="center", fontsize=9.0, fontweight="bold", color="#222222")

    ax.axhline(2.5, color="#888888", linestyle="--", linewidth=0.9)
    ax.set_yticks(ye)
    ax.set_yticklabels([lbl for _, lbl, _, _ in entries], fontsize=9.5)
    ax.set_xlabel("Water Sites Misclassified as Fallow/Barren (out of 70)")
    ax.set_xlim(0, 46)
    ax.set_title("Mixed AI Blind: Water → Fallow/Barren Error Count", pad=32)
    h_leg = [
        mpatches.Patch(facecolor=C_V22, edgecolor="#333333", label="Locked primary models"),
        mpatches.Patch(facecolor=C_HYP, edgecolor="#333333", hatch="//", label="*Hypothesis references only (NOT promoted)"),
    ]
    ax.legend(handles=h_leg, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.5)
    fig.text(
        0.5, -0.03,
        "No switch from locked V22_ENS_PRIMARY based on reused blind scores. Lower Water→Fallow counts for context-paste models\n"
        "are kept strictly as hypotheses to test on the fresh 400-site human-labelled Task C benchmark.",
        ha="center", fontsize=8.0, color="#555555", style="italic",
    )
    save_fig(fig, "fig5_blind_water_to_fallow.png")

    manifest = {
        "status": "OK",
        "source_kernel": "daneshselwal/singrauli-v22-eval-holdout",
        "npz_opened": False,
        "holdout_rescored": False,
        "v22_primary_strategy": summary["v22_primary_strategy"],
        "figures": saved,
    }
    (OUT / "figures_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("DONE make_v22_figures ->", len(saved), "PNGs saved.", flush=True)


if __name__ == "__main__":
    main()
