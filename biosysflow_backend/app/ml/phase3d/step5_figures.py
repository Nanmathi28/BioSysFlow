"""
Phase 3D Step 5 (Phase K):
  Generates all 15 publication-quality figures on a uniform canvas (7.50 x 4.80 in ->
  6000 x 3840 px RGB 800-DPI LZW TIFF + genuine vector SVG with editable text),
  verifies every TIFF & SVG file via Pillow and XML parsing, and saves
  reports/phase3d_validation/figures/phase3d_figure_manifest.csv.

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d\\step5_figures.py
"""
from __future__ import annotations

import io
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from phase3d_common import (  # noqa: E402
    COPRAS_DIR,
    FIG_ROOT,
    MODEL_META_MAP,
    OPS_DIR,
    PRED_DIR,
    ROBUST_DIR,
    SEGMENTS_ORDER,
    STAT_DIR,
    SVG_DIR,
    TIFF_DIR,
    collect_immutable_hashes,
)

DPI_TARGET = 800
CANVAS_W_IN = 7.50
CANVAS_H_IN = 4.80
EXPECTED_PX_W = int(round(CANVAS_W_IN * DPI_TARGET))  # 6000
EXPECTED_PX_H = int(round(CANVAS_H_IN * DPI_TARGET))  # 3840

PALETTE_TYPE = {
    "Non-ML": "#0f766e",   # Deep teal
    "ML": "#2563eb",       # Royal blue
}

PALETTE_FAMILY = {
    "Intermittent": "#0f766e",
    "Baseline": "#0284c7",
    "Statistical": "#6366f1",
    "Decision-Tree": "#2563eb",
    "Boosting": "#d97706",
    "Simple Regression": "#64748b",
}


def apply_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.4,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#d1d5db",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "grid.color": "#e5e7eb",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    })


def save_and_verify_dual(fig: plt.Figure, stem: str, caption: str) -> dict[str, Any]:
    tiff_path = os.path.join(TIFF_DIR, f"{stem}.tiff")
    svg_path = os.path.join(SVG_DIR, f"{stem}.svg")

    fig.savefig(svg_path, format="svg", facecolor="white")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI_TARGET, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    with Image.open(buf) as im:
        rgb = im.convert("RGB")
        rgb.save(tiff_path, format="TIFF", compression="tiff_lzw", dpi=(DPI_TARGET, DPI_TARGET))

    with Image.open(tiff_path) as chk:
        chk.load()
        fmt, mode, (w, h) = chk.format, chk.mode, chk.size
        dpi = chk.info.get("dpi", (0, 0))
        comp = chk.info.get("compression", "")

    assert fmt == "TIFF" and mode == "RGB" and comp == "tiff_lzw"
    assert (w, h) == (EXPECTED_PX_W, EXPECTED_PX_H), f"{stem}: {(w, h)} != {(EXPECTED_PX_W, EXPECTED_PX_H)}"
    assert dpi[0] >= DPI_TARGET and dpi[1] >= DPI_TARGET

    root = ET.parse(svg_path).getroot()
    assert root.tag.endswith("svg")
    with open(svg_path, "r", encoding="utf-8") as f:
        svg_txt = f.read().lower()
    assert ("<path" in svg_txt or "<rect" in svg_txt) and ("<image" not in svg_txt), f"SVG not genuine vector: {stem}"

    return {
        "figure_id": stem.split("_")[0],
        "stem": stem,
        "tiff_file": f"tiff/{stem}.tiff",
        "svg_file": f"svg/{stem}.svg",
        "width_px": w,
        "height_px": h,
        "dpi_x": round(float(dpi[0]), 1),
        "dpi_y": round(float(dpi[1]), 1),
        "color_mode": mode,
        "compression": comp,
        "tiff_size_mb": round(os.path.getsize(tiff_path) / (1024 * 1024), 2),
        "svg_size_kb": round(os.path.getsize(svg_path) / 1024, 1),
        "svg_genuine_vector": True,
        "caption": caption,
        "status": "PASS",
    }


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs(TIFF_DIR, exist_ok=True)
    os.makedirs(SVG_DIR, exist_ok=True)
    apply_pub_style()
    hashes_before = collect_immutable_hashes()

    df_sum = pd.read_csv(os.path.join(PRED_DIR, "phase3d_common_benchmark_summary.csv")).sort_values("WAPE").reset_index(drop=True)
    df_pred = pd.read_csv(
        os.path.join(PRED_DIR, "phase3d_prediction_level_results.csv"),
        dtype={"sku_id": str, "model_name": str, "abc_xyz_train": str},
        low_memory=False,
    )
    df_wil = pd.read_csv(os.path.join(STAT_DIR, "phase3d_wilcoxon_results.csv"))
    df_fr = pd.read_csv(os.path.join(STAT_DIR, "phase3d_friedman_results.csv"))
    df_cop_rank = pd.read_csv(os.path.join(COPRAS_DIR, "phase3d_copras_ranking.csv"))
    df_cop_sens = pd.read_csv(os.path.join(COPRAS_DIR, "phase3d_copras_sensitivity.csv"))
    df_seg = pd.read_csv(os.path.join(ROBUST_DIR, "phase3d_segment_comparison.csv"))
    df_hor = pd.read_csv(os.path.join(ROBUST_DIR, "phase3d_horizon_comparison.csv"))
    df_zero = pd.read_csv(os.path.join(ROBUST_DIR, "phase3d_zero_demand_analysis.csv"))
    df_ops = pd.read_csv(os.path.join(OPS_DIR, "phase3d_operational_benchmark.csv"))

    manifest: list[dict[str, Any]] = []

    # 1. Overall 16-Model CV Comparison
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    d1 = df_sum.iloc[::-1]
    colors = [PALETTE_FAMILY[f] for f in d1["family"]]
    bars = ax.barh(d1["model"], d1["WAPE"], color=colors, height=0.72, alpha=0.92)
    for b, v in zip(bars, d1["WAPE"]):
        ax.text(v + 0.4, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=7.0)
    ax.set_xlim(0, float(d1["WAPE"].max()) * 1.38)
    ax.set_xlabel("Pooled Expanding-Window CV WAPE (%) — Lower is Better")
    fig.suptitle("Fig 1. Overall Forecasting CV WAPE Across All 16 Models (Weeks 19–30, n=5,921)", fontsize=9.2, fontweight="bold", y=0.96)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in PALETTE_FAMILY.items()]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.99, 0.99), ncol=2, fontsize=6.5)
    ax.grid(axis="x", alpha=0.5)
    fig.subplots_adjust(left=0.23, right=0.96, top=0.89, bottom=0.12)
    manifest.append(save_and_verify_dual(fig, "fig01_overall_model_comparison", "Pooled CV WAPE (%) across all 16 models on identical 5,921 A+B SKU-weeks."))

    # 2. ML-Only 8-Model Comparison (CV WAPE & RMSE)
    ml_d = df_sum[df_sum["model_type"] == "ML"].sort_values("WAPE").reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(CANVAS_W_IN, CANVAS_H_IN), sharey=True)
    ml_rev = ml_d.iloc[::-1]
    c_ml = [PALETTE_FAMILY[f] for f in ml_rev["family"]]
    b1 = ax1.barh(ml_rev["model"], ml_rev["WAPE"], color=c_ml, height=0.64)
    for b, v in zip(b1, ml_rev["WAPE"]):
        ax1.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=7.0)
    ax1.set_xlim(0, float(ml_rev["WAPE"].max()) * 1.16)
    ax1.set_xlabel("Pooled CV WAPE (%)")
    ax1.set_title("CV WAPE (%)")
    ax1.grid(axis="x", alpha=0.5)

    b2 = ax2.barh(ml_rev["model"], ml_rev["RMSE"], color=c_ml, height=0.64, alpha=0.80)
    for b, v in zip(b2, ml_rev["RMSE"]):
        ax2.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=7.0)
    ax2.set_xlim(0, float(ml_rev["RMSE"].max()) * 1.15)
    ax2.set_xlabel("Pooled CV RMSE (units)")
    ax2.set_title("CV RMSE (units)")
    ax2.grid(axis="x", alpha=0.5)
    fig.suptitle("Fig 2. Machine-Learning Benchmark Leaderboard Across 8 Supervised Algorithms (CV Weeks 19–30)", fontsize=10, fontweight="bold")
    fig.subplots_adjust(left=0.22, right=0.97, top=0.84, bottom=0.14, wspace=0.12)
    manifest.append(save_and_verify_dual(fig, "fig02_ml_only_comparison", "CV WAPE (%) and RMSE across the 8 tuned ML algorithms on Class A+B."))

    # 3. Fold-Wise Performance Across Folds 1..4
    lead_models = ["tsb", "ets_guarded", "croston_classic", "moving_avg_4w", "extra_trees", "random_forest", "xgboost"]
    fold_labels = {1: "Fold 1\n(Wk 19–21)", 2: "Fold 2\n(Wk 22–24)", 3: "Fold 3\n(Wk 25–27)", 4: "Fold 4\n(Wk 28–30)"}
    line_styles = {"tsb": ("#0f766e", "-", "o", 2.2), "ets_guarded": ("#6366f1", "--", "s", 1.5), "croston_classic": ("#14b8a6", "-.", "^", 1.5), "moving_avg_4w": ("#0284c7", ":", "D", 1.7), "extra_trees": ("#2563eb", "-", "v", 1.8), "random_forest": ("#1d4ed8", "--", "P", 1.5), "xgboost": ("#d97706", "-", "*", 1.7)}
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    for m in lead_models:
        sub = df_pred[df_pred["model_name"] == m]
        fw = [100.0 * sub[sub["fold"] == f]["absolute_error"].sum() / sub[sub["fold"] == f]["actual_demand"].sum() for f in [1, 2, 3, 4]]
        col, ls, mk, lw = line_styles[m]
        ax.plot([1, 2, 3, 4], fw, label=m, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=5)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels([fold_labels[i] for i in [1, 2, 3, 4]])
    ax.set_ylabel("Fold CV WAPE (%)")
    ax.set_title("Fig 3. Cross-Fold Stability Across Chronological Expanding CV Folds (Leading Models)")
    ax.legend(ncol=2, loc="upper right", fontsize=7.2)
    ax.grid(alpha=0.5)
    fig.subplots_adjust(left=0.11, right=0.96, top=0.89, bottom=0.16)
    manifest.append(save_and_verify_dual(fig, "fig03_fold_wise_performance", "Fold-by-fold WAPE trajectory across expanding CV folds 1–4."))

    # 4. Paired Model Error Comparison (SKU-level MAE diff: TSB - Challenger)
    sku_mae = df_pred.groupby(["model_name", "sku_id"], as_index=False)["absolute_error"].mean().pivot(index="sku_id", columns="model_name", values="absolute_error")
    chals_4 = ["croston_classic", "moving_avg_4w", "ets_guarded", "extra_trees", "random_forest", "xgboost", "ridge_regression"]
    diffs_4 = [sku_mae["tsb"].to_numpy() - sku_mae[c].to_numpy() for c in chals_4]
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    ax.boxplot(diffs_4, tick_labels=[c.replace("_", "\n") for c in chals_4], showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#ccfbf1", color="#0f766e"), medianprops=dict(color="#b91c1c", linewidth=1.6))
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.1, label="Parity (0 difference)")
    ax.set_ylabel("Paired SKU-MAE Diff: MAE(TSB) - MAE(Challenger)\n(Below 0 = TSB Lower Error)")
    ax.set_title("Fig 4. Paired SKU-Level Error Differences Across N=508 Paired SKUs (Outliers Hidden)")
    ax.grid(axis="y", alpha=0.5)
    ax.legend(loc="lower left")
    fig.subplots_adjust(left=0.13, right=0.96, top=0.89, bottom=0.18)
    manifest.append(save_and_verify_dual(fig, "fig04_paired_error_comparison", "IQR distribution of paired SKU MAE differences (TSB minus each key challenger)."))

    # 5. Statistical Significance Summary (-log10 Holm p)
    prim_w = df_wil[df_wil["comparison_group"] == "primary_vs_tsb"].copy()
    prim_w["neg_log10_holm"] = -prim_w["ln_holm_primary_p"] / math.log(10.0)
    prim_s = prim_w.sort_values("neg_log10_holm", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    bars = ax.barh(prim_s["model_b"], prim_s["neg_log10_holm"], color="#0f766e", height=0.68, alpha=0.9)
    thr = -math.log10(0.05)
    ax.axvline(thr, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Holm alpha = 0.05 (-log10 = {thr:.2f})")
    for b, val in zip(bars, prim_s["neg_log10_holm"]):
        ax.text(val + 0.8, b.get_y() + b.get_height() / 2, f"{val:.1f}", va="center", fontsize=6.9)
    ax.set_xlim(0, float(prim_s["neg_log10_holm"].max()) * 1.12)
    ax.set_xlabel(r"$-\log_{10}(\mathrm{Holm\text{-}adjusted\ } p\text{-value})$  (All 15/15 Reject Equal SKU-MAE Null)")
    fig.suptitle("Fig 5. Holm-Adjusted Wilcoxon Significance: TSB vs 15 Challengers (N=508 Paired SKUs)", fontsize=9.1, fontweight="bold", y=0.96)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.5)
    fig.subplots_adjust(left=0.23, right=0.96, top=0.88, bottom=0.14)
    manifest.append(save_and_verify_dual(fig, "fig05_statistical_significance_summary", "Holm-adjusted paired Wilcoxon significance across 15 TSB vs challenger comparisons."))

    # 6. Effect Size & Bootstrap WAPE CI Comparison
    prim_e = prim_w.sort_values("rank_biserial_r", ascending=True).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(CANVAS_W_IN, CANVAS_H_IN), sharey=True)
    ax1.barh(prim_e["model_b"], prim_e["rank_biserial_r"], color="#0d9488", height=0.68)
    ax1.axvline(0.0, color="black", lw=0.9)
    ax1.axvline(-0.3, color="#6b7280", linestyle=":", lw=0.9, label="|r|=0.3 (medium)")
    ax1.set_xlabel("Matched-Pairs Rank-Biserial r\n(Negative = TSB Lower SKU-MAE)")
    ax1.set_title("Rank-Biserial Effect Size")
    ax1.legend(loc="upper left", fontsize=6.8)
    ax1.grid(axis="x", alpha=0.5)

    y_pos = np.arange(len(prim_e))
    wdiff = prim_e["pooled_wape_diff_pp"].to_numpy()
    err_lo = wdiff - prim_e["wape_diff_ci95_low"].to_numpy()
    err_hi = prim_e["wape_diff_ci95_high"].to_numpy() - wdiff
    ax2.errorbar(wdiff, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#1d4ed8", ecolor="#93c5fd", elinewidth=2.0, capsize=3, markersize=4)
    ax2.axvline(0.0, color="#dc2626", linestyle="--", lw=1.1)
    ax2.set_xlabel("Pooled WAPE Diff (pp): TSB - Challenger\n(10,000 SKU-Cluster Bootstrap 95% CI)")
    ax2.set_title("Cluster-Bootstrap WAPE Diff (pp)")
    ax2.grid(axis="x", alpha=0.5)
    fig.suptitle("Fig 6. Practical Effect Sizes and 95% SKU-Cluster Bootstrap CIs (TSB vs Challengers)", fontsize=9.8, fontweight="bold")
    fig.subplots_adjust(left=0.22, right=0.97, top=0.84, bottom=0.17, wspace=0.10)
    manifest.append(save_and_verify_dual(fig, "fig06_effect_size_comparison", "Matched-pairs rank-biserial r and 95% SKU-cluster bootstrap WAPE CIs."))

    # 7. Friedman Post-Hoc Average Rank & Nemenyi CD Plot
    fr_ranks = df_fr[df_fr["analysis"] == "Model_Average_Friedman_Rank"].sort_values("avg_friedman_rank_mae_508").reset_index(drop=True)
    cd_val = float(df_fr.iloc[0]["nemenyi_CD_alpha05"])
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    y_r = np.arange(len(fr_ranks))[::-1]
    c_r = [PALETTE_TYPE[t] for t in fr_ranks["model_type"]]
    ax.hlines(y_r, fr_ranks["avg_friedman_rank_mae_508"] - cd_val / 2.0, fr_ranks["avg_friedman_rank_mae_508"] + cd_val / 2.0, color="#94a3b8", lw=2.2)
    ax.scatter(fr_ranks["avg_friedman_rank_mae_508"], y_r, c=c_r, s=36, zorder=4)
    ax.axvline(float(fr_ranks.iloc[0]["avg_friedman_rank_mae_508"]) + cd_val, color="#dc2626", linestyle="--", lw=1.1, label=f"TSB Avg Rank + CD ({cd_val:.2f})")
    ax.set_yticks(y_r)
    ax.set_yticklabels(fr_ranks["model"])
    ax.set_xlabel("Average Friedman Rank Across N=508 SKUs (1 = Lowest SKU MAE; Bars = +/- CD/2)")
    fig.suptitle(f"Fig 7. Friedman Omnibus Ranks & Nemenyi Critical Difference (CD={cd_val:.3f}, alpha=0.05)", fontsize=9.2, fontweight="bold", y=0.96)
    handles7 = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=v, markersize=6, label=k) for k, v in PALETTE_TYPE.items()] + [ax.get_legend_handles_labels()[0][0]]
    ax.legend(handles=handles7, loc="upper right", fontsize=7.0)
    ax.grid(axis="x", alpha=0.5)
    fig.subplots_adjust(left=0.22, right=0.96, top=0.88, bottom=0.14)
    manifest.append(save_and_verify_dual(fig, "fig07_friedman_posthoc_comparison", "Average Friedman ranks across 508 SKUs with Nemenyi CD intervals."))

    # 8. COPRAS Final Ranking (Utility Degree U_i)
    c_rev = df_cop_rank.sort_values("U_utility_degree_pct", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    bars = ax.barh(c_rev["model"], c_rev["U_utility_degree_pct"], color=[PALETTE_FAMILY[f] for f in c_rev["family"]], height=0.70, alpha=0.92)
    for b, u, rnk in zip(bars, c_rev["U_utility_degree_pct"], c_rev["copras_rank"]):
        ax.text(u + 1.0, b.get_y() + b.get_height() / 2, f"#{int(rnk)} ({u:.1f}%)", va="center", fontsize=6.9)
    ax.set_xlim(0, 118)
    ax.set_xlabel("COPRAS Relative Utility Degree U_i (%) — Higher is Better")
    fig.suptitle("Fig 8. COPRAS Ranking Under Primary Weights (W1: 70% Predictive / 30% Operational)", fontsize=9.2, fontweight="bold", y=0.96)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in PALETTE_FAMILY.items()], loc="lower right", ncol=2, fontsize=6.8)
    ax.grid(axis="x", alpha=0.5)
    fig.subplots_adjust(left=0.23, right=0.96, top=0.88, bottom=0.13)
    manifest.append(save_and_verify_dual(fig, "fig08_copras_final_ranking", "COPRAS utility degree Ui (%) across all 16 models under W1 primary weights."))

    # 9. COPRAS Weight Sensitivity Across W1..W5
    w_cols = ["W1_Primary_rank", "W2_Accuracy_Focused_rank", "W3_Balanced_50_50_rank", "W4_Operational_Focused_rank", "W5_Sensitivity_With_RMSE_rank"]
    w_lbls = ["W1\nPrimary", "W2\nAccuracy\n(85/15)", "W3\nBalanced\n(50/50)", "W4\nOperational\n(35/65)", "W5\n+RMSE"]
    top8_cop = df_cop_sens.sort_values("W1_Primary_rank").head(8)
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    cop_palette = {"croston_classic": "#0284c7", "moving_avg_4w": "#f97316", "tsb": "#0f766e", "naive_last_week": "#16a34a", "ridge_regression": "#dc2626", "extra_trees": "#2563eb", "random_forest": "#7c3aed", "decision_tree": "#9333ea"}
    for _, row in top8_cop.iterrows():
        ranks_w = [int(row[c]) for c in w_cols]
        col = cop_palette.get(row["model"], "#64748b")
        lw = 2.4 if row["model"] == "tsb" else 1.5
        ax.plot(range(len(w_cols)), ranks_w, marker="o", linewidth=lw, label=f"{row['model']} (#{min(ranks_w)}..#{max(ranks_w)})", color=col)
    ax.invert_yaxis()
    ax.set_yticks(range(1, 17))
    ax.set_xticks(range(len(w_cols)))
    ax.set_xticklabels(w_lbls)
    ax.set_ylabel("COPRAS Rank (1 = Best)")
    fig.suptitle("Fig 9. COPRAS Rank Sensitivity Across Five Weight Configurations (Top 8 Models)", fontsize=9.2, fontweight="bold", y=0.96)
    ax.legend(loc="lower right", ncol=2, fontsize=6.7)
    ax.grid(alpha=0.45)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.88, bottom=0.16)
    manifest.append(save_and_verify_dual(fig, "fig09_copras_weight_sensitivity", "COPRAS rank stability for top 8 alternatives across weight configurations W1..W5."))

    # 10. Actual vs Predicted Demand (CV log1p: TSB vs Best ML extra_trees)
    sub_tsb = df_pred[df_pred["model_name"] == "tsb"]
    sub_et = df_pred[df_pred["model_name"] == "extra_trees"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(CANVAS_W_IN, CANVAS_H_IN), sharey=True)
    for ax_c, sub_c, col, ttl in [
        (ax1, sub_tsb, "#0f766e", "TSB (a=0.20, b=0.20) — CV WAPE 34.27%"),
        (ax2, sub_et, "#2563eb", "Extra Trees (Best ML) — CV WAPE 35.49%"),
    ]:
        lx = np.log1p(sub_c["actual_demand"].to_numpy())
        ly = np.log1p(sub_c["predicted_demand"].to_numpy())
        ax_c.scatter(lx, ly, alpha=0.18, s=7, color=col, edgecolors="none")
        lm = max(float(lx.max()), float(ly.max())) * 1.03
        ax_c.plot([0, lm], [0, lm], "r--", lw=1.0, label="y = x")
        ax_c.set_title(ttl)
        ax_c.set_xlabel("log1p(Actual Weekly Dispensing)")
        ax_c.legend(loc="upper left", fontsize=7.0)
        ax_c.grid(alpha=0.35)
    ax1.set_ylabel("log1p(Predicted Weekly Dispensing)")
    fig.suptitle("Fig 10. Out-of-Fold CV Actual vs Predicted Weekly Dispensing (n=5,921 SKU-Weeks)", fontsize=9.8, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.14, wspace=0.08)
    manifest.append(save_and_verify_dual(fig, "fig10_actual_vs_predicted", "CV out-of-fold log1p actual vs predicted scatter comparing TSB and Extra Trees."))

    # 11. Residual Analysis (Signed error boxplots + Pct Bias across top models)
    top8_names = ["tsb", "ets_guarded", "croston_classic", "moving_avg_4w", "extra_trees", "random_forest", "xgboost", "croston_sba"]
    res_list = [df_pred[df_pred["model_name"] == m]["signed_error"].to_numpy() for m in top8_names]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(CANVAS_W_IN, CANVAS_H_IN))
    ax1.boxplot(res_list, tick_labels=[m.replace("_", "\n") for m in top8_names], showfliers=False, patch_artist=True,
                boxprops=dict(facecolor="#e0f2fe", color="#0369a1"), medianprops=dict(color="#b91c1c", lw=1.3))
    ax1.axhline(0.0, color="black", linestyle="--", lw=1.0)
    ax1.set_ylabel("Signed Residual (Pred - Actual, units)")
    ax1.set_title("Residual IQR (Outliers Hidden)")
    ax1.tick_params(axis="x", labelsize=6.3)
    ax1.grid(axis="y", alpha=0.45)

    pb_vals = [float(df_sum[df_sum["model"] == m]["Pct_Bias"].iloc[0]) for m in top8_names]
    c_pb = ["#0f766e" if MODEL_META_MAP[m]["type"] == "Non-ML" else "#2563eb" for m in top8_names]
    ax2.barh(top8_names[::-1], pb_vals[::-1], color=c_pb[::-1], height=0.65)
    ax2.axvline(0.0, color="black", lw=1.0)
    ax2.set_xlabel("Volume-Weighted Percentage Bias (%)")
    ax2.set_title("CV Percentage Bias (%)")
    ax2.grid(axis="x", alpha=0.45)
    fig.suptitle("Fig 11. Residual Distribution and Systematic Bias Across Leading Candidates (CV Weeks 19–30)", fontsize=9.5, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.84, bottom=0.18, wspace=0.38)
    manifest.append(save_and_verify_dual(fig, "fig11_residual_analysis", "Residual IQR and aggregate percentage bias across 8 leading candidates."))

    # 12. Zero-Demand Performance (Zero-actual MAE vs Positive-actual MAE)
    z_top = df_zero[df_zero["model"].isin(["tsb", "ets_guarded", "croston_classic", "moving_avg_4w", "extra_trees", "random_forest", "xgboost", "hist_gradient_boosting"])].copy()
    z_top = z_top.sort_values("zero_week_MAE").reset_index(drop=True)
    x_z = np.arange(len(z_top))
    w_bar = 0.36
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    ax.bar(x_z - w_bar / 2, z_top["zero_week_MAE"], width=w_bar, color="#f59e0b", label="Zero-Actual Weeks (y=0, n=1,505)")
    ax.bar(x_z + w_bar / 2, z_top["pos_week_MAE"], width=w_bar, color="#0f766e", label="Positive-Actual Weeks (y>0, n=4,416)")
    ax.set_xticks(x_z)
    ax.set_xticklabels([m.replace("_", "\n") for m in z_top["model"]], fontsize=6.9)
    ax.set_ylabel("Mean Absolute Error (units)")
    ax.set_title("Fig 12. Performance Split: Zero Recorded Dispensing Weeks vs Positive Dispensing Weeks")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.45)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.17)
    manifest.append(save_and_verify_dual(fig, "fig12_zero_demand_performance", "MAE breakdown comparing zero-dispensing weeks (y=0) against positive weeks (y>0)."))

    # 13. Segment-Level Performance Heatmap (AX..BZ) using genuine vector pcolormesh
    hm_models = ["tsb", "ets_guarded", "croston_classic", "moving_avg_4w", "extra_trees", "random_forest", "xgboost"]
    seg_piv = df_seg[df_seg["model"].isin(hm_models)].pivot(index="segment", columns="model", values="WAPE").reindex(SEGMENTS_ORDER)[hm_models]
    mat_hm = seg_piv.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    im = ax.pcolormesh(np.clip(mat_hm, 0, 120.0), cmap="YlGnBu", vmin=15, vmax=120, edgecolors="white", linewidth=0.6)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(hm_models)) + 0.5)
    ax.set_xticklabels([m.replace("_", "\n") for m in hm_models], fontsize=7.1)
    ax.set_yticks(np.arange(len(SEGMENTS_ORDER)) + 0.5)
    ax.set_yticklabels(SEGMENTS_ORDER)
    for i in range(len(SEGMENTS_ORDER)):
        for j in range(len(hm_models)):
            v = mat_hm[i, j]
            txt_c = "white" if min(v, 120.0) > 72 else "#111827"
            ax.text(j + 0.5, i + 0.5, f"{v:.1f}%", ha="center", va="center", color=txt_c, fontsize=7.0, fontweight="bold" if j == 0 else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.solids.set_rasterized(False)
    cbar.set_label("CV WAPE (%) [clipped at 120% color scale]")
    ax.set_title("Fig 13. Training-Defined ABC–XYZ Segment CV WAPE (%) Heatmap Across Top Models")
    fig.subplots_adjust(left=0.08, right=0.90, top=0.89, bottom=0.16)
    manifest.append(save_and_verify_dual(fig, "fig13_segment_level_performance", "CV WAPE (%) across ABC-XYZ segments AX..BZ (color scale capped at 120% for contrast)."))

    # 14. Rolling 1w vs Fixed-Origin 8w Horizon Comparison (Post-Selection Holdout Diagnostic)
    hor_top = df_hor[df_hor["model"].isin(["tsb", "moving_avg_4w", "croston_classic", "ets_guarded", "extra_trees", "random_forest", "xgboost", "croston_sba"])].sort_values("fix_8w_WAPE").reset_index(drop=True)
    xh = np.arange(len(hor_top))
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    ax.bar(xh - w_bar / 2, hor_top["roll_1w_WAPE"], width=w_bar, color="#0f766e", label="Rolling 1-Week-Ahead (Holdout Wk 31–38)")
    ax.bar(xh + w_bar / 2, hor_top["fix_8w_WAPE"], width=w_bar, color="#d97706", label="Fixed-Origin 8-Week Recursive (Origin = Wk 30)")
    for xi, r1, r8 in zip(xh, hor_top["roll_1w_WAPE"], hor_top["fix_8w_WAPE"]):
        ax.text(xi - w_bar / 2, r1 + 0.5, f"{r1:.1f}", ha="center", fontsize=6.4)
        ax.text(xi + w_bar / 2, r8 + 0.5, f"{r8:.1f}", ha="center", fontsize=6.4)
    ax.set_xticks(xh)
    ax.set_xticklabels([m.replace("_", "\n") for m in hor_top["model"]], fontsize=6.9)
    ax.set_ylim(0, float(hor_top["fix_8w_WAPE"].max()) * 1.15)
    ax.set_ylabel("Holdout Diagnostic WAPE (%)")
    ax.set_title("Fig 14. Horizon Robustness: Rolling 1-Week vs Fixed-Origin 8-Week (Post-Selection Diagnostic ONLY)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.45)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.17)
    manifest.append(save_and_verify_dual(fig, "fig14_rolling_vs_fixed_origin", "Post-selection holdout comparison of rolling 1w vs fixed-origin 8w recursive horizons."))

    # 15. Computational Efficiency Pareto (Pred Latency vs CV WAPE)
    eff_df = df_sum.merge(df_ops[["model", "cohort_pred_ms", "deployment_complexity_score"]], on="model")
    fig, ax = plt.subplots(figsize=(CANVAS_W_IN, CANVAS_H_IN))
    for mtype, col, mk in [("Non-ML", "#0f766e", "o"), ("ML", "#2563eb", "s")]:
        sub_e = eff_df[eff_df["model_type"] == mtype]
        ax.scatter(sub_e["cohort_pred_ms"], sub_e["WAPE"], s=sub_e["deployment_complexity_score"] * 28, c=col, marker=mk, alpha=0.82, label=f"{mtype} (size = complexity 1..4)", edgecolors="white", linewidth=0.5)
    label_targets = ["tsb", "croston_classic", "moving_avg_4w", "extra_trees", "random_forest", "xgboost", "ets_guarded", "arima", "ridge_regression", "linear_regression"]
    offsets = {"tsb": (6, -9), "croston_classic": (6, -1), "moving_avg_4w": (-58, -11), "extra_trees": (8, -11), "random_forest": (-58, 8), "xgboost": (7, 7), "ets_guarded": (-55, -10), "arima": (-35, 6), "ridge_regression": (6, 2), "linear_regression": (6, -6)}
    for _, r in eff_df[eff_df["model"].isin(label_targets)].iterrows():
        dx, dy = offsets.get(r["model"], (4, 4))
        ax.annotate(r["model"], (r["cohort_pred_ms"], r["WAPE"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.7)
    ax.set_xscale("log")
    ax.set_xlabel("Full-Cohort Prediction Latency (ms, log scale) — Left is Faster")
    ax.set_ylabel("Pooled CV WAPE (%) — Down is Better")
    ax.set_title("Fig 15. Accuracy-Efficiency Frontier: CV WAPE vs Full-Cohort Latency & Complexity")
    ax.legend(loc="upper right", fontsize=7.2)
    ax.grid(alpha=0.45, which="both")
    fig.subplots_adjust(left=0.10, right=0.96, top=0.89, bottom=0.14)
    manifest.append(save_and_verify_dual(fig, "fig15_computational_efficiency", "Pareto frontier plotting CV WAPE (%) against log cohort prediction latency (ms)."))

    df_man = pd.DataFrame(manifest)
    df_man.to_csv(os.path.join(FIG_ROOT, "phase3d_figure_manifest.csv"), index=False)

    hashes_after = collect_immutable_hashes()
    changed = [p for p in hashes_before if hashes_after.get(p) != hashes_before[p]]
    assert len(changed) == 0, f"Immutable files mutated: {changed}"
    print(f"[Phase 3D Step K Figures] Generated & verified {len(df_man)} TIFF (800 DPI LZW) + SVG pairs in {time.perf_counter() - t0:.2f}s. 0 immutable files modified.")


if __name__ == "__main__":
    main()
