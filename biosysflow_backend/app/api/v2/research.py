"""Stage 3 read-only router serving verified Phase 3D.1 Mendeley research benchmarks."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.auth.dependencies import require_roles
from app.schemas.v2_forecasting import ResearchBenchmarksResponse, ResearchModelMetric

router = APIRouter(prefix="/api/v2/research", tags=["Research Benchmarks v2"])

_REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports" / "phase3d1_validation"


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Phase 3D.1 validation artifact missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@router.get("/benchmarks", response_model=ResearchBenchmarksResponse)
def get_phase3d1_benchmarks(
    _user=Depends(require_roles("admin", "pharmacist")),
):
    """
    Serve verified Phase 3D.1 offline Mendeley 16-model CV leaderboard, statistical tests,
    COPRAS rankings, and holdout diagnostics (clearly separated from live INR data).
    """
    try:
        comp_rows = _read_csv_rows(_REPORTS_DIR / "phase3d1_corrected_model_comparison.csv")
        friedman_rows = _read_csv_rows(
            _REPORTS_DIR / "statistics" / "phase3d1_corrected_friedman_results.csv"
        )
        wilcoxon_rows = _read_csv_rows(
            _REPORTS_DIR / "statistics" / "phase3d1_corrected_wilcoxon_results.csv"
        )
        copras_rows = _read_csv_rows(_REPORTS_DIR / "phase3d1_corrected_copras_ranking.csv")
        holdout_rows = _read_csv_rows(_REPORTS_DIR / "holdout" / "phase3d1_holdout_metrics.csv")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    friedman_primary = next(
        (r for r in friedman_rows if r.get("analysis") == "Primary_MAE_All_527_SKUs"), {}
    )
    friedman_ranks = {
        r["model"]: float(r["avg_friedman_rank_mae"])
        for r in friedman_rows
        if r.get("analysis") == "Model_Average_Rank" and r.get("model")
    }
    copras_map = {
        r["model"]: (int(r["copras_rank"]), float(r["U_utility_degree_pct"]))
        for r in copras_rows
        if r.get("model")
    }
    holdout_map = {
        r["model"]: (float(r["roll_1w_WAPE"]), float(r["fix_8w_WAPE"]))
        for r in holdout_rows
        if r.get("model")
    }

    sorted_comp = sorted(comp_rows, key=lambda r: float(r["WAPE"]))
    models: list[ResearchModelMetric] = []
    for idx, row in enumerate(sorted_comp, start=1):
        model_key = row["model"]
        copras_rank, copras_u = copras_map.get(model_key, (None, None))
        roll_wape, fix_wape = holdout_map.get(model_key, (None, None))
        models.append(
            ResearchModelMetric(
                rank_cv_wape=idx,
                model=model_key,
                display_name=row["display_name"],
                model_type=row["model_type"],
                family=row["family"],
                n_skus_eval=int(row["n_skus_eval"]),
                n_obs_eval=int(row["n_obs_eval"]),
                cv_wape_pct=round(float(row["WAPE"]), 4),
                cv_mae=round(float(row["MAE"]), 4),
                cv_rmse=round(float(row["RMSE"]), 4),
                cv_mase=round(float(row["MASE"]), 4),
                cv_pct_bias=round(float(row["Pct_Bias"]), 4),
                friedman_avg_rank=(
                    round(friedman_ranks[model_key], 4) if model_key in friedman_ranks else None
                ),
                copras_rank=copras_rank,
                copras_utility_pct=round(copras_u, 4) if copras_u is not None else None,
                holdout_roll_1w_wape_pct=round(roll_wape, 4) if roll_wape is not None else None,
                holdout_fix_8w_wape_pct=round(fix_wape, 4) if fix_wape is not None else None,
            )
        )

    tsb_metric = next((m for m in models if m.model == "tsb"), None)
    rf_metric = next((m for m in models if m.model == "random_forest"), None)
    copras_top = min(
        (m for m in models if m.copras_rank is not None),
        key=lambda m: m.copras_rank,
        default=None,
    )

    primary_wilcoxon = [
        r for r in wilcoxon_rows if r.get("comparison_group") == "primary_tsb_vs_challenger"
    ]
    tsb_holm_wins = sum(1 for r in primary_wilcoxon if r.get("significant_holm_05") == "True")
    tsb_vs_rf = next((r for r in primary_wilcoxon if r.get("model_b") == "random_forest"), {})

    stat_summary: dict[str, Any] = {
        "n_sku_blocks": int(float(friedman_primary.get("n_sku_blocks", 527))),
        "k_models": int(float(friedman_primary.get("k_models", 16))),
        "friedman_chi2": round(float(friedman_primary.get("friedman_chi2", 0.0)), 4),
        "kendalls_W": round(float(friedman_primary.get("kendalls_W", 0.0)), 4),
        "friedman_p_value": friedman_primary.get("p_value_formatted"),
        "tsb_friedman_avg_rank": tsb_metric.friedman_avg_rank if tsb_metric else None,
        "tsb_wilcoxon_holm_wins": tsb_holm_wins,
        "tsb_wilcoxon_holm_total_challengers": len(primary_wilcoxon),
        "tsb_vs_random_forest": {
            "holm_p_value": tsb_vs_rf.get("holm_primary_p_formatted"),
            "rank_biserial_r": (
                round(float(tsb_vs_rf["rank_biserial_r"]), 4)
                if tsb_vs_rf.get("rank_biserial_r")
                else None
            ),
            "pooled_wape_diff_pp": (
                round(float(tsb_vs_rf["pooled_wape_diff_pp"]), 4)
                if tsb_vs_rf.get("pooled_wape_diff_pp")
                else None
            ),
        },
    }

    return ResearchBenchmarksResponse(
        dataset_name="Mendeley Data - Retail Sales Dataset of a Pharmacy in Indonesia",
        dataset_doi="10.17632/2ym7v78wtd.1",
        dataset_year=2015,
        benchmark_currency="IDR",
        production_currency="INR",
        is_live_production_data=False,
        disclaimer=(
            "Offline 2015 Mendeley research benchmark (Indonesian pharmacy, IDR). "
            "Distinct from live BioSysFlow production data (INR); research CV/holdout "
            "metrics do not guarantee live production accuracy."
        ),
        selected_production_model={
            "model": "tsb",
            "params": {"alpha": 0.20, "beta": 0.20},
            "cv_wape_pct": tsb_metric.cv_wape_pct if tsb_metric else 33.9623,
            "holdout_roll_1w_wape_pct": (
                tsb_metric.holdout_roll_1w_wape_pct if tsb_metric else 34.1978
            ),
            "holdout_fix_8w_wape_pct": (
                tsb_metric.holdout_fix_8w_wape_pct if tsb_metric else 38.0509
            ),
        },
        best_ml_challenger={
            "model": "random_forest",
            "cv_wape_pct": rf_metric.cv_wape_pct if rf_metric else 35.1507,
        },
        copras_winner={
            "model": copras_top.model if copras_top else "croston_classic",
            "cv_wape_pct": copras_top.cv_wape_pct if copras_top else 34.73,
            "copras_utility_pct": copras_top.copras_utility_pct if copras_top else 100.0,
        },
        statistical_summary=stat_summary,
        models=models,
    )
