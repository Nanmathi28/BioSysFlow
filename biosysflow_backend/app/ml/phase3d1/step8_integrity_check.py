"""
Phase 3D.1 Step 8 - Final Integrity, Immutability, Boundary & Completion Verification.

Verifies:
  1. All 253 immutable prior files (raw CSVs, requirements.txt, Phase 1-3D outputs) match their
     SHA-256 baseline (0 mutated).
  2. All required Phase 3D.1 deliverables exist and are non-empty.
  3. Zero modifications to React frontend, FastAPI endpoints, database schemas, or deployment configs.

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d1\\step8_integrity_check.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3d1_context import (  # noqa: E402
    ARTIFACT_DIR,
    COPRAS_DIR,
    HOLDOUT_DIR,
    INTEGRITY_DIR,
    ML_BENCH_DIR,
    NONML_DIR,
    OPS_DIR,
    OUT_DIR,
    POP_DIR,
    ROBUST_DIR,
    STATS_DIR,
)
from prepare_mendeley_ts import BACKEND_DIR, sha256_file  # noqa: E402

REQUIRED_FILES = [
    os.path.join(OUT_DIR, "phase3d1_feature_provenance_audit.md"),
    os.path.join(OUT_DIR, "phase3d1_feature_leakage_correction.md"),
    os.path.join(ML_BENCH_DIR, "phase3d1_grid_audit_all_148_configs.csv"),
    os.path.join(ML_BENCH_DIR, "phase3d1_grid_audit_training_log.txt"),
    os.path.join(ML_BENCH_DIR, "phase3d1_grid_audit_reproduction_check.csv"),
    os.path.join(ML_BENCH_DIR, "phase3d1_ml_best_hyperparameters.csv"),
    os.path.join(ML_BENCH_DIR, "phase3d1_ml_fold_metrics.csv"),
    os.path.join(ML_BENCH_DIR, "phase3d1_ml_oof_predictions_selected.csv"),
    os.path.join(OUT_DIR, "phase3d1_corrected_model_comparison.csv"),
    os.path.join(OUT_DIR, "phase3d1_corrected_prediction_results.csv"),
    os.path.join(NONML_DIR, "phase3d1_non_ml_comparison.csv"),
    os.path.join(OUT_DIR, "phase3d1_non_ml_comparison.md"),
    os.path.join(POP_DIR, "phase3d1_fold_population_drift.csv"),
    os.path.join(POP_DIR, "phase3d1_population_summary.json"),
    os.path.join(OUT_DIR, "phase3d1_population_change_report.md"),
    os.path.join(STATS_DIR, "phase3d1_corrected_wilcoxon_results.csv"),
    os.path.join(STATS_DIR, "phase3d1_sku_cluster_bootstrap.csv"),
    os.path.join(STATS_DIR, "phase3d1_corrected_friedman_results.csv"),
    os.path.join(STATS_DIR, "phase3d1_posthoc_120pairs.csv"),
    os.path.join(STATS_DIR, "phase3d1_mase_audit.csv"),
    os.path.join(OUT_DIR, "phase3d1_statistical_validation_report.md"),
    os.path.join(COPRAS_DIR, "phase3d1_corrected_copras_ranking.csv"),
    os.path.join(COPRAS_DIR, "phase3d1_copras_sensitivity.csv"),
    os.path.join(COPRAS_DIR, "phase3d1_copras_criterion_dispersion.csv"),
    os.path.join(OUT_DIR, "phase3d1_copras_validation_report.md"),
    os.path.join(HOLDOUT_DIR, "phase3d1_holdout_rolling_1w_predictions.csv"),
    os.path.join(HOLDOUT_DIR, "phase3d1_holdout_fixed_origin_8w_predictions.csv"),
    os.path.join(HOLDOUT_DIR, "phase3d1_holdout_metrics.csv"),
    os.path.join(HOLDOUT_DIR, "phase3d1_holdout_perturbation_proofs.csv"),
    os.path.join(OPS_DIR, "phase3d1_operational_benchmark.csv"),
    os.path.join(ROBUST_DIR, "phase3d1_segment_breakdown.csv"),
    os.path.join(ROBUST_DIR, "phase3d1_zero_demand_analysis.csv"),
    os.path.join(ROBUST_DIR, "phase3d1_fold_stability.csv"),
    os.path.join(OUT_DIR, "phase3d1_operational_and_robustness_report.md"),
    os.path.join(ARTIFACT_DIR, "phase3d1_artifact_manifest.csv"),
    os.path.join(OUT_DIR, "figures", "phase3d1_figure_manifest.csv"),
    os.path.join(OUT_DIR, "phase3d1_final_model_decision.md"),
    os.path.join(OUT_DIR, "phase3d1_reproducibility_report.md"),
]


def main() -> None:
    base_df = pd.read_csv(os.path.join(INTEGRITY_DIR, "phase3d1_resume_immutable_baseline.csv"))
    changed = []
    missing_imm = []
    for _, r in base_df.iterrows():
        p, expected = str(r["path"]), str(r["sha256"])
        if not os.path.isfile(p):
            missing_imm.append(p)
        elif sha256_file(p) != expected:
            changed.append(p)
    assert not changed and not missing_imm, f"Immutable violation: changed={changed}, missing={missing_imm}"

    missing_deliv = [p for p in REQUIRED_FILES if (not os.path.isfile(p)) or os.path.getsize(p) == 0]
    assert not missing_deliv, f"Missing/empty deliverables: {missing_deliv}"

    repo_root = os.path.dirname(BACKEND_DIR)
    gd = subprocess.run(["git", "diff", "--name-only"], cwd=repo_root, capture_output=True, text=True)
    modified_tracked = [ln.strip() for ln in gd.stdout.splitlines() if ln.strip()]
    # Ensure no app/frontend/endpoint/schema files touched
    forbidden = [p for p in modified_tracked if any(x in p for x in ["biosysflow_frontend/src", "app/api", "app/routes", "app/models", "alembic", "vercel", "render"])]
    assert not forbidden, f"Boundary violation: {forbidden}"

    res = {
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "immutable_files_checked": len(base_df),
        "immutable_files_changed": len(changed),
        "required_deliverables_checked": len(REQUIRED_FILES),
        "required_deliverables_missing_or_empty": len(missing_deliv),
        "git_modified_tracked_files": modified_tracked,
        "forbidden_boundary_files_modified": forbidden,
        "status": "PASS",
    }
    with open(os.path.join(INTEGRITY_DIR, "phase3d1_integrity_check.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[Step 8] INTEGRITY PASS: {len(base_df)}/{len(base_df)} immutable files unchanged; {len(REQUIRED_FILES)}/{len(REQUIRED_FILES)} deliverables verified; 0 boundary violations.", flush=True)


if __name__ == "__main__":
    main()
