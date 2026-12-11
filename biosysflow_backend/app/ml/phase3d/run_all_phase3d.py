"""
Master orchestrator for reproducing all Phase 3D stages cleanly in sequence.

Run from biosysflow_backend/:
  .\\venv\\Scripts\\python.exe -u app\\ml\\phase3d\\run_all_phase3d.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    "step1_audit_and_predictions.py",
    "step2_statistical_tests.py",
    "step4_robustness_and_ops.py",
    "step3_copras_mcdm.py",
    "step5_figures.py",
    "step6_final_reports_and_verify.py",
]


def main() -> None:
    t0 = time.perf_counter()
    for script in STEPS:
        path = os.path.join(THIS_DIR, script)
        print(f"\n=== Running {script} ===")
        res = subprocess.run([sys.executable, "-u", path], check=False)
        if res.returncode != 0:
            raise SystemExit(f"Step failed with code {res.returncode}: {script}")
    print(f"\n[run_all_phase3d] All {len(STEPS)} Phase 3D scripts succeeded in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
