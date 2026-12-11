"""
Phase 3D.1 Step 0 (resume session) - integrity snapshot before any resumed execution.

1. SHA-256 baseline of all immutable prior assets (raw CSVs, requirements.txt, Phase 1-3C-ML outputs,
   Phase 3D validation outputs) -> integrity/phase3d1_resume_immutable_baseline.csv
2. Byte-exact archive copy of every pre-resume Phase 3D.1 output (from task-874/task-921) to
   reports/phase3d1_validation/_archive_pre_resume/ with a SHA-256 manifest, so that regenerated
   deliverables never destroy the earlier evidence.
"""
from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "phase3d"), os.path.dirname(HERE)):
    sys.path.insert(0, _p)
from prepare_mendeley_ts import sha256_file  # noqa: E402
from step1_fold_specific_benchmark import OUT_DIR, collect_phase3d1_immutable_hashes  # noqa: E402

ARCH = os.path.join(OUT_DIR, "_archive_pre_resume")
INTEG = os.path.join(OUT_DIR, "integrity")


def main() -> None:
    os.makedirs(INTEG, exist_ok=True)
    ts = datetime.now().isoformat(timespec="seconds")
    base_path = os.path.join(INTEG, "phase3d1_resume_immutable_baseline.csv")
    if not os.path.isfile(base_path):
        h = collect_phase3d1_immutable_hashes()
        pd.DataFrame({"path": list(h.keys()), "sha256": list(h.values()), "snapshot_at": ts}).to_csv(base_path, index=False)
        print(f"Immutable baseline: {len(h)} files hashed.")
    else:
        print("Immutable baseline already exists - kept unchanged.")

    if os.path.isdir(ARCH):
        print("Archive already exists - kept unchanged.")
        return
    rows = []
    for root, dirs, files in os.walk(OUT_DIR):
        dirs[:] = [d for d in dirs if not d.startswith("_archive") and d != "integrity"]
        for fn in files:
            src = os.path.join(root, fn)
            rel = os.path.relpath(src, OUT_DIR)
            dst = os.path.join(ARCH, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            s1, s2 = sha256_file(src), sha256_file(dst)
            assert s1 == s2
            rows.append({"relative_path": rel, "bytes": os.path.getsize(src), "sha256": s1,
                         "mtime": datetime.fromtimestamp(os.path.getmtime(src)).isoformat(timespec="seconds")})
    pd.DataFrame(rows).to_csv(os.path.join(INTEG, "phase3d1_pre_resume_output_manifest.csv"), index=False)
    print(f"Archived {len(rows)} pre-resume Phase 3D.1 files to {ARCH}")


if __name__ == "__main__":
    main()
