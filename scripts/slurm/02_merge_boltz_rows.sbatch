#!/usr/bin/env bash
#SBATCH --job-name=egfr_boltz_merge
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/boltz_merge_%j.out
#SBATCH --error=logs/boltz_merge_%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
MANIFEST="${MANIFEST:?Set MANIFEST}"
ROWS_DIR="${ROWS_DIR:-$PROJECT_ROOT/features/boltz_rows}"
FEATURES_OUT="${FEATURES_OUT:-$PROJECT_ROOT/features/boltz_mutant_variant_features.csv}"
CONDA_ENV="${CONDA_ENV:-boltz}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

python - "$MANIFEST" "$ROWS_DIR" "$FEATURES_OUT" <<'PY'
from pathlib import Path
import sys
import pandas as pd

manifest, row_dir, output = map(Path, sys.argv[1:])
expected = pd.read_csv(manifest)
rows = sorted(row_dir.glob("*.csv"))
if not rows:
    raise SystemExit("No per-variant feature rows found")
features = pd.concat([pd.read_csv(path) for path in rows], ignore_index=True)
if features.variant_id.duplicated().any():
    raise SystemExit("Duplicate variant_id values in compact feature rows")
missing = expected.loc[~expected.variant_id.isin(features.variant_id)]
if not missing.empty:
    missing.to_csv(output.with_name("boltz_feature_failures.csv"), index=False)
    raise SystemExit(f"Missing {len(missing)} variants; wrote boltz_feature_failures.csv")
output.parent.mkdir(parents=True, exist_ok=True)
features.sort_values(["position", "wt", "mut"]).to_csv(output, index=False)
print(f"Wrote {output} for {len(features)} variants")
PY
