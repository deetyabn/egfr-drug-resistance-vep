#!/usr/bin/env bash
# Submit Boltz prediction, extraction, and ablation jobs with dependencies.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PROJECT_ROOT
export MANIFEST="${MANIFEST:-$PROJECT_ROOT/boltz_inputs_manifest.csv}"
for name in MAIN_CSV EXTERNAL_CSV ESM_CACHE DRUG_FEATURES; do
  [[ -n "${!name:-}" ]] || { echo "Export $name before submitting." >&2; exit 2; }
done

predict=$(sbatch --parsable "$PROJECT_ROOT/slurm/01_boltz_predict.sbatch")
extract=$(sbatch --parsable --dependency="afterok:$predict" "$PROJECT_ROOT/slurm/02_extract_boltz_features.sbatch")
ablate=$(sbatch --parsable --dependency="afterok:$extract" "$PROJECT_ROOT/slurm/03_run_boltz_ablations.sbatch")
echo "Submitted: predict=$predict extract=$extract ablation=$ablate"
