#!/usr/bin/env bash
# Submit ESM-3 caching and WT Boltz prediction in parallel, then extract and ablate.
set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export PROJECT_ROOT
mkdir -p "$PROJECT_ROOT/logs"
for name in MAIN_CSV EXTERNAL_CSV DRUG_FEATURES; do
  [[ -n "${!name:-}" ]] || { echo "Export $name before submitting." >&2; exit 2; }
done
export ESM3_INPUT="${ESM3_INPUT:-$MAIN_CSV}"
export ESM3_OUTPUT="${ESM3_OUTPUT:-$PROJECT_ROOT/features/esm3_variant_embeddings.npz}"
export WT_BOLTZ_INPUT="${WT_BOLTZ_INPUT:-$PROJECT_ROOT/egfr_wt.yaml}"
export WT_PREDICTION_ROOT="${WT_PREDICTION_ROOT:-$PROJECT_ROOT/boltz_wt}"
export FEATURES_OUT="${FEATURES_OUT:-$PROJECT_ROOT/features/boltz_wt_variant_features.csv}"

esm=$(sbatch --parsable "$PROJECT_ROOT/slurm/00_cache_esm3.sbatch")
wt=$(INPUT_DIR="$WT_BOLTZ_INPUT" PREDICTION_ROOT="$WT_PREDICTION_ROOT" sbatch --parsable "$PROJECT_ROOT/slurm/01_boltz_predict.sbatch")
extract=$(sbatch --parsable --dependency="afterok:$wt" "$PROJECT_ROOT/slurm/02_extract_wt_boltz_features.sbatch")
ablate=$(ESM_CACHE="$ESM3_OUTPUT" sbatch --parsable --dependency="afterok:$esm:$extract" "$PROJECT_ROOT/slurm/03_run_boltz_ablations.sbatch")
echo "Submitted: esm3=$esm wt_boltz=$wt extract=$extract ablation=$ablate"
