#!/usr/bin/env bash
#SBATCH --job-name=egfr_esm3_af_ablation
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/esm3_af_ablation_%j.out
#SBATCH --error=logs/esm3_af_ablation_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
: "${MAIN_CSV:?}"
: "${EXTERNAL_CSV:?}"
: "${SPLIT_ASSIGNMENTS:?}"
: "${ESM_CACHE:?}"
: "${STRUCTURE_FEATURES:?}"
: "${DRUG_FEATURES:?}"
: "${RESULTS_OUT:?}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate boltz

python "$PROJECT_ROOT/run_egfr_ablations.py" \
  --input "$MAIN_CSV" \
  --external-test "$EXTERNAL_CSV" \
  --split-assignments "$SPLIT_ASSIGNMENTS" \
  --esm-cache "$ESM_CACHE" \
  --structure-features "$STRUCTURE_FEATURES" \
  --drug-features "$DRUG_FEATURES" \
  --output-dir "$RESULTS_OUT" \
  --drug-modes morgan \
  --models ridge,elasticnet,svr,extratrees \
  --feature-sets mutation,esm_delta,mutation+esm_delta,mutation+structure,mutation+esm_delta+structure