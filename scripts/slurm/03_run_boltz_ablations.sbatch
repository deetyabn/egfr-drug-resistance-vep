#!/usr/bin/env bash
#SBATCH --job-name=egfr_boltz_ablation
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/boltz_ablation_%j.out
#SBATCH --error=logs/boltz_ablation_%j.err

set -euo pipefail
# Required: export MAIN_CSV, EXTERNAL_CSV, ESM_CACHE, and DRUG_FEATURES before submission.
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
FEATURES_OUT="${FEATURES_OUT:-$PROJECT_ROOT/features/boltz_mutant_variant_features.csv}"
RESULTS_OUT="${RESULTS_OUT:-$PROJECT_ROOT/results/boltz_mutant}"
CONDA_ENV="${CONDA_ENV:-boltz}"
: "${MAIN_CSV:?Set MAIN_CSV to the internal EGFR CSV}"
: "${EXTERNAL_CSV:?Set EXTERNAL_CSV to the Robichaux external CSV}"
: "${ESM_CACHE:?Set ESM_CACHE to the ESM embedding .npz file}"
: "${DRUG_FEATURES:?Set DRUG_FEATURES to the drug feature CSV}"
mkdir -p "$PROJECT_ROOT/logs" "$RESULTS_OUT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
ARGS=(
  --input "$MAIN_CSV"
  --external-test "$EXTERNAL_CSV"
  --output-dir "$RESULTS_OUT"
  --esm-cache "$ESM_CACHE"
  --boltz-features "$FEATURES_OUT"
  --drug-features "$DRUG_FEATURES"
  --drug-modes "${DRUG_MODES:-morgan}"
  --models "${MODELS:-ridge,elasticnet,svr,extratrees}"
  --feature-sets "${FEATURE_SETS:-mutation,esm_delta,boltz,mutation+esm_delta+boltz}"
  --n-repeats "${N_REPEATS:-5}"
)
[[ -n "${SPLIT_ASSIGNMENTS:-}" ]] && ARGS+=(--split-assignments "$SPLIT_ASSIGNMENTS")
[[ "${INTERACTIONS:-0}" == "1" ]] && ARGS+=(--interactions)
python "$PROJECT_ROOT/run_egfr_ablations.py" "${ARGS[@]}"
