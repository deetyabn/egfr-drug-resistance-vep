#!/usr/bin/env bash
# Compare ESM-2 and ESM-3 under identical, leak-free fixed-split conditions.
# Submit from the EGFR project root; see the command below this file.
#
# Task 0: ESM-2 cache
# Task 1: ESM-3 cache
# Both tasks run the same 16-configuration targeted grid:
#   4 protein feature sets × 2 drug representations × 2 model classes.

#SBATCH --job-name=egfr_esm_cmp
#SBATCH --partition=mit_normal
#SBATCH --array=0-1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail

: "${PROJECT_ROOT:?Submit with PROJECT_ROOT set to the egfr-drug-resistance-vep directory.}"
: "${CONDA_ENV:=boltz}"

cd "$PROJECT_ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

case "${SLURM_ARRAY_TASK_ID}" in
  0)
    BACKBONE="esm2"
    ESM_CACHE="$PROJECT_ROOT/features/esm2_t6_variant_embeddings.npz"
    ;;
  1)
    BACKBONE="esm3"
    ESM_CACHE="$PROJECT_ROOT/features/esm3_variant_embeddings.npz"
    ;;
  *)
    echo "Unexpected array task: ${SLURM_ARRAY_TASK_ID}" >&2
    exit 2
    ;;
esac

MAIN_CSV="$PROJECT_ROOT/cleaned_datasets/final_analysis_v1/analysis_table.csv"
EXTERNAL_CSV="$PROJECT_ROOT/cleaned_datasets/robichaux_long.csv"
SPLIT_ASSIGNMENTS="$PROJECT_ROOT/cleaned_datasets/final_analysis_v1/position_splits.csv"
STRUCTURE_FEATURES="$PROJECT_ROOT/features/alphafold_variant_features.csv"
DRUG_FEATURES="$PROJECT_ROOT/features/drug_rich.csv"
OUTPUT_DIR="$PROJECT_ROOT/results/${BACKBONE}_matched_interactions"

for required in run_egfr_ablations.py "$MAIN_CSV" "$EXTERNAL_CSV" "$SPLIT_ASSIGNMENTS" "$ESM_CACHE" "$STRUCTURE_FEATURES" "$DRUG_FEATURES"; do
  [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 1; }
done

mkdir -p "$OUTPUT_DIR"

python run_egfr_ablations.py \
  --input "$MAIN_CSV" \
  --external-test "$EXTERNAL_CSV" \
  --output-dir "$OUTPUT_DIR" \
  --esm-cache "$ESM_CACHE" \
  --structure-features "$STRUCTURE_FEATURES" \
  --drug-features "$DRUG_FEATURES" \
  --feature-sets "esm_delta,esm_delta+structure,mutation+esm_delta,mutation+esm_delta+structure" \
  --drug-modes "identity,morgan" \
  --models "svr,extratrees" \
  --split-assignments "$SPLIT_ASSIGNMENTS" \
  --interactions
