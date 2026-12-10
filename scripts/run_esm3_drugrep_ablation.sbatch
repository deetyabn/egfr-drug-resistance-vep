#!/usr/bin/env bash
# ESM3 ablation array for five drug-representation arms on one fixed split.
# Task 0 is the existing drug_rich.csv baseline; tasks 1-4 use generated tables.

#SBATCH --job-name=egfr_esm3_drugrep
#SBATCH --partition=mit_normal
#SBATCH --array=0-4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --error=logs/%x-%A_%a.err

set -euo pipefail
: "${PROJECT_ROOT:?Set PROJECT_ROOT when submitting.}"
: "${CONDA_ENV:?Set CONDA_ENV to the environment used for the successful ESM3 ablation.}"

cd "$PROJECT_ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

case "${SLURM_ARRAY_TASK_ID}" in
  0) REP="baseline_drug_rich"; DRUG_FEATURES="$PROJECT_ROOT/features/drug_rich.csv" ;;
  1) REP="ecfp4_2048"; DRUG_FEATURES="$PROJECT_ROOT/features/drug_representations/drug_ecfp4_2048.csv" ;;
  2) REP="ecfp6_2048"; DRUG_FEATURES="$PROJECT_ROOT/features/drug_representations/drug_ecfp6_2048.csv" ;;
  3) REP="rdkit2d"; DRUG_FEATURES="$PROJECT_ROOT/features/drug_representations/drug_rdkit2d.csv" ;;
  4) REP="ecfp6_rdkit2d"; DRUG_FEATURES="$PROJECT_ROOT/features/drug_representations/drug_ecfp6_rdkit2d.csv" ;;
  *) echo "Unexpected array task ${SLURM_ARRAY_TASK_ID}" >&2; exit 2 ;;
esac

MAIN_CSV="$PROJECT_ROOT/cleaned_datasets/final_analysis_v1/analysis_table.csv"
EXTERNAL_CSV="$PROJECT_ROOT/cleaned_datasets/robichaux_long.csv"
SPLIT_ASSIGNMENTS="$PROJECT_ROOT/cleaned_datasets/final_analysis_v1/position_splits.csv"
ESM_CACHE="$PROJECT_ROOT/features/esm3_variant_embeddings.npz"
STRUCTURE_FEATURES="$PROJECT_ROOT/features/alphafold_variant_features.csv"
OUTPUT_DIR="$PROJECT_ROOT/results/esm3_drugrep_${REP}"

for required in run_egfr_ablations.py "$MAIN_CSV" "$EXTERNAL_CSV" "$SPLIT_ASSIGNMENTS" "$ESM_CACHE" "$STRUCTURE_FEATURES" "$DRUG_FEATURES"; do
  [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 1; }
done
mkdir -p "$OUTPUT_DIR"

# Morgan mode is the script's generic numeric-drug-feature path. The selected
# CSV above determines which molecular representation it receives.  The runner
# derives standard mutation physicochemical descriptors when the input table
# does not already provide them.
python run_egfr_ablations.py \
  --input "$MAIN_CSV" \
  --external-test "$EXTERNAL_CSV" \
  --output-dir "$OUTPUT_DIR" \
  --esm-cache "$ESM_CACHE" \
  --structure-features "$STRUCTURE_FEATURES" \
  --drug-features "$DRUG_FEATURES" \
  --feature-sets "esm_delta,esm_delta+structure,mutation+esm_delta,mutation+esm_delta+structure" \
  --drug-modes "morgan" \
  --models "svr,extratrees" \
  --split-assignments "$SPLIT_ASSIGNMENTS" \
  --interactions
