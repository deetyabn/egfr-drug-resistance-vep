#!/usr/bin/env bash
# Five shared, repeated position-held-out mutant-Boltz comparisons.
# Run prepare_nearcomplete_mutant_boltz.py and make_repeated_position_splits.py first.

#SBATCH --job-name=egfr_mutboltz_rep
#SBATCH --partition=mit_normal
#SBATCH --array=0-4
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
CONDA_ENV="${CONDA_ENV:-boltz}"
MAIN_CSV="${MAIN_CSV:-$PROJECT_DIR/cleaned_datasets/final_analysis_v1/analysis_table_boltz_nearcomplete.csv}"
EXTERNAL_CSV="${EXTERNAL_CSV:-$PROJECT_DIR/cleaned_datasets/robichaux_long_boltz_nearcomplete.csv}"
ESM_CACHE="${ESM_CACHE:-$PROJECT_DIR/features/esm3_variant_embeddings.npz}"
BOLTZ_FEATURES="${BOLTZ_FEATURES:-$PROJECT_DIR/features/boltz_mutant_variant_features_nearcomplete.csv}"
DRUG_FEATURES="${DRUG_FEATURES:-$PROJECT_DIR/features/drug_representations/drug_ecfp6_rdkit2d.csv}"
SPLIT_DIR="${SPLIT_DIR:-$PROJECT_DIR/cleaned_datasets/final_analysis_v1/mutant_boltz_repeated_splits}"
RESULTS_ROOT="${RESULTS_ROOT:-$PROJECT_DIR/results/mutant_boltz_repeated}"

cd "$PROJECT_DIR"
mkdir -p logs "$RESULTS_ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

REPEAT=$(printf '%02d' "$SLURM_ARRAY_TASK_ID")
SPLIT_ASSIGNMENTS="$SPLIT_DIR/position_splits_repeat_${REPEAT}.csv"
OUTDIR="$RESULTS_ROOT/repeat_${REPEAT}"

for required in run_egfr_ablations.py final_deck_paired_stats.py "$MAIN_CSV" "$EXTERNAL_CSV" "$ESM_CACHE" "$BOLTZ_FEATURES" "$DRUG_FEATURES" "$SPLIT_ASSIGNMENTS"; do
  [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 2; }
done

python run_egfr_ablations.py \
  --input "$MAIN_CSV" \
  --external-test "$EXTERNAL_CSV" \
  --output-dir "$OUTDIR" \
  --esm-cache "$ESM_CACHE" \
  --boltz-features "$BOLTZ_FEATURES" \
  --drug-features "$DRUG_FEATURES" \
  --feature-sets "esm_delta,esm_delta+boltz" \
  --drug-modes "morgan" \
  --models "svr" \
  --split-assignments "$SPLIT_ASSIGNMENTS" \
  --interactions

python final_deck_paired_stats.py \
  --predictions "$OUTDIR/all_predictions.csv" \
  --baseline-features esm_delta \
  --candidate-features esm_delta+boltz \
  --model svr \
  --drug-features morgan \
  --bootstrap 5000 \
  --permutations 5000 \
  --seed "$((20261202 + SLURM_ARRAY_TASK_ID))" \
  --outdir "$OUTDIR/statistics"
