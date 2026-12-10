#!/usr/bin/env bash
# Confirmatory mutant-Boltz ablation and within-site evaluation.
# Submit from the EGFR project root:
#   CONDA_ENV=boltz BOLTZ_FEATURES=$PWD/features/mutant_boltz_features.csv \
#   sbatch run_mutant_boltz_confirmatory.sbatch
#
# Required input feature table columns are variant_id plus the extracted
# mutant-Boltz features (accessibility, secondary structure, and local contacts).

#SBATCH --job-name=egfr_mutant_boltz
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
CONDA_ENV="${CONDA_ENV:-boltz}"
MAIN_CSV="${MAIN_CSV:-$PROJECT_DIR/cleaned_datasets/final_analysis_v1/analysis_table.csv}"
EXTERNAL_CSV="${EXTERNAL_CSV:-$PROJECT_DIR/cleaned_datasets/robichaux_long.csv}"
SPLIT_ASSIGNMENTS="${SPLIT_ASSIGNMENTS:-$PROJECT_DIR/cleaned_datasets/final_analysis_v1/position_splits.csv}"
ESM_CACHE="${ESM_CACHE:-$PROJECT_DIR/features/esm3_variant_embeddings.npz}"
DRUG_FEATURES="${DRUG_FEATURES:-$PROJECT_DIR/features/drug_rich.csv}"
: "${BOLTZ_FEATURES:?Set BOLTZ_FEATURES to the complete mutant-Boltz feature CSV}"

cd "$PROJECT_DIR"
mkdir -p logs results
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

for required in run_egfr_ablations.py "$MAIN_CSV" "$EXTERNAL_CSV" "$SPLIT_ASSIGNMENTS" "$ESM_CACHE" "$DRUG_FEATURES" "$BOLTZ_FEATURES"; do
  [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 2; }
done

OUTDIR="$PROJECT_DIR/results/mutant_boltz_confirmatory_${SLURM_JOB_ID}"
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
  --train-region all \
  --evaluation-region all

# This creates the slide-12 within-site table and figure from the newly written
# all_predictions.csv.  Do not claim external within-site results when each
# external site has too few substitutions to calculate a correlation.
python make_missing_slide_figures.py \
  --paired-stats "$PROJECT_DIR/paired_position_block_statistics.csv" \
  --boltz-summary "$OUTDIR/ablation_summary.csv" \
  --boltz-predictions "$OUTDIR/all_predictions.csv" \
  --outdir "$OUTDIR/figures"

echo "Finished: $OUTDIR"
