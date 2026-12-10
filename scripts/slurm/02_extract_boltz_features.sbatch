#!/usr/bin/env bash
#SBATCH --job-name=egfr_boltz_extract
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/boltz_extract_%j.out
#SBATCH --error=logs/boltz_extract_%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
INPUT_DIR="${INPUT_DIR:-$PROJECT_ROOT/boltz_inputs}"
MANIFEST="${MANIFEST:-$PROJECT_ROOT/boltz_inputs_manifest.csv}"
PREDICTION_ROOT="${PREDICTION_ROOT:-$PROJECT_ROOT/boltz_all_variants}"
FEATURES_OUT="${FEATURES_OUT:-$PROJECT_ROOT/features/boltz_mutant_variant_features.csv}"
CONDA_ENV="${CONDA_ENV:-boltz}"
mkdir -p "$PROJECT_ROOT/logs" "$(dirname "$FEATURES_OUT")"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
python "$PROJECT_ROOT/extract_boltz_variant_features.py" \
  --manifest "$MANIFEST" \
  --prediction-root "$PREDICTION_ROOT" \
  --chain A \
  --output "$FEATURES_OUT"
