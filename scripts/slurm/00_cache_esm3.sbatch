#!/usr/bin/env bash
#SBATCH --job-name=egfr_esm3_cache
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --output=logs/esm3_cache_%j.out
#SBATCH --error=logs/esm3_cache_%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
ESM3_INPUT="${ESM3_INPUT:-$PROJECT_ROOT/cleaned_datasets/modeling_v1/egfr_modeling.csv}"
ESM3_OUTPUT="${ESM3_OUTPUT:-$PROJECT_ROOT/features/esm3_variant_embeddings.npz}"
CONDA_ENV="${CONDA_ENV:-boltz}"
mkdir -p "$PROJECT_ROOT/logs" "$(dirname "$ESM3_OUTPUT")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
python "$PROJECT_ROOT/cache_esm3_variant_embeddings.py" \
  --input "$ESM3_INPUT" \
  --output "$ESM3_OUTPUT" \
  --device cuda \
  --window 512