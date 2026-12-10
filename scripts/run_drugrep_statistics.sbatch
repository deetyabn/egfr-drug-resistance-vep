#!/usr/bin/env bash
# Run after every task in run_esm3_drugrep_ablation.sbatch succeeds.

#SBATCH --job-name=egfr_drugrep_stats
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${PROJECT_ROOT:?Set PROJECT_ROOT when submitting.}"
: "${CONDA_ENV:?Set CONDA_ENV to the ESM3 ablation environment.}"

cd "$PROJECT_ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

python analyze_drugrep_statistics.py \
  --results-root "$PROJECT_ROOT/results" \
  --output-dir "$PROJECT_ROOT/results/esm3_drugrep_statistics" \
  --n-bootstrap 5000 \
  --n-permutations 5000
