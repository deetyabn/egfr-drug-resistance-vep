#!/usr/bin/env bash
#SBATCH --job-name=egfr_domain_ablation
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/egfr_domain_ablation_%j.out
#SBATCH --error=logs/egfr_domain_ablation_%j.err

set -euo pipefail

# Override these at submission time when paths differ, for example:
# CONDA_ENV=boltz MAIN_CSV=cleaned_datasets/final_analysis_v1/analysis_table.csv sbatch run_domain_ablations.sbatch
PROJECT_DIR="${PROJECT_DIR:-$PWD}"
CONDA_ENV="${CONDA_ENV:-boltz}"
MAIN_CSV="${MAIN_CSV:-$PROJECT_DIR/cleaned_datasets/final_analysis_v1/analysis_table.csv}"
EXTERNAL_CSV="${EXTERNAL_CSV:-$PROJECT_DIR/cleaned_datasets/robichaux_long.csv}"
SPLIT_ASSIGNMENTS="${SPLIT_ASSIGNMENTS:-$PROJECT_DIR/cleaned_datasets/modeling_v1/position_splits.csv}"
ESM_CACHE="${ESM_CACHE:-$PROJECT_DIR/features/esm2_t6_variant_embeddings.npz}"
DRUG_FEATURES="${DRUG_FEATURES:-$PROJECT_DIR/features/drug_rich.csv}"
FEATURE_SETS="${FEATURE_SETS:-mutation,esm_delta,mutation+esm_delta}"
MODELS="${MODELS:-ridge,elasticnet,svr,extratrees}"

cd "$PROJECT_DIR"
mkdir -p logs results

# Initialise Conda explicitly: Slurm batch shells do not inherit interactive
# shell functions such as `conda activate`.
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
echo "Activated Conda environment: $CONDA_DEFAULT_ENV"
echo "Python: $(command -v python)"
python -c 'import sys; print("Python version:", sys.version.split()[0])'

for required in "$MAIN_CSV" "$EXTERNAL_CSV" "$SPLIT_ASSIGNMENTS" "$ESM_CACHE" "$DRUG_FEATURES"; do
  [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 2; }
done

COMMON=(
  --input "$MAIN_CSV"
  --external-test "$EXTERNAL_CSV"
  --split-assignments "$SPLIT_ASSIGNMENTS"
  --esm-cache "$ESM_CACHE"
  --drug-features "$DRUG_FEATURES"
  --feature-sets "$FEATURE_SETS"
  --drug-modes identity,morgan
  --models "$MODELS"
  --interactions
)

# 1) Full-data model: reports Kim/Hayes plus kinase/non-kinase strata.
python run_egfr_ablations.py "${COMMON[@]}" \
  --train-region all --evaluation-region all \
  --output-dir "results/domain_full_${SLURM_JOB_ID}"

# 2--3) Fair kinase-domain comparison: identical fixed held-out kinase positions.
python run_egfr_ablations.py "${COMMON[@]}" \
  --train-region all --evaluation-region kinase \
  --output-dir "results/domain_kinase_eval_full_train_${SLURM_JOB_ID}"

python run_egfr_ablations.py "${COMMON[@]}" \
  --train-region kinase --evaluation-region kinase \
  --output-dir "results/domain_kinase_eval_kinase_train_${SLURM_JOB_ID}"
