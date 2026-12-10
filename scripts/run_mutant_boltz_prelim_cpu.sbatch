#!/usr/bin/env bash
# Preliminary complete-case mutant-Boltz ablation.  This job uses CPUs only.
# Submit from the project root with:
#   sbatch run_mutant_boltz_prelim_cpu.sbatch
# Override the conda environment or any input path when needed, e.g.:
#   CONDA_ENV=boltz sbatch run_mutant_boltz_prelim_cpu.sbatch

#SBATCH --job-name=egfr_boltz_prelim
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
CONDA_ENV="${CONDA_ENV:-boltz}"

MAIN_CSV="${MAIN_CSV:-$PROJECT_ROOT/cleaned_datasets/final_analysis_v1/analysis_table_boltz_prelim.csv}"
EXTERNAL_CSV="${EXTERNAL_CSV:-$PROJECT_ROOT/cleaned_datasets/robichaux_long_boltz_prelim.csv}"
SPLIT_ASSIGNMENTS="${SPLIT_ASSIGNMENTS:-$PROJECT_ROOT/cleaned_datasets/final_analysis_v1/position_splits.csv}"
ESM3_CACHE="${ESM3_CACHE:-$PROJECT_ROOT/features/esm3_variant_embeddings.npz}"
BOLTZ_FEATURES="${BOLTZ_FEATURES:-$PROJECT_ROOT/features/boltz_mutant_variant_features_prelim.csv}"
DRUG_FEATURES="${DRUG_FEATURES:-$PROJECT_ROOT/features/drug_representations/drug_ecfp6_rdkit2d.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/results/mutant_boltz_prelim_${SLURM_JOB_ID}}"
export MAIN_CSV EXTERNAL_CSV SPLIT_ASSIGNMENTS ESM3_CACHE BOLTZ_FEATURES DRUG_FEATURES OUTPUT_DIR

mkdir -p "$PROJECT_ROOT/logs" "$OUTPUT_DIR"
cd "$PROJECT_ROOT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

# Keep numerical libraries from oversubscribing the CPU allocation.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export NUMEXPR_NUM_THREADS="$SLURM_CPUS_PER_TASK"

for required in \
  run_egfr_ablations.py "$MAIN_CSV" "$EXTERNAL_CSV" "$SPLIT_ASSIGNMENTS" \
  "$ESM3_CACHE" "$BOLTZ_FEATURES" "$DRUG_FEATURES"; do
  [[ -f "$required" ]] || { echo "Missing required file: $required" >&2; exit 2; }
done

python - <<'PY'
import os
import pandas as pd

for name in ("MAIN_CSV", "EXTERNAL_CSV", "BOLTZ_FEATURES"):
    path = os.environ[name]
    df = pd.read_csv(path, nrows=5)
    if name == "BOLTZ_FEATURES" and "variant_id" not in df.columns:
        raise ValueError(f"{path} lacks the required variant_id column")
    print(f"{name}: {path}")
    print(f"  columns: {len(df.columns)}")
PY

echo "Started: $(date)"
echo "Host: $(hostname)"
echo "CPUs: ${SLURM_CPUS_PER_TASK}; memory requested: 96G"

MAIN_CSV="$MAIN_CSV" EXTERNAL_CSV="$EXTERNAL_CSV" BOLTZ_FEATURES="$BOLTZ_FEATURES" \
python run_egfr_ablations.py \
  --input "$MAIN_CSV" \
  --external-test "$EXTERNAL_CSV" \
  --output-dir "$OUTPUT_DIR" \
  --esm-cache "$ESM3_CACHE" \
  --boltz-features "$BOLTZ_FEATURES" \
  --drug-features "$DRUG_FEATURES" \
  --feature-sets "esm_delta,esm_delta+boltz" \
  --drug-modes "morgan" \
  --models "svr" \
  --split-assignments "$SPLIT_ASSIGNMENTS" \
  --interactions

echo "Finished: $(date)"
echo "Results: $OUTPUT_DIR"
