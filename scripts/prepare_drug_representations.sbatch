#!/usr/bin/env bash
#SBATCH --job-name=egfr_drugrep_prep
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
: "${PROJECT_ROOT:?Set PROJECT_ROOT when submitting.}"
: "${CONDA_ENV:?Set CONDA_ENV to the environment containing RDKit.}"
: "${SMILES_FILE:?Set SMILES_FILE to curated drug→SMILES JSON or CSV.}"

cd "$PROJECT_ROOT"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

python -c "from rdkit import Chem; print('RDKit OK')"
python build_drug_representations.py \
  --input "$PROJECT_ROOT/features/drug_rich.csv" \
  --smiles-file "$SMILES_FILE" \
  --output-dir "$PROJECT_ROOT/features/drug_representations"
