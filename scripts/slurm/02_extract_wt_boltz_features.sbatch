#!/usr/bin/env bash
#SBATCH --job-name=egfr_boltz_wt_extract
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/boltz_wt_extract_%j.out
#SBATCH --error=logs/boltz_wt_extract_%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
: "${MAIN_CSV:?Set MAIN_CSV to the internal EGFR CSV}"
WT_PREDICTION_ROOT="${WT_PREDICTION_ROOT:-$PROJECT_ROOT/boltz_wt}"
FEATURES_OUT="${FEATURES_OUT:-$PROJECT_ROOT/features/boltz_wt_variant_features.csv}"
CONDA_ENV="${CONDA_ENV:-boltz}"
mkdir -p "$PROJECT_ROOT/logs" "$(dirname "$FEATURES_OUT")"
PDB=$(find "$WT_PREDICTION_ROOT" -type f \( -name '*.pdb' -o -name '*.cif' -o -name '*.mmcif' \) | sort | head -n 1)
[[ -n "$PDB" ]] || { echo "No Boltz structure found under $WT_PREDICTION_ROOT" >&2; exit 2; }
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
python "$PROJECT_ROOT/extract_boltz_structural_features.py" \
  --variants "$MAIN_CSV" --structure "$PDB" --chain A --output "$FEATURES_OUT"
