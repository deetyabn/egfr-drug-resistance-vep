#!/usr/bin/env bash
#SBATCH --job-name=egfr_boltz_predict
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=logs/boltz_predict_%j.out
#SBATCH --error=logs/boltz_predict_%j.err

set -euo pipefail
PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
INPUT_DIR="${INPUT_DIR:-$PROJECT_ROOT/boltz_inputs}"
PREDICTION_ROOT="${PREDICTION_ROOT:-$PROJECT_ROOT/boltz_all_variants}"
BOLTZ_CACHE="${BOLTZ_CACHE:-$PROJECT_ROOT/.boltz_cache}"
CONDA_ENV="${CONDA_ENV:-boltz}"
mkdir -p "$PROJECT_ROOT/logs" "$PREDICTION_ROOT" "$BOLTZ_CACHE"
[[ -e "$INPUT_DIR" ]] || { echo "Missing INPUT_DIR: $INPUT_DIR" >&2; exit 2; }

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
nvidia-smi
python - <<'PY'
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the allocated GPU"
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "GPU:", torch.cuda.get_device_name(0))
PY

boltz predict "$INPUT_DIR" \
  --use_msa_server \
  --out_dir "$PREDICTION_ROOT" \
  --cache "$BOLTZ_CACHE" \
  --output_format pdb \
  --accelerator gpu \
  --devices 1 \
  --model boltz2 \
  --num_workers "$SLURM_CPUS_PER_TASK"
