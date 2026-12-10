#!/usr/bin/env bash
# One array task predicts one mutant, writes a feature row, then removes its PDB.
# Submit through submit_compact_boltz_pipeline.sh rather than directly.
#SBATCH --job-name=egfr_boltz_compact
#SBATCH --partition=mit_preemptable
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/boltz_compact_%A_%a.out
#SBATCH --error=logs/boltz_compact_%A_%a.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$SLURM_SUBMIT_DIR}"
MANIFEST="${MANIFEST:?Set MANIFEST to the YAML manifest}"
ROWS_DIR="${ROWS_DIR:-$PROJECT_ROOT/features/boltz_rows}"
BOLTZ_CACHE="${BOLTZ_CACHE:-$PROJECT_ROOT/.boltz_cache}"
CONDA_ENV="${CONDA_ENV:-boltz}"
DSSP_BIN="${DSSP_BIN:-}"
: "${VARIANTS_PER_TASK:?Set VARIANTS_PER_TASK}"
: "${TOTAL_VARIANTS:?Set TOTAL_VARIANTS}"

mkdir -p "$PROJECT_ROOT/logs" "$ROWS_DIR" "$BOLTZ_CACHE"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

first_index=$((SLURM_ARRAY_TASK_ID * VARIANTS_PER_TASK))
last_index=$((first_index + VARIANTS_PER_TASK - 1))
(( last_index < TOTAL_VARIANTS )) || last_index=$((TOTAL_VARIANTS - 1))
(( first_index < TOTAL_VARIANTS )) || exit 0

temporary_dir=""
cleanup() { [[ -z "$temporary_dir" ]] || rm -rf "$temporary_dir"; }
trap cleanup EXIT
nvidia-smi

for ((variant_index=first_index; variant_index<=last_index; variant_index++)); do
  # The existing generator writes comma-safe variant IDs and absolute YAML paths.
  record=$(sed -n "$((variant_index + 2))p" "$MANIFEST")
  [[ -n "$record" ]] || { echo "No manifest record for index $variant_index" >&2; exit 2; }
  IFS=, read -r variant_id position wt mut yaml <<< "$record"

  safe_id=$(printf '%s' "$variant_id" | tr -cs '[:alnum:]._-' '_')
  output="$ROWS_DIR/${safe_id}.csv"
  if [[ -s "$output" ]]; then
    echo "Already extracted $variant_id: $output"
    continue
  fi

  temporary_parent="${SLURM_TMPDIR:-$PROJECT_ROOT/tmp_boltz}"
  mkdir -p "$temporary_parent"
  temporary_dir=$(mktemp -d "$temporary_parent/boltz_${SLURM_JOB_ID}_${variant_index}_XXXX")

  boltz predict "$yaml" \
    --use_msa_server \
    --out_dir "$temporary_dir/prediction" \
    --cache "$BOLTZ_CACHE" \
    --output_format pdb \
    --accelerator gpu \
    --devices 1 \
    --model boltz2 \
    --num_workers "$SLURM_CPUS_PER_TASK"

  pdb=$(find "$temporary_dir/prediction" -type f -name '*.pdb' | sort | grep -E '(rank_0|model_0)' | head -n 1 || true)
  [[ -n "$pdb" ]] || pdb=$(find "$temporary_dir/prediction" -type f -name '*.pdb' | sort | head -n 1)
  [[ -n "$pdb" ]] || { echo "Boltz wrote no PDB for $variant_id" >&2; exit 1; }

  dssp_args=()
  [[ -n "$DSSP_BIN" ]] && dssp_args=(--dssp "$DSSP_BIN")
  python "$PROJECT_ROOT/extract_one_boltz_structure.py" \
    --variant-id "$variant_id" --position "$position" --wt "$wt" --mut "$mut" \
    --structure "$pdb" --structure-id "boltz2:${variant_id}:rank_0" --chain A \
    "${dssp_args[@]}" --output "$output"

  rm -rf "$temporary_dir"
  temporary_dir=""
  echo "Completed $variant_id; deleted temporary prediction."
done
