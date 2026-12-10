#!/usr/bin/env bash
# Rebuild YAMLs, run a disk-bounded Boltz array, then merge compact features.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
MAIN_CSV="${MAIN_CSV:-$PROJECT_ROOT/cleaned_datasets/modeling_v1/egfr_modeling.csv}"
INPUT_DIR="${INPUT_DIR:-$PROJECT_ROOT/boltz_inputs}"
MANIFEST="${MANIFEST:-$PROJECT_ROOT/boltz_inputs_manifest.csv}"
ROWS_DIR="${ROWS_DIR:-$PROJECT_ROOT/features/boltz_rows}"
FEATURES_OUT="${FEATURES_OUT:-$PROJECT_ROOT/features/boltz_mutant_variant_features.csv}"
BOLTZ_CACHE="${BOLTZ_CACHE:-$PROJECT_ROOT/.boltz_cache}"
CONDA_ENV="${CONDA_ENV:-boltz}"
MAX_CONCURRENT="${MAX_CONCURRENT:-10}"
VARIANTS_PER_TASK="${VARIANTS_PER_TASK:-25}"
DSSP_BIN="${DSSP_BIN:-$(command -v mkdssp || true)}"

for path in "$PROJECT_ROOT/make_boltz_variant_inputs.py" "$PROJECT_ROOT/extract_one_boltz_structure.py" \
            "$PROJECT_ROOT/slurm/01_boltz_array_extract_cleanup.sbatch" "$PROJECT_ROOT/slurm/02_merge_boltz_rows.sbatch"; do
  [[ -e "$path" ]] || { echo "Missing required pipeline file: $path" >&2; exit 2; }
done
[[ -e "$MAIN_CSV" ]] || { echo "Missing MAIN_CSV: $MAIN_CSV" >&2; exit 2; }

mkdir -p "$PROJECT_ROOT/logs" "$ROWS_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
python "$PROJECT_ROOT/make_boltz_variant_inputs.py" \
  --input "$MAIN_CSV" --outdir "$INPUT_DIR" --manifest "$MANIFEST" --chain A

count=$(($(wc -l < "$MANIFEST") - 1))
(( count > 0 )) || { echo "Manifest has no variants" >&2; exit 2; }
(( VARIANTS_PER_TASK > 0 )) || { echo "VARIANTS_PER_TASK must be positive" >&2; exit 2; }
array_count=$(( (count + VARIANTS_PER_TASK - 1) / VARIANTS_PER_TASK ))

array_job=$(sbatch --parsable --array="0-$((array_count - 1))%$MAX_CONCURRENT" \
  --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MANIFEST="$MANIFEST",ROWS_DIR="$ROWS_DIR",BOLTZ_CACHE="$BOLTZ_CACHE",CONDA_ENV="$CONDA_ENV",DSSP_BIN="$DSSP_BIN",VARIANTS_PER_TASK="$VARIANTS_PER_TASK",TOTAL_VARIANTS="$count" \
  "$PROJECT_ROOT/slurm/01_boltz_array_extract_cleanup.sbatch")
merge_job=$(sbatch --parsable --dependency="afterok:$array_job" \
  --export=ALL,PROJECT_ROOT="$PROJECT_ROOT",MANIFEST="$MANIFEST",ROWS_DIR="$ROWS_DIR",FEATURES_OUT="$FEATURES_OUT",CONDA_ENV="$CONDA_ENV" \
  "$PROJECT_ROOT/slurm/02_merge_boltz_rows.sbatch")
echo "Submitted compact Boltz array=$array_job (variants=$count, array tasks=$array_count, variants/task=$VARIANTS_PER_TASK, max concurrent=$MAX_CONCURRENT); merge=$merge_job"
