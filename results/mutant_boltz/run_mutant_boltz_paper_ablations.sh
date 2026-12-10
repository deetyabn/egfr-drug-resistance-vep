#!/usr/bin/env bash
# Run matched ESM-delta + mutation + structural-context comparisons for the paper.
# Requires run_egfr_ablations.py and prepare_mutant_boltz_paper_inputs.py.
set -euo pipefail

for required in MAIN_CSV EXTERNAL_CSV SPLIT_ASSIGNMENTS ESM_CACHE WT_FEATURES MUTANT_ROWS; do
  [[ -n "${!required:-}" ]] || { echo "Export $required first." >&2; exit 2; }
done

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$PROJECT_ROOT/paper_mutant_boltz}"
RUNNER="${RUNNER:-$PROJECT_ROOT/run_egfr_ablations.py}"
PREP="${PREP:-$ANALYSIS_DIR/prepare_mutant_boltz_paper_inputs.py}"
MODEL="${MODEL:-svr}"
DRUG_MODE="${DRUG_MODE:-identity}"
N_JOBS="${N_JOBS:-1}"

mkdir -p "$ANALYSIS_DIR/inputs" "$ANALYSIS_DIR/runs"
python "$PREP" \
  --wt-features "$WT_FEATURES" \
  --mutant-rows "$MUTANT_ROWS" \
  --expected-variants "$MAIN_CSV" \
  --output-dir "$ANALYSIS_DIR/inputs"

COMMON=(--input "$MAIN_CSV" --external-test "$EXTERNAL_CSV" --esm-cache "$ESM_CACHE" \
  --split-assignments "$SPLIT_ASSIGNMENTS" --models "$MODEL" --drug-modes "$DRUG_MODE")
if [[ -n "${DRUG_FEATURES:-}" && "$DRUG_MODE" != "identity" ]]; then
  COMMON+=(--drug-features "$DRUG_FEATURES")
fi

# One shared no-structure baseline plus four tables with an identical 7-feature
# structural block.  Each run uses the same fixed held-out positions.
python "$RUNNER" "${COMMON[@]}" \
  --feature-sets "mutation+esm_delta" \
  --output-dir "$ANALYSIS_DIR/runs/no_structure"

for label in wt_context mutant_context delta_context wt_plus_delta_context; do
  python "$RUNNER" "${COMMON[@]}" \
    --boltz-features "$ANALYSIS_DIR/inputs/${label}.csv" \
    --feature-sets "mutation+esm_delta+boltz" \
    --output-dir "$ANALYSIS_DIR/runs/$label"
done

echo "Finished. Next run analyze_mutant_boltz_paper_results.py and analyze_wt_mutant_feature_similarity.py."
