#!/usr/bin/env bash
#SBATCH --job-name=egfr_mut_boltz_paper
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/egfr_mut_boltz_paper_%j.out
#SBATCH --error=logs/egfr_mut_boltz_paper_%j.err

# Before sbatch, export: PROJECT_ROOT, MAIN_CSV, EXTERNAL_CSV, SPLIT_ASSIGNMENTS,
# ESM_CACHE, WT_FEATURES, MUTANT_ROWS.  Optionally export ANALYSIS_DIR, MODEL,
# DRUG_MODE, and DRUG_FEATURES.  Submit from an environment in which python has
# numpy/pandas/scipy/sklearn/matplotlib installed.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
ANALYSIS_DIR="${ANALYSIS_DIR:-$PROJECT_ROOT/paper_mutant_boltz}"
mkdir -p "$PROJECT_ROOT/logs"

bash "$ANALYSIS_DIR/run_mutant_boltz_paper_ablations.sh"

python "$ANALYSIS_DIR/analyze_mutant_boltz_paper_results.py" \
  --runs-dir "$ANALYSIS_DIR/runs" \
  --output-dir "$ANALYSIS_DIR/results" \
  --n-bootstrap 10000

python "$ANALYSIS_DIR/analyze_wt_mutant_feature_similarity.py" \
  --changes "$ANALYSIS_DIR/inputs/wt_mutant_feature_changes.csv" \
  --output-dir "$ANALYSIS_DIR/similarity/all_mutants"

python "$ANALYSIS_DIR/analyze_wt_mutant_feature_similarity.py" \
  --changes "$ANALYSIS_DIR/inputs/wt_mutant_feature_changes.csv" \
  --output-dir "$ANALYSIS_DIR/similarity/high_confidence" \
  --min-plddt 70

echo "Paper analyses complete: $ANALYSIS_DIR"
