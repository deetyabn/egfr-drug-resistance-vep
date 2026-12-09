#!/bin/bash

#SBATCH --job-name=egfr_all
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=mit_preemptable
#SBATCH --time=36:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --requeue

set -euo pipefail
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

ENV_PREFIX="${ENV_PREFIX:-$REPO_DIR/.conda/egfr-ablation}"
cd "$REPO_DIR"
mkdir -p logs features results "$(dirname "$ENV_PREFIX")" "$REPO_DIR/.conda/pkgs" "$REPO_DIR/.cache/huggingface"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$REPO_DIR/.conda/pkgs}"
export HF_HOME="${HF_HOME:-$REPO_DIR/.cache/huggingface}"

if ! command -v conda >/dev/null 2>&1 && [[ -n "${CONDA_MODULE:-}" ]]; then
  module load "$CONDA_MODULE"
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "conda is unavailable. Load the cluster's Conda/Miniforge module, then submit with CONDA_MODULE=<module-name>." >&2
  exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"

ENV_YAML="$(mktemp "${TMPDIR:-/tmp}/egfr-ablation-env.XXXXXX.yml")"
trap 'rm -f "$ENV_YAML"' EXIT
cat > "$ENV_YAML" <<'YAML'
name: egfr-ablation
channels:
  - pytorch
  - nvidia
  - conda-forge
  - defaults
dependencies:
  - python=3.11
  - numpy
  - pandas
  - scipy
  - scikit-learn
  - rdkit
  - requests
  - tqdm
  - pytorch
  - pytorch-cuda=12.1
  - transformers=4.55.*
  - tokenizers
YAML
if ! conda run --prefix "$ENV_PREFIX" python -c 'import torch, transformers, rdkit, sklearn; assert tuple(map(int, transformers.__version__.split(".")[:2])) < (4, 56)' >/dev/null 2>&1; then
  if [[ -d "$ENV_PREFIX" ]]; then
    echo "Updating incomplete environment: $ENV_PREFIX"
    conda env update --prefix "$ENV_PREFIX" --file "$ENV_YAML" --prune
  else
    echo "Creating cluster environment: $ENV_PREFIX"
    conda env create --prefix "$ENV_PREFIX" --file "$ENV_YAML"
  fi
fi

export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-}"
set +u
conda activate "$ENV_PREFIX"
set -u
python -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable in this job"; print("PyTorch CUDA:", torch.cuda.get_device_name(0))'

# access or create ESM cache
if [[ -s features/esm2_t6_variant_embeddings.npz ]]; then
  echo "Reusing existing ESM cache"
else
  python scripts/cache_esm_variant_embeddings.py \
    --input cleaned_datasets/esm_input.csv \
    --output features/esm2_t6_variant_embeddings.npz \
    --model facebook/esm2_t6_8M_UR50D \
    --device cuda --batch-size 16 --window 1022
fi

# PDB features --> need to update with AF/Boltz to test hypothesis
PDB_ARGS=()
if [[ -n "${EGFR_PDB:-}" ]]; then PDB_ARGS=(--pdb "$EGFR_PDB"); fi
if [[ -s features/static_structure_features.csv ]]; then
  echo "Reusing existing static structure features"
else
  python scripts/make_static_structure_features.py \
    --input cleaned_datasets/esm_input.csv "${PDB_ARGS[@]}" \
    --output features/static_structure_features.csv
fi

# drug cache
python - <<'PY'
import pandas as pd
main = pd.read_csv('cleaned_datasets/esm_input.csv')[['drug']]
external = pd.read_csv('cleaned_datasets/robichaux_long.csv')[['drug']]
pd.concat([main, external], ignore_index=True).drop_duplicates().to_csv(
    'features/ablation_drug_names.csv', index=False
)
PY
SMILES_ARGS=()
if [[ -f drug_smiles_cache.json ]]; then
  SMILES_ARGS=(--smiles-file drug_smiles_cache.json)
elif [[ -s features/drug_morgan_rdkit.csv ]]; then
  SMILES_ARGS=(--smiles-file features/drug_morgan_rdkit.csv)
fi
python scripts/make_drug_features.py \
  --drugs-from features/ablation_drug_names.csv \
  "${SMILES_ARGS[@]}" \
  --fetch-pubchem --require-complete \
  --output features/drug_morgan_rdkit.csv

# run each set of features
RUN_SCOPE="${RUN_SCOPE:-core}"
if [[ "$RUN_SCOPE" == "core" ]]; then
  FEATURE_SETS="mutation,structure,mutation+structure,esm_delta,mutation+esm_delta+structure"
  MODELS="ridge,svr,extratrees"
elif [[ "$RUN_SCOPE" == "full" ]]; then
  FEATURE_SETS="mutation,structure,mutation+structure,esm_wt,esm_mut,esm_delta,mutation+esm_delta,esm_delta+structure,mutation+esm_delta+structure"
  MODELS="ridge,elasticnet,svr,extratrees"
else
  echo "RUN_SCOPE must be core or full" >&2; exit 2
fi

python scripts/run_egfr_ablations.py \
  --input cleaned_datasets/esm_input.csv \
  --external-test cleaned_datasets/robichaux_long.csv \
  --esm-cache features/esm2_t6_variant_embeddings.npz \
  --structure-features features/static_structure_features.csv \
  --drug-features features/drug_morgan_rdkit.csv \
  --feature-sets "$FEATURE_SETS" \
  --drug-modes identity,morgan \
  --models "$MODELS" \
  --interactions --n-repeats 5 \
  --output-dir "results/all_in_one_${RUN_SCOPE}_${SLURM_JOB_ID}"
