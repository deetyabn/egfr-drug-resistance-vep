#!/bin/bash
#SBATCH --job-name=esm_ridge
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --partition=mit_preemptable
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --requeue

mkdir -p logs

# ===== paths =====
REPO_DIR=${REPO_DIR:-/home/deetyabn/orcd/scratch/egfr-drug-resistance-vep}

cd REPO_DIR

python esm_quicktest.py --input cleaned_datasets/esm_input.csv --output_dir esm_ridge_results_new --run_id esm_ridge_new