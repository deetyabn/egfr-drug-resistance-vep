# EGFR held-out position analyses

On 5,258 test observations at 235 EGFR sites, adding wild-type AlphaFold geometry changed study-balanced mean absolute error from 0.715954 to 0.716093. In the Kim osimertinib assay without T790M, the sequence-plus-position model ranked site medians with Spearman ρ = 0.415 and correctly ordered 50.1% of substitution pairs within sites. [Paired statistics](../results/paired_esm2_alphafold/primary_comparison.csv) · [Ranking by assay](../results/06_prediction_patterns_and_burial/ranking_by_condition.csv)

| Notebook | Question | Saved evidence |
| --- | --- | --- |
| [03 · Cohort and coverage](../03_final_analysis_table_and_coverage.ipynb) | Which observations and sites enter each split after reserving the external positions? | [Split counts](../cleaned_datasets/final_analysis_v1/split_counts.csv) · [Coverage figure](../cleaned_datasets/final_analysis_v1/coverage_map.png) · [Residue features](../cleaned_datasets/final_analysis_v1/residue_3d_features.csv) |
| [04 · Paired ESM-2 and AlphaFold](../04_paired_esm2_alphafold.ipynb) | Does adding three WT geometry features reduce error on the same test rows? | [Predictions](../results/paired_esm2_alphafold/paired_test_predictions.csv) · [Paired effect with interval](../results/paired_esm2_alphafold/paired_mae.png) |
| [05 · Coverage and errors](../05_coverage_and_errors.ipynb) | Does the assay gap persist on matched substitutions? What changes with kinase-only training? | [Matched gaps](../results/05_coverage_and_errors/matched_spearman_gaps.csv) · [Training comparison](../results/05_coverage_and_errors/hayes_training_comparison.csv) · [Selected examples](../results/05_coverage_and_errors/selected_examples.csv) |
| [06 · Ranking and burial](../06_prediction_patterns_and_burial.ipynb) | Can the model distinguish substitutions at one site? Does burial modify the effect of hydrophobicity? | [Ranking figure](../results/06_prediction_patterns_and_burial/position_and_substitution_ranking.png) · [Measured versus predicted](../results/06_prediction_patterns_and_burial/measured_vs_predicted.png) · [Burial comparison](../results/06_prediction_patterns_and_burial/interaction_paired_mae.csv) |
| [07 · Final sequence baselines](../07_final_split_model_comparison.ipynb) | How do ESM-2 and simple amino-acid features compare on the final split? | [Equal-study scores](../results/07_model_comparison/overall_equal_study.csv) · [Paired tests](../results/07_model_comparison/paired_tests_equal_study.csv) · [Baseline figure](../results/07_model_comparison/model_comparison.png) |
| [08 · Mutant side-chain contacts](../08_mutant_structure.ipynb) | Do substitution-specific FASPR packing features help beyond WT geometry? | [Paired results](../results/08_mutant_structure/paired_mae.csv) · [Crystal comparison](../results/08_mutant_structure/crystal_pair.csv) · [Pinned inputs](../results/08_mutant_structure/inputs/) |

The earlier check-in used 5,496 test rows and a different tuning and aggregation procedure. Its original per-assay scores for all four models are available in [checkin2_per_condition_metrics.csv](../results/checkin2_per_condition_metrics.csv). The final sequence baseline is notebook 07.

## Running the notebooks

Run 03–08 in numerical order from the repository root. The saved tables and figures can be inspected directly. Notebook 03 starts from the versioned [prepared data](../cleaned_datasets/modeling_v1/). Notebook 04 supplies the predictions used by 05, 06, and 08. Notebook 06 reads notebook 05’s selected examples for its annotated figure.

The fits in 04–08 use a local mutation-site ESM-2 cache. To generate it on a fresh checkout, run the following command in the repository root with NumPy, pandas, SciPy, scikit-learn, PyTorch, and Transformers installed. The first build requires the pretrained Hugging Face model `facebook/esm2_t6_8M_UR50D` and embeds each substitution in the original modeling table. Subsequent runs reuse the cache. The separate array under `features/esm2_t6_variant_embeddings.npz` contains window-pooled embeddings for another analysis.

```sh
python scripts/dom_esm_test.py --cache-only
```

The notebooks also use Jupyter/IPython and Matplotlib. The structure analyses use Biopython and PyDSSP, notebook 07 imports threadpoolctl, and notebook 08 builds the bundled FASPR source with a C++ compiler. The source archive includes its license and rotamer library. Notebook 08 checks the archive and both input crystal structures against their saved hashes.

For the separate Slurm ablation sweep, submit the job from the repository root so it resolves the scripts and data there. Create the log directory before submission so Slurm can open its output files.

```sh
mkdir -p logs
sbatch scripts/run_all_ablations.slurm
```
