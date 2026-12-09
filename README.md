# Predicting EGFR variant response to kinase inhibitors


**Do features from a 3D reference structure improve drug-response prediction at unseen EGFR residue positions?** Our main experiment compared **ESM-2 + sequence-position features** with **the same features + reference-structure measurements**. Both models used the same substitutions, assay backgrounds, drugs, and position splits. Adding wild-type geometry gave a paired MAE gain of −0.000139 (95% interval −0.000329 to +0.000056) on 235 held-out sites. [Final notebooks, results, and reproduction instructions](docs/analysis.md)

The primary endpoint is the change in standardized mean absolute error (MAE). We computed MAE within Kim and within Hayes, then gave each study equal weight. A positive gain (MAE without geometry minus MAE with geometry) favors structure. [Paired MAE figure](results/paired_esm2_alphafold/paired_mae.png) · [Results by assay](results/paired_esm2_alphafold/per_condition_metrics.csv)

## Source data

| Source file | Measurement or reference | Role |
| --- | --- | --- |
| [Hayes workbook](data/raw/hayes-z-scores.xlsx) | Erlotinib enrichment Z-score from a full-length EGFR substitution screen in PC9 cells, sheet `All` | Internal evaluation across EGFR |
| [Kim workbook](data/raw/kim-supp.xlsx) | Prime-editing resistance scores from a kinase-focused screen, sheet `Supplementary Table 5`. Afatinib and osimertinib were tested in an exon-19-deletion background, with a third osimertinib condition carrying T790M | Internal evaluation within each condition |
| [Robichaux workbook](data/raw/robichaux.xlsx) | Replicate measurements of log(mutant/WT IC₅₀) in Ba/F3 cells, sheet `Panel A` | External transfer to shared and unseen drugs |
| [Canonical EGFR sequence](data/raw/egfr_P00533.fasta) | UniProt P00533, 1,210 residues | Reference amino acids and residue numbering across assays |

## To get the results

1. Run [01 · Clean and explore EGFR](01_clean_and_explore_egfr.ipynb) from the repository root to read Hayes and Kim, verify substitutions against the reference sequence, and record exclusions. The `source_file` column in the cleaned CSVs and observation map is the original filename relative to `data/raw/`. Its sheet and row identify the workbook record.
2. Run [02 · Data preparation](02_data_preparation.ipynb) from the root to aggregate 27,312 source measurements into 26,779 substitution–condition rows and assign shared position splits. Run `python scripts/robichaux_processing.py` to build the external table of 486 substitution–drug rows. [Modeling manifest](cleaned_datasets/modeling_v1/manifest.json) · [External table](cleaned_datasets/robichaux_long.csv)
3. Follow the [final analyses](docs/analysis.md) for notebooks 03–08. Reserving the 20 Robichaux positions leaves 26,093 internal rows. [Final split counts](cleaned_datasets/final_analysis_v1/split_counts.csv) · [Assay coverage figure](cleaned_datasets/final_analysis_v1/coverage_map.png) · [External prediction figure](results/ablation_uniform_split_robichaux/checkin_figures/04_external_prediction_scatter.png)

The early exploration notebooks cover score distributions, class imbalance, and variant tracks. They run from the repository root or from their own directory. [Hayes and Kim exploration](notebooks/exploration/data_exploration.ipynb) · [Kim score distributions](notebooks/exploration/kim_data_exploration.ipynb) · [Variant-track figure](results/exploration/egfr_tracks_combined.png)

<details>
<summary>Check-in results and original work plan</summary>

## Where Check-in 2 left us

- The cleaning and preparation notebooks aggregate 27,312 Kim/Hayes observations into 26,779 substitution–condition rows. Each of 1,208 canonical residue positions belongs to one fixed partition. Source identifiers, published scores, background annotations, and quality flags are retained. [Cleaning](01_clean_and_explore_egfr.ipynb) · [Preparation](02_data_preparation.ipynb) · [Data manifest](cleaned_datasets/modeling_v1/manifest.json)
- Dominique’s ridge models showed condition-dependent ranking gains from ESM-2, with MAE near the condition-median baseline. They used 5,496 test rows. Deetya’s latest ablations used 5,258 internal test rows after reserving the 20 Robichaux positions. The external panel contains 27 substitutions across 18 drugs, with weak ranking on both shared and unseen drugs. Use the latter split policy for the final comparison. [Check-in ridge metrics](results/checkin2_per_condition_metrics.csv) · [Fixed-split results](results/ablation_uniform_split_robichaux/ablation_metrics_long.csv) · [External split audit](results/ablation_uniform_split_robichaux/external_generalization_audit.csv)
- The existing feature table supplies amino-acid chemistry, linear position, a domain flag, and sequence distances to selected residues. Coordinate-derived features are the missing comparison. The previous drug comparison used **one-hot drug identity** and **Morgan fingerprints with RDKit descriptors**.

**Model fitting and statistics.** Use a validation-selected regression setup, fix drug identity and assay-background inputs across arms, and keep the structure comparison on identical rows even if coordinate coverage is incomplete. Fit preprocessing on eligible training rows. Keep internal test positions out of model selection and fitting. For external evaluation, lock the setup before refitting on eligible training and validation rows. Both evaluation panels were examined at check-in. Report paired MAE differences with 95% bootstrap intervals by resampling entire residue positions. For the primary statistical test, swap the two models’ predictions together for all rows at each position. 

**External interpretation.** Report within-drug ranking separately for the 3 shared and 15 unseen drugs. The external MAE uses targets standardized within each drug across the Robichaux panel, so zero represents that panel’s drug mean. All unseen drug names receive the same unknown identity encoding. Show prediction spread alongside ranking to make shrinkage toward the mean visible. [Robichaux processing](scripts/robichaux_processing.py)

## Planned deeper dive into full-length and kinase-focused coverage

Hayes sampled substitutions across full-length EGFR. Kim focused its editing screen around the kinase domain. Both modeling tables use canonical EGFR as the sequence proxy. The positions that a screen measured and the sequence context supplied to an embedding model are separate experimental choices. For the final annotation use the UniProt protein kinase domain, **residues 712–979 inclusive**. The older static-feature script defaults to 696–1022. Use the documented UniProt bounds for the final position control and keep all positions actually measured by Kim visible in the coverage map. [UniProt EGFR](https://www.uniprot.org/uniprotkb/P00533/entry) · [Earlier feature definition](scripts/make_static_structure_features.py)

1. **Is prediction easier in the kinase domain within one assay?** Using one fixed model’s saved predictions, report Hayes results on all test rows, kinase-domain rows, and rows outside the domain. Compare each with its baseline on the same rows. Report MAE, Spearman, row and position counts, and position-level uncertainty. This holds erlotinib, assay, and model fixed.
2. **Does the Hayes–Kim performance gap persist on the same substitutions?** For each Kim condition, match internal test rows to Hayes by canonical position, reference amino acid, and mutant amino acid. Score the same variants separately against each assay’s own target. Show how the gap changes from the broader panels to the matched panels. Drug, assay, and genetic background can still explain a residual gap.
3. **Does kinase-focused training improve prediction?** Train one model on all eligible Hayes training positions and a second on kinase-domain Hayes positions only. Evaluate both on the **same Hayes kinase-domain test rows** with a common target scale and feature set. Select any hyperparameters using the same kinase-domain validation positions. Add repeated, position-count-matched samples from the broader training set to gauge the effect of training-set size. A paired gain here answers the training question directly.
4. **If time permits, does sequence context itself matter?** On that same kinase-only cohort, compare embeddings from the usual canonical-sequence windows with embeddings from a kinase-domain crop. Keep mutation rows, fold assignments, pooling rule, and prediction head fixed. This is a separate follow-up to the coverage and training comparisons.

</details>
