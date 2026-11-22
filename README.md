# Predicting EGFR variant response to kinase inhibitors

## The final comparison

**Do features from a 3D reference structure improve drug-response prediction at unseen EGFR residue positions?** Our main experiment will compare **ESM-2 + sequence-position features** with **the same features + reference-structure measurements**. Both models will see the same substitutions, assay backgrounds, drugs, and position splits. A gain would support using reference geometry for this task. 

The primary endpoint is the change in standardized mean absolute error (MAE). Compute MAE within Kim and within Hayes, then give each study equal weight. Define improvement as MAE without 3D features minus MAE with 3D features, so a positive value favors structure. Report MAE and Spearman rank correlation for each of the four internal assay conditions as well.

## Where Check-in 2 left us

| Dataset | Measurement and coverage | Role |
| --- | --- | --- |
| Hayes | Erlotinib enrichment Z-score from a full-length EGFR substitution screen in PC9 cells | Internal evaluation across EGFR |
| Kim | Prime-editing resistance scores for a kinase-focused screen. Afatinib and osimertinib were tested in an exon-19-deletion background, with a third osimertinib condition carrying T790M | Internal evaluation within each condition |
| Robichaux | Replicate measurements of log(mutant/WT IC₅₀) in Ba/F3 cells, summarized per substitution and inhibitor | External transfer to shared and unseen drugs |

- The cleaning and preparation notebooks aggregate 27,312 Kim/Hayes observations into 26,779 substitution–condition rows. Each of 1,208 canonical residue positions belongs to one fixed partition. Source identifiers, published scores, background annotations, and quality flags are retained. [Cleaning](01_clean_and_explore_egfr.ipynb) · [Preparation](02_data_preparation.ipynb) · [Data manifest](cleaned_datasets/modeling_v1/manifest.json)
- Dominique’s ridge models showed condition-dependent ranking gains from ESM-2, with MAE near the condition-median baseline. They used 5,496 test rows. Deetya’s latest ablations used 5,258 internal test rows after reserving the 20 Robichaux positions. The external panel contains 27 substitutions across 18 drugs, with weak ranking on both shared and unseen drugs. Use the latter split policy for the final comparison. [Ridge figures](dom_working_folder/results_figures/) · [Fixed-split results](ablation_uniform_split_robichaux/ablation_metrics_long.csv) · [External split audit](ablation_uniform_split_robichaux/external_generalization_audit.csv)
- The existing feature table supplies amino-acid chemistry, linear position, a domain flag, and sequence distances to selected residues. Coordinate-derived features are the missing comparison. The previous drug comparison used **one-hot drug identity** and **Morgan fingerprints with RDKit descriptors**.

## Work plan

| When | Lead | Deliverable |
| --- | --- | --- |
| Nov 22–24  | Run notebook 03, review the split counts, target scalers, assay summary, and coverage map. These row IDs define the benchmark. |
| Nov 23–25  | Map a reference EGFR structure to canonical P00533. Extract relative solvent accessibility, secondary structure, and local 3D contact count. Record structure accession/version, chain, residue coverage, and confidence. |
| Nov 24–26 |  Run a training-condition median baseline, simple amino-acid features, ESM-2 alone, ESM-2 + position, and the primary structure comparison. Save predictions for every row and model, including the internal test set. |
| Nov 26–28 | Estimate uncertainty, run the coverage comparisons below, and select one representative improvement and one substantial miss with reliable measurements. |
| Nov 28–30 |  Freeze the figures and results table. |



**Model fitting and statistics.** Use a validation-selected regression setup, fix drug identity and assay-background inputs across arms, and keep the structure comparison on identical rows even if coordinate coverage is incomplete. Fit preprocessing on eligible training rows. Keep internal test positions out of model selection and fitting. For external evaluation, lock the setup before refitting on eligible training and validation rows. Both evaluation panels were examined at check-in. Report paired MAE differences with 95% bootstrap intervals by resampling entire residue positions. For the primary statistical test, swap the two models’ predictions together for all rows at each position. 

**External interpretation.** Report within-drug ranking separately for the 3 shared and 15 unseen drugs. The external MAE uses targets standardized within each drug across the Robichaux panel, so zero represents that panel’s drug mean. All unseen drug names receive the same unknown identity encoding. Show prediction spread alongside ranking to make shrinkage toward the mean visible. [Robichaux processing](robichaux_processing.py)

## Planned deeper dive into full-length and kinase-focused coverage

Hayes sampled substitutions across full-length EGFR. Kim focused its editing screen around the kinase domain. Both modeling tables use canonical EGFR as the sequence proxy. The positions that a screen measured and the sequence context supplied to an embedding model are separate experimental choices. For the final annotation use the UniProt protein kinase domain, **residues 712–979 inclusive**. The older static-feature script defaults to 696–1022. Use the documented UniProt bounds for the final position control and keep all positions actually measured by Kim visible in the coverage map. [UniProt EGFR](https://www.uniprot.org/uniprotkb/P00533/entry) · [Earlier feature definition](make_static_structure_features.py)

1. **Is prediction easier in the kinase domain within one assay?** Using one fixed model’s saved predictions, report Hayes results on all test rows, kinase-domain rows, and rows outside the domain. Compare each with its baseline on the same rows. Report MAE, Spearman, row and position counts, and position-level uncertainty. This holds erlotinib, assay, and model fixed.
2. **Does the Hayes–Kim performance gap persist on the same substitutions?** For each Kim condition, match internal test rows to Hayes by canonical position, reference amino acid, and mutant amino acid. Score the same variants separately against each assay’s own target. Show how the gap changes from the broader panels to the matched panels. Drug, assay, and genetic background can still explain a residual gap.
3. **Does kinase-focused training improve prediction?** Train one model on all eligible Hayes training positions and a second on kinase-domain Hayes positions only. Evaluate both on the **same Hayes kinase-domain test rows** with a common target scale and feature set. Select any hyperparameters using the same kinase-domain validation positions. Add repeated, position-count-matched samples from the broader training set to gauge the effect of training-set size. A paired gain here answers the training question directly.
4. **If time permits, does sequence context itself matter?** On that same kinase-only cohort, compare embeddings from the usual canonical-sequence windows with embeddings from a kinase-domain crop. Keep mutation rows, fold assignments, pooling rule, and prediction head fixed. This is a separate follow-up to the coverage and training comparisons.

## Figures for the submission

1. **Assay coverage.** Three residue tracks across canonical EGFR with the kinase region shaded and the external sites identified. Pair with the retained row and position counts.
2. **Main structure result.** Paired change in MAE with 95% intervals and condition-specific ranking. State the common test cohort and how many positions have mapped structural features.
3. **Coverage and errors.** Show the Hayes full-length, kinase, and matched-substitution results, then illustrate one improvement and one miss with measured values, predictions, and assay context.
4. **External transfer.** Show shared- and unseen-drug performance against baseline, plus observed versus predicted response on common axes. Discuss the different experimental endpoint when comparing with prior structure-based work. [Maus et al., Boltz-kinase](papers/boltz_k_egfr_cancer_disc_paper-4.pdf)
