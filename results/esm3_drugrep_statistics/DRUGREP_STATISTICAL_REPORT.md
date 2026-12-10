# Drug-representation statistical analysis

## Pre-specified primary comparison

This analysis compares each fixed drug representation with `baseline_drug_rich` on the Robichaux **unseen-drug** subset. It uses only `SVR + ESM delta + static structure + numeric drug representation`, because this was the primary scientifically valid zero-shot drug configuration selected before these representation results were observed.

All methods are paired on the same 405 rows from 20 held-out positions. The confidence intervals resample whole positions. The two-sided permutation test swaps baseline/candidate prediction vectors as whole position blocks. Holm adjustment controls family-wise error across the four planned representation comparisons.

## Important scope limitation

These tests quantify differences on the canonical fixed split. They do **not** quantify variation across alternate internal splits. A later repeated shared-split benchmark remains necessary for a final claim of robust superiority.
