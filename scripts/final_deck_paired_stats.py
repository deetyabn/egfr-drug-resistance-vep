#!/usr/bin/env python3
"""Paired, position-blocked statistics for final EGFR ablation slides.

The input is the long prediction table written by ``run_egfr_ablations.py``.
It compares two feature arms within the *same* split/model/drug representation,
then resamples complete residue-position clusters.  This preserves all
substitutions and drug conditions measured at a residue.

Example
-------
python final_deck_paired_stats.py \
  --predictions results/all_predictions.csv \
  --baseline-features esm_delta \
  --candidate-features esm_delta+structure \
  --outdir final_static_structure_stats

Do not select the best model after examining these results.  Run one
pre-specified comparison per slide, e.g. ESM delta vs ESM delta + static
structure, or ESM3 delta vs ESM3 delta + mutant Boltz on the complete-case
table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


KEYS = ["variant_id", "position", "drug", "target", "study", "split", "model", "drug_features", "repeat"]


def metric(frame: pd.DataFrame, pred_col: str) -> float:
    """Study-macro Spearman; return NaN for degenerate bootstrap samples."""
    values = []
    for _, group in frame.groupby("study", sort=False):
        if group["target"].nunique() < 2 or group[pred_col].nunique() < 2:
            continue
        value = spearmanr(group["target"], group[pred_col]).statistic
        if np.isfinite(value):
            values.append(float(value))
    return float(np.mean(values)) if values else np.nan


def position_resample(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Resample complete position blocks independently within each study."""
    samples = []
    for _, group in frame.groupby("study", sort=False):
        positions = group["position"].drop_duplicates().to_numpy()
        draw = rng.choice(positions, size=len(positions), replace=True)
        lookup = {p: g for p, g in group.groupby("position", sort=False)}
        samples.extend(lookup[p] for p in draw)
    return pd.concat(samples, ignore_index=True)


def paired_swap(frame: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Swap paired predictions for complete residue positions under the null."""
    out = frame.copy()
    for _, idx in out.groupby(["study", "position"], sort=False).groups.items():
        if rng.random() < 0.5:
            left = out.loc[idx, "baseline"].copy()
            out.loc[idx, "baseline"] = out.loc[idx, "candidate"].to_numpy()
            out.loc[idx, "candidate"] = left.to_numpy()
    return out


def compare(frame: pd.DataFrame, rng: np.random.Generator, n_boot: int, n_perm: int) -> dict[str, float]:
    observed = metric(frame, "candidate") - metric(frame, "baseline")
    boots = []
    for _ in range(n_boot):
        sample = position_resample(frame, rng)
        value = metric(sample, "candidate") - metric(sample, "baseline")
        if np.isfinite(value):
            boots.append(value)
    null = []
    for _ in range(n_perm):
        swapped = paired_swap(frame, rng)
        null.append(metric(swapped, "candidate") - metric(swapped, "baseline"))
    null = np.asarray(null)
    return {
        "baseline_spearman": metric(frame, "baseline"),
        "candidate_spearman": metric(frame, "candidate"),
        "delta_spearman": observed,
        "delta_ci_low": float(np.quantile(boots, 0.025)),
        "delta_ci_high": float(np.quantile(boots, 0.975)),
        "permutation_p": float((np.sum(np.abs(null) >= abs(observed)) + 1) / (len(null) + 1)),
        "rows": int(len(frame)),
        "positions": int(frame["position"].nunique()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--baseline-features", required=True)
    parser.add_argument("--candidate-features", required=True)
    parser.add_argument("--model", default=None, help="Optional one pre-specified model")
    parser.add_argument("--drug-features", default=None, help="Optional one fixed drug encoding")
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    d = pd.read_csv(args.predictions)
    required = set(KEYS + ["features", "prediction"])
    missing = required - set(d.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if args.model:
        d = d[d["model"].eq(args.model)]
    if args.drug_features:
        d = d[d["drug_features"].eq(args.drug_features)]
    baseline = d[d["features"].eq(args.baseline_features)][KEYS + ["prediction"]].rename(columns={"prediction": "baseline"})
    candidate = d[d["features"].eq(args.candidate_features)][KEYS + ["prediction"]].rename(columns={"prediction": "candidate"})
    paired = baseline.merge(candidate, on=KEYS, how="inner", validate="one_to_one")
    if len(paired) != len(baseline) or len(paired) != len(candidate):
        raise ValueError("Feature arms do not contain identical rows after filtering. Use a complete-case table or resolve the mismatch.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = []
    for split, group in paired.groupby("split", sort=False):
        result = compare(group, rng, args.bootstrap, args.permutations)
        rows.append({"split": split, "baseline_features": args.baseline_features,
                     "candidate_features": args.candidate_features, **result})
    result = pd.DataFrame(rows)
    result.to_csv(args.outdir / "paired_position_block_statistics.csv", index=False)
    print(result.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
