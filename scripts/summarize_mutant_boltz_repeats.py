#!/usr/bin/env python3
"""Summarize five pre-specified repeated split statistics with Holm correction."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd


def exact_sign_flip_p(values: np.ndarray) -> float:
    observed = abs(values.mean())
    null = np.array([abs(np.mean(np.asarray(signs) * values)) for signs in itertools.product((-1, 1), repeat=len(values))])
    return float(np.mean(null >= observed - 1e-15))


def holm(pvalues: pd.Series) -> pd.Series:
    ordered = pvalues.sort_values()
    adjusted = pd.Series(index=ordered.index, dtype=float)
    previous = 0.0
    m = len(ordered)
    for rank, (idx, p) in enumerate(ordered.items()):
        value = min(1.0, (m - rank) * p)
        adjusted[idx] = max(previous, value)
        previous = adjusted[idx]
    return adjusted.reindex(pvalues.index)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    files = sorted(args.results_root.glob("repeat_*/statistics/paired_position_block_statistics.csv"))
    if len(files) < 2:
        raise ValueError("Need at least two completed repeated-split statistics files.")
    frames = []
    for path in files:
        d = pd.read_csv(path)
        d["repeat_id"] = path.parents[1].name
        frames.append(d)
    per_repeat = pd.concat(frames, ignore_index=True)
    args.outdir.mkdir(parents=True, exist_ok=True)
    per_repeat.to_csv(args.outdir / "mutant_boltz_repeated_split_statistics.csv", index=False)

    rows = []
    for split, group in per_repeat.groupby("split", sort=False):
        values = group["delta_spearman"].to_numpy(dtype=float)
        rows.append({
            "split": split,
            "n_repeats": len(group),
            "mean_delta_spearman": values.mean(),
            "median_delta_spearman": np.median(values),
            "sd_delta_spearman": values.std(ddof=1) if len(values) > 1 else np.nan,
            "min_delta_spearman": values.min(),
            "max_delta_spearman": values.max(),
            "positive_repeats": int((values > 0).sum()),
            "sign_flip_p": exact_sign_flip_p(values),
            "mean_within_split_permutation_p": group["permutation_p"].mean(),
        })
    summary = pd.DataFrame(rows)
    summary["holm_adjusted_sign_flip_p"] = holm(summary["sign_flip_p"])
    summary.to_csv(args.outdir / "mutant_boltz_repeated_split_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
