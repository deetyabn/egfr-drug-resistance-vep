#!/usr/bin/env python3
"""Pre-specified paired statistics for the ESM3 drug-representation array.

Primary endpoint: Robichaux unseen-drug Spearman correlation for the fixed
SVR + ESM-delta + static-structure + numeric-drug-feature configuration.
Each new representation is compared with the current drug_rich baseline using
whole-position bootstrap CIs and a paired, position-block permutation test.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

RNG = np.random.default_rng(20261124)
SPLIT = "external_unseen_positions_unseen_drugs"
MODEL = "svr"
FEATURES = "esm_delta+structure"
DRUG_MODE = "morgan"


def score(y, pred):
    return {
        "spearman": float(spearmanr(y, pred).statistic),
        "mae": float(np.abs(y - pred).mean()),
        "r2": float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
    }


def paired_scores(frame):
    y = frame.target.to_numpy()
    baseline = score(y, frame.prediction_baseline.to_numpy())
    candidate = score(y, frame.prediction_candidate.to_numpy())
    return {**{f"baseline_{k}": v for k, v in baseline.items()},
            **{f"candidate_{k}": v for k, v in candidate.items()},
            **{f"delta_{k}": candidate[k] - baseline[k] for k in baseline}}


def bootstrap(frame, n):
    groups = [x for _, x in frame.groupby("position", sort=False)]
    rows = []
    for _ in range(n):
        sampled = pd.concat([groups[i] for i in RNG.integers(0, len(groups), len(groups))], ignore_index=True)
        rows.append(paired_scores(sampled))
    return pd.DataFrame(rows)


def paired_position_permutation(frame, observed, n):
    """Swap representation prediction vectors as whole position blocks."""
    groups = [x.copy() for _, x in frame.groupby("position", sort=False)]
    null = np.empty(n)
    for i in range(n):
        chunks = []
        for group in groups:
            x = group.copy()
            if RNG.integers(0, 2):
                x[["prediction_baseline", "prediction_candidate"]] = x[["prediction_candidate", "prediction_baseline"]].to_numpy()
            chunks.append(x)
        null[i] = paired_scores(pd.concat(chunks, ignore_index=True))["delta_spearman"]
    return float((1 + np.sum(np.abs(null) >= abs(observed))) / (n + 1))


def holm(pvalues):
    """Holm-adjusted p-values, returned in the original order."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def load_predictions(results_root, name):
    path = results_root / f"esm3_drugrep_{name}" / "external_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    x = pd.read_csv(path)
    x = x[(x.split == SPLIT) & (x.model == MODEL) & (x.features == FEATURES) & (x.drug_features == DRUG_MODE)].copy()
    if x.empty:
        raise ValueError(f"No primary prediction rows in {path}")
    return x


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--baseline", default="baseline_drug_rich")
    parser.add_argument("--representations", default="ecfp4_2048,ecfp6_2048,rdkit2d,ecfp6_rdkit2d")
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--n-permutations", type=int, default=5000)
    args = parser.parse_args()

    root, out = Path(args.results_root), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    baseline = load_predictions(root, args.baseline)
    keys = ["variant_id", "position", "drug", "target", "study", "split", "model", "features", "drug_features", "repeat"]
    reps = [x.strip() for x in args.representations.split(",") if x.strip()]
    records = []
    for rep in reps:
        candidate = load_predictions(root, rep)
        pair = baseline.merge(candidate, on=keys, suffixes=("_baseline", "_candidate"), validate="one_to_one")
        if len(pair) != len(baseline) or len(pair) != len(candidate):
            raise ValueError(f"Prediction rows do not match for {rep}")
        point = paired_scores(pair)
        boot = bootstrap(pair, args.n_bootstrap)
        record = {"representation": rep, "rows": len(pair), "positions": pair.position.nunique(), **point}
        for metric in ("spearman", "mae", "r2"):
            record[f"delta_{metric}_ci_low"], record[f"delta_{metric}_ci_high"] = boot[f"delta_{metric}"].quantile([.025, .975]).to_numpy()
        record["permutation_p"] = paired_position_permutation(pair, point["delta_spearman"], args.n_permutations)
        records.append(record)
    result = pd.DataFrame(records)
    result["holm_adjusted_p"] = holm(result.permutation_p)
    result.to_csv(out / "drugrep_primary_statistics.csv", index=False)

    y = np.arange(len(result))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for ax, metric, label, title in [
        (axes[0], "spearman", "Δ Spearman (representation − baseline)", "Primary endpoint"),
        (axes[1], "mae", "Δ MAE (representation − baseline)", "Negative favors representation"),
    ]:
        point = result[f"delta_{metric}"].to_numpy()
        lo, hi = result[f"delta_{metric}_ci_low"].to_numpy(), result[f"delta_{metric}_ci_high"].to_numpy()
        ax.errorbar(point, y, xerr=np.vstack([point - lo, hi - point]), fmt="o", color="#3C2C92", capsize=4, lw=2)
        ax.axvline(0, color="#777", ls="--", lw=1)
        ax.set(yticks=y, yticklabels=result.representation, xlabel=label, title=title)
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Fixed-split, paired position-level comparison of drug representations", weight="bold", fontsize=13)
    fig.savefig(out / "drugrep_primary_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "drugrep_primary_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    report = f"""# Drug-representation statistical analysis

## Pre-specified primary comparison

This analysis compares each fixed drug representation with `baseline_drug_rich` on the Robichaux **unseen-drug** subset. It uses only `SVR + ESM delta + static structure + numeric drug representation`, because this was the primary scientifically valid zero-shot drug configuration selected before these representation results were observed.

All methods are paired on the same {len(baseline):,} rows from {baseline.position.nunique()} held-out positions. The confidence intervals resample whole positions. The two-sided permutation test swaps baseline/candidate prediction vectors as whole position blocks. Holm adjustment controls family-wise error across the four planned representation comparisons.

## Important scope limitation

These tests quantify differences on the canonical fixed split. They do **not** quantify variation across alternate internal splits. A later repeated shared-split benchmark remains necessary for a final claim of robust superiority.
"""
    (out / "DRUGREP_STATISTICAL_REPORT.md").write_text(report)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
