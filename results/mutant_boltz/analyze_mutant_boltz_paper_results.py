#!/usr/bin/env python3
"""Compute matched, position-block bootstrap comparisons for mutant Boltz models."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LABELS = ["no_structure", "wt_context", "mutant_context", "delta_context", "wt_plus_delta_context"]
DISPLAY = {"no_structure": "No structure", "wt_context": "WT context", "mutant_context": "Mutant context", "delta_context": "Structural change", "wt_plus_delta_context": "WT + change"}


def rho(df):
    return float(spearmanr(df.target, df.prediction).statistic) if len(df) >= 3 else np.nan


def position_bootstrap(base, candidate, n_boot, seed):
    joined = base.merge(candidate, on=["variant_id", "position", "drug", "target", "study", "domain_region", "split"], suffixes=("_base", "_candidate"), validate="one_to_one")
    if len(joined) != len(base) or len(joined) != len(candidate):
        raise ValueError("Prediction rows are not perfectly matched across runs; do not compare them.")
    positions = joined.position.unique()
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for i in range(n_boot):
        draw = rng.choice(positions, size=len(positions), replace=True)
        sampled = pd.concat([joined.loc[joined.position.eq(p)] for p in draw], ignore_index=True)
        values[i] = rho(sampled.rename(columns={"prediction_candidate": "prediction"})) - rho(sampled.rename(columns={"prediction_base": "prediction"}))
    observed = rho(joined.rename(columns={"prediction_candidate": "prediction"})) - rho(joined.rename(columns={"prediction_base": "prediction"}))
    return observed, np.quantile(values, .025), np.quantile(values, .975), 2 * min((values <= 0).mean(), (values >= 0).mean()), len(joined), len(positions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True, help="Directory containing no_structure/, wt_context/, etc.")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    predictions = {}
    for label in LABELS:
        path = Path(args.runs_dir) / label / "all_predictions.csv"
        if not path.exists(): raise FileNotFoundError(path)
        d = pd.read_csv(path)
        d = d[d.model.eq("svr")].copy()
        if d.empty: raise ValueError(f"No SVR predictions in {path}")
        predictions[label] = d

    all_stats = []
    for split in sorted(predictions["no_structure"].split.unique()):
        base = predictions["no_structure"].query("split == @split")
        for label, d in predictions.items():
            candidate = d.query("split == @split")
            if label == "no_structure":
                effect, low, high, p = 0., 0., 0., 1.
                n, npos = len(base), base.position.nunique()
            else:
                effect, low, high, p, n, npos = position_bootstrap(base, candidate, args.n_bootstrap, args.seed)
            all_stats.append({"split": split, "comparison": label, "label": DISPLAY[label], "spearman": rho(candidate), "delta_spearman_vs_no_structure": effect, "ci_low": low, "ci_high": high, "two_sided_bootstrap_p": p, "n_rows": n, "n_positions": npos})
    stats = pd.DataFrame(all_stats)
    stats.to_csv(out / "matched_position_bootstrap_spearman.csv", index=False)

    fig, axes = plt.subplots(1, len(stats.split.unique()), figsize=(6 * len(stats.split.unique()), 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (split, part) in zip(axes, stats.groupby("split", sort=False)):
        part = part.set_index("comparison").loc[LABELS].reset_index()
        y = np.arange(len(part))
        ax.errorbar(part.delta_spearman_vs_no_structure, y, xerr=[part.delta_spearman_vs_no_structure - part.ci_low, part.ci_high - part.delta_spearman_vs_no_structure], fmt="o", color="#1f4e79", capsize=3)
        ax.axvline(0, color="0.4", lw=1)
        ax.set_yticks(y, part.label)
        ax.set_xlabel("Δ Spearman vs. no structure\n(95% position-bootstrap CI)")
        ax.set_title(split.replace("_", " "))
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "matched_structural_model_effects.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "matched_structural_model_effects.pdf", bbox_inches="tight")
    print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
