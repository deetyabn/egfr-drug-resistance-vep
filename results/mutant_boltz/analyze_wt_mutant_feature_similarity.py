#!/usr/bin/env python3
"""Quantify and visualize mutation-induced shifts in matched Boltz descriptors."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--changes", required=True, help="wt_mutant_feature_changes.csv from the preparation script")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--min-plddt", type=float, default=None, help="Optional mutant pLDDT sensitivity threshold")
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.changes)
    features = [c.removeprefix("wt_") for c in d if c.startswith("wt_")]
    if args.min_plddt is not None:
        if "mut_plddt" not in d: raise ValueError("mut_plddt unavailable")
        d = d.loc[d.mut_plddt >= args.min_plddt].copy()
    if d.empty: raise ValueError("No rows remain after confidence filtering")

    rows = []
    z_wt, z_mut = [], []
    for feature in features:
        wt, mut = d[f"wt_{feature}"].astype(float), d[f"mut_{feature}"].astype(float)
        finite = wt.notna() & mut.notna()
        wt, mut = wt[finite], mut[finite]
        median = wt.median(); q1, q3 = wt.quantile(.25), wt.quantile(.75)
        scale = q3 - q1
        if not np.isfinite(scale) or scale == 0: scale = wt.std()
        if not np.isfinite(scale) or scale == 0: scale = 1.0
        d.loc[finite, f"z_wt_{feature}"] = (wt - median) / scale
        d.loc[finite, f"z_mut_{feature}"] = (mut - median) / scale
        rows.append({"feature": feature, "n": int(finite.sum()), "spearman_wt_vs_mut": spearmanr(wt, mut).statistic, "mean_signed_change": float((mut-wt).mean()), "median_abs_change_in_wt_IQR": float(((mut-wt).abs()/scale).median())})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "wt_mutant_feature_similarity_summary.csv", index=False)

    zw = d[[f"z_wt_{x}" for x in features]].to_numpy(float)
    zm = d[[f"z_mut_{x}" for x in features]].to_numpy(float)
    valid = np.isfinite(zw) & np.isfinite(zm)
    # Median-impute only for the multivariate score; raw per-feature summaries retain their true n.
    zw = np.where(valid, zw, 0.0); zm = np.where(valid, zm, 0.0)
    denom = np.linalg.norm(zw, axis=1) * np.linalg.norm(zm, axis=1)
    d["standardized_structural_distance"] = np.linalg.norm(zm - zw, axis=1)
    d["standardized_cosine_similarity"] = np.divide((zw * zm).sum(axis=1), denom, out=np.full(len(d), np.nan), where=denom > 0)
    keep = ["variant_id", "standardized_structural_distance", "standardized_cosine_similarity", "mut_plddt"]
    d[keep].to_csv(out / "per_variant_structural_similarity.csv", index=False)

    ncols = 3; nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.2*nrows), squeeze=False)
    for ax, feature in zip(axes.flat, features):
        x, y = d[f"wt_{feature}"], d[f"mut_{feature}"]
        ax.scatter(x, y, s=4, alpha=.17, color="#2166ac", rasterized=True)
        lo, hi = np.nanmin([x.min(), y.min()]), np.nanmax([x.max(), y.max()])
        ax.plot([lo, hi], [lo, hi], color="0.35", lw=.8)
        r = summary.loc[summary.feature.eq(feature), "spearman_wt_vs_mut"].iloc[0]
        ax.set_title(f"{feature}\nρ = {r:.2f}")
        ax.set_xlabel("WT value"); ax.set_ylabel("Mutant value")
    for ax in axes.flat[len(features):]: ax.axis("off")
    fig.tight_layout()
    suffix = "" if args.min_plddt is None else f"_plddt_ge_{args.min_plddt:g}"
    fig.savefig(out / f"wt_vs_mutant_feature_scatter{suffix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"wt_vs_mutant_feature_scatter{suffix}.pdf", bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(5.3, 3.8))
    ax.hist(d.standardized_structural_distance, bins=50, color="#1f4e79", edgecolor="white")
    ax.set(xlabel="WT–mutant structural distance (WT-IQR standardized)", ylabel="Number of variants")
    fig.tight_layout()
    fig.savefig(out / f"structural_distance_distribution{suffix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"structural_distance_distribution{suffix}.pdf", bbox_inches="tight")
    print(summary.to_string(index=False))
    print(d[["standardized_structural_distance", "standardized_cosine_similarity"]].describe().to_string())


if __name__ == "__main__":
    main()
