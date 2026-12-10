#!/usr/bin/env python3
"""Create slide-ready figures from the completed EGFR ablation outputs.

Examples
--------
python make_missing_slide_figures.py \
  --paired-stats paired_position_block_statistics.csv \
  --boltz-summary mutant_boltz_completecase/ablation_summary.csv \
  --boltz-predictions mutant_boltz_completecase/all_predictions.csv \
  --outdir figures_missing_slides

The script makes three 300-dpi PNGs and matching PDFs:
  01_static_structure_paired_effects : paired, position-block bootstrap effects
  02_mutant_boltz_effects            : ESM-3 delta versus ESM-3 delta + Boltz
  03_within_site_ranking             : within-position rank correlation analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


BLUE = "#2369A6"
ORANGE = "#DF7C32"
INK = "#17212B"
GREY = "#667085"
LIGHT = "#E9EEF3"


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def nice_split(value: str) -> str:
    return {
        "internal_fixed_test": "Internal held-out positions",
        "external_unseen_positions_shared_drugs": "External: shared drugs",
        "external_unseen_positions_unseen_drugs": "External: unseen drugs",
    }.get(value, value.replace("_", " "))


def static_structure(stats: pd.DataFrame, out: Path) -> None:
    d = stats.copy()
    d["label"] = d["split"].map(nice_split)
    d = d.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    y = np.arange(len(d))
    ax.axvline(0, color="#98A2B3", lw=1)
    ax.errorbar(
        d.delta_spearman, y,
        xerr=[d.delta_spearman - d.delta_ci_low, d.delta_ci_high - d.delta_spearman],
        fmt="o", color=BLUE, ecolor=BLUE, capsize=4, ms=8, lw=2,
    )
    for yi, row in zip(y, d.itertuples()):
        ax.text(row.delta_ci_high + 0.003, yi, f"Δρ = {row.delta_spearman:+.3f}\np = {row.permutation_p:.3f}",
                va="center", fontsize=10, color=INK)
    ax.set_yticks(y, d.label)
    ax.set_xlabel("Change in Spearman correlation (structure − baseline)")
    ax.set_title("Static wild-type structure improves internal ranking, not external transfer", loc="left", weight="bold", color=INK)
    ax.set_xlim(min(-0.045, d.delta_ci_low.min() - .01), max(.075, d.delta_ci_high.max() + .05))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=LIGHT)
    fig.tight_layout()
    save(fig, out / "01_static_structure_paired_effects")


def boltz_effect(summary: pd.DataFrame, out: Path) -> None:
    d = summary.query("model == 'svr' and drug_features == 'morgan' and subset == 'study_macro' and training_region == 'all' and region == 'all'").copy()
    keep = ["internal_fixed_test", "external_unseen_positions_shared_drugs", "external_unseen_positions_unseen_drugs"]
    d = d[d.split.isin(keep) & d.features.isin(["esm_delta", "esm_delta+boltz"])]
    wide = d.pivot(index="split", columns="features", values="spearman_mean").reindex(keep)
    if wide.empty or not {"esm_delta", "esm_delta+boltz"}.issubset(wide.columns):
        raise ValueError("Could not find study_macro ESM-3 delta and ESM-3 delta + Boltz rows.")
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    y = np.arange(len(wide))
    ax.hlines(y, wide.esm_delta, wide["esm_delta+boltz"], color="#B6C2CF", lw=2, zorder=1)
    ax.scatter(wide.esm_delta, y, s=75, color=BLUE, label="ESM-3 Δ", zorder=2)
    ax.scatter(wide["esm_delta+boltz"], y, s=75, color=ORANGE, label="ESM-3 Δ + mutant Boltz", zorder=2)
    for yi, (base, boltz) in enumerate(zip(wide.esm_delta, wide["esm_delta+boltz"])):
        ax.text(max(base, boltz) + .008, yi, f"Δρ = {boltz-base:+.3f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, [nice_split(x) for x in wide.index])
    ax.invert_yaxis()
    ax.set_xlabel("Spearman correlation")
    ax.set_title("Mutant Boltz features did not improve complete-case performance", loc="left", weight="bold", color=INK)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=LIGHT)
    fig.tight_layout()
    save(fig, out / "02_mutant_boltz_effects")


def within_site(predictions: pd.DataFrame, out: Path) -> None:
    # Prediction files store kinase and non-kinase rows separately.  Keep both;
    # their position sets do not overlap, so this reconstructs the all-site test.
    d = predictions.query("model == 'svr' and drug_features == 'morgan' and training_region == 'all' and features in ['esm_delta', 'esm_delta+boltz']").copy()
    # The analysis measures discrimination *among substitutions at the same site*, study, and drug.
    records = []
    for (split, study, drug, position, feature), g in d.groupby(["split", "study", "drug", "position", "features"]):
        if len(g) < 3 or g.target.nunique() < 2 or g.prediction.nunique() < 2:
            continue
        rho = spearmanr(g.target, g.prediction).statistic
        if np.isfinite(rho):
            records.append({"split": split, "study": study, "drug": drug, "position": position,
                            "features": feature, "within_site_spearman": rho, "n_variants": len(g)})
    r = pd.DataFrame(records)
    if r.empty:
        raise ValueError("No position groups with at least three variable targets and predictions were found.")
    r.to_csv(out / "within_site_spearman_by_group.csv", index=False)
    keep = ["internal_fixed_test", "external_unseen_positions_shared_drugs", "external_unseen_positions_unseen_drugs"]
    r = r[r.split.isin(keep)]
    plot = (r.groupby(["split", "features"], as_index=False)
              .agg(median_rho=("within_site_spearman", "median"), n_groups=("within_site_spearman", "size")))
    # External held-out sites do not have enough substitutions per site for a
    # within-site correlation.  Do not plot missing bars as zero-valued results.
    keep = [s for s in keep if s in set(plot.split)]
    fig, ax = plt.subplots(figsize=(6.4 if len(keep) == 1 else 8.2, 4.2))
    x = np.arange(len(keep)); width = .32
    base = plot.set_index(["split", "features"]).median_rho
    a = [base.get((s, "esm_delta"), np.nan) for s in keep]
    b = [base.get((s, "esm_delta+boltz"), np.nan) for s in keep]
    ax.axhline(0, color="#98A2B3", lw=1)
    ax.bar(x-width/2, a, width, color=BLUE, label="ESM-3 Δ")
    ax.bar(x+width/2, b, width, color=ORANGE, label="ESM-3 Δ + mutant Boltz")
    for i, s in enumerate(keep):
        n = plot.loc[plot.split.eq(s), "n_groups"].max()
        if pd.notna(n): ax.text(i, min(a[i], b[i]) - .07, f"{int(n)} site–drug groups", ha="center", fontsize=9, color=GREY)
    labels = {"internal_fixed_test": "Internal\nheld-out sites",
              "external_unseen_positions_shared_drugs": "External\nshared drugs",
              "external_unseen_positions_unseen_drugs": "External\nunseen drugs"}
    ax.set_xticks(x, [labels[s] for s in keep])
    ax.set_ylabel("Median within-site Spearman correlation")
    ax.set_title("Ranking substitutions within the same site remains difficult", loc="left", weight="bold", color=INK)
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=LIGHT)
    fig.tight_layout()
    save(fig, out / "03_within_site_ranking")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--paired-stats", type=Path, required=True)
    p.add_argument("--boltz-summary", type=Path, required=True)
    p.add_argument("--boltz-predictions", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    args = p.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    static_structure(pd.read_csv(args.paired_stats), args.outdir)
    boltz_effect(pd.read_csv(args.boltz_summary), args.outdir)
    within_site(pd.read_csv(args.boltz_predictions), args.outdir)


if __name__ == "__main__":
    main()
