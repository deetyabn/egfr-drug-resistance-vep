#!/usr/bin/env python3
"""Create a compact average-effect figure for the kinase-training experiment."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

ROOT = Path("results")
OUT = Path("domain_training_figures")
FULL = ROOT / "domain_kinase_eval_full_train_30469457" / "ablation_metrics_long.csv"
KINASE = ROOT / "domain_kinase_eval_kinase_train_30469457" / "ablation_metrics_long.csv"

PANELS = [
    ("internal_fixed_test", "Internal\nheld-out kinase", 1832),
    ("external_unseen_positions_shared_drugs", "External unseen positions\nshared drugs", 75),
    ("external_unseen_positions_unseen_drugs", "External unseen positions\nunseen drugs", 375),
]


def paired_spearman(full, kinase, split):
    subset = "study_macro" if split == "internal_fixed_test" else "Robichaux"
    keys = ["split", "region", "subset", "model", "features", "drug_features", "repeat"]
    a = full[(full.split == split) & (full.region == "kinase") & (full.subset == subset)]
    b = kinase[(kinase.split == split) & (kinase.region == "kinase") & (kinase.subset == subset)]
    d = a.merge(b, on=keys, suffixes=("_full", "_kinase"), validate="one_to_one")
    assert len(d) == 24
    return d.spearman_kinase.to_numpy() - d.spearman_full.to_numpy()


def percentile_ci(values, n_boot=20_000, seed=17):
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975])


def p_label(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def main():
    OUT.mkdir(exist_ok=True)
    full, kinase = pd.read_csv(FULL), pd.read_csv(KINASE)
    stats, deltas = [], []
    for split, label, n in PANELS:
        x = paired_spearman(full, kinase, split)
        lo, hi = percentile_ci(x)
        test = wilcoxon(x, alternative="two-sided")
        stats.append({"evaluation": label.replace("\n", " "), "kinase_n": n, "mean_delta_spearman": x.mean(),
                      "ci_95_low": lo, "ci_95_high": hi, "settings_improved": int((x > 0).sum()),
                      "settings_total": len(x), "wilcoxon_statistic": test.statistic, "wilcoxon_p": test.pvalue})
        deltas.append(x)
    stats = pd.DataFrame(stats)
    stats.to_csv(OUT / "average_domain_effect_statistics.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.82, bottom=0.23)
    x = np.arange(3)
    means = stats.mean_delta_spearman.to_numpy()
    lower = means - stats.ci_95_low.to_numpy()
    upper = stats.ci_95_high.to_numpy() - means
    colors = ["#287D8E" if v > 0 else "#9BA4AE" for v in means]
    ax.bar(x, means, width=0.56, color=colors, edgecolor="none", zorder=2)
    ax.errorbar(x, means, yerr=np.vstack([lower, upper]), fmt="none", ecolor="#1F2937",
                elinewidth=1.4, capsize=4, zorder=3)
    rng = np.random.default_rng(48)
    for i, values in enumerate(deltas):
        jitter = rng.uniform(-0.17, 0.17, size=len(values))
        ax.scatter(np.full(len(values), i) + jitter, values, s=26, c="#FFFFFF",
                   edgecolor="#374151", linewidth=0.75, zorder=4, alpha=0.92)
        y = max(0.027, means[i] + upper[i] + 0.008)
        ax.text(i, y, f"{p_label(stats.wilcoxon_p[i])}",
                ha="center", va="bottom", fontsize=9,
                weight=("bold" if stats.wilcoxon_p[i] < 0.05 else "normal"))
    ax.axhline(0, color="#111827", lw=1.0, zorder=1)
    ax.set_xticks(x, [p[1] for p in PANELS])
    ax.set_ylim(-0.032, 0.047)
    ax.set_ylabel("Paired Δ Spearman correlation\n(kinase-only − full-EGFR)")
    ax.set_title("Kinase-only training improves internal ranking, but not external generalization", fontsize=13, weight="bold", pad=14)
    ax.grid(axis="y", color="#E5E7EB", lw=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0.5, -0.31,
            "Bars = mean difference; error bars = bootstrap 95% CI.\n"
            "P values: two-sided Wilcoxon signed-rank test",
            transform=ax.transAxes, ha="center", va="top", fontsize=8.2, color="#4B5563")
    fig.savefig(OUT / "average_domain_effects.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / "average_domain_effects.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
