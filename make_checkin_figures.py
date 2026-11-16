#!/usr/bin/env python3
"""Create Check-in 2 figures from EGFR ablation outputs.

The figures compare protein representation, drug representation, and model
class. Feature sets containing the legacy ``structure`` label are excluded:
that block is engineered sequence-position metadata, not 3D structure.

Example
-------
python make_checkin_figures.py \
  --summary ../upload/ablation_summary.csv \
  --predictions ../upload/external_predictions.csv \
  --outdir figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "identity": "#2F6FB0",
    "morgan": "#D98631",
    "baseline": "#A8A8A8",
    "external": "#C65A4B",
}

SPLIT_INTERNAL = "internal_position_holdout"
LOCKED_MODEL = "extratrees"
LOCKED_FEATURES = "esm_delta"
LOCKED_DRUG_FEATURES = "identity"

PROTEIN_SPECS = [
    ("mutation", "AA chemistry"),
    ("esm_wt", "ESM WT"),
    ("esm_mut", "ESM mutant"),
    ("esm_delta", "ESM delta"),
    ("mutation+esm_delta", "AA + ESM delta"),
]
MODEL_SPECS = [
    ("elasticnet", "Elastic net"),
    ("ridge", "Ridge"),
    ("svr", "SVR"),
    ("extratrees", "ExtraTrees"),
]


def save(fig: plt.Figure, outdir: Path, stem: str) -> None:
    fig.savefig(outdir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(outdir / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def pick(summary: pd.DataFrame, split: str, model: str, features: str,
         drug_features: str, subset: str = "pooled") -> pd.Series:
    rows = summary.loc[
        (summary["split"] == split)
        & (summary["model"] == model)
        & (summary["features"] == features)
        & (summary["drug_features"] == drug_features)
        & (summary["subset"] == subset)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {split=}, {model=}, {features=}, "
                         f"{drug_features=}, {subset=}; found {len(rows)}.")
    return rows.iloc[0]


def analysis_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """Keep pooled internal rows used for representation/model comparisons."""
    allowed = [feature for feature, _ in PROTEIN_SPECS]
    return summary.loc[
        (summary["split"] == SPLIT_INTERNAL)
        & (summary["subset"] == "pooled")
        & (summary["features"].isin(allowed))
    ].copy()


def protein_model_heatmap(summary: pd.DataFrame, outdir: Path) -> None:
    """Compare protein encodings and model class, averaging two drug encodings."""
    d = analysis_rows(summary)
    feature_order = [feature for feature, _ in PROTEIN_SPECS]
    model_order = [model for model, _ in MODEL_SPECS]
    table = d.pivot_table(index="model", columns="features", values="mae_mean", aggfunc="mean")
    table = table.reindex(index=model_order, columns=feature_order)

    fig, ax = plt.subplots(figsize=(10.4, 4.8))
    im = ax.imshow(table.to_numpy(), cmap="YlGnBu_r", vmin=0.728, vmax=0.765, aspect="auto")
    ax.set_xticks(range(len(PROTEIN_SPECS)), [label for _, label in PROTEIN_SPECS])
    ax.set_yticks(range(len(MODEL_SPECS)), [label for _, label in MODEL_SPECS])
    ax.set_xlabel("Protein representation")
    ax.set_title("Model architectures and protein representations", loc="left", weight="bold")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iat[i, j]
            color = "white" if value < 0.741 else "#1A1A1A"
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", color=color, weight="bold", fontsize=10)
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Mean absolute error")
    ax.set_xticks(np.arange(-0.5, len(PROTEIN_SPECS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(MODEL_SPECS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.text(0, -0.20, "Averages SMILES and Morgan drug encodings; 5 position-holdout splits.",
            transform=ax.transAxes, fontsize=9, color="#4D4D4D")
    fig.tight_layout()
    save(fig, outdir, "01_protein_representation_by_model")


def drug_representation(summary: pd.DataFrame, outdir: Path) -> None:
    """Compare identity versus Morgan drug encodings within each model class."""
    d = analysis_rows(summary)
    model_order = [model for model, _ in MODEL_SPECS]
    means = d.groupby(["model", "drug_features"])["mae_mean"].mean()
    stds = d.groupby(["model", "drug_features"])["mae_mean"].std()

    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    x = np.arange(len(model_order))
    width = 0.34
    for offset, encoding, label in [(-width / 2, "identity", "Drug identity"),
                                    (width / 2, "morgan", "Morgan fingerprint")]:
        values = [means.loc[(model, encoding)] for model in model_order]
        errors = [stds.loc[(model, encoding)] for model in model_order]
        bars = ax.bar(x + offset, values, width, yerr=errors, capsize=4,
                      color=COLORS[encoding], label=label, edgecolor="white")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.0013, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [label for _, label in MODEL_SPECS])
    ax.set_ylabel("Mean absolute error")
    ax.set_ylim(0.725, 0.765)
    ax.set_title("SMILES and Morgan fingerprints have similar internal performance", loc="left", weight="bold")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.17))
    ax.text(0, -0.20, "Bars: mean across protein representations. Error bars: SD across representations.",
            transform=ax.transAxes, fontsize=9, color="#4D4D4D")
    fig.tight_layout()
    save(fig, outdir, "02_drug_representation_by_model")


def external_locked_model(summary: pd.DataFrame, predictions: pd.DataFrame, outdir: Path) -> None:
    """Compare a fixed internally selected model with the constant-mean baseline."""
    splits = ["external_shared_drugs", "external_unseen_drugs"]
    labels = ["Shared drugs\n(3 drugs, 81 rows)", "Unseen drugs\n(15 drugs, 405 rows)"]
    baseline_mae, winner_mae, winner_r2 = [], [], []
    for split in splits:
        unique_test = predictions.loc[predictions["split"] == split].drop_duplicates(["variant_id", "drug", "target"])
        baseline_mae.append(unique_test["target"].abs().mean())
        row = pick(summary, split, LOCKED_MODEL, LOCKED_FEATURES, LOCKED_DRUG_FEATURES)
        winner_mae.append(row.mae_mean)
        winner_r2.append(row.r2_mean)

    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    x = np.arange(len(splits))
    width = 0.34
    b0 = ax.bar(x - width / 2, baseline_mae, width, color=COLORS["baseline"], label="Constant-mean baseline")
    b1 = ax.bar(x + width / 2, winner_mae, width, color=COLORS["external"], label="Locked internal model")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Mean absolute error")
    ax.set_title("Sequence-only model do not generalize well to external data", loc="left", weight="bold")
    ax.set_ylim(0.70, 0.90)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left")
    for bars, values in [(b0, baseline_mae), (b1, winner_mae)]:
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.006, f"{value:.3f}",
                    ha="center", va="bottom", fontsize=10, weight="bold")
    for i, r2 in enumerate(winner_r2):
        ax.text(x[i], 0.708, f"R² = {r2:.3f}", ha="center", va="bottom", fontsize=9)
    ax.text(0.01, -0.25, "ExtraTrees + ESM delta + drug identity",
            transform=ax.transAxes, fontsize=9, color="#4D4D4D")
    fig.tight_layout()
    save(fig, outdir, "03_external_generalization")


def external_scatter(predictions: pd.DataFrame, outdir: Path) -> None:
    """Show regression-to-the-mean behavior of the fixed internal winner."""
    q = predictions.loc[
        (predictions["model"] == LOCKED_MODEL)
        & (predictions["features"] == LOCKED_FEATURES)
        & (predictions["drug_features"] == LOCKED_DRUG_FEATURES)
        & (predictions["split"].isin(["external_shared_drugs", "external_unseen_drugs"]))
    ].copy()
    panels = [("external_shared_drugs", "Shared drugs"), ("external_unseen_drugs", "Unseen drugs")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True)
    lim = 3.1
    for ax, (split, title) in zip(axes, panels):
        d = q.loc[q["split"] == split]
        for _, group in d.groupby("drug"):
            ax.scatter(group["target"], group["prediction"], s=22, alpha=0.72, linewidths=0)
        ax.plot([-lim, lim], [-lim, lim], linestyle="--", color="#555555", linewidth=1, label="Perfect prediction")
        ax.axhline(0, color="#CFCFCF", linewidth=0.7)
        ax.axvline(0, color="#CFCFCF", linewidth=0.7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(title, weight="bold")
        ax.set_xlabel("Observed standardized response")
        ax.grid(color="#EEEEEE", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.text(0.03, 0.04, f"Prediction SD: {d['prediction'].std():.2f}\nTarget SD: {d['target'].std():.2f}",
                transform=ax.transAxes, fontsize=9,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CCCCCC"})
    axes[0].set_ylabel("Predicted standardized response")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("External predictions are compressed near the mean", x=0.08, ha="left", weight="bold", y=1.02)
    fig.tight_layout()
    save(fig, outdir, "04_external_prediction_scatter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True, help="Path to ablation_summary.csv")
    parser.add_argument("--predictions", type=Path, required=True, help="Path to external_predictions.csv")
    parser.add_argument("--outdir", type=Path, default=Path("figures"), help="Directory for PNG and PDF outputs")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(args.summary)
    predictions = pd.read_csv(args.predictions)
    protein_model_heatmap(summary, args.outdir)
    drug_representation(summary, args.outdir)
    external_locked_model(summary, predictions, args.outdir)
    external_scatter(predictions, args.outdir)
    print(f"Wrote 4 figures (PNG and PDF) to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
