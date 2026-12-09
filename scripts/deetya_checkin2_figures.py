#!/usr/bin/env python3
"""Create check-in figures from fixed-split, study-macro ablation outputs."""

from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FEATURES = [("mutation", "AA chemistry"), ("esm_delta", "ESM delta"),
            ("mutation+esm_delta", "AA + ESM delta")]
MODELS = [("ridge", "Ridge"), ("elasticnet", "Elastic net"),
          ("svr", "SVR"), ("extratrees", "ExtraTrees")]
LOCKED = {"model": "extratrees", "features": "esm_delta", "drug_features": "identity"}
INTERNAL = "internal_fixed_test"
EXTERNAL = ["external_unseen_positions_shared_drugs", "external_unseen_positions_unseen_drugs"]
EXTERNAL_LABELS = ["Shared drugs\n(3 drugs, 81 rows)", "Unseen drugs\n(15 drugs, 405 rows)"]


def save(fig, outdir, stem):
    for ext, kwargs in [("png", {"dpi": 300}), ("pdf", {})]:
        fig.savefig(outdir / f"{stem}.{ext}", bbox_inches="tight", facecolor="white", **kwargs)
    plt.close(fig)


def internal(summary):
    return summary[(summary.split == INTERNAL) & (summary.subset == "study_macro")].copy()


def fig1(summary, outdir):
    d = internal(summary)
    table = (d.groupby(["model", "features"], as_index=False).mae_mean.mean()
             .pivot(index="model", columns="features", values="mae_mean")
             .reindex(index=[x[0] for x in MODELS], columns=[x[0] for x in FEATURES]))
    fig, ax = plt.subplots(figsize=(7.7, 4.5))
    im = ax.imshow(table, cmap="YlGnBu_r", aspect="auto")
    ax.set_xticks(range(len(FEATURES)), [x[1] for x in FEATURES])
    ax.set_yticks(range(len(MODELS)), [x[1] for x in MODELS])
    ax.set_xlabel("Protein representation")
    ax.set_title("ESM delta improves performance", loc="left", weight="bold")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            val = table.iloc[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", weight="bold",
                    color="white" if val < table.to_numpy().mean() else "#1A1A1A")
    cb = fig.colorbar(im, ax=ax, pad=.02)
    cb.set_label("MAE")
    ax.text(0, -.20, "Average SMILES and Morgan; Kim and Hayes equally weighted.",
            transform=ax.transAxes, fontsize=9, color="#4D4D4D")
    fig.tight_layout()
    save(fig, outdir, "01_protein_representation_by_model")


def fig2(summary, outdir):
    d = internal(summary)
    x, width = np.arange(len(MODELS)), .34
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    for offset, enc, color, label in [(-width / 2, "identity", "#2F6FB0", "Drug identity"),
                                      (width / 2, "morgan", "#D98631", "Morgan fingerprint")]:
        values = [d[(d.model == model) & (d.drug_features == enc)].mae_mean.mean() for model, _ in MODELS]
        bars = ax.bar(x + offset, values, width, color=color, label=label, edgecolor="white")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, val + .002, f"{val:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, [x[1] for x in MODELS])
    ax.set_ylabel("Study-macro MAE")
    ax.set_ylim(.67, .77)
    ax.set_title("SMILES and Morgan fingerprints have similar performance", loc="left", weight="bold")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5, 1.16))
    ax.grid(axis="y", color="#D9D9D9", linewidth=.8); ax.set_axisbelow(True)
    ax.text(0, -.20, "Bars average the protein representations; Kim and Hayes are equally weighted.",
            transform=ax.transAxes, fontsize=9, color="#4D4D4D")
    fig.tight_layout()
    save(fig, outdir, "02_drug_representation_by_model")


def locked(summary, split):
    q = summary[(summary.split == split) & (summary.subset == "study_macro")]
    for col, val in LOCKED.items(): q = q[q[col] == val]
    if len(q) != 1: raise ValueError(f"Expected one locked row for {split}; found {len(q)}")
    return q.iloc[0]


def fig3(summary, predictions, outdir):
    model = [locked(summary, s) for s in EXTERNAL]
    baseline = []
    for split in EXTERNAL:
        d = predictions[predictions.split == split].drop_duplicates(["variant_id", "drug", "target"])
        baseline.append(d.target.abs().mean())
    x, width = np.arange(2), .34
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    a = ax.bar(x-width/2, baseline, width, color="#A8A8A8", label="Constant-mean baseline")
    b = ax.bar(x+width/2, [r.mae_mean for r in model], width, color="#C65A4B", label="Locked internal model")
    ax.set_xticks(x, EXTERNAL_LABELS); ax.set_ylabel("Mean absolute error"); ax.set_ylim(.70, .90)
    ax.set_title("Sequence-only model does not generalize well", loc="left", weight="bold")
    ax.legend(frameon=False, loc="upper left"); ax.grid(axis="y", color="#D9D9D9", linewidth=.8); ax.set_axisbelow(True)
    for bars, values in [(a, baseline), (b, [r.mae_mean for r in model])]:
        for bar, val in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, val+.006, f"{val:.3f}", ha="center", weight="bold")
    for i, r in enumerate(model):
        ax.text(x[i], .708, f"Spearman = {r.spearman_mean:.3f}", ha="center", fontsize=9)
    ax.text(.01, -.25, "ExtraTrees + ESM delta + SMILES; Robichaux positions excluded from fitting.",
            transform=ax.transAxes, fontsize=9, color="#4D4D4D")
    fig.tight_layout()
    save(fig, outdir, "03_external_generalization")


def fig4(predictions, outdir):
    d = predictions.copy()
    for col, val in LOCKED.items(): d = d[d[col] == val]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharex=True, sharey=True)
    lim = 3.1
    for ax, split, title in zip(axes, EXTERNAL, ["Shared drugs", "Unseen drugs"]):
        q = d[d.split == split]
        for _, g in q.groupby("drug"):
            ax.scatter(g.target, g.prediction, s=22, alpha=.72, linewidths=0)
        ax.plot([-lim, lim], [-lim, lim], "--", color="#555555", label="Perfect prediction")
        ax.axhline(0, color="#CFCFCF", linewidth=.7); ax.axvline(0, color="#CFCFCF", linewidth=.7)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), title=title, xlabel="Observed standardized response")
        ax.title.set_weight("bold"); ax.grid(color="#EEEEEE", linewidth=.6); ax.set_axisbelow(True)
        ax.text(.03, .04, f"Prediction SD: {q.prediction.std():.2f}\nTarget SD: {q.target.std():.2f}",
                transform=ax.transAxes, fontsize=9, bbox={"boxstyle":"round,pad=.3", "facecolor":"white", "edgecolor":"#CCCCCC"})
    axes[0].set_ylabel("Predicted standardized response"); axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("External predictions are compressed near the mean", x=.08, ha="left", weight="bold", y=1.02)
    fig.tight_layout()
    save(fig, outdir, "04_external_prediction_scatter")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True); p.add_argument("--predictions", required=True); p.add_argument("--outdir", default="results/ablation_uniform_split_robichaux/checkin_figures")
    a = p.parse_args(); out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    summary, predictions = pd.read_csv(a.summary), pd.read_csv(a.predictions)
    fig1(summary, out); fig2(summary, out); fig3(summary, predictions, out); fig4(predictions, out)
    print(f"Wrote figures to {out.resolve()}")


if __name__ == "__main__": main()
