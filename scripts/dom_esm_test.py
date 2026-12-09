#!/usr/bin/env python3
"""Compare additive and interaction ridge models using either ESM-2 backend."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
ALPHAS = [0.1, 1, 10, 100, 1000, 10000, 100000, 1000000]

def load_esm2(name, backend, device):
    """Return a model and tokenizer/batch converter with a common interface."""
    if backend == "fair-esm":
        import esm
        if not hasattr(esm, "pretrained") or not hasattr(esm.pretrained, name):
            raise ImportError("This backend needs the fair-esm package; the installed esm package is different.")
        model, alphabet = getattr(esm.pretrained, name)()
        processor = alphabet.get_batch_converter()
        layer = model.num_layers
    else:
        from transformers import AutoTokenizer, EsmModel
        processor = AutoTokenizer.from_pretrained(f"facebook/{name}")
        model = EsmModel.from_pretrained(f"facebook/{name}")
        layer = model.config.num_hidden_layers
    return model.eval().to(device), processor, layer


@torch.no_grad()
def embed_sequence(sequence, model, processor, layer, backend, device):
    """Average overlapping windows to cover full-length EGFR."""
    last = max(len(sequence) - 900, 0)
    starts = sorted(set(range(0, last + 1, 450)) | {last})
    total = None
    count = np.zeros(len(sequence), dtype=np.float32)
    for start in starts:
        window = sequence[start:start + 900]
        if backend == "fair-esm":
            _, _, tokens = processor([("EGFR", window)])
            hidden = model(tokens.to(device), repr_layers=[layer])["representations"][layer]
        else:
            tokens = processor(window, return_tensors="pt")
            tokens = {key: value.to(device) for key, value in tokens.items()}
            hidden = model(**tokens).last_hidden_state
        residues = hidden[0, 1:len(window) + 1].cpu().numpy()
        if total is None:
            total = np.zeros((len(sequence), residues.shape[1]), dtype=np.float32)
        total[start:start + len(window)] += residues
        count[start:start + len(window)] += 1
    return total / count[:, None]


def prepare_data(path):
    df = pd.read_csv(path, low_memory=False)
    required = ["protein_id", "task_id", "sequence", "position", "wt", "mut",
                "drug", "study", "assay_condition", "response", "split"]
    if not set(required).issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(set(required) - set(df.columns))}")
    if df[required].isna().any().any() or not df["protein_id"].is_unique:
        raise ValueError("Required values must be present and protein_id unique.")
    for col in ["sequence", "wt", "mut"]:
        df[col] = df[col].str.strip().str.upper()
    positions = pd.to_numeric(df["position"], errors="raise")
    if not np.isfinite(positions).all() or not positions.eq(np.floor(positions)).all():
        raise ValueError("Positions must be finite integers.")
    df["position"] = positions.astype(int)
    df["response"] = pd.to_numeric(df["response"], errors="raise")
    if not np.isfinite(df["response"]).all():
        raise ValueError("Responses must be finite.")
    if not df["split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Unexpected split label.")
    if not df.groupby("position")["split"].nunique().eq(1).all():
        raise ValueError("Position leakage across saved splits.")
    counts = pd.crosstab(df["task_id"], df["split"]).reindex(
        columns=["train", "validation", "test"], fill_value=0)
    if not counts.gt(0).all().all():
        raise ValueError("Every condition needs all three partitions.")
    amino_acids = set("ACDEFGHIKLMNPQRSTVWY")
    for row in df.itertuples(index=False):
        if (not 1 <= row.position <= len(row.sequence)
                or row.wt not in amino_acids or row.mut not in amino_acids
                or row.wt == row.mut or row.sequence[row.position - 1] != row.wt):
            raise ValueError(f"Invalid substitution: {row.protein_id}")
    return df


def amino_acid_features(df):
    """40 identity flags plus mutant-minus-reference property changes."""
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"

    # Hydrophobicity, molecular mass (Da), and coarse charge.
    # Mass approximates size; histidine is treated as neutral.
    properties = np.array([
        [ 1.8,  89.0932,  0],  # A
        [ 2.5, 121.1582,  0],  # C
        [-3.5, 133.1027, -1],  # D
        [-3.5, 147.1293, -1],  # E
        [ 2.8, 165.1891,  0],  # F
        [-0.4,  75.0666,  0],  # G
        [-3.2, 155.1546,  0],  # H
        [ 4.5, 131.1729,  0],  # I
        [-3.9, 146.1876,  1],  # K
        [ 3.8, 131.1729,  0],  # L
        [ 1.9, 149.2113,  0],  # M
        [-3.5, 132.1179,  0],  # N
        [-1.6, 115.1305,  0],  # P
        [-3.5, 146.1445,  0],  # Q
        [-4.5, 174.2010,  1],  # R
        [-0.8, 105.0926,  0],  # S
        [-0.7, 119.1192,  0],  # T
        [ 4.2, 117.1463,  0],  # V
        [-0.9, 204.2252,  0],  # W
        [-1.3, 181.1885,  0],  # Y
    ], dtype=np.float32)

    wt = np.array([amino_acids.index(aa) for aa in df["wt"]])
    mut = np.array([amino_acids.index(aa) for aa in df["mut"]])
    identity = np.eye(20, dtype=np.float32)

    return np.column_stack([
        identity[wt],
        identity[mut],
        properties[mut] - properties[wt],
    ])


def mutation_features(df, args, device):
    columns = ["sequence", "position", "wt", "mut"]
    variants = df[columns].drop_duplicates().sort_values(columns).reset_index(drop=True)
    signature = f"{args.backend}|{args.model}|pooled-v2-window900-stride450"
    key = hashlib.sha256((signature + variants.to_csv(index=False)).encode()).hexdigest()
    cache_path = Path(args.cache_dir) / f"{key}.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            features = cache["features"]
        print(f"Loaded mutation cache: {cache_path}")
    else:
        model, processor, layer = load_esm2(args.model, args.backend, device)
        references, features = {}, []
        for i, row in enumerate(variants.itertuples(index=False), start=1):
            if row.sequence not in references:
                references[row.sequence] = embed_sequence(
                    row.sequence, model, processor, layer, args.backend, device)
            pos = row.position - 1
            mutant = row.sequence[:pos] + row.mut + row.sequence[pos + 1:]
            wt = references[row.sequence][pos]
            mut = embed_sequence(mutant, model, processor, layer, args.backend, device)[pos]
            features.append(np.concatenate([wt, mut, mut - wt]))
            if i % 100 == 0 or i == len(variants):
                print(f"Embedded {i}/{len(variants)} substitutions")
        features = np.asarray(features, dtype=np.float32)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, features=features)
    if features.ndim != 2 or len(features) != len(variants) or not np.isfinite(features).all():
        raise ValueError("Invalid mutation cache.")
    variants["feature_row"] = np.arange(len(variants))
    indices = df[columns].merge(
        variants, on=columns, how="left", sort=False, validate="many_to_one"
    )["feature_row"].to_numpy()
    return features[indices], cache_path


def design_matrix(mutation, labels, tasks, mode):
    condition = (np.asarray(labels)[:, None] == np.asarray(tasks)[None, :]).astype(np.float32)
    if not np.all(condition.sum(axis=1) == 1):
        raise ValueError("Unknown condition.")
    blocks = [mutation, condition]
    if mode == "interaction":
        blocks += [mutation * condition[:, j:j + 1] for j in range(len(tasks))]
    return np.concatenate(blocks, axis=1)


def fit_ridge(X, frame, alpha):
    labels = frame["task_id"]
    weights = len(labels) / (labels.nunique() * labels.map(labels.value_counts()))
    return Ridge(alpha=float(alpha), solver="lsqr", tol=1e-4).fit(
        X, frame["response"].to_numpy(), sample_weight=weights.to_numpy())


def task_metrics(frame, predictions):
    scored = frame[["task_id", "response"]].assign(prediction=np.asarray(predictions))
    rows = []
    for task, group in scored.groupby("task_id"):
        y, pred = group["response"], group["prediction"]
        rho = spearmanr(y, pred).statistic if y.nunique() > 1 and pred.nunique() > 1 else np.nan
        rows.append({"task_id": task, "n": len(group), "spearman": rho,
                     "mae": mean_absolute_error(y, pred)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representation",choices=["esm", "amino-acid"],default="esm",)
    parser.add_argument("--backend", choices=["fair-esm", "transformers"], default="transformers")
    parser.add_argument("--feature_mode", choices=["additive", "interaction"])
    parser.add_argument("--input", default=str(ROOT / "cleaned_datasets/modeling_v1/egfr_modeling.csv"))
    parser.add_argument("--output_dir")
    parser.add_argument("--cache_dir", default=str(ROOT / "features/esm_site_cache"))
    parser.add_argument("--cache-only", action="store_true",
                        help="Build or validate the mutation-site ESM-2 cache and exit before fitting.")
    parser.add_argument("--model", default="esm2_t6_8M_UR50D",
                        choices=["esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D", "esm2_t30_150M_UR50D"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.cache_only and args.representation != "esm":
        parser.error("--cache-only requires the esm representation")
    if not args.cache_only and not (args.feature_mode and args.output_dir):
        parser.error("fitting requires --feature_mode and --output_dir")
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    df = prepare_data(args.input)
    if not args.cache_only:
        output = Path(args.output_dir)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Use a new results directory: {output}")
    if args.representation == "amino-acid":
        mutation, cache_path = amino_acid_features(df), None
        print(f"Representation: amino-acid; mode: {args.feature_mode}")
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Embedding with {args.backend} on {device}")
        mutation, cache_path = mutation_features(df, args, device)
        if args.cache_only:
            print(f"Mutation-site cache: {cache_path}")
            return

    train, val, test = [np.flatnonzero(df["split"].eq(s)) for s in ["train", "validation", "test"]]
    tasks = sorted(df.iloc[train]["task_id"].unique())

    def matrices(fit_rows, predict_rows):
        scaler = StandardScaler().fit(mutation[fit_rows])
        return tuple(design_matrix(
            scaler.transform(mutation[rows]), df.iloc[rows]["task_id"],
            tasks, args.feature_mode) for rows in [fit_rows, predict_rows])

    X_train, X_val = matrices(train, val)
    validation = []
    for alpha in ALPHAS:
        model = fit_ridge(X_train, df.iloc[train], alpha)
        metrics = task_metrics(df.iloc[val], model.predict(X_val))
        if not np.isfinite(metrics["spearman"]).all():
            raise ValueError("Validation Spearman is undefined for a condition.")
        validation.append({"alpha": alpha,
                           "val_macro_spearman": metrics["spearman"].mean(),
                           "val_macro_mae": metrics["mae"].mean()})
        print(validation[-1])
    validation = pd.DataFrame(validation)
    best = validation.sort_values(
        ["val_macro_spearman", "val_macro_mae"], ascending=[False, True]).iloc[0]
    del X_train, X_val
    trainval = np.concatenate([train, val])
    X_trainval, X_test = matrices(trainval, test)
    model = fit_ridge(X_trainval, df.iloc[trainval], best["alpha"])
    columns = ["protein_id", "task_id", "study", "drug", "assay_condition",
               "position", "wt", "mut", "split", "response"]
    predictions = df.iloc[test][columns].copy()
    predictions["prediction"] = model.predict(X_test)
    medians = df.iloc[trainval].groupby("task_id")["response"].median()
    predictions["median_baseline"] = predictions["task_id"].map(medians)
    metrics = task_metrics(predictions, predictions["prediction"])
    baseline = task_metrics(predictions, predictions["median_baseline"])
    metrics = metrics.merge(
        baseline[["task_id", "mae"]].rename(columns={"mae": "median_baseline_mae"}),
        on="task_id", validate="one_to_one")

    output.mkdir(parents=True, exist_ok=True)
    tables = {"test_predictions.csv": predictions, "per_condition_metrics.csv": metrics,
              "validation_alpha_results.csv": validation,
              "split_assignments.csv": df[["protein_id", "task_id", "position", "split"]]}
    for name, table in tables.items():
        table.to_csv(output / name, index=False)
    config = {**vars(args), "backend": args.backend if args.representation == "esm" else None,
             "model": args.model if args.representation == "esm" else None, "selected_alpha": float(best["alpha"]), 
             "tasks": tasks,
              "mutation_cache": str(cache_path), "task_weighting": "equal",
              "input_sha256": hashlib.sha256(Path(args.input).read_bytes()).hexdigest()}
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(metrics.to_string(index=False))
    print(f"Test macro Spearman: {metrics['spearman'].mean(skipna=False):.4f}")
    print(f"Test macro MAE: {metrics['mae'].mean():.4f}")
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
