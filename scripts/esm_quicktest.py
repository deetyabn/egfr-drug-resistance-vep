#!/usr/bin/env python3

import argparse
import json
import os
import random
import warnings
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, EsmModel

from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score


ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]

PUBCHEM_ALIASES = {
    "azd3759": "zolertinib",
    "sapatinib": "sapitinib",
    "tarlox-tki": "tarloxotinib",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_esm2(model_name, device):
    model_id = f"facebook/{model_name}"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = EsmModel.from_pretrained(model_id).eval().to(device)

    # Final transformer layer: 6 for esm2_t6_8M_UR50D.
    layer = model.config.num_hidden_layers
    return model, tokenizer, layer


@torch.no_grad()
def embed_sequence(sequence, model, tokenizer, layer, device,
                   window_size=900, stride=450):
    starts = list(range(0, max(len(sequence) - window_size, 0) + 1, stride))
    final_start = max(len(sequence) - window_size, 0)

    if starts[-1] != final_start:
        starts.append(final_start)

    embedding_sum = None
    embedding_count = np.zeros(len(sequence), dtype=np.int32)

    for start in starts:
        end = min(start + window_size, len(sequence))

        tokens = tokenizer(
            sequence[start:end],
            return_tensors="pt",
            add_special_tokens=True,
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}

        result = model(**tokens, output_hidden_states=True)
        embeddings = result.hidden_states[layer][0, 1:end - start + 1]
        embeddings = embeddings.cpu().numpy()

        if embedding_sum is None:
            embedding_sum = np.zeros(
                (len(sequence), embeddings.shape[1]),
                dtype=np.float32,
            )

        embedding_sum[start:end] += embeddings
        embedding_count[start:end] += 1

    return embedding_sum / embedding_count[:, None]


def fetch_pubchem_smiles(drug):
    """Fetch SMILES string from PubChem by drug name."""
    query = PUBCHEM_ALIASES.get(drug.lower().strip(), drug)
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(query)}/property/IsomericSMILES,CanonicalSMILES/JSON"
    )
    request = Request(url, headers={"User-Agent": "egfr-esm2-baseline/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
        properties = payload["PropertyTable"]["Properties"][0]
        return (properties.get("SMILES") or properties.get("IsomericSMILES")
                or properties.get("CanonicalSMILES"))
    except Exception as error:
        raise ValueError(
            f"Could not retrieve a PubChem SMILES for {drug!r}. "
            "Add a drug_smiles column to the CSV, or correct the drug name."
        ) from error


def resolve_drug_smiles(df, cache_path):
    """Use supplied SMILES when present; otherwise fetch/cache one per drug."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    resolved = {}
    for drug, group in df.groupby("drug", sort=True):
        supplied = []
        if "drug_smiles" in group.columns:
            supplied = [str(v).strip() for v in group["drug_smiles"].dropna() if str(v).strip()]
        unique_supplied = set(supplied)
        if len(unique_supplied) > 1:
            raise ValueError(f"More than one SMILES was supplied for {drug!r}")
        if unique_supplied:
            resolved[drug] = unique_supplied.pop()
        elif drug in cache:
            resolved[drug] = cache[drug]
        else:
            print(f"Fetching SMILES for {drug} from PubChem...")
            resolved[drug] = fetch_pubchem_smiles(drug)
    cache.update(resolved)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return df["drug"].map(resolved)


def get_rdkit_fingerprints(smiles_list, radius=2, n_bits=256):
    """Create Morgan fingerprints from SMILES."""
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
    except ImportError:
        return None

    fingerprints = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            raise ValueError(f"Could not parse drug SMILES: {smiles}")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fingerprints.append(arr)
    return np.stack(fingerprints)

## baseline test of esm-2 embeddings + ridge regression

def prepare_data(df, use_rdkit=True, fingerprint_bits=256, smiles_cache=None):
    required = ["sequence", "position", "wt", "mut", "drug", "response"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    df = df.copy()
    # Retain a stable link to the input file before filtering or resetting the
    # DataFrame index.  `row_id` is a run-local identifier used in every output.
    df["source_row_index"] = df.index.to_numpy()
    df["sequence"] = df["sequence"].astype(str).str.upper().str.strip()
    df["wt"] = df["wt"].astype(str).str.upper().str.strip()
    df["mut"] = df["mut"].astype(str).str.upper().str.strip()
    df["drug"] = df["drug"].astype(str).str.strip()
    df["position"] = pd.to_numeric(df["position"], errors="raise").astype(int)
    df["response"] = pd.to_numeric(df["response"], errors="coerce")
    df = df.dropna(subset=["response"]).reset_index(drop=True)
    df["row_id"] = np.arange(len(df), dtype=int)

    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    mutants = []
    for row in df.itertuples(index=False):
        seq = row.sequence
        pos = row.position
        wt = row.wt
        mut = row.mut
        if pos < 1 or pos > len(seq):
            raise ValueError(f"Position {pos} is outside sequence length {len(seq)}")
        if seq[pos - 1] != wt:
            raise ValueError(f"WT mismatch at position {pos}: sequence has {seq[pos-1]}, but CSV says {wt}.")
        if wt not in valid_aa or mut not in valid_aa:
            raise ValueError(f"Unexpected amino acid at position {pos}: {wt}>{mut}")
        if wt == mut:
            raise ValueError(f"WT and mutant amino acids are identical at position {pos}")
        mutant_seq = seq[:pos - 1] + mut + seq[pos:]
        mutants.append(mutant_seq)

    df["mutant_sequence"] = mutants
    df["variant_id"] = (
        df["position"].astype(str) + ":" + df["wt"] + ">" + df["mut"]
        + ":" + df["drug"]
    )

    drug_features = None
    if use_rdkit:
        try:
            import rdkit
        except ImportError:
            warnings.warn("RDKit unavailable.")
        else:
            df["drug_smiles"] = resolve_drug_smiles(
                df, smiles_cache or "drug_smiles_cache.json"
            )
            drug_features = get_rdkit_fingerprints(
                df["drug_smiles"].tolist(), n_bits=fingerprint_bits
            )

    if drug_features is None:
        warnings.warn("Using one-hot drug identity features.")
        drug_features = pd.get_dummies(df["drug"], dtype=float).to_numpy(dtype=np.float32)

    return df, drug_features


def build_features(df, drug_features, model, tokenizer, layer, device):
    """Build one feature vector per variant-drug measurement."""
    unique_sequences = set(df["sequence"]).union(set(df["mutant_sequence"]))
    embedding_cache = {}

    print(f"Embedding {len(unique_sequences)} unique protein sequences...")
    for i, seq in enumerate(sorted(unique_sequences), start=1):
        embedding_cache[seq] = embed_sequence(
            seq, model, tokenizer, layer, device
        )
        if i % 25 == 0 or i == len(unique_sequences):
            print(f"  Embedded {i}/{len(unique_sequences)}")

    features = []
    for i, row in enumerate(df.itertuples(index=False)):
        pos_idx = row.position - 1
        wt_embedding = embedding_cache[row.sequence][pos_idx]
        mut_embedding = embedding_cache[row.mutant_sequence][pos_idx]
        delta_embedding = mut_embedding - wt_embedding
        features.append(
            np.concatenate([
                wt_embedding,
                mut_embedding,
                delta_embedding,
                drug_features[i],
            ])
        )

    return np.asarray(features, dtype=np.float32)


def split_by_position(df, test_size, val_size, seed):
    """Create train/validation/test sets with disjoint residue positions."""
    groups = df["position"].to_numpy()
    indices = np.arange(len(df))

    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(outer.split(indices, groups=groups))

    trainval_groups = groups[trainval_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed + 1)
    train_rel, val_rel = next(
        inner.split(trainval_idx, groups=trainval_groups)
    )
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]

    return train_idx, val_idx, test_idx


def safe_spearman(y_true, y_pred):
    value = spearmanr(y_true, y_pred).statistic
    return float(value) if np.isfinite(value) else float("nan")


def regression_metrics(y_true, y_pred):
    """Return comparable regression metrics without failing on constant targets."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "n": int(len(y_true)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "spearman": safe_spearman(y_true, y_pred),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def evaluate(y_true, y_pred, label):
    metrics = regression_metrics(y_true, y_pred)
    print(f"\n{label}")
    print(f"  N:       {metrics['n']}")
    print(f"  MAE:     {metrics['mae']:.4f}")
    print(f"  RMSE:    {metrics['rmse']:.4f}")
    print(f"  Spearman:{metrics['spearman']:.4f}")
    print(f"  R2:      {metrics['r2']:.4f}")
    return metrics


def audit_splits(df, train_idx, val_idx, test_idx):
    """Fail fast unless rows and residue positions are split disjointly."""
    split_indices = {
        "train": np.asarray(train_idx),
        "validation": np.asarray(val_idx),
        "test": np.asarray(test_idx),
    }
    all_indices = np.concatenate(list(split_indices.values()))
    if len(np.unique(all_indices)) != len(all_indices):
        raise RuntimeError("A row appears in more than one split.")
    if set(all_indices) != set(range(len(df))):
        raise RuntimeError("The split assignments do not cover every prepared row.")

    positions = {
        name: set(df.iloc[idx]["position"].tolist())
        for name, idx in split_indices.items()
    }
    for left, right in (("train", "validation"), ("train", "test"),
                        ("validation", "test")):
        overlap = positions[left] & positions[right]
        if overlap:
            raise RuntimeError(
                f"Position leakage between {left} and {right}: "
                f"{sorted(overlap)[:10]}"
            )

    return pd.DataFrame([
        {"split": name, "n_rows": len(idx), "n_positions": len(positions[name])}
        for name, idx in split_indices.items()
    ])


def drug_mean_baseline(train_drugs, train_y, target_drugs):
    """Training-only drug mean, with the global train mean as a safe fallback."""
    means = pd.DataFrame({"drug": train_drugs, "response": train_y}).groupby(
        "drug"
    )["response"].mean()
    global_mean = float(np.mean(train_y))
    return np.asarray([means.get(drug, global_mean) for drug in target_drugs])


def main():
    parser = argparse.ArgumentParser(description="ESM-2 EGFR resistance baseline")
    parser.add_argument("--input", required=True, help="Canonical variant CSV")
    parser.add_argument("--output_dir", default="results/esm2_results")
    parser.add_argument(
        "--model",
        default="esm2_t6_8M_UR50D",
        choices=["esm2_t6_8M_UR50D", "esm2_t12_35M_UR50D",
                 "esm2_t30_150M_UR50D"],
    )
    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--val_size", type=float, default=0.20,
                        help="Fraction of the remaining positions used for validation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fingerprint_bits", type=int, default=256)
    parser.add_argument("--no_rdkit", action="store_true")
    parser.add_argument(
        "--smiles_cache", default=None,
        help="JSON cache for PubChem lookups (default: OUTPUT_DIR/drug_smiles_cache.json)",
    )
    parser.add_argument(
        "--run_id", default=None,
        help="Optional label written into every result file (default: generated UUID).",
    )
    args = parser.parse_args()

    if not 0 < args.test_size < 1 or not 0 < args.val_size < 1:
        raise ValueError("test_size and val_size must both be between 0 and 1")

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or str(uuid4())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    raw_df = pd.read_csv(args.input)
    smiles_cache = args.smiles_cache or output_dir / "drug_smiles_cache.json"
    df, drug_features = prepare_data(
        raw_df,
        use_rdkit=not args.no_rdkit,
        fingerprint_bits=args.fingerprint_bits,
        smiles_cache=smiles_cache,
    )
    if df["position"].nunique() < 5:
        raise ValueError(
            "Need at least 5 distinct residue positions for a meaningful "
            "train/validation/test split."
        )

    model, tokenizer, layer = load_esm2(args.model, device)
    X = build_features(df, drug_features, model, tokenizer, layer, device)
    y = df["response"].to_numpy(dtype=np.float32)

    train_idx, val_idx, test_idx = split_by_position(
        df, args.test_size, args.val_size, args.seed
    )
    split_audit = audit_splits(df, train_idx, val_idx, test_idx)
    print("\nSplit audit")
    print(split_audit.to_string(index=False))

    # Standardize using training data only. Apply the same transform to val/test.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_val = scaler.transform(X[val_idx])
    # Select regularization strength using validation Spearman correlation.
    best_alpha = None
    best_score = -np.inf
    validation_results = []

    for alpha in ALPHAS:
        reg = Ridge(alpha=alpha)
        reg.fit(X_train, y[train_idx])
        val_pred = reg.predict(X_val)
        score = safe_spearman(y[val_idx], val_pred)
        validation_results.append({
            "run_id": run_id,
            "alpha": alpha,
            "val_spearman": score,
            "val_mae": mean_absolute_error(y[val_idx], val_pred),
        })
        print(f"alpha={alpha:7.3g} | val Spearman={score:.4f} | "
              f"val MAE={mean_absolute_error(y[val_idx], val_pred):.4f}")
        if np.isfinite(score) and score > best_score:
            best_score = score
            best_alpha = alpha

    if best_alpha is None:
        # Fallback if validation scores are constant/undefined.
        best_alpha = 1.0
        warnings.warn("Validation Spearman undefined; falling back to alpha=1.0")

    # Refit on train + validation, preserving the untouched residue-level test set.
    trainval_idx = np.concatenate([train_idx, val_idx])
    final_scaler = StandardScaler()
    X_trainval = final_scaler.fit_transform(X[trainval_idx])
    X_test_final = final_scaler.transform(X[test_idx])

    final_model = Ridge(alpha=best_alpha)
    final_model.fit(X_trainval, y[trainval_idx])
    test_pred = final_model.predict(X_test_final)

    ridge_metrics = evaluate(y[test_idx], test_pred, "Held-out residue test performance")

    # Every baseline is fit using train + validation only.  This makes the
    # comparison honest while keeping the test residue positions untouched.
    baseline_predictions = {
        "zero": np.zeros(len(test_idx), dtype=float),
        "global_trainval_mean": np.full(len(test_idx), np.mean(y[trainval_idx])),
        "drug_trainval_mean": drug_mean_baseline(
            df.iloc[trainval_idx]["drug"], y[trainval_idx], df.iloc[test_idx]["drug"]
        ),
        "ridge": test_pred,
    }
    baseline_metrics = []
    for method, prediction in baseline_predictions.items():
        metrics = regression_metrics(y[test_idx], prediction)
        metrics.update({"run_id": run_id, "method": method})
        baseline_metrics.append(metrics)
    baseline_metrics_df = pd.DataFrame(baseline_metrics)[
        ["run_id", "method", "n", "mae", "rmse", "spearman", "r2"]
    ]
    print("\nHeld-out test comparison")
    print(baseline_metrics_df.drop(columns="run_id").to_string(index=False))

    # Per-drug metrics; useful because studies may have different score distributions.
    test_output = df.iloc[test_idx][
        ["row_id", "source_row_index", "variant_id", "position", "wt", "mut", "drug", "response"]
    ].copy()
    test_output.insert(0, "run_id", run_id)
    test_output["split"] = "test"
    test_output["prediction"] = test_pred
    test_output.to_csv(output_dir / "test_predictions.csv", index=False)

    per_drug = []
    for drug, group in test_output.groupby("drug"):
        metrics = regression_metrics(group["response"], group["prediction"])
        metrics.update({"run_id": run_id, "drug": drug, "method": "ridge"})
        per_drug.append(metrics)
    pd.DataFrame(per_drug).to_csv(output_dir / "per_drug_metrics.csv", index=False)
    pd.DataFrame(validation_results).to_csv(
        output_dir / "validation_alpha_results.csv", index=False
    )
    baseline_metrics_df.to_csv(output_dir / "test_baseline_metrics.csv", index=False)

    # Save split metadata to make the evaluation reproducible.
    split_df = pd.DataFrame({
        "row_id": np.concatenate([train_idx, val_idx, test_idx]),
        "split": (["train"] * len(train_idx) + ["validation"] * len(val_idx)
                  + ["test"] * len(test_idx)),
    })
    split_df = split_df.merge(
        df[["row_id", "source_row_index", "variant_id", "position", "wt", "mut", "drug", "response"]],
        on="row_id", how="left", validate="one_to_one",
    )
    split_df.insert(0, "run_id", run_id)
    split_df.to_csv(output_dir / "split_assignments.csv", index=False)
    split_audit.insert(0, "run_id", run_id)
    split_audit.to_csv(output_dir / "split_audit.csv", index=False)

    run_metadata = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": str(Path(args.input).resolve()),
        "n_prepared_rows": int(len(df)),
        "n_unique_positions": int(df["position"].nunique()),
        "seed": args.seed,
        "test_size": args.test_size,
        "val_size": args.val_size,
        "alpha_grid": ALPHAS,
        "selected_alpha": best_alpha,
        "ridge_test_metrics": ridge_metrics,
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True) + "\n"
    )

    print(f"\nRun ID: {run_id}")
    print(f"Selected alpha: {best_alpha}")
    print(f"Saved results to: {output_dir.resolve()}")
    print("Important: compare models only when their run IDs and split assignments match.")


if __name__ == "__main__":
    main()
