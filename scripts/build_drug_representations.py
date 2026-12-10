#!/usr/bin/env python3
"""Build fixed, drug-level RDKit representations for EGFR ablations.

The input table provides the required drug names. SMILES may be present there
or supplied in a separate curated JSON/CSV mapping. The script writes numeric
feature tables compatible with run_egfr_ablations.py and a manifest.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


def find_smiles_column(frame):
    for name in ("smiles", "canonical_smiles", "isomeric_smiles"):
        if name in frame.columns:
            return name
    raise ValueError("Input needs one of: smiles, canonical_smiles, isomeric_smiles")


def read_smiles_file(path):
    """Read either a {drug: SMILES} JSON cache or a two-column CSV."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        with open(path) as handle:
            value = json.load(handle)
        if not isinstance(value, dict):
            raise ValueError("SMILES JSON must be a mapping from drug name to SMILES")
        return pd.DataFrame({"drug": value.keys(), "smiles": value.values()})
    frame = pd.read_csv(path)
    if "drug" not in frame:
        raise ValueError("SMILES CSV needs a drug column")
    smiles_col = find_smiles_column(frame)
    return frame[["drug", smiles_col]].rename(columns={smiles_col: "smiles"})


def fingerprint(mol, radius, n_bits=2048):
    bitvect = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    values = np.zeros(n_bits, dtype=np.uint8)
    for idx in bitvect.GetOnBits():
        values[idx] = 1
    return values


def descriptors(mol, descriptor_names):
    return np.asarray([fn(mol) for _, fn in descriptor_names], dtype=float)


def table(drugs, feature_matrix, prefix):
    return pd.concat(
        [drugs[["drug"]].reset_index(drop=True),
         pd.DataFrame(feature_matrix, columns=[f"{prefix}_{i:04d}" for i in range(feature_matrix.shape[1])])],
        axis=1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Existing drug feature table; must contain drug")
    parser.add_argument("--smiles-file", help="Curated drug→SMILES JSON cache or CSV. Required if input has no SMILES column.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    source = pd.read_csv(args.input)
    if "drug" not in source.columns:
        raise ValueError("Input needs a drug column")
    drugs = source[["drug"]].drop_duplicates().copy()
    drugs["drug"] = drugs.drug.astype(str).str.lower()
    if args.smiles_file:
        smiles = read_smiles_file(args.smiles_file)
        smiles["drug"] = smiles.drug.astype(str).str.lower()
        source = drugs.merge(smiles.drop_duplicates("drug"), on="drug", how="left", validate="one_to_one")
    else:
        smiles_col = find_smiles_column(source)
        source = source[["drug", smiles_col]].rename(columns={smiles_col: "smiles"}).drop_duplicates("drug")
        source["drug"] = source.drug.astype(str).str.lower()
    missing = source.loc[source.smiles.isna() | source.smiles.astype(str).str.strip().eq(""), "drug"].tolist()
    if missing:
        raise ValueError("Missing curated SMILES for: " + ", ".join(missing))
    source = source.sort_values("drug").reset_index(drop=True)

    mols = []
    for row in source.itertuples(index=False):
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for {row.drug}: {row.smiles!r}")
        mols.append(mol)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ecfp4 = np.vstack([fingerprint(mol, radius=2) for mol in mols])
    ecfp6 = np.vstack([fingerprint(mol, radius=3) for mol in mols])
    descriptor_fns = Descriptors._descList
    rdkit2d = np.vstack([descriptors(mol, descriptor_fns) for mol in mols])
    rdkit2d[~np.isfinite(rdkit2d)] = np.nan

    outputs = {
        "ecfp4_2048": table(source, ecfp4, "ecfp4"),
        "ecfp6_2048": table(source, ecfp6, "ecfp6"),
        "rdkit2d": table(source, rdkit2d, "rdkit2d"),
        "ecfp6_rdkit2d": table(source, np.hstack([ecfp6, rdkit2d]), "feature"),
    }
    manifest = []
    for name, frame in outputs.items():
        path = output_dir / f"drug_{name}.csv"
        frame.to_csv(path, index=False)
        manifest.append({"representation": name, "path": str(path), "n_drugs": len(frame), "n_numeric_features": frame.shape[1] - 1})
    pd.DataFrame(manifest).to_csv(output_dir / "representation_manifest.csv", index=False)
    print(pd.DataFrame(manifest).to_string(index=False))


if __name__ == "__main__":
    main()
