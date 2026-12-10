#!/usr/bin/env python3
"""Assemble a complete-case mutant-Boltz table without median-imputing missing variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--rows-dir", type=Path, required=True)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--features-out", type=Path, required=True)
    parser.add_argument("--main-out", type=Path, required=True)
    parser.add_argument("--external-out", type=Path, required=True)
    args = parser.parse_args()

    manifest = pd.read_csv(args.manifest)
    if "variant_id" not in manifest:
        raise ValueError("Manifest requires a variant_id column.")
    complete = []
    for variant in manifest["variant_id"].astype(str):
        path = args.rows_dir / f"{variant}.csv"
        if path.is_file() and path.stat().st_size > 0:
            complete.append(variant)
    complete_ids = set(complete)
    if not complete_ids:
        raise ValueError("No non-empty per-variant Boltz rows were found.")

    parts = []
    for variant in sorted(complete_ids):
        row = pd.read_csv(args.rows_dir / f"{variant}.csv")
        if len(row) != 1:
            raise ValueError(f"Expected one feature row for {variant}; found {len(row)}.")
        row["variant_id"] = variant
        parts.append(row)
    features = pd.concat(parts, ignore_index=True).drop_duplicates("variant_id", keep="last")
    metadata = ["position", "wt", "mut", "chain", "structure_file", "model_rank", "rank", "mapping", "variant"]
    features = features.drop(columns=[c for c in metadata if c in features], errors="ignore")
    if features["variant_id"].duplicated().any():
        raise ValueError("Mutant-Boltz table contains duplicate variant IDs.")

    main = pd.read_csv(args.main)
    main_ids = main["wt"].astype(str) + main["position"].astype(int).astype(str) + main["mut"].astype(str)
    main_complete = main.loc[main_ids.isin(complete_ids)].copy()

    external = pd.read_csv(args.external)
    external_ids = (external["reference_aa"].astype(str)
                    + external["position"].astype(int).astype(str)
                    + external["mutant_aa"].astype(str))
    external_complete = external.loc[external_ids.isin(complete_ids)].copy()

    for path in (args.features_out, args.main_out, args.external_out):
        path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.features_out, index=False)
    main_complete.to_csv(args.main_out, index=False)
    external_complete.to_csv(args.external_out, index=False)

    print(f"Complete variant structures: {len(features):,}/{len(manifest):,}")
    print(f"Main rows retained: {len(main_complete):,}/{len(main):,}; positions: {main_complete.position.nunique():,}")
    print(f"External rows retained: {len(external_complete):,}/{len(external):,}; positions: {external_complete.position.nunique():,}")


if __name__ == "__main__":
    main()
