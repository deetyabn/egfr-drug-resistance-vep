#!/usr/bin/env python3
"""Make matched WT, mutant, and change-only Boltz feature tables for EGFR.

The WT table is the output of extract_boltz_structural_features.py.  The
mutant source is either the directory of one-row files from the mutant Boltz
array or its .zip archive.  Outputs deliberately retain only descriptors that
exist in *both* sources, so source comparisons do not confound feature source
with feature count.
"""
import argparse
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = {
    "sasa": ("boltz_sasa", "solvent_accessible_area"),
    "relative_sasa": ("boltz_rel_sasa", "relative_solvent_accessibility"),
    "exposed": ("boltz_exposed", "exposed"),
    "contact_count": ("boltz_contact_count", "ca_contacts_8A"),
    "local_contact_count": ("boltz_local_contact_count", "local_ca_contacts_8A"),
    "mean_contact_distance": ("boltz_mean_contact_distance", "mean_ca_contact_distance"),
    "plddt": ("boltz_plddt", "plddt"),
}


def read_mutant_rows(source: Path) -> pd.DataFrame:
    """Read either a combined CSV, a CSV directory, or a zip of CSV rows."""
    if source.is_file() and source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    if source.is_dir():
        files = sorted(source.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {source}")
        return pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    if source.suffix.lower() != ".zip":
        raise ValueError("--mutant-rows must be a combined CSV, directory of CSVs, or a .zip archive")
    with zipfile.ZipFile(source) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise ValueError(f"No CSV files found in {source}")
        return pd.concat((pd.read_csv(archive.open(n)) for n in names), ignore_index=True)


def validate_unique(df: pd.DataFrame, name: str) -> None:
    if "variant_id" not in df:
        raise ValueError(f"{name} needs a variant_id column")
    duplicates = df.variant_id[df.variant_id.duplicated()].unique()
    if len(duplicates):
        raise ValueError(f"{name} has duplicate variant IDs, e.g. {duplicates[:5].tolist()}")


def write_feature_table(path: Path, ids: pd.Series, values: pd.DataFrame) -> None:
    result = pd.concat([ids.reset_index(drop=True), values.reset_index(drop=True)], axis=1)
    result.to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--wt-features", required=True, help="WT Boltz feature CSV from extract_boltz_structural_features.py")
    ap.add_argument("--mutant-rows", required=True, help="Combined mutant CSV, one-row CSV directory, or boltz_rows.zip")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--expected-variants", help="Optional modeling CSV. Used only to report coverage.")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    wt = pd.read_csv(args.wt_features)
    mut = read_mutant_rows(Path(args.mutant_rows))
    validate_unique(wt, "WT feature table")
    validate_unique(mut, "mutant feature table")

    required_wt = [v[0] for v in FEATURES.values()]
    required_mut = [v[1] for v in FEATURES.values()]
    missing_wt = sorted(set(required_wt) - set(wt.columns))
    missing_mut = sorted(set(required_mut) - set(mut.columns))
    if missing_wt or missing_mut:
        raise ValueError(f"Missing columns: WT={missing_wt}; mutant={missing_mut}")
    if "structure_mapped" in mut and not mut.structure_mapped.fillna(False).all():
        raise ValueError("Some mutant rows are not structure-mapped; resolve before analysis.")

    wt_small = wt[["variant_id", *required_wt]].rename(columns={a: f"wt_{k}" for k, (a, _) in FEATURES.items()})
    mut_small = mut[["variant_id", *required_mut]].rename(columns={b: f"mut_{k}" for k, (_, b) in FEATURES.items()})
    merged = wt_small.merge(mut_small, on="variant_id", how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("WT and mutant tables have no overlapping variant_id values")

    feature_names = list(FEATURES)
    for name in feature_names:
        merged[f"delta_{name}"] = merged[f"mut_{name}"] - merged[f"wt_{name}"]

    # Feature tables contain only numeric feature blocks: this prevents metadata
    # such as position or model_rank being accidentally used as a predictor.
    write_feature_table(out / "wt_context.csv", merged[["variant_id"]], merged[[f"wt_{x}" for x in feature_names]].set_axis([f"struct_{x}" for x in feature_names], axis=1))
    write_feature_table(out / "mutant_context.csv", merged[["variant_id"]], merged[[f"mut_{x}" for x in feature_names]].set_axis([f"struct_{x}" for x in feature_names], axis=1))
    write_feature_table(out / "delta_context.csv", merged[["variant_id"]], merged[[f"delta_{x}" for x in feature_names]].set_axis([f"struct_delta_{x}" for x in feature_names], axis=1))
    both = pd.concat([
        merged[[f"wt_{x}" for x in feature_names]].set_axis([f"struct_wt_{x}" for x in feature_names], axis=1),
        merged[[f"delta_{x}" for x in feature_names]].set_axis([f"struct_delta_{x}" for x in feature_names], axis=1),
    ], axis=1)
    write_feature_table(out / "wt_plus_delta_context.csv", merged[["variant_id"]], both)
    merged.to_csv(out / "wt_mutant_feature_changes.csv", index=False)

    audit = {
        "wt_rows": len(wt), "mutant_rows": len(mut), "matched_rows": len(merged),
        "wt_only": int((~wt.variant_id.isin(mut.variant_id)).sum()),
        "mutant_only": int((~mut.variant_id.isin(wt.variant_id)).sum()),
        "mutant_low_confidence_plddt_lt50": float((mut["plddt"] < 50).mean()),
        "mutant_high_confidence_plddt_ge70": float((mut["plddt"] >= 70).mean()),
    }
    if args.expected_variants:
        expected = pd.read_csv(args.expected_variants)
        required = {"position", "wt", "mut"}
        if required - set(expected):
            raise ValueError(f"Expected variants table missing {required - set(expected)}")
        ids = expected.wt.astype(str) + expected.position.astype(int).astype(str) + expected.mut.astype(str)
        audit["modeling_rows"] = len(expected)
        audit["modeling_rows_covered"] = int(ids.isin(merged.variant_id).sum())
        audit["modeling_variant_coverage"] = audit["modeling_rows_covered"] / len(expected)
    pd.DataFrame([audit]).to_csv(out / "feature_merge_audit.csv", index=False)
    print(pd.Series(audit).to_string())
    print(f"Wrote matched feature tables to {out}")


if __name__ == "__main__":
    main()
