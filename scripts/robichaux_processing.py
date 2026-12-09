import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data/raw/robichaux.xlsx"
OUTPUT_FILE = ROOT / "cleaned_datasets/robichaux_long.csv"

drugs = [
    "Erlotinib", "Gefitinib", "AZD3759", "Sapatinib",
    "Afatinib", "Dacomitinib", "Neratinib", "Poziotinib",
    "Tarlox-TKI", "CLN-081", "AZ5104", "Mobocertinib",
    "Osimertinib", "Nazartinib", "Olmutinib",
    "Rociletinib", "Naquotinib", "Lazertinib",
]

rob = pd.read_excel(INPUT_FILE, sheet_name="Panel A")
rob["source_row"] = rob.index + 2

# variants compatible with the Kim/Hayes single-substitution format
pattern = r"^([ACDEFGHIKLMNPQRSTVWY])([1-9]\d*)([ACDEFGHIKLMNPQRSTVWY])$"

records = []

for _, row in rob.iterrows():
    match = re.fullmatch(pattern, str(row["EGFR Mutation"]).strip())

    if match is None:
        continue

    reference_aa, position, mutant_aa = match.groups()

    for j, drug in enumerate(drugs):

        replicate_values = pd.to_numeric(
            row.iloc[5 + 3 * j : 8 + 3 * j],
            errors="coerce",
        ).dropna()

        if replicate_values.empty:
            continue

        records.append(
            {
                "study": "Robichaux",
                "drug": drug.lower(),
                "assay_condition": "BaF3",
                "variant": row["EGFR Mutation"],
                "reference_aa": reference_aa,
                "position": int(position),
                "mutant_aa": mutant_aa,
                "response_raw": replicate_values.median(),
                "replicate_sd": replicate_values.std(ddof=1),
                "n_replicates": len(replicate_values),
                "source_row": row["source_row"],
            }
        )

rob_long = pd.DataFrame(records)

# Standardize per drug
zscore_groups = ["study", "drug", "assay_condition"]

rob_long["response_zscore"] = (
    rob_long.groupby(zscore_groups)["response_raw"]
    .transform(lambda x: (x - x.mean()) / x.std(ddof=0))
)

assert rob_long["response_zscore"].notna().all()

OUTPUT_FILE.parent.mkdir(exist_ok=True)
rob_long.to_csv(OUTPUT_FILE, index=False)
print(f"Saved {len(rob_long):,} observations to {OUTPUT_FILE}")
