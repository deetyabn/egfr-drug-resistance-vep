#!/usr/bin/env python3
"""Create low-cost mutation and static-structure features for EGFR variants.

PDB residue numbers must match EGFR canonical protein positions.  AlphaFold PDB
files are supported: their B-factor/pLDDT is retained as a confidence feature.
No mutant-structure inference is performed here.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

AA = {
    "A": (1.8, 88.6, 0), "C": (2.5, 108.5, 0), "D": (-3.5, 111.1, -1), "E": (-3.5, 138.4, -1),
    "F": (2.8, 189.9, 0), "G": (-0.4, 60.1, 0), "H": (-3.2, 153.2, 0.1), "I": (4.5, 166.7, 0),
    "K": (-3.9, 168.6, 1), "L": (3.8, 166.7, 0), "M": (1.9, 162.9, 0), "N": (-3.5, 114.1, 0),
    "P": (-1.6, 112.7, 0), "Q": (-3.5, 143.8, 0), "R": (-4.5, 173.4, 1), "S": (-0.8, 89.0, 0),
    "T": (-0.7, 116.1, 0), "V": (4.2, 140.0, 0), "W": (-0.9, 227.8, 0), "Y": (-1.3, 193.6, 0),
}

def vid(df): return df.wt.astype(str) + df.position.astype(int).astype(str) + df.mut.astype(str)

def read_ca(pdb_path):
    coords, bfac = {}, {}
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                try:
                    resi = int(line[22:26]); coords[resi] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
                    bfac[resi] = float(line[60:66])
                except ValueError:
                    pass
    return coords, bfac

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--pdb", help="Optional WT EGFR/kinase PDB with canonical residue numbering")
    ap.add_argument("--kinase-start", type=int, default=696)
    ap.add_argument("--kinase-end", type=int, default=1022)
    args = ap.parse_args()
    d = pd.read_csv(args.input).drop_duplicates(["wt", "position", "mut"]).copy()
    d["variant_id"] = vid(d)
    pos = d.position.astype(int)
    for name, idx in {"hydrophobicity": 0, "volume": 1, "charge": 2}.items():
        d[f"wt_{name}"] = d.wt.map(lambda x: AA.get(x, (np.nan,)*3)[idx])
        d[f"mut_{name}"] = d.mut.map(lambda x: AA.get(x, (np.nan,)*3)[idx])
        d[f"delta_{name}"] = d[f"mut_{name}"] - d[f"wt_{name}"]
    d["position_scaled"] = pos / 1210.0
    d["in_kinase_domain"] = ((pos >= args.kinase_start) & (pos <= args.kinase_end)).astype(int)
    for site in [719, 746, 750, 790, 797, 858]: d[f"dist_to_{site}"] = (pos - site).abs()
    if args.pdb:
        xyz, b = read_ca(args.pdb)
        out = []
        all_xyz = np.array(list(xyz.values())) if xyz else np.empty((0, 3))
        for p in pos:
            c = xyz.get(int(p))
            if c is None: out.append((np.nan, np.nan, np.nan)); continue
            distances = np.linalg.norm(all_xyz - c, axis=1)
            out.append(((distances < 8.0).sum() - 1, float(b.get(int(p), np.nan)), float(distances[distances > 0].min())))
        d[["ca_contact_count_8A", "structure_confidence", "nearest_ca_distance"]] = pd.DataFrame(out, index=d.index)
    keep = [c for c in d if c == "variant_id" or c.startswith(("wt_", "mut_", "delta_", "position_", "in_", "dist_", "ca_", "structure_", "nearest_"))]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    d[keep].to_csv(args.output, index=False)
    print(f"Wrote {len(d)} variant feature rows to {args.output}")

if __name__ == "__main__": main()
