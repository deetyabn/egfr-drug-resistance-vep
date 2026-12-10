#!/usr/bin/env python3
"""Generate shared repeated position-held-out splits for paired mutant-Boltz tests."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--test-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()

    main = pd.read_csv(args.main)
    external = pd.read_csv(args.external)
    positions = np.sort(main["position"].dropna().astype(int).unique())
    external_positions = set(external["position"].dropna().astype(int))
    eligible = np.array([p for p in positions if p not in external_positions], dtype=int)
    if len(eligible) < 10:
        raise ValueError("Too few non-external positions to create repeated splits.")

    n_test = max(1, round(len(eligible) * args.test_fraction))
    rng = np.random.default_rng(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = []
    for repeat in range(args.n_repeats):
        test_positions = set(rng.choice(eligible, size=n_test, replace=False))
        split = pd.DataFrame({"position": positions})
        split["split"] = np.where(split["position"].isin(test_positions), "test", "train")
        path = args.outdir / f"position_splits_repeat_{repeat:02d}.csv"
        split.to_csv(path, index=False)
        summary.append({"repeat": repeat, "seed": args.seed + repeat,
                        "test_positions": len(test_positions), "train_positions": len(positions) - len(test_positions),
                        "path": str(path)})
    pd.DataFrame(summary).to_csv(args.outdir / "split_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
