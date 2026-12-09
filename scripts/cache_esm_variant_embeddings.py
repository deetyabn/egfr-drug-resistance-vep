#!/usr/bin/env python3
"""Cache WT, mutant, and delta ESM-2 embeddings for unique EGFR variants.

Cache is keyed by ``variant_id`` (ex. L858R). Uses a mutation-centred window by default.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def variant_id(df):
    return df["wt"].astype(str) + df["position"].astype(int).astype(str) + df["mut"].astype(str)


def centred_window(sequence, position_1based, window):
    """Return a window which contains the mutated residue."""
    if len(sequence) <= window:
        return sequence
    centre = position_1based - 1
    start = max(0, min(centre - window // 2, len(sequence) - window))
    return sequence[start : start + window]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True, help=".npz output path")
    ap.add_argument("--model", default="facebook/esm2_t6_8M_UR50D")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--window", type=int, default=1022)
    ap.add_argument("--device", default=None, help="cuda, mps, or cpu; auto if omitted")
    args = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    df = pd.read_csv(args.input)
    required = {"sequence", "position", "wt", "mut"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input is missing columns: {sorted(missing)}")
    df["variant_id"] = variant_id(df)
    variants = df.drop_duplicates("variant_id")[["variant_id", "sequence", "position", "wt", "mut"]].copy()

    def make_pair(row):
        pos = int(row.position) - 1
        seq = str(row.sequence)
        if not (0 <= pos < len(seq)):
            raise ValueError(f"{row.variant_id}: position is outside sequence")
        if seq[pos] != str(row.wt):
            raise ValueError(f"{row.variant_id}: sequence has {seq[pos]} at position {row.position}, not WT {row.wt}")
        mutseq = seq[:pos] + str(row.mut) + seq[pos + 1 :]
        return centred_window(seq, int(row.position), args.window), centred_window(mutseq, int(row.position), args.window)

    pairs = [make_pair(row) for row in variants.itertuples(index=False)]
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Caching {len(variants)} variants on {device} with {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    wt_all, mut_all = [], []
    with torch.inference_mode():
        for start in range(0, len(pairs), args.batch_size):
            wt_batch, mut_batch = zip(*pairs[start : start + args.batch_size])
            def embed(seqs):
                x = tok(list(seqs), return_tensors="pt", padding=True, truncation=True, max_length=args.window + 2)
                x = {k: v.to(device) for k, v in x.items()}
                out = model(**x).last_hidden_state
                mask = x["attention_mask"].unsqueeze(-1)
                # Mean-pool
                mask[:, 0] = 0
                lengths = x["attention_mask"].sum(1) - 1
                for i, length in enumerate(lengths.tolist()):
                    mask[i, length] = 0
                return ((out * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy().astype("float32")
            wt_all.append(embed(wt_batch)); mut_all.append(embed(mut_batch))
            if (start // args.batch_size + 1) % 25 == 0 or start + args.batch_size >= len(pairs):
                print(f"  embedded {min(start + args.batch_size, len(pairs))}/{len(pairs)}")
    wt = np.vstack(wt_all); mut = np.vstack(mut_all)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, variant_id=variants.variant_id.astype(str).to_numpy(dtype="U"), wt=wt, mut=mut, delta=mut - wt,
                        model=np.array(args.model), window=np.array(args.window))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
