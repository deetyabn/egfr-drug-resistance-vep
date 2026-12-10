#!/usr/bin/env python3
"""Cache ESM-3 WT/mutant/delta sequence embeddings in the benchmark NPZ format.

Uses the open ESM-3 small model by default. ESM-3 has a shorter context than
full EGFR, so a mutation-centred sequence window is used deliberately.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def window(seq, pos, width):
    if len(seq)<=width: return seq
    start=max(0,min(pos-1-width//2,len(seq)-width)); return seq[start:start+width]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True); ap.add_argument("--output",required=True)
    ap.add_argument("--model",default="esm3_sm_open_v1"); ap.add_argument("--window",type=int,default=1024); ap.add_argument("--device",default="cuda")
    args=ap.parse_args(); d=pd.read_csv(args.input); required={"sequence","position","wt","mut"}
    if required-set(d): raise ValueError(f"Missing {required-set(d)}")
    d["variant_id"]=d.wt.astype(str)+d.position.astype(int).astype(str)+d.mut.astype(str); d=d.drop_duplicates("variant_id")
    try:
        import torch
        from esm.models.esm3 import ESM3
        from esm.sdk.api import ESMProtein, LogitsConfig
    except ImportError as e: raise SystemExit("Install the ESM package first (pip install esm): "+str(e))
    print(f"Loading {args.model} on CPU first", flush=True)
    model = ESM3.from_pretrained(args.model)
    print(
        f"Loaded model with {sum(p.numel() for p in model.parameters()):,} parameters",
        flush=True,
    )
    model = model.to(args.device).eval()
    print(f"Moved model to {args.device}", flush=True)
    wt_all = []
    mut_all = []
    def embed(seq):
        tensor = model.encode(ESMProtein(sequence=seq)).to(args.device)
        result = model.logits(
            tensor,
            LogitsConfig(sequence=False, return_embeddings=True),
        )
    
        h = result.embeddings
    
        # ESM3 returns [batch, tokens, embedding_dim].
        if h.ndim == 3:
            if h.shape[0] != 1:
                raise ValueError(f"Expected one sequence per call; got {h.shape}")
            h = h[0]
    
        # Mean-pool residue tokens, excluding BOS and EOS.
        return h[1:-1].mean(dim=0).detach().float().cpu().numpy()
    with torch.inference_mode():
        for i,r in enumerate(d.itertuples(index=False),1):
            seq=str(r.sequence); pos=int(r.position)
            if not 0<=pos-1<len(seq) or seq[pos-1]!=str(r.wt): raise ValueError(f"Bad sequence/WT for {r.variant_id}")
            mut=seq[:pos-1]+str(r.mut)+seq[pos:]
            wt_all.append(embed(window(seq,pos,args.window))); mut_all.append(embed(window(mut,pos,args.window)))
            if i%10==0 or i==len(d): print(f"embedded {i}/{len(d)}")
    wt=np.vstack(wt_all).astype("float32"); mut=np.vstack(mut_all).astype("float32"); out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    if wt.shape[0] != len(d) or mut.shape[0] != len(d):
        raise ValueError(
            f"Expected {len(d)} pooled embeddings; got wt={wt.shape}, mut={mut.shape}"
        )
    np.savez_compressed(out,variant_id=d.variant_id.to_numpy(dtype="U"),wt=wt,mut=mut,delta=mut-wt,model=np.array(args.model),window=np.array(args.window))
    print(f"Wrote {out}")
if __name__=="__main__": main()
