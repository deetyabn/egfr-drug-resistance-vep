#!/usr/bin/env python3
"""Paired, position-clustered bootstrap tests for ablation predictions.

Tests are performed on identical held-out rows, resampling positions (not rows)
so multiple drug measurements for one variant do not inflate precision.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ["split", "repeat", "variant_id", "drug", "target"]

def label(d):
    return d["model"] + " | " + d["features"] + " | " + d["drug_features"]

def paired_bootstrap(delta, groups, n_boot, seed):
    """Return mean delta, percentile CI and two-sided sign-consistent p value."""
    rng=np.random.default_rng(seed); unique=np.asarray(pd.unique(groups)); vals=[]
    for _ in range(n_boot):
        chosen=rng.choice(unique, len(unique), replace=True)
        vals.append(np.concatenate([delta[groups == g] for g in chosen]).mean())
    vals=np.asarray(vals); obs=float(delta.mean())
    p=2*min((vals >= 0).mean(), (vals <= 0).mean())
    return obs, np.quantile(vals,.025), np.quantile(vals,.975), min(1.0, p)

def holm(p):
    order=np.argsort(p); out=np.empty(len(p)); running=0.0; m=len(p)
    for rank, idx in enumerate(order):
        running=max(running, (m-rank)*p[idx]); out[idx]=min(1.,running)
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--predictions",required=True)
    ap.add_argument("--reference",required=True,help="Exact 'model | features | drug_features' label")
    ap.add_argument("--output",required=True); ap.add_argument("--splits",default="internal_position_holdout")
    ap.add_argument("--n-bootstrap",type=int,default=10000); ap.add_argument("--seed",type=int,default=7)
    args=ap.parse_args(); d=pd.read_csv(args.predictions); d["configuration"]=label(d)
    ref=d[d.configuration.eq(args.reference)].copy()
    if ref.empty: raise ValueError("Reference is absent. Available: "+", ".join(sorted(d.configuration.unique())))
    rows=[]
    for split in args.splits.split(","):
        base=ref[ref.split.eq(split)]
        for config, candidate in d[d.split.eq(split)].groupby("configuration"):
            if config==args.reference: continue
            q=base.merge(candidate, on=KEYS, suffixes=("_ref","_candidate"), validate="one_to_one")
            if q.empty: continue
            # Positive delta means the candidate improves MAE over reference.
            delta=np.abs(q.target_ref-q.prediction_ref).to_numpy()-np.abs(q.target_candidate-q.prediction_candidate).to_numpy()
            est,lo,hi,p=paired_bootstrap(delta,q.position_ref.to_numpy(),args.n_boot,args.seed)
            rows.append(dict(split=split,reference=args.reference,candidate=config,n_rows=len(q),n_positions=q.position_ref.nunique(),mae_improvement=est,ci_low=lo,ci_high=hi,p_value=p))
    out=pd.DataFrame(rows)
    if len(out): out["p_holm"]=holm(out.p_value.to_numpy()); out["significant_0.05"]=out.p_holm<.05
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); out.to_csv(args.output,index=False)
    print(f"Wrote {args.output} ({len(out)} paired comparisons)")
if __name__=="__main__": main()
