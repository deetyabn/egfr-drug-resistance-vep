#!/usr/bin/env python3
"""Make one Boltz YAML input per unique amino-acid variant.

The resulting directory is a valid `boltz predict` input directory. Every YAML
contains its own mutant sequence, so predictions are genuinely variant-specific.
"""
import argparse
import re
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--input",required=True,help="CSV with sequence, position, wt, mut")
    ap.add_argument("--outdir",required=True,help="Directory containing YAMLs only")
    ap.add_argument("--manifest",default=None,help="CSV manifest path; default is alongside, not inside, --outdir")
    ap.add_argument("--chain",default="A")
    ap.add_argument("--limit",type=int,default=None,help="Optional smoke-test cap on number of variants")
    args=ap.parse_args(); d=pd.read_csv(args.input); required={"sequence","position","wt","mut"}
    if required-set(d): raise ValueError(f"Missing columns: {sorted(required-set(d))}")
    d["variant_id"]=d.wt.astype(str)+d.position.astype(int).astype(str)+d.mut.astype(str); d=d.drop_duplicates("variant_id").copy()
    if args.limit: d=d.iloc[:args.limit].copy()
    out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
    manifest_path=Path(args.manifest) if args.manifest else out.parent/f"{out.name}_manifest.csv"
    manifest=[]
    for r in d.itertuples(index=False):
        seq=str(r.sequence).strip().upper(); pos=int(r.position)-1; wt=str(r.wt).upper(); mut=str(r.mut).upper()
        if not (0<=pos<len(seq)) or seq[pos]!=wt: raise ValueError(f"{r.variant_id}: sequence has invalid/mismatched WT residue")
        mutseq=seq[:pos]+mut+seq[pos+1:]; safe=re.sub(r"[^A-Za-z0-9_.-]","_",r.variant_id); yaml_path=out/f"{safe}.yaml"
        yaml_path.write_text(
            f"version: 1\n"
            f"sequences:\n"
            f"  - protein:\n"
            f"      id: {args.chain}\n"
            f"      sequence: {mutseq}\n"
        )
        manifest.append({"variant_id":r.variant_id,"position":int(r.position),"wt":wt,"mut":mut,"yaml":str(yaml_path.resolve())})
    pd.DataFrame(manifest).to_csv(manifest_path,index=False)
    print(f"Wrote {len(manifest)} YAML inputs and {manifest_path}")
if __name__=="__main__": main()
