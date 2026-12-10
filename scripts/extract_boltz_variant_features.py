#!/usr/bin/env python3
"""Aggregate residue features from one Boltz-predicted structure per variant."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MAX_ASA={"A":129,"R":274,"N":195,"D":193,"C":167,"Q":225,"E":223,"G":104,"H":224,"I":197,"L":201,"K":236,"M":224,"F":240,"P":159,"S":155,"T":172,"W":285,"Y":263,"V":174}

def choose_structure(root, variant_id):
    candidates=[p for p in root.rglob("*") if p.suffix.lower() in {".pdb",".cif",".mmcif"} and variant_id in str(p)]
    if not candidates: return None
    # Prefer Boltz's first-ranked/sample-0 structure when multiple samples exist.
    return sorted(candidates,key=lambda p:("model_0" not in p.name and "rank_0" not in p.name,len(str(p))))[0]

def feature(path, chain_id, position, mutant, offset):
    from Bio.PDB import PDBParser, MMCIFParser, ShrakeRupley
    parser=MMCIFParser(QUIET=True) if path.suffix.lower() in {".cif",".mmcif"} else PDBParser(QUIET=True)
    structure=parser.get_structure("boltz",str(path)); model=next(structure.get_models()); chain=model[chain_id]; ShrakeRupley().compute(structure,level="R")
    residues=[r for r in chain if r.id[0]==" " and "CA" in r]; target=position+offset; residue=next((r for r in residues if r.id[1]==target),None)
    if residue is None: raise ValueError(f"residue {target} absent from chain {chain_id}")
    nums=np.array([r.id[1] for r in residues]); coords=np.vstack([r["CA"].coord for r in residues]); dist=np.linalg.norm(coords-residue["CA"].coord,axis=1); nonlocal_mask=np.abs(nums-target)>=3; contacts=(dist<8)&nonlocal_mask
    sasa=float(getattr(residue,"sasa",np.nan)); rel=sasa/MAX_ASA.get(mutant,np.nan)
    return {"boltz_variant_sasa":sasa,"boltz_variant_rel_sasa":rel,"boltz_variant_exposed":float(rel>=.25),"boltz_variant_contact_count":int(contacts.sum()),"boltz_variant_mean_contact_distance":float(dist[contacts].mean()) if contacts.any() else np.nan,"boltz_variant_plddt":float(np.mean([a.bfactor for a in residue.get_atoms()]))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--manifest",required=True); ap.add_argument("--prediction-root",required=True)
    ap.add_argument("--output",required=True); ap.add_argument("--chain",default="A"); ap.add_argument("--position-offset",type=int,default=0)
    args=ap.parse_args(); manifest=pd.read_csv(args.manifest); root=Path(args.prediction_root); rows=[]; missing=[]
    for r in manifest.itertuples(index=False):
        path=choose_structure(root,str(r.variant_id))
        if path is None: missing.append({"variant_id":r.variant_id,"reason":"structure not found"}); continue
        try:
            row={"variant_id":r.variant_id,"boltz_structure_path":str(path)}; row.update(feature(path,args.chain,int(r.position),str(r.mut),args.position_offset)); rows.append(row)
        except Exception as e: missing.append({"variant_id":r.variant_id,"reason":str(e)})
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(args.output,index=False)
    if missing: pd.DataFrame(missing).to_csv(Path(args.output).with_name("boltz_feature_failures.csv"),index=False)
    print(f"Wrote features for {len(rows)}/{len(manifest)} variants to {args.output}")
if __name__=="__main__": main()
