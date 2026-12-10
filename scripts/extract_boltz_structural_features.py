#!/usr/bin/env python3
"""Extract per-variant structural context from a Boltz PDB/mmCIF prediction.

Output features are WT structural context at the changed residue: relative SASA,
secondary structure (when DSSP is installed), local 3D contact density and
mean pLDDT/B-factor. They are intentionally separate from mutation chemistry.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

MAX_ASA={"A":129,"R":274,"N":195,"D":193,"C":167,"Q":225,"E":223,"G":104,"H":224,"I":197,"L":201,"K":236,"M":224,"F":240,"P":159,"S":155,"T":172,"W":285,"Y":263,"V":174}
SS={"H":"helix","G":"helix","I":"helix","E":"sheet","B":"sheet","T":"turn","S":"turn","-":"coil"}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--variants",required=True,help="CSV with position/wt/mut")
    ap.add_argument("--structure",required=True,help="Boltz PDB or mmCIF model")
    ap.add_argument("--output",required=True); ap.add_argument("--chain",default="A")
    ap.add_argument("--position-offset",type=int,default=0,help="PDB residue number = variant position + offset")
    ap.add_argument("--dssp",default=None,help="Path/name of mkdssp; omit to output unknown secondary structure")
    args=ap.parse_args(); d=pd.read_csv(args.variants); required={"position","wt","mut"}
    if required-set(d): raise ValueError(f"Missing {required-set(d)}")
    from Bio.PDB import PDBParser, MMCIFParser, ShrakeRupley
    parser=MMCIFParser(QUIET=True) if str(args.structure).lower().endswith((".cif",".mmcif")) else PDBParser(QUIET=True)
    structure=parser.get_structure("boltz",args.structure); model=next(structure.get_models()); chain=model[args.chain]
    ShrakeRupley().compute(structure,level="R")
    residues=[r for r in chain if r.id[0]==" " and "CA" in r]; by_num={r.id[1]:r for r in residues}; ca=np.vstack([r["CA"].coord for r in residues]); nums=np.array([r.id[1] for r in residues])
    ss={}
    if args.dssp:
        try:
            from Bio.PDB import DSSP
            for key,value in DSSP(model,args.structure,dssp=args.dssp).property_dict.items():
                if key[0]==args.chain: ss[key[1][1]]=value[1]
        except Exception as e: print(f"Warning: DSSP unavailable ({e}); writing unknown secondary structure")
    rows=[]
    for r in d.itertuples(index=False):
        pos=int(r.position)+args.position_offset; residue=by_num.get(pos)
        if residue is None: raise ValueError(f"No chain {args.chain} residue {pos} for variant position {r.position}")
        coord=residue["CA"].coord; dist=np.linalg.norm(ca-coord,axis=1); nonlocal_mask=np.abs(nums-pos)>=3; contacts=(dist<8.0)&nonlocal_mask; local=(dist<8.0)&(np.abs(nums-pos)<=12)&nonlocal_mask
        aa=str(r.wt); sasa=float(getattr(residue,"sasa",np.nan)); rel=sasa/MAX_ASA.get(aa,np.nan); code=SS.get(ss.get(pos,"?"),"unknown")
        row={"variant_id":f"{r.wt}{int(r.position)}{r.mut}","boltz_sasa":sasa,"boltz_rel_sasa":rel,"boltz_exposed":float(rel>=.25),"boltz_contact_count":int(contacts.sum()),"boltz_local_contact_count":int(local.sum()),"boltz_mean_contact_distance":float(dist[contacts].mean()) if contacts.any() else np.nan,"boltz_plddt":float(np.mean([a.bfactor for a in residue.get_atoms()]))}
        for name in ["helix","sheet","turn","coil","unknown"]: row[f"boltz_ss_{name}"]=float(code==name)
        rows.append(row)
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(out,index=False); print(f"Wrote {out} for {len(rows)} variants")
if __name__=="__main__": main()
