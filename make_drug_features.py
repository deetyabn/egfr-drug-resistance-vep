#!/usr/bin/env python3
"""Build Morgan and simple RDKit descriptors from a curated drug--SMILES CSV/JSON.

Use --smiles-file for the reproducible path.  --fetch-pubchem can pull SMILES not in curated file
"""
import argparse, json
from pathlib import Path
import pandas as pd

def read_smiles(path):
    if path.endswith('.json'):
        with open(path) as fh: obj=json.load(fh)
        if isinstance(obj,dict): return pd.DataFrame({"drug":obj.keys(),"smiles":obj.values()})
    d=pd.read_csv(path)
    if not {"drug","smiles"}.issubset(d): raise ValueError("SMILES file needs drug,smiles columns")
    return d[["drug","smiles"]]

def fetch(name):
    import requests
    url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"+requests.utils.quote(name,safe='')+"/property/CanonicalSMILES/JSON"
    r=requests.get(url,timeout=30); r.raise_for_status()
    return r.json()["PropertyTable"]["Properties"][0]["ConnectivitySMILES"]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--drugs-from",help="CSV with a drug column; add only these drugs")
    ap.add_argument("--smiles-file",help="CSV/JSON mapping drug to SMILES")
    ap.add_argument("--fetch-pubchem",action="store_true")
    ap.add_argument("--require-complete",action="store_true",help="Fail rather than write a partial drug feature table")
    ap.add_argument("--output",required=True); ap.add_argument("--n-bits",type=int,default=256)
    args=ap.parse_args()
    if not args.smiles_file and not args.fetch_pubchem: raise ValueError("Provide --smiles-file or --fetch-pubchem")
    base=read_smiles(args.smiles_file) if args.smiles_file else pd.DataFrame(columns=["drug","smiles"])
    base["drug"]=base.drug.str.lower()
    drugs=set(base.drug)
    if args.drugs_from:
        drugs |= set(pd.read_csv(args.drugs_from).drug.astype(str).str.lower())
    rows=[]; missing=[]
    for drug in sorted(drugs):
        hit=base[base.drug==drug]
        smiles=hit.smiles.iloc[0] if len(hit) else None
        if smiles is None and args.fetch_pubchem:
            try: smiles=fetch(drug)
            except Exception as e: missing.append((drug,str(e))); continue
        if smiles: rows.append((drug,smiles))
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    out=[]
    for drug,smiles in rows:
        mol=Chem.MolFromSmiles(smiles)
        if mol is None: missing.append((drug,"invalid SMILES")); continue
        fp=AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=args.n_bits)
        r={"drug":drug,"smiles":smiles,"mol_wt":Descriptors.MolWt(mol),"logp":Descriptors.MolLogP(mol),
           "tpsa":Descriptors.TPSA(mol),"hbd":Descriptors.NumHDonors(mol),"hba":Descriptors.NumHAcceptors(mol),
           "rot_bonds":Descriptors.NumRotatableBonds(mol)}
        r.update({f"morgan_{i}":int(fp.GetBit(i)) for i in range(args.n_bits)}); out.append(r)
    if missing and args.require_complete:
        raise RuntimeError("Could not build features for every drug. Add SMILES for: " + ", ".join(x[0] for x in missing))
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(out).to_csv(args.output,index=False)
    print(f"Wrote {len(out)} drug feature rows to {args.output}")
    if missing: print("Missing/invalid drugs:",missing)

if __name__=='__main__': main()
