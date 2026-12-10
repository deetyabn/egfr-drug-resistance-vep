#!/usr/bin/env python3
"""Resolve benchmark drug names to canonical isomeric SMILES via PubChem PUG REST.

The resulting table can be passed directly to make_drug_features.py. Failed
lookups are retained in a separate CSV; do not silently omit them.
"""
import argparse
import json
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import pandas as pd

# Names in the source tables that are common aliases rather than PubChem's
# preferred compound names. Values are tried after the source-table label.
ALIASES={"cln-081":["zipalertinib"],"tarlox-tki":["tarloxotinib"],"sapatinib":["sapitinib"]}

def resolve(name, retries=3):
    queries=[name]+ALIASES.get(name.lower(),[])
    for query in queries:
        url="https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"+quote(query,safe="")+"/property/CanonicalSMILES,IsomericSMILES/JSON"
        for attempt in range(retries):
            try:
                with urlopen(url,timeout=30) as response: data=json.load(response)
                props=data["PropertyTable"]["Properties"][0]
                smiles=props.get("IsomericSMILES") or props.get("CanonicalSMILES") or props.get("SMILES") or props.get("ConnectivitySMILES")
                if smiles: return smiles,query,None
            except Exception as exc:
                error=str(exc)
                if attempt+1<retries: time.sleep(2**attempt)
        # Try the next alias after retries for this spelling.
    return None,None,error if "error" in locals() else "not found"

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--inputs",nargs="+",required=True,help="One or more CSVs containing a drug column")
    ap.add_argument("--output",required=True); ap.add_argument("--failed-output",default=None)
    args=ap.parse_args(); drugs=[]
    for path in args.inputs:
        d=pd.read_csv(path)
        if "drug" not in d: raise ValueError(f"{path} has no drug column")
        drugs.extend(d.drug.dropna().astype(str).str.strip().str.lower())
    rows=[]; failed=[]
    for drug in sorted(set(drugs)):
        smiles,query,error=resolve(drug)
        if smiles: rows.append({"drug":drug,"smiles":smiles,"pubchem_query":query})
        else: failed.append({"drug":drug,"reason":error})
        print(f"{'OK' if smiles else 'FAILED'}: {drug}",flush=True); time.sleep(.25)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(rows).to_csv(args.output,index=False)
    failed_path=Path(args.failed_output) if args.failed_output else Path(args.output).with_name("drug_smiles_unresolved.csv")
    pd.DataFrame(failed).to_csv(failed_path,index=False)
    print(f"Wrote {len(rows)} SMILES to {args.output}; {len(failed)} unresolved to {failed_path}")
if __name__=="__main__": main()
