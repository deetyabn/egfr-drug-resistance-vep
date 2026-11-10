#!/usr/bin/env python3

import argparse
import json
import os
import random
import warnings
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import torch
import esm

from scipy.stats import spearmanr
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score


ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]

PUBCHEM_ALIASES = {
    "azd3759": "zolertinib",
    "sapatinib": "sapitinib",
    "tarlox-tki": "tarloxotinib",
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_esm2(model_name, device):
    """Load a pretrained ESM-2 model and its batch converter."""
    if model_name == "esm2_t6_8M_UR50D":
        model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        layer = 6
    elif model_name == "esm2_t12_35M_UR50D":
        model, alphabet = esm.pretrained.esm2_t12_35M_UR50D()
        layer = 12
    elif model_name == "esm2_t30_150M_UR50D":
        model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
        layer = 30
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model = model.eval().to(device)
    return model, alphabet, alphabet.get_batch_converter(), layer


@torch.no_grad()
def embed_sequence(sequence, model, batch_converter, layer, device, window_size=900, stride=450):
    """Return full-length per-residue embeddings using overlapping ESM-2 windows."""
    starts = list(range(0, max(len(sequence) - window_size, 0) + 1, stride))
    final_start = max(len(sequence) - window_size, 0)
    if starts[-1] != final_start:
        starts.append(final_start)

    embedding_sum = None
    embedding_count = np.zeros(len(sequence), dtype=np.int32)
    for start in starts:
        end = min(start + window_size, len(sequence))
        _, _, tokens = batch_converter([("protein", sequence[start:end])])
        result = model(tokens.to(device), repr_layers=[layer], return_contacts=False)
        window_embeddings = result["representations"][layer][0, 1:end-start+1]
        window_embeddings = window_embeddings.cpu().numpy()
        if embedding_sum is None:
            embedding_sum = np.zeros((len(sequence), window_embeddings.shape[1]), dtype=np.float32)
        embedding_sum[start:end] += window_embeddings
        embedding_count[start:end] += 1
    return embedding_sum / embedding_count[:, None]


def fetch_pubchem_smiles(drug):
    """Fetch SMILES string from PubChem by drug name."""
    query = PUBCHEM_ALIASES.get(drug.lower().strip(), drug)
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(query)}/property/IsomericSMILES,CanonicalSMILES/JSON"
    )
    request = Request(url, headers={"User-Agent": "egfr-esm2-baseline/1.0"})
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
        properties = payload["PropertyTable"]["Properties"][0]
        return (properties.get("SMILES") or properties.get("IsomericSMILES")
                or properties.get("CanonicalSMILES"))
    except Exception as error:
        raise ValueError(
            f"Could not retrieve a PubChem SMILES for {drug!r}. "
            "Add a drug_smiles column to the CSV, or correct the drug name."
        ) from error


def resolve_drug_smiles(df, cache_path):
    """Use supplied SMILES when present; otherwise fetch/cache one per drug."""
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    resolved = {}
    for drug, group in df.groupby("drug", sort=True):
        supplied = []
        if "drug_smiles" in group.columns:
            supplied = [str(v).strip() for v in group["drug_smiles"].dropna() if str(v).strip()]
        unique_supplied = set(supplied)
        if len(unique_supplied) > 1:
            raise ValueError(f"More than one SMILES was supplied for {drug!r}")
        if unique_supplied:
            resolved[drug] = unique_supplied.pop()
        elif drug in cache:
            resolved[drug] = cache[drug]
        else:
            print(f"Fetching SMILES for {drug} from PubChem...")
            resolved[drug] = fetch_pubchem_smiles(drug)
    cache.update(resolved)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return df["drug"].map(resolved)


def get_rdkit_fingerprints(smiles_list, radius=2, n_bits=256):
    """Create Morgan fingerprints from SMILES."""
    try:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import AllChem
    except ImportError:
        return None

    fingerprints = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            raise ValueError(f"Could not parse drug SMILES: {smiles}")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        fingerprints.append(arr)
    return np.stack(fingerprints)
