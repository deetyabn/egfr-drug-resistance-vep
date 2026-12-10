#!/usr/bin/env python3
"""Extract one compact, mutation-specific feature row from a Boltz structure.

The source structure is intentionally transient.  ``structure_file`` is a
durable logical identifier, not a path to a retained PDB.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MAX_ASA = {
    "A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225,
    "E": 223, "G": 104, "H": 224, "I": 197, "L": 201, "K": 236,
    "M": 224, "F": 240, "P": 159, "S": 155, "T": 172, "W": 285,
    "Y": 263, "V": 174,
}
SS_LABEL = {
    "H": "helix", "G": "helix", "I": "helix", "E": "sheet",
    "B": "sheet", "T": "turn", "S": "turn", "-": "coil",
}


def secondary_structure(model, structure_path: Path, chain_id: str, dssp: str | None):
    if not dssp:
        return {}
    try:
        from Bio.PDB import DSSP

        result = DSSP(model, str(structure_path), dssp=dssp)
        return {
            key[1][1]: SS_LABEL.get(value[1], "unknown")
            for key, value in result.property_dict.items()
            if key[0] == chain_id
        }
    except Exception as exc:  # Keep the compact feature row usable without DSSP.
        print(f"Warning: DSSP unavailable ({exc}); secondary_structure=unknown")
        return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-id", required=True)
    parser.add_argument("--position", type=int, required=True)
    parser.add_argument("--wt", required=True)
    parser.add_argument("--mut", required=True)
    parser.add_argument("--structure", required=True, type=Path)
    parser.add_argument("--structure-id", required=True)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--position-offset", type=int, default=0)
    parser.add_argument("--dssp", default=None)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from Bio.PDB import MMCIFParser, PDBParser, ShrakeRupley

    structure_path = args.structure
    parser_cls = MMCIFParser if structure_path.suffix.lower() in {".cif", ".mmcif"} else PDBParser
    structure = parser_cls(QUIET=True).get_structure("boltz", str(structure_path))
    model = next(structure.get_models())
    chain = model[args.chain]
    ShrakeRupley().compute(structure, level="R")

    residues = [residue for residue in chain if residue.id[0] == " " and "CA" in residue]
    if not residues:
        raise ValueError(f"No standard residues with CA atoms in chain {args.chain}")
    residue_number = args.position + args.position_offset
    target = next((residue for residue in residues if residue.id[1] == residue_number), None)
    if target is None:
        raise ValueError(f"No chain {args.chain} residue {residue_number} for canonical position {args.position}")

    residue_numbers = np.asarray([residue.id[1] for residue in residues])
    coordinates = np.vstack([residue["CA"].coord for residue in residues])
    distances = np.linalg.norm(coordinates - target["CA"].coord, axis=1)
    # Exclude the mutation itself and immediate sequence neighbours.
    nonlocal_mask = np.abs(residue_numbers - residue_number) >= 3
    contacts = (distances < 8.0) & nonlocal_mask
    local_contacts = contacts & (np.abs(residue_numbers - residue_number) <= 12)
    neighbor_residues = [residue for residue, keep in zip(residues, contacts) if keep]

    ss = secondary_structure(model, structure_path, args.chain, args.dssp)
    sasa = float(getattr(target, "sasa", np.nan))
    mut = args.mut.upper()
    relative_sasa = sasa / MAX_ASA[mut] if mut in MAX_ASA else np.nan
    target_plddt = float(np.mean([atom.bfactor for atom in target.get_atoms()]))
    neighbor_plddt = [np.mean([atom.bfactor for atom in residue.get_atoms()]) for residue in neighbor_residues]

    row = {
        "variant_id": args.variant_id,
        "position": args.position,
        "wt": args.wt.upper(),
        "mut": mut,
        "structure_file": args.structure_id,
        "structure_deleted_after_extraction": True,
        "chain": args.chain,
        "residue_number": residue_number,
        "structure_mapped": True,
        "solvent_accessible_area": sasa,
        "relative_solvent_accessibility": relative_sasa,
        "exposed": float(relative_sasa >= 0.25),
        "secondary_structure": ss.get(residue_number, "unknown"),
        "ca_contacts_8A": int(contacts.sum()),
        "local_ca_contacts_8A": int(local_contacts.sum()),
        "mean_ca_contact_distance": float(distances[contacts].mean()) if contacts.any() else np.nan,
        "plddt": target_plddt,
        "mean_contact_plddt": float(np.mean(neighbor_plddt)) if neighbor_plddt else np.nan,
        "boltz_model": "boltz2",
        "model_rank": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    pd.DataFrame([row]).to_csv(temporary, index=False)
    temporary.replace(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
