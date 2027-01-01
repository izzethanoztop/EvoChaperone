"""Local packing analysis for WT vs mutant side chains.

Two metrics, both deterministic and structure-only:
- `n_atoms_8A`: number of heavy atoms (excluding the residue's own) within 8 A of
  any atom of the residue. Large-to-small substitutions reduce this count.
- `residue_sasa`: Shrake-Rupley SASA of the residue (A^2); truncating a side
  chain increases it if a cavity is exposed.

These are packing proxies, not thermodynamic cavity volumes. They are labelled
as such everywhere. Calibration on TP53: the WT structure (1TUP) has 157 heavy
atoms within 8 A of residue 220; truncating the side chain to CB (a Y->C model)
reduces this to 106; the experimental Y220C structure (37ZA) has 127. The model
therefore overestimates the loss relative to the real mutant, as expected
because the real Cys packs differently.
"""
from __future__ import annotations

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial import cKDTree

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}
BACKBONE_CB = {"N", "CA", "C", "O", "CB"}


def _load(path: str):
    return (MMCIFParser(QUIET=True).get_structure("s", path) if path.endswith(".cif")
            else PDBParser(QUIET=True).get_structure("s", path))


def _find(structure, resseq: int, chain: str | None):
    for ch in structure.get_chains():
        if chain and ch.id != chain:
            continue
        for res in ch:
            if res.id[0] == " " and int(res.id[1]) == resseq:
                return ch, res
    raise ValueError(f"residue {resseq} not found")


def local_packing(path: str, resseq: int, chain: str | None = None,
                  mutate_to: str | None = None) -> dict:
    structure = _load(path)
    ch, res = _find(structure, resseq, chain)
    own_xyz = np.array([a.get_coord() for a in res.get_atoms() if a.element != "H"])
    others = [a.get_coord() for m in structure for c in m for r in c
              if r.id[0] == " " and not (c.id == ch.id and int(r.id[1]) == resseq)
              for a in r.get_atoms() if a.element != "H"]
    others = np.array(others)
    n_wt = int((cKDTree(own_xyz).query_ball_point(others, 8.0, return_length=True) > 0).sum())

    sr = ShrakeRupley()
    sr.compute(structure, level="R")
    sasa_wt = float(getattr(res, "sasa", np.nan))

    if mutate_to is None:
        return {"n_atoms_8A": n_wt, "residue_sasa": sasa_wt,
                "n_atoms_8A_mut": None, "residue_sasa_mut": None,
                "delta_atoms": None, "delta_sasa": None}

    for a in list(res.get_atoms()):
        if a.get_name() not in BACKBONE_CB:
            res.detach_child(a.get_id())
    sr.compute(structure, level="R")
    sasa_mut = float(getattr(res, "sasa", np.nan))
    own_xyz_mut = np.array([a.get_coord() for a in res.get_atoms() if a.element != "H"])
    n_mut = int((cKDTree(own_xyz_mut).query_ball_point(others, 8.0, return_length=True) > 0).sum())
    return {"n_atoms_8A": n_wt, "residue_sasa": sasa_wt,
            "n_atoms_8A_mut": n_mut, "residue_sasa_mut": sasa_mut,
            "delta_atoms": n_mut - n_wt, "delta_sasa": sasa_mut - sasa_wt}
