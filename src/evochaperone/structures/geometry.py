"""Heavy-atom geometry helpers for pocket-distance calculations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser
from scipy.spatial import cKDTree

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}


def structure_atoms(path: str | Path, res_map: dict[tuple[str, int], int] | None = None) -> dict[int, np.ndarray]:
    """Map UniProt position -> (n_atoms, 3) heavy-atom coordinates.

    If `res_map` is given ({(chain, resseq): upos}), it is used to translate PDB
    numbering to UniProt positions. Otherwise PDB residue numbers are assumed to
    equal UniProt positions (true for AlphaFold DB models).
    """
    path = str(path)
    st = (MMCIFParser(QUIET=True).get_structure("s", path) if path.endswith(".cif")
          else PDBParser(QUIET=True).get_structure("s", path))
    out: dict[int, list] = {}
    for model in st:
        for chain in model:
            for res in chain:
                if res.id[0] != " ":
                    continue
                if THREE_TO_ONE.get(res.get_resname().upper()) is None:
                    continue
                coords = [np.array(a.get_coord(), dtype=float) for a in res.get_atoms()
                          if a.element != "H"]
                if not coords:
                    continue
                if res_map is not None:
                    upos = res_map.get((chain.id, int(res.id[1])))
                    if upos is None:
                        continue
                else:
                    upos = int(res.id[1])
                out.setdefault(int(upos), []).extend(coords)
        break
    return {k: np.vstack(v) for k, v in out.items()}


def min_distance(atoms_a: np.ndarray, atoms_b: np.ndarray) -> float:
    if atoms_a is None or atoms_b is None or len(atoms_a) == 0 or len(atoms_b) == 0:
        return float("nan")
    tree = cKDTree(atoms_b)
    d, _ = tree.query(atoms_a, k=1)
    return float(np.min(d))
