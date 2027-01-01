"""Relative solvent accessibility (Shrake-Rupley) per residue."""
from __future__ import annotations

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.SASA import ShrakeRupley

from ..config import PROCESSED_DIR

MAX_ASA = {  # Tien et al. 2013 theoretical maximal ASA (A^2)
    "A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223,
    "G": 104, "H": 224, "I": 197, "L": 201, "K": 236, "M": 224, "F": 228,
    "P": 159, "S": 130, "T": 172, "W": 264, "Y": 255, "V": 174,
}
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M",
}


def compute_rsa(path: str, upos_map: dict[tuple[str, int], int]) -> pd.DataFrame:
    path = str(path)
    st = (MMCIFParser(QUIET=True).get_structure("s", path) if path.endswith(".cif")
          else PDBParser(QUIET=True).get_structure("s", path))
    sr = ShrakeRupley()
    sr.compute(st, level="R")
    rows = []
    for model in st:
        for chain in model:
            for res in chain:
                if res.id[0] != " ":
                    continue
                aa = THREE_TO_ONE.get(res.get_resname().upper())
                upos = upos_map.get((chain.id, int(res.id[1])))
                if aa is None or upos is None:
                    continue
                asa = float(getattr(res, "sasa", np.nan))
                rows.append({"chain": chain.id, "resseq": int(res.id[1]),
                             "upos": upos, "aa": aa, "asa": asa,
                             "rsa": asa / MAX_ASA.get(aa, 200.0)})
        break
    return pd.DataFrame(rows)


def rsa_for_gene(gene: str, path: str, residues_path: str) -> pd.DataFrame:
    res = pd.read_parquet(residues_path)
    upos_map = {(str(r.chain), int(r.resseq)): int(r.upos) for r in res.itertuples()}
    out = compute_rsa(path, upos_map)
    out["gene"] = gene
    out.to_parquet(PROCESSED_DIR / "contacts" / f"{gene}_rsa.parquet", index=False)
    return out
