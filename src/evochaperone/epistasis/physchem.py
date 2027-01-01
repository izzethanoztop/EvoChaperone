"""Physicochemical property deltas for compensatory substitutions.

Scales (fixed, published):
- Volume: Zamyatnin (1972) residue volumes, A^3.
- Hydrophobicity: Kyte & Doolittle (1982).
- Charge at pH 7.4, aromaticity, H-bond donors/acceptors: standard amino-acid
  chemistry, encoded explicitly below.
"""
from __future__ import annotations

VOLUME = {  # Zamyatnin 1972
    "A": 88.6, "R": 173.4, "N": 114.1, "D": 111.1, "C": 108.5, "Q": 143.8,
    "E": 138.4, "G": 60.1, "H": 153.2, "I": 166.7, "L": 166.7, "K": 168.6,
    "M": 162.9, "F": 189.9, "P": 112.7, "S": 89.0, "T": 116.1, "W": 227.8,
    "Y": 193.6, "V": 140.0,
}
HYDRO = {  # Kyte & Doolittle
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
CHARGE = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 0.1}
AROMATIC = set("FWY")
DONORS = {"R": 5, "N": 2, "Q": 2, "H": 2, "K": 1, "S": 1, "T": 1, "W": 1, "Y": 1}
ACCEPTORS = {"D": 4, "E": 4, "N": 2, "Q": 2, "H": 1, "S": 2, "T": 2, "Y": 2, "C": 1}


def delta(wt: str, mut: str) -> dict[str, float]:
    return {
        "d_volume": VOLUME.get(mut, 0) - VOLUME.get(wt, 0),
        "d_hydrophobicity": HYDRO.get(mut, 0) - HYDRO.get(wt, 0),
        "d_charge": CHARGE.get(mut, 0) - CHARGE.get(wt, 0),
        "d_aromatic": int(mut in AROMATIC) - int(wt in AROMATIC),
        "d_donors": DONORS.get(mut, 0) - DONORS.get(wt, 0),
        "d_acceptors": ACCEPTORS.get(mut, 0) - ACCEPTORS.get(wt, 0),
    }


def classify(wt: str, mut: str) -> str:
    d = delta(wt, mut)
    if d["d_volume"] >= 40:
        return "cavity_filling"
    if d["d_volume"] <= -40:
        return "cavity_creating"
    if abs(d["d_charge"]) >= 1:
        return "charge_compensation"
    if abs(d["d_hydrophobicity"]) >= 2:
        return "hydrophobicity_compensation"
    return "neutral"
