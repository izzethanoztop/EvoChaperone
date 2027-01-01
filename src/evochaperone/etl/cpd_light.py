"""Lightweight CPD detection from an in-memory ortholog alignment (no pair search)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..epistasis.tree import sankoff_binary
from .orthologs import OrthologAlignment


def lightweight_cpd(gene: str, aln: OrthologAlignment, variants: pd.DataFrame) -> list[dict]:
    species = list(aln.species)
    if not species:
        return []
    n = len(species)
    # matrix: human positions x species
    mat = np.full((len(aln.columns), n), "-", dtype="<U1")
    for r, col in enumerate(aln.columns):
        for k, sp in enumerate(species):
            mat[r, k] = col["res"].get(sp, "-")
    pos_index = {col["pos"]: r for r, col in enumerate(aln.columns)}
    human = {col["pos"]: col["human"] for col in aln.columns}
    out = []
    seen = set()
    for v in variants.to_dict("records"):
        pos = v.get("pos_uniprot")
        if pos is None or pd.isna(pos) or int(pos) not in pos_index:
            continue
        pos = int(pos)
        vkey = (pos, v["wt_aa"], v["mut_aa"])
        if vkey in seen:
            continue
        seen.add(vkey)
        arr = mat[pos_index[pos]]
        if human[pos] != v["wt_aa"]:
            continue
        valid = arr != "-"
        carriers = valid & (arr == v["mut_aa"])
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        tips = {sp: bool(carriers[k]) for k, sp in enumerate(species) if valid[k]}
        if aln.tree:
            asr = sankoff_binary(aln.tree, tips)
            root = bool(asr["states"][id(aln.tree)]) if asr["states"] else False
            n_gains, n_losses = int(asr["gains"]), int(asr["losses"])
        else:
            root, n_gains, n_losses = None, None, None
        carrier_species = [species[k] for k in np.where(carriers)[0]]
        out.append({
            "pos": pos, "wt_aa": v["wt_aa"], "mut_aa": v["mut_aa"],
            "sig_class": v["sig_class"], "stars": int(v["stars"]),
            "hgvs_p": v["hgvs_p"], "transcript": v.get("transcript"),
            "n_species": n_valid, "n_carriers": int(carriers.sum()),
            "carrier_frac": float(carriers.sum()) / n_valid,
            "n_gains": n_gains, "n_losses": n_losses,
            "root_has_mut": root,
            "carriers": ";".join(carrier_species[:10]),
        })
    return out
