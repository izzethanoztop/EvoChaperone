"""TP53 WT vs Y220C pocket comparison on experimental structures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBIO, Select

from evochaperone.config import PROCESSED_DIR, ensure_dir
from evochaperone.etl.uniprot import fetch_uniprot
from evochaperone.structures.pockets import run_p2rank
from evochaperone.structures.rcsb import download_assembly, map_chain, parse_chains
from evochaperone.structures.run_pockets import parse_predictions

OUT = ensure_dir(PROCESSED_DIR / "case_studies")


class ChainSelect(Select):
    def __init__(self, chain):
        self.chain = chain

    def accept_chain(self, chain):
        return chain.id == self.chain


def extract_chain(cif: Path, chain: str, out_pdb: Path) -> Path:
    st = MMCIFParser(QUIET=True).get_structure("s", str(cif))
    for ch in st.get_chains():
        if ch.id == chain:
            ch.id = "A"          # PDB format allows 1-character chain IDs only
    io = PDBIO()
    io.set_structure(st)
    io.save(str(out_pdb), ChainSelect("A"))
    return out_pdb


def analyze(pdb_id: str, chain: str, label: str, uniprot_seq: str):
    cif = download_assembly(pdb_id, 1)
    pdb = extract_chain(cif, chain, OUT / f"TP53_{label}_{pdb_id}.pdb")
    chains, _ = parse_chains(pdb)
    mapped, ident = map_chain(chains["A"], uniprot_seq)
    res = mapped
    res_map = {("A", int(r["resseq"])): int(r["upos"]) for r in res}
    pred_dir = OUT / f"p2rank_{pdb_id}"
    csv = pred_dir / f"{pdb.name}_predictions.csv"
    if not csv.exists():
        csv = run_p2rank(pdb, pred_dir)
    contacts = pd.read_parquet(PROCESSED_DIR / "contacts" / "TP53_core_contacts.parquet") \
        if (PROCESSED_DIR / "contacts" / "TP53_core_contacts.parquet").exists() else pd.DataFrame(
            columns=["i", "j", "min_dist"])
    pk = parse_predictions(csv, res_map, {p: 100.0 for p in res_map.values()}, contacts)
    pk["pdb_id"] = pdb_id
    pk["label"] = label
    pk.to_parquet(OUT / f"TP53_{label}_pockets.parquet", index=False)
    # local packing around residue 220 (heavy atoms within 8 A, SASA)
    from .cavity import local_packing
    pack = local_packing(str(pdb), 220, "A")
    modeled = None
    if label == "wt":
        modeled = local_packing(str(pdb), 220, "A", mutate_to="C")
    nearest_center = None
    if not pk.empty:
        centers = pk[["center_x", "center_y", "center_z"]].to_numpy(float)
        # residue CA from the mapped table
        ca = np.array([r["ca"] for r in res if r["upos"] == 220][0])
        d = np.linalg.norm(centers - ca[None, :], axis=1)
        nearest_center = float(d.min())
    near = pk[pk.residues.apply(lambda xs: 220 in xs)] if not pk.empty else pk
    return {"pdb_id": pdb_id, "label": label, "n_pockets": int(len(pk)),
            "top_score": float(pk.score.max()) if not pk.empty else None,
            "local_packing_220": pack,
            "modeled_y220c": modeled,
            "nearest_pocket_center_to_220_A": nearest_center,
            "pockets_containing_220": near[["rank", "score", "probability", "sas_points",
                                            "surf_atoms", "n_residues"]].to_dict("records")}


if __name__ == "__main__":
    up = fetch_uniprot("TP53")
    out = [analyze("1TUP", "A", "wt", up["sequence"]),
           analyze("37ZA", "AAA", "y220c", up["sequence"])]
    (OUT / "TP53_case.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps(out, indent=2, default=str))
