"""Persist the CFTR 5UAK pocket analysis with contacts, classes and hashes."""
from __future__ import annotations

import json

import pandas as pd

from evochaperone.config import PROCESSED_DIR
from evochaperone.etl.uniprot import fetch_uniprot, functional_sites
from evochaperone.structures.afdb import contacts
from evochaperone.structures.pockets import gate_pockets
from evochaperone.structures.run_pockets import parse_predictions
from evochaperone.util import sha256_file

PDB = PROCESSED_DIR / "case_studies" / "CFTR_5UAK_chainA.pdb"
CSV = PROCESSED_DIR / "p2rank_runs" / "CFTR_5UAK" / f"{PDB.name}_predictions.csv"
POCKETS = PROCESSED_DIR / "pockets"
CONTACTS = PROCESSED_DIR / "contacts"


def main() -> dict:
    from Bio.PDB import PDBParser
    st = PDBParser(QUIET=True).get_structure("s", str(PDB))
    residues = []
    for res in st[0]["A"]:
        if res.id[0] != " " or "CA" not in res:
            continue
        residues.append({"chain": "A", "resseq": int(res.id[1]), "upos": int(res.id[1]),
                         "aa": "X", "ca": res["CA"].get_coord(),
                         "atoms": [a.get_coord() for a in res.get_atoms() if a.element != "H"]})
    df = contacts(residues)
    df.to_parquet(CONTACTS / "CFTR_5UAK.parquet", index=False)
    res_table = pd.read_parquet(CONTACTS / "CFTR_residues.parquet")
    res_map = {(str(r.chain), int(r.resseq)): int(r.upos) for r in res_table.itertuples()}
    plddt = {int(r.upos): float(r.plddt) for r in res_table.itertuples()}
    pk = gate_pockets(parse_predictions(CSV, res_map, plddt, df))
    up = fetch_uniprot("CFTR")
    site_pos = {p for s in functional_sites(up) for p in range(s["start"], s["end"] + 1)}
    classes, scores = [], []
    for r in pk.to_dict("records"):
        sub = df[df.i.isin(r["residues"]) & df.j.isin(site_pos)]
        d = float(sub.min_dist.min()) if not sub.empty else float("inf")
        classes.append("IV" if d <= 8 else "I")
        scores.append(r["score"])
    pk["pocket_class"] = classes
    pk["score"] = scores
    pk.to_parquet(POCKETS / "CFTR_5UAK.parquet", index=False)
    out = {"pdb": "5UAK", "resolution": 3.87, "chain": "A",
           "n_pockets": int(len(pk)), "n_claimable": int(pk.claimable.sum()),
           "classes_claimable": pk[pk.claimable].pocket_class.value_counts().to_dict(),
           "top_score": float(pk.score.max()),
           "pdb_sha256": sha256_file(PDB),
           "pockets_sha256": sha256_file(POCKETS / "CFTR_5UAK.parquet"),
           "contacts_sha256": sha256_file(CONTACTS / "CFTR_5UAK.parquet")}
    (PROCESSED_DIR / "case_studies" / "CFTR_5UAK.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
