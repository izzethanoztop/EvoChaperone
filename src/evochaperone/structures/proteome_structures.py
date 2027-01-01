"""Tier-A structural layer: AFDB download, mapping, contacts and P2Rank pockets.

Runs over the Phase 1 gene set in a deterministic order (largest variant count
first), with per-gene checkpoints. P2Rank runs in parallel; contacts are stored
for downstream distance work.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from ..config import PROCESSED_DIR
from ..etl.proteome import CPD_DIR
from ..util import utc_now, write_manifest
from .afdb import CONTACT_DIR, download_afdb, map_to_uniprot, parse_structure
from .pockets import POCKET_DIR, run_p2rank
from .run_pockets import annotate

STRUCT_DIR = PROCESSED_DIR / "proteome" / "structures"
STRUCT_DIR.mkdir(parents=True, exist_ok=True)


def _one(gene: str, acc: str, seq: str = "") -> dict:
    from ..etl.uniprot import fetch_uniprot
    out = STRUCT_DIR / f"{gene}.json"
    if out.exists():
        return json.loads(out.read_text())
    try:
        seq = fetch_uniprot(gene)["sequence"]
        path, meta = download_afdb(acc)
        residues, _ = parse_structure(path)
        residues, ident, delta = map_to_uniprot(residues, seq)
        if ident < 0.995:
            raise RuntimeError(f"identity {ident:.4f} < 0.995")
        from .afdb import contacts
        df = contacts(residues)
        df["gene"] = gene
        df.to_parquet(CONTACT_DIR / f"{gene}.parquet", index=False)
        pd.DataFrame([{k: v for k, v in r.items() if k != "atoms"} for r in residues]) \
            .to_parquet(CONTACT_DIR / f"{gene}_residues.parquet", index=False)
        p2dir = PROCESSED_DIR / "p2rank_runs" / f"{gene}_afdb"
        csv = p2dir / f"{path.name}_predictions.csv"
        if not csv.exists():
            csv = run_p2rank(path, p2dir, threads=1)
        pk = annotate(gene, "afdb", csv)
        pk.to_parquet(POCKET_DIR / f"{gene}_afdb.parquet", index=False)
        rec = {"gene": gene, "status": "ok", "uniprot": acc,
               "plddt_mean": float(sum(r["plddt"] for r in residues) / max(len(residues), 1)),
               "n_pockets": int(len(pk)),
               "n_claimable": int(pk.claimable.sum()) if not pk.empty else 0,
               "classes": pk.pocket_class.value_counts().to_dict() if not pk.empty else {},
               "identity": ident, "length_delta": delta,
               "pdb_sha256": None}
    except Exception as exc:
        rec = {"gene": gene, "status": "failed", "error": str(exc)[:250]}
    out.write_text(json.dumps(rec))
    return rec


def run(limit: int | None = None, workers: int = 5) -> dict:
    genes = []
    for f in CPD_DIR.glob("*.json"):
        d = json.loads(f.read_text())
        if d.get("n_mapped", 0) > 0 and d.get("n_orthologs", 0) > 0:
            genes.append((d["gene"], d.get("uniprot"), d.get("length"),
                          d.get("n_mapped", 0)))
    genes.sort(key=lambda x: (-x[3], x[0]))
    if limit:
        genes = genes[:limit]
    summary = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, g, acc): g for g, acc, _, _ in genes if acc}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            summary[r["gene"]] = r
            if i % 25 == 0:
                print(f"{i}/{len(futs)} {r['gene']} {r['status']}", flush=True)
    write_manifest("proteome_structures", {"results": summary, "generated": utc_now()})
    ok = [v for v in summary.values() if v["status"] == "ok"]
    return {"n": len(genes), "n_ok": len(ok),
            "n_pockets": sum(v.get("n_pockets", 0) for v in ok)}


if __name__ == "__main__":
    import sys
    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv) > 1 else None), indent=1))
