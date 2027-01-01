"""Per-gene variant->UniProt preparation with checkpointing (no alignment)."""
from __future__ import annotations

import json


from ..config import PROCESSED_DIR
from .refseq import build_transcript_map, transcript_to_protein
from .uniprot import fetch_uniprot

PREP_DIR = PROCESSED_DIR / "proteome" / "gene_prep"
PREP_DIR.mkdir(parents=True, exist_ok=True)


def prep_gene(gene: str, variants: list[dict]) -> dict:
    out = PREP_DIR / f"{gene}.json"
    if out.exists():
        return {"gene": gene, "status": "cached"}
    try:
        up = fetch_uniprot(gene)
        seq = up["sequence"]
        tm_cache = {}
        rows = []
        for rec in variants:
            tr = rec.get("transcript")
            if not tr:
                continue
            if tr not in tm_cache:
                np_acc, _ = transcript_to_protein(up, tr)
                tm = build_transcript_map(tr, np_acc, up["accession"], seq) if np_acc else None
                tm_cache[tr] = {"valid": bool(tm and tm.valid),
                                "pos_map": tm.pos_map if tm else {}}
            tm = tm_cache[tr]
            pos = tm["pos_map"].get(rec["pos_hgvs"]) if tm["valid"] else None
            ok = bool(pos) and seq[pos - 1] == rec["wt_aa"]
            if ok:
                rows.append({"pos": int(pos), "wt": rec["wt_aa"], "mut": rec["mut_aa"],
                             "sig_class": rec["sig_class"], "stars": int(rec["stars"]),
                             "hgvs_p": rec["hgvs_p"], "transcript": tr})
        payload = {"gene": gene, "uniprot": up["accession"], "sequence": seq,
                   "variants": rows}
        out.write_text(json.dumps(payload))
        return {"gene": gene, "status": "ok", "uniprot": up["accession"],
                "n_variants": len(rows)}
    except Exception as exc:
        return {"gene": gene, "status": "failed", "error": str(exc)[:250]}


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import sys

    from .clinvar import build_catalog

    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    cat = build_catalog()
    cat = cat[(cat.sig_class == "pathogenic") & (cat.stars >= 2)].copy()
    cat["gene"] = cat.gene.fillna("").str.split(";").str[0]
    genes = sorted(cat.gene.unique())
    if n:
        genes = genes[:n]
    jobs = [(g, cat[cat.gene == g][["transcript", "pos_hgvs", "wt_aa", "mut_aa",
                                    "sig_class", "stars", "hgvs_p"]].to_dict("records"))
            for g in genes]
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(prep_gene, g, v): g for g, v in jobs}
        for f in as_completed(futs):
            r = f.result()
            done += 1
            if done % 50 == 0:
                print(done, r, flush=True)
    print("finished", done)
