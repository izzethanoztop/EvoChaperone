"""Phase 1 proteome-scale CPD layer (tiered atlas).

Tier A (this module): every ClinVar gene with >= 2-star P/LP missense variants.
For each gene: UniProt canonical sequence, RefSeq->UniProt mapping, one-to-one
ortholog alignment, CPD detection. Checkpointed per gene; resumable.
"""
from __future__ import annotations

import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from ..config import PROCESSED_DIR
from ..util import utc_now, write_manifest
from .clinvar import build_catalog
from .orthologs import build_alignment
from .refseq import build_transcript_map, transcript_to_protein
from .uniprot import fetch_uniprot

OUT = PROCESSED_DIR / "proteome"
OUT.mkdir(parents=True, exist_ok=True)
CPD_DIR = OUT / "cpd"
CPD_DIR.mkdir(parents=True, exist_ok=True)
MAP_DIR = OUT / "variants"
MAP_DIR.mkdir(parents=True, exist_ok=True)


def _asr_gains(tips: dict[str, bool]) -> int:
    from ..epistasis.tree import sankoff_binary
    return sankoff_binary.__wrapped__(tips) if hasattr(sankoff_binary, "__wrapped__") else 0


def process_gene(job: tuple[str, list[dict]]) -> dict:
    gene, variants = job
    out_cpd = CPD_DIR / f"{gene}.json"
    if out_cpd.exists():
        return {"gene": gene, "status": "cached"}
    try:
        from .cpd_light import lightweight_cpd
        up = fetch_uniprot(gene)
        seq = up["sequence"]
        # transcript maps
        tm_cache: dict[str, dict] = {}
        mapped = []
        for rec in variants:
            tr = rec.get("transcript")
            if not tr:
                continue
            if tr not in tm_cache:
                np_acc, _ = transcript_to_protein(up, tr)
                tm = (build_transcript_map(tr, np_acc, up["accession"], seq)
                      if np_acc else None)
                tm_cache[tr] = ({"valid": bool(tm and tm.valid),
                                 "identity": getattr(tm, "identity", None),
                                 "pos_map": tm.pos_map if tm else {}})
            tm = tm_cache[tr]
            pos_u = tm["pos_map"].get(rec["pos_hgvs"]) if tm["valid"] else None
            ok = bool(pos_u) and seq[pos_u - 1] == rec["wt_aa"]
            mapped.append({**rec, "pos_uniprot": pos_u, "aa_match": ok})
        df = pd.DataFrame(mapped)
        df.to_parquet(MAP_DIR / f"{gene}.parquet", index=False)
        good = df[df.aa_match]
        if good.empty:
            out_cpd.write_text(json.dumps({"gene": gene, "cpds": [], "n_variants": 0}))
            return {"gene": gene, "status": "ok", "n_variants": len(df), "n_cpd": 0,
                    "n_orthologs": 0}
        aln = build_alignment(gene, seq, with_tree=False)
        cpd = lightweight_cpd(gene, aln, good)
        payload = {"gene": gene, "uniprot": up["accession"], "length": len(seq),
                   "n_variants": int(len(df)), "n_mapped": int(len(good)),
                   "n_orthologs": len(aln.species),
                   "cpds": cpd}
        out_cpd.write_text(json.dumps(payload))
        return {"gene": gene, "status": "ok", "uniprot": up["accession"],
                "n_variants": int(len(df)), "n_mapped": int(len(good)),
                "n_orthologs": len(aln.species),
                "n_cpd": int(sum(1 for r in cpd if r["n_carriers"] >= 1)),
                "n_cpd_ge2": int(sum(1 for r in cpd if r["n_carriers"] >= 2))}
    except Exception as exc:
        return {"gene": gene, "status": "failed",
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "trace": traceback.format_exc()[-500:]}


def run(max_genes: int | None = None, workers: int = 6, force: bool = False) -> dict:
    cat = build_catalog()
    cat = cat[(cat.sig_class == "pathogenic") & (cat.stars >= 2)].copy()
    cat["gene_clean"] = cat.gene.fillna("").str.split(";").str[0]
    cat = cat[cat.gene_clean.str.match(r"^[A-Za-z0-9\-]+$")]
    genes = sorted(cat.gene_clean.dropna().unique().tolist())
    if max_genes:
        genes = genes[:max_genes]
    jobs = []
    for g in genes:
        sub = cat[cat.gene_clean == g][["transcript", "pos_hgvs", "wt_aa", "mut_aa",
                                        "sig_class", "stars", "hgvs_p", "variation_id"]]
        jobs.append((g, sub.to_dict("records")))
    # highest-evidence genes first (deterministic, biology-independent ordering)
    jobs.sort(key=lambda j: (-len(j[1]), j[0]))
    summary = {}
    t0 = utc_now()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_gene, j): j[0] for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            summary[r["gene"]] = r
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} done; last={r['gene']} {r['status']}", flush=True)
    write_manifest("proteome_cpd", {"started": t0, "finished": utc_now(),
                                    "n_genes": len(genes), "results": summary})
    ok = [v for v in summary.values() if v["status"] in ("ok", "cached")]
    return {"n_genes": len(genes), "n_ok": len(ok),
            "n_failed": sum(1 for v in summary.values() if v["status"] == "failed"),
            "n_cpd": sum(v.get("n_cpd", 0) for v in ok)}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    print(json.dumps(run(n, w), indent=1))
