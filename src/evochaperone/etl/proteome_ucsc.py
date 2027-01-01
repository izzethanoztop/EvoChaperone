"""Proteome-scale CPD layer from UCSC 100-way exonAA alignments.

Streams the 496 MB knownCanonical.exonAA.fa.gz once, processing only the 2,261
ClinVar gene transcripts. Per-gene checkpoints make the run resumable.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..config import PROCESSED_DIR, RAW_DIR, ensure_dir
from ..epistasis.tree import prune_to_keys, sankoff_binary
from ..util import utc_now, write_manifest
from .gene_prep import PREP_DIR
from .ucsc import EXONAA, build_matrix, concat_exons, iter_transcripts, load_tree

OUT = ensure_dir(PROCESSED_DIR / "proteome_ucsc")
CPD_DIR = ensure_dir(OUT / "cpd")
GENE_MAP = OUT / "gene_to_enst.json"


def build_gene_map() -> dict[str, list[str]]:
    """gene -> ordered candidate ENSTs (MANE Select first, then knownCanonical).

    Only transcripts present in the UCSC exonAA file are kept when possible;
    the available-ID set is extracted once from the file headers.
    """
    if GENE_MAP.exists():
        return json.loads(GENE_MAP.read_text())
    align_dir = RAW_DIR / "alignments"
    h = pd.read_csv(align_dir / "hgnc_complete_set.txt",
                    sep="\t", dtype=str, low_memory=False)
    kc = pd.read_csv(align_dir / "knownCanonical.txt.gz",
                     sep="\t", header=None, dtype=str)
    kc["ensg"] = kc[5].str.split(".").str[0]
    kc["enst"] = kc[4]
    h["ensg"] = h.ensembl_gene_id.str.split(".").str[0]
    h["mane"] = h.mane_select.fillna("").str.split("|").str[0]
    avail_path = align_dir / "available_enst.txt"
    avail = set()
    if avail_path.exists():
        avail = {x.split(".")[0].strip() for x in avail_path.read_text().splitlines()}
    j = h[["symbol", "ensg", "mane"]].dropna().drop_duplicates("symbol").merge(
        kc[["ensg", "enst"]].drop_duplicates(["ensg", "enst"]), on="ensg", how="left")
    out: dict[str, list[str]] = {}
    for r in j.itertuples():
        cands = [x for x in (r.mane, r.enst) if isinstance(x, str) and x]
        if avail:
            cands = [x for x in cands if x.split(".")[0] in avail] or cands
        if cands:
            out[r.symbol] = list(dict.fromkeys(cands))
    GENE_MAP.write_text(json.dumps(out))
    return out


def process_transcript(gene: str, human_ens: str, species: dict[str, dict],
                       tree: dict) -> dict | None:
    prep_path = PREP_DIR / f"{gene}.json"
    if not prep_path.exists():
        return None
    prep = json.loads(prep_path.read_text())
    sp_seqs = {sp: concat_exons(ex) for sp, ex in species.items()}
    cols, meta = build_matrix(human_ens, sp_seqs, prep["sequence"])
    try:
        pruned = prune_to_keys(tree, set(meta))
    except Exception:
        return None
    sp_list = list(meta)
    if not sp_list:
        return None
    mat = np.full((len(cols), len(sp_list)), "-", dtype="<U1")
    for r, c in enumerate(cols):
        for k, sp in enumerate(sp_list):
            mat[r, k] = c["res"].get(sp, "-")
    human = {c["pos"]: c["human"] for c in cols}
    cpds = []
    seen = set()
    for v in prep["variants"]:
        pos = int(v["pos"])
        if pos < 1 or pos > len(cols) or human[pos] != v["wt"]:
            continue
        key = (pos, v["mut"])
        if key in seen:
            continue
        seen.add(key)
        arr = mat[pos - 1]
        valid = arr != "-"
        carriers = valid & (arr == v["mut"])
        if valid.sum() == 0:
            continue
        tips = {sp: bool(carriers[k]) for k, sp in enumerate(sp_list) if valid[k]}
        asr = sankoff_binary(pruned, tips)
        cpds.append({
            "pos": pos, "wt_aa": v["wt"], "mut_aa": v["mut"],
            "sig_class": v["sig_class"], "stars": v["stars"], "hgvs_p": v["hgvs_p"],
            "n_species": int(valid.sum()), "n_carriers": int(carriers.sum()),
            "carrier_frac": float(carriers.sum()) / int(valid.sum()),
            "n_gains": int(asr["gains"]), "n_losses": int(asr["losses"]),
            "root_has_mut": bool(asr["states"][id(pruned)]),
            "carriers": ";".join([sp for k, sp in enumerate(sp_list) if carriers[k]][:12]),
        })
    return {"gene": gene, "uniprot": prep["uniprot"], "length": len(prep["sequence"]),
            "n_species": len(sp_list), "n_variants": len(prep["variants"]),
            "cpds": cpds}


def run(limit: int | None = None) -> dict:
    gmap = build_gene_map()
    from .clinvar import build_catalog
    cat = build_catalog()
    cat = cat[(cat.sig_class == "pathogenic") & (cat.stars >= 2)].copy()
    cat["gene"] = cat.gene.fillna("").str.split(";").str[0]
    genes = [g for g in sorted(cat.gene.unique()) if g in gmap]
    if limit:
        genes = genes[:limit]
    targets = {t.split(".")[0] for g in genes for t in gmap[g]}
    tree = load_tree()
    enst_to_gene = {t.split(".")[0]: g for g in genes for t in gmap[g]}
    done = 0
    for tx, species in iter_transcripts(EXONAA, targets):
        gene = enst_to_gene.get(tx)
        if not gene:
            continue
        out = CPD_DIR / f"{gene}.json"
        if out.exists():
            done += 1
            continue
        try:
            human = concat_exons(species.get("hg38", {}))
            rec = process_transcript(gene, human, species, tree)
            if rec:
                out.write_text(json.dumps(rec))
        except Exception as exc:
            out.write_text(json.dumps({"gene": gene, "error": str(exc)[:250]}))
        done += 1
        if done % 50 == 0:
            print(f"{done}/{len(genes)} {gene}", flush=True)
    write_manifest("proteome_ucsc_cpd", {"genes": len(genes), "processed": done,
                                         "generated": utc_now()})
    return {"genes": len(genes), "processed": done}


if __name__ == "__main__":
    import sys
    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv) > 1 else None), indent=1))
