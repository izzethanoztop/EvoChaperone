"""Offline bulk preparation: UniProt TSV + gene2refseq + RefSeq protein FASTA.

No per-gene network calls. Produces the same gene_prep/*.json contract.
"""
from __future__ import annotations

import gzip
import json
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from ..config import PROCESSED_DIR, RAW_DIR, ensure_dir
from .clinvar import build_catalog
from .refseq import build_transcript_map

RAW = RAW_DIR
PREP_DIR = ensure_dir(PROCESSED_DIR / "proteome" / "gene_prep")
NP_PKL = RAW / "refseq_np_sequences.pkl"
G2R = RAW / "gene2refseq_human.tsv"


def load_uniprot() -> dict[str, tuple[str, str]]:
    df = pd.read_csv(RAW / "uniprot_human_reviewed.tsv", sep="\t", dtype=str)
    out: dict[str, tuple[str, str]] = {}
    for r in df.itertuples(index=False):
        acc, primary, names, seq = r[0], r[1], r[2], r[4]
        if not isinstance(seq, str):
            continue
        syms = set()
        if isinstance(primary, str):
            syms.add(primary)
        if isinstance(names, str):
            syms.update(names.split())
        for s in syms:
            out.setdefault(s, (acc, seq))
    return out


def load_gene2refseq() -> dict[str, str]:
    out = {}
    with open(G2R, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6:
                continue
            rna, prot = p[3], p[5]
            if rna.startswith("NM_") and prot.startswith("NP_"):
                out.setdefault(rna.split(".")[0], prot)
    return out


def load_refseq_proteins() -> dict[str, str]:
    if NP_PKL.exists():
        return pickle.loads(NP_PKL.read_bytes())
    out = {}
    for f in sorted((RAW / "refseq").glob("human.*.protein.faa.gz")):
        with gzip.open(f, "rt", errors="replace") as fh:
            acc = None
            for line in fh:
                if line.startswith(">"):
                    acc = line[1:].split()[0]
                    out[acc] = ""
                elif acc:
                    out[acc] += line.strip()
    NP_PKL.write_bytes(pickle.dumps(out))
    return out


_G = {}


def _init(np_seqs: dict, up_map: dict, g2r: dict):
    _G["np"] = np_seqs
    _G["up"] = up_map
    _G["g2r"] = g2r


def _prep_one(job):
    gene, tx_variants = job
    if (PREP_DIR / f"{gene}.json").exists():
        return {"gene": gene, "status": "cached"}
    up = _G["up"].get(gene)
    if not up:
        return {"gene": gene, "status": "no_uniprot"}
    acc, seq = up
    rows = []
    for tr, variants in tx_variants.items():
        np_acc = _G["g2r"].get(tr.split(".")[0])
        ref = _G["np"].get(np_acc) if np_acc else None
        if not ref:
            continue
        tm = build_transcript_map(tr, np_acc, acc, seq, ref_seq=ref,
                                  min_identity=0.85, min_coverage=0.70)
        if not tm.valid:
            continue
        for v in variants:
            pos = tm.pos_map.get(v["pos_hgvs"])
            if pos and seq[pos - 1] == v["wt_aa"]:
                rows.append({"pos": int(pos), "wt": v["wt_aa"], "mut": v["mut_aa"],
                             "sig_class": v["sig_class"], "stars": int(v["stars"]),
                             "hgvs_p": v["hgvs_p"], "transcript": tr})
    (PREP_DIR / f"{gene}.json").write_text(json.dumps(
        {"gene": gene, "uniprot": acc, "sequence": seq, "variants": rows}))
    return {"gene": gene, "status": "ok", "n": len(rows), "uniprot": acc}


def main(workers: int = 8) -> dict:
    up = load_uniprot()
    g2r = load_gene2refseq()
    np_seqs = load_refseq_proteins()
    print(f"uniprot genes {len(up)}, NM->NP {len(g2r)}, NP seqs {len(np_seqs)}", flush=True)

    cat = build_catalog()
    cat = cat[(cat.sig_class == "pathogenic") & (cat.stars >= 2)].copy()
    cat["gene"] = cat.gene.fillna("").str.split(";").str[0]
    jobs = []
    for g, sub in cat.groupby("gene"):
        tx_variants = {}
        for tr, tsub in sub.groupby("transcript"):
            if isinstance(tr, str):
                tx_variants[tr] = tsub[["pos_hgvs", "wt_aa", "mut_aa", "sig_class",
                                        "stars", "hgvs_p"]].to_dict("records")
        jobs.append((g, tx_variants))
    print(f"jobs {len(jobs)}", flush=True)

    done = 0
    results = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                             initargs=(np_seqs, up, g2r)) as ex:
        futs = {ex.submit(_prep_one, j): j[0] for j in jobs}
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            done += 1
            if done % 100 == 0:
                ok = sum(1 for x in results if x.get("status") == "ok")
                print(f"{done}/{len(jobs)} ok={ok}", flush=True)
    summary = pd.Series([r.get("status") for r in results]).value_counts().to_dict()
    print(summary)
    return {"jobs": len(jobs), **summary}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
