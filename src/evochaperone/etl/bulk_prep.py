"""Bulk gene preparation: parallel UniProt + batched NCBI efetch.

Replaces one-request-per-gene RefSeq fetching (the ~5 genes/min bottleneck) with
batched protein FASTA downloads (100 IDs per request).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


from ..config import PROCESSED_DIR
from .clinvar import build_catalog
from .refseq import build_transcript_map, transcript_to_protein
from .uniprot import fetch_uniprot

PREP_DIR = PROCESSED_DIR / "proteome" / "gene_prep"
PREP_DIR.mkdir(parents=True, exist_ok=True)


def fetch_fasta_batch(ids: list[str]) -> dict[str, str]:
    import requests
    out: dict[str, str] = {}
    for start in range(0, len(ids), 100):
        chunk = ids[start:start + 100]
        url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
               f"db=protein&id={','.join(chunk)}&rettype=fasta&retmode=text")
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=120)
                if r.status_code == 200:
                    cur = None
                    for line in r.text.splitlines():
                        if line.startswith(">"):
                            acc = line[1:].split()[0]
                            cur = acc
                            out[acc] = ""
                        elif cur:
                            out[cur] += line.strip()
                    break
                time.sleep(3 * (attempt + 1))
            except Exception:
                time.sleep(3 * (attempt + 1))
        time.sleep(0.4)
    return out


def main(workers: int = 6) -> dict:
    cat = build_catalog()
    cat = cat[(cat.sig_class == "pathogenic") & (cat.stars >= 2)].copy()
    cat["gene"] = cat.gene.fillna("").str.split(";").str[0]
    genes = sorted(cat.gene.unique())
    todo = [g for g in genes if not (PREP_DIR / f"{g}.json").exists()]
    print(f"{len(genes)} genes, {len(todo)} to prepare", flush=True)

    ups: dict[str, dict] = {}
    def _up(g):
        try:
            return g, fetch_uniprot(g)
        except Exception:
            return g, None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(_up, g) for g in todo]):
            g, up = f.result()
            if up:
                ups[g] = up
    print(f"uniprot fetched: {len(ups)}", flush=True)

    np_ids = set()
    per_gene_tx: dict[str, list[str]] = {}
    for g, up in ups.items():
        trs = sorted(set(cat[cat.gene == g].transcript.dropna()))
        per_gene_tx[g] = trs
        for tr in trs:
            np_acc, _ = transcript_to_protein(up, tr)
            if np_acc:
                np_ids.add(np_acc)
    seqs = fetch_fasta_batch(sorted(np_ids))
    print(f"refseq sequences fetched: {len(seqs)} / {len(np_ids)}", flush=True)

    done = failed = 0
    for g, up in ups.items():
        try:
            rows = []
            for tr in per_gene_tx[g]:
                np_acc, _ = transcript_to_protein(up, tr)
                ref = seqs.get(np_acc) if np_acc else None
                if not ref:
                    continue
                tm = build_transcript_map(tr, np_acc, up["accession"], up["sequence"],
                                          ref_seq=ref)
                if not tm.valid:
                    continue
                sub = cat[(cat.gene == g) & (cat.transcript == tr)]
                for v in sub.to_dict("records"):
                    pos = tm.pos_map.get(v["pos_hgvs"])
                    if pos and up["sequence"][pos - 1] == v["wt_aa"]:
                        rows.append({"pos": int(pos), "wt": v["wt_aa"], "mut": v["mut_aa"],
                                     "sig_class": v["sig_class"], "stars": int(v["stars"]),
                                     "hgvs_p": v["hgvs_p"], "transcript": tr})
            (PREP_DIR / f"{g}.json").write_text(json.dumps({
                "gene": g, "uniprot": up["accession"], "sequence": up["sequence"],
                "variants": rows}))
            done += 1
        except Exception as exc:
            failed += 1
            (PREP_DIR / f"{g}.json").write_text(json.dumps({"gene": g, "error": str(exc)[:250]}))
    print(f"prepared {done}, failed {failed}", flush=True)
    return {"genes": len(genes), "todo": len(todo), "prepared": done, "failed": failed}


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
