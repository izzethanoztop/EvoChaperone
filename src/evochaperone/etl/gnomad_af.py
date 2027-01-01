"""gnomAD v4 allele-frequency annotation for ClinVar CPDs (GraphQL, batched)."""
from __future__ import annotations

import gzip
import time

import pandas as pd
import requests

from ..config import PROCESSED_DIR, ensure_dir
from .clinvar import RAW_DIR

API = "https://gnomad.broadinstitute.org/api"
OUT = ensure_dir(PROCESSED_DIR / "gnomad")


def clinvar_snv_ids(wanted: set[str] | None = None) -> dict[str, dict]:
    """VariationID -> genomic SNV fields from variant_summary (GRCh38)."""
    out = {}
    with gzip.open(RAW_DIR / "clinvar" / "variant_summary.txt.gz", "rt",
                   encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        idx = {c: i for i, c in enumerate(header)}
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) <= idx["AlternateAlleleVCF"]:
                continue
            if p[idx["Assembly"]] != "GRCh38" or p[idx["Type"]] != "single nucleotide variant":
                continue
            ref, alt = p[idx["ReferenceAlleleVCF"]], p[idx["AlternateAlleleVCF"]]
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                continue
            vid = p[idx["VariationID"]]
            if wanted is not None and vid not in wanted:
                continue
            out[vid] = {"chrom": p[idx["Chromosome"]], "pos": int(p[idx["Start"]]),
                        "ref": ref, "alt": alt}
    return out


def query_batch(items: list[tuple[str, str]]) -> dict:
    parts = []
    for i, (label, vid) in enumerate(items):
        parts.append(f'v{i}: variant(dataset: gnomad_r4, variantId:"{vid}"){{ variantId exome{{af}} genome{{af}} }}')
    q = "query {" + " ".join(parts) + "}"
    for attempt in range(4):
        try:
            r = requests.post(API, json={"query": q}, timeout=90)
            if r.status_code == 200:
                payload = r.json()
                if "data" in payload and payload["data"]:
                    return payload["data"]
            time.sleep(2 * (attempt + 1))
        except Exception:
            time.sleep(2 * (attempt + 1))
    return {}


def run(variation_ids: list[str] | None = None, batch: int = 10) -> pd.DataFrame:
    meta = clinvar_snv_ids(set(variation_ids) if variation_ids else None)
    vids = sorted(meta)
    rows = []
    for start in range(0, len(vids), batch):
        chunk = vids[start:start + batch]
        items = [(f"v{i}", f"{meta[v]['chrom']}-{meta[v]['pos']}-{meta[v]['ref']}-{meta[v]['alt']}")
                 for i, v in enumerate(chunk)]
        data = query_batch(items)
        for i, v in enumerate(chunk):
            d = data.get(f"v{i}") or {}
            ex = (d.get("exome") or {}).get("af")
            ge = (d.get("genome") or {}).get("af")
            af = max([x for x in (ex, ge) if x is not None], default=None)
            rows.append({"variation_id": v, **meta[v], "af_exome": ex, "af_genome": ge,
                         "af_max": af, "found": d.get("variantId") is not None})
        if start % (batch * 5) == 0:
            print(f"{start}/{len(vids)}", flush=True)
        time.sleep(0.5)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "gnomad_cpd_af.parquet", index=False)
    return df


if __name__ == "__main__":
    print(run().head())
