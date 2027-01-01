"""ClinVar variant catalog: parse, filter, classify, and checkpoint.

Source: https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz
(accessed 2026-11-29; the legacy /txt/ path now returns 404 -- recorded deviation).
"""
from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from ..config import (BENIGN_TERMS, PATHOGENIC_TERMS, PILOT_GENES,
                      PROCESSED_DIR, RAW_DIR, REVIEW_STARS)
from ..util import sha256_file, utc_now, write_manifest

CLINVAR_GZ = RAW_DIR / "clinvar" / "variant_summary.txt.gz"
OUT_ALL = PROCESSED_DIR / "clinvar_missense.parquet"

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q",
    "Glu": "E", "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K",
    "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W",
    "Tyr": "Y", "Val": "V", "Ter": "*", "Sec": "U", "Pyl": "O",
}

MISSENSE_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})\)")
TRANSCRIPT_RE = re.compile(r"^([NX][MR]_\d+(?:\.\d+)?)")
SUB_RE = re.compile(r"^[ACGT]>[ACGT]$")

USECOLS = ["#AlleleID", "Type", "Name", "GeneSymbol", "ClinicalSignificance",
           "RS# (dbSNP)", "PhenotypeList", "OriginSimple", "Assembly",
           "Chromosome", "Start", "ReferenceAlleleVCF", "AlternateAlleleVCF",
           "ReviewStatus", "VariationID", "LastEvaluated"]


def classify_significance(value: str) -> str:
    low = (value or "").lower()
    if "conflicting" in low:
        return "conflicting"
    core = {t.strip() for t in re.split(r"[;,]", low)}
    if any(t in PATHOGENIC_TERMS for t in core):
        return "pathogenic"
    if any(t in BENIGN_TERMS for t in core):
        return "benign"
    if "pathogenic" in low and "benign" not in low:
        return "pathogenic"
    if "benign" in low and "pathogenic" not in low:
        return "benign"
    return "other"


def parse_row(row: dict) -> dict | None:
    name = row.get("Name") or ""
    m = MISSENSE_RE.search(name)
    if not m:
        return None
    ref3, pos, alt3 = m.groups()
    if ref3 not in AA3 or alt3 not in AA3:
        return None
    ref, alt = AA3[ref3], AA3[alt3]
    if ref == alt or alt == "*" or ref == "*":
        return None
    tm = TRANSCRIPT_RE.match(name)
    sig = classify_significance(row.get("ClinicalSignificance", ""))
    if sig not in ("pathogenic", "benign"):
        return None
    review = row.get("ReviewStatus", "") or ""
    stars = REVIEW_STARS.get(review, 0)
    if stars < 1:
        return None
    return {
        "gene": row.get("GeneSymbol"),
        "transcript": tm.group(1) if tm else None,
        "hgvs_p": m.group(0)[3:-1],
        "wt_aa": ref,
        "pos_hgvs": int(pos),
        "mut_aa": alt,
        "sig_class": sig,
        "stars": stars,
        "review_status": review,
        "phenotype": (row.get("PhenotypeList") or "")[:300],
        "variation_id": row.get("VariationID"),
        "allele_id": row.get("#AlleleID") or row.get("AlleleID"),
        "chromosome": row.get("Chromosome"),
        "start": row.get("Start"),
        "ref_vcf": row.get("ReferenceAlleleVCF"),
        "alt_vcf": row.get("AlternateAlleleVCF"),
        "last_evaluated": row.get("LastEvaluated"),
        "assembly": row.get("Assembly"),
    }


def build_catalog(force: bool = False) -> pd.DataFrame:
    if OUT_ALL.exists() and not force:
        return pd.read_parquet(OUT_ALL)

    rows: list[dict] = []
    total = 0
    assembly_counts: Counter = Counter()
    reader = pd.read_csv(CLINVAR_GZ, sep="\t", chunksize=250_000, dtype=str,
                         usecols=USECOLS, compression="gzip", on_bad_lines="skip")
    for chunk in reader:
        total += len(chunk)
        assembly_counts.update(chunk["Assembly"].fillna("NA").value_counts().to_dict())
        sub = chunk[(chunk["Assembly"] == "GRCh38") & (chunk["Type"] == "single nucleotide variant")]
        for rec in sub.to_dict("records"):
            parsed = parse_row(rec)
            if parsed is not None:
                rows.append(parsed)
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["gene", "hgvs_p", "sig_class", "variation_id"])
    df["ref_vcf"] = df["ref_vcf"].where(df["ref_vcf"].str.match(SUB_RE), None)
    df.to_parquet(OUT_ALL, index=False)

    write_manifest("clinvar_catalog", {
        "source": "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz",
        "source_path_deviation": "legacy /pub/clinvar/txt/ returned HTTP 404 on 2026-11-29",
        "file_sha256": sha256_file(CLINVAR_GZ),
        "file_bytes": CLINVAR_GZ.stat().st_size,
        "retrieved_utc": utc_now(),
        "rows_scanned": total,
        "assembly_value_counts": dict(assembly_counts),
        "missense_rows_kept": int(len(df)),
        "pathogenic_rows": int((df.sig_class == "pathogenic").sum()),
        "benign_rows": int((df.sig_class == "benign").sum()),
        "genes": int(df.gene.nunique()),
        "stars_distribution": {str(k): int(v) for k, v in df.stars.value_counts().sort_index().items()},
        "filters": {
            "assembly": "GRCh38",
            "type": "single nucleotide variant",
            "hgvs": "single amino-acid substitution p.(XaaN Yaa)",
            "review_stars_min": 1,
            "significance": "pathogenic/likely pathogenic or benign/likely benign",
        },
    })
    return df


def pilot_catalog(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df.gene.isin(PILOT_GENES)].copy()
    return out


if __name__ == "__main__":
    d = build_catalog()
    print("rows", len(d), "genes", d.gene.nunique())
    print(d.groupby(["gene", "sig_class"]).size().unstack(fill_value=0).loc[
        [g for g in PILOT_GENES if g in set(d.gene)]])
