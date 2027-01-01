"""Phase 0 pilot annotation: ClinVar variants -> UniProt coordinates + ortholog matrices."""
from __future__ import annotations

import json

import pandas as pd

from ..config import (MIN_ORTHOLOG_COVERAGE, MIN_ORTHOLOG_IDENTITY,
                      PILOT_GENES, PROCESSED_DIR)
from ..util import utc_now, write_manifest
from .clinvar import build_catalog
from .orthologs import build_alignment
from .refseq import build_transcript_map, transcript_to_protein
from .uniprot import fetch_uniprot

ALIAS = {"GBA": "GBA1"}
ALIGN_DIR = PROCESSED_DIR / "alignments"
ALIGN_DIR.mkdir(parents=True, exist_ok=True)


def _canonical_symbol(gene: str) -> str:
    g = (gene or "").split(";")[0]
    return ALIAS.get(g, g)


def annotate_gene(gene: str, variants: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    up = fetch_uniprot(gene)
    seq = up["sequence"]
    tm_cache: dict[str, object] = {}
    rows = []
    for rec in variants.to_dict("records"):
        tr = rec.get("transcript")
        if not tr:
            continue
        if tr not in tm_cache:
            np_acc, src = transcript_to_protein(up, tr)
            tm_cache[tr] = (build_transcript_map(tr, np_acc, up["accession"], seq)
                            if np_acc else None)
        tm = tm_cache[tr]
        pos_u = None
        wt_u = None
        match = False
        if tm is not None and tm.valid:
            pos_u = tm.pos_map.get(rec["pos_hgvs"])
            if pos_u:
                wt_u = seq[pos_u - 1]
                match = wt_u == rec["wt_aa"]
        rows.append({**rec, "gene_symbol": gene, "uniprot_acc": up["accession"],
                     "pos_uniprot": pos_u, "wt_aa_uniprot": wt_u,
                     "aa_match": match,
                     "transcript_valid": bool(tm and tm.valid),
                     "transcript_identity": getattr(tm, "identity", None)})
    out = pd.DataFrame(rows)
    return out, up


def run_pilot(force: bool = False) -> pd.DataFrame:
    out_path = PROCESSED_DIR / "pilot_variants.parquet"
    if out_path.exists() and not force:
        return pd.read_parquet(out_path)

    cat = build_catalog()
    cat = cat.copy()
    cat["gene_canon"] = cat.gene.map(_canonical_symbol)
    frames = []
    up_meta = {}
    for gene in PILOT_GENES:
        canon = ALIAS.get(gene, gene)
        v = cat[cat.gene_canon == canon]
        if v.empty:
            print(f"[skip] {gene}: no ClinVar missense rows")
            continue
        ann, up = annotate_gene(canon, v)
        frames.append(ann)
        up_meta[gene] = {k: up[k] for k in ("accession", "entry_id", "protein_name",
                                            "length", "annotation_score")}
        print(f"[ok] {gene}: {len(ann)} variants, uniprot {up['accession']} "
              f"({len(ann[ann.aa_match])} coordinate-verified)")
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(out_path, index=False)
    write_manifest("pilot_variant_annotation", {
        "genes_requested": PILOT_GENES,
        "genes_found": sorted(df.gene_symbol.unique().tolist()),
        "uniprot": up_meta,
        "rows": int(len(df)),
        "coordinate_verified": int(df.aa_match.sum()),
        "verification_rate": float(df.aa_match.mean()),
        "transcript_invalid": int((~df.transcript_valid).sum()),
        "generated": utc_now(),
    })
    return df


def build_pilot_alignments(force: bool = False) -> dict:
    """Fetch ortholog alignments for pilot genes and persist matrices + QC."""
    cat = build_catalog()
    cat["gene_canon"] = cat.gene.map(_canonical_symbol)
    summary = {}
    for gene in PILOT_GENES:
        canon = ALIAS.get(gene, gene)
        path = ALIGN_DIR / f"{canon}.parquet"
        if path.exists() and not force:
            summary[gene] = {"status": "cached"}
            continue
        try:
            up = fetch_uniprot(canon)
            aln = build_alignment(canon, up["sequence"])
        except Exception as exc:
            summary[gene] = {"status": "failed", "error": str(exc)}
            print(f"[fail] {gene}: {exc}")
            continue
        # QC: coverage/identity filters per species
        n_cols = len(aln.columns)
        keep = {}
        for key, meta in aln.species.items():
            seq = "".join(c["res"].get(key, "-") for c in aln.columns)
            cov = sum(ch != "-" for ch in seq) / max(n_cols, 1)
            ident = float(meta.get("perc_id") or 0.0)
            if cov >= MIN_ORTHOLOG_COVERAGE and ident >= MIN_ORTHOLOG_IDENTITY:
                keep[key] = {**meta, "coverage": cov}
        rows = []
        for c in aln.columns:
            row = {"pos": c["pos"], "human": c["human"]}
            for key in keep:
                row[key] = c["res"].get(key, "-")
            rows.append(row)
        mat = pd.DataFrame(rows)
        mat.to_parquet(path, index=False)
        tree_path = ALIGN_DIR / f"{canon}.tree.json"
        tree_path.write_text(json.dumps(aln.tree), encoding="utf-8")
        summary[gene] = {
            "status": "ok", "uniprot": up["accession"], "length": up["length"],
            "n_one2one": aln.n_one2one, "n_species_kept": len(keep),
            "alignment_columns": n_cols, "notes": aln.notes,
            "tree": str(tree_path), "matrix": str(path),
        }
        print(f"[ok] {gene}: {len(keep)}/{aln.n_one2one} orthologs kept, "
              f"{n_cols} human columns")
    write_manifest("pilot_alignments", {"genes": summary, "generated": utc_now()})
    return summary


if __name__ == "__main__":
    d = run_pilot()
    print(d.groupby(["gene_symbol", "sig_class"]).size().unstack(fill_value=0))
    s = build_pilot_alignments()
    for g, v in s.items():
        print(g, v.get("status"), v.get("n_species_kept"), v.get("error", ""))
