"""Attach ThermoMPNN stability predictions to pilot compensatory pairs."""
from __future__ import annotations

import json

import pandas as pd

from ..config import PILOT_GENES, PROCESSED_DIR, RAW_DIR
from ..etl.pilot_annotate import ALIAS
from ..util import utc_now, write_manifest
from .cpd import CPD_DIR
from .thermompnn import annotate_pairs, parse_single, run_single

OUT = PROCESSED_DIR / "thermompnn"


def run(genes: list[str] | None = None, force: bool = False) -> dict:
    variants = pd.read_parquet(PROCESSED_DIR / "pilot_variants.parquet")
    summary = {}
    for gene in (genes or PILOT_GENES):
        canon = ALIAS.get(gene, gene)
        out = CPD_DIR / f"{canon}_pairs_ddg.parquet"
        if out.exists() and not force:
            summary[gene] = {"status": "cached"}
            continue
        sub = variants[variants.gene_symbol == canon]
        if sub.empty:
            summary[gene] = {"status": "no_variants"}
            continue
        acc = sub.uniprot_acc.iloc[0]
        hits = sorted((RAW_DIR / "alphafold").glob(f"AF-{acc}-F1-model_v*.pdb"))
        if not hits:
            summary[gene] = {"status": "no_structure"}
            continue
        try:
            df = run_single(canon, hits[-1])
            ddg = parse_single(df)
        except Exception as exc:
            summary[gene] = {"status": "failed", "error": str(exc)[:300]}
            print(f"[fail] {gene}: {str(exc)[:200]}")
            continue
        pairs = pd.read_parquet(CPD_DIR / f"{canon}_pairs.parquet")
        if pairs.empty:
            ann = pairs.assign(ddG_cpd=None, ddG_comp=None, ddG_sum=None, rescue_proxy=None)
            ann.to_parquet(out, index=False)
            summary[gene] = {"status": "ok", "n_pairs": 0, "n_with_ddg": 0}
            print(f"[ok] {gene}: no pathogenic pairs")
            continue
        res = pd.read_parquet(PROCESSED_DIR / "contacts" / f"{canon}_residues.parquet")
        res_map = {(str(r.chain), int(r.resseq)): int(r.upos) for r in res.itertuples()}
        ann = annotate_pairs(canon, pairs, res_map, ddg)
        ann.to_parquet(out, index=False)
        n = int(ann.ddG_cpd.notna().sum())
        summary[gene] = {"status": "ok", "n_pairs": int(len(ann)), "n_with_ddg": n,
                         "n_cpd_destabilizing_gt1": int((ann.ddG_cpd > 1).sum()),
                         "median_ddG_cpd": float(ann.ddG_cpd.median()) if n else None,
                         "median_ddG_comp": float(ann.ddG_comp.median()) if n else None}
        print(f"[ok] {gene}: {n}/{len(ann)} pairs with ddG; "
              f"median ddG(m)={summary[gene]['median_ddG_cpd']}")
    write_manifest("pilot_ddg", {"genes": summary, "generated": utc_now()})
    return summary


if __name__ == "__main__":
    import sys
    genes = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    print(json.dumps(run(genes), indent=1))
