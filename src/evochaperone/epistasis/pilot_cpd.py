"""Phase 0 CPD + 3D compensatory-pair runner."""
from __future__ import annotations

import json
import time

import pandas as pd

from ..config import PILOT_GENES, PROCESSED_DIR
from ..etl.pilot_annotate import ALIAS
from ..util import utc_now, write_manifest
from ..structures.afdb import CONTACT_DIR
from .cpd import CPD_DIR, cpd_table, load_gene, pair_table

SUMMARY = PROCESSED_DIR / "pilot_cpd_summary.json"


def run(genes: list[str] | None = None, force: bool = False) -> dict:
    variants = pd.read_parquet(PROCESSED_DIR / "pilot_variants.parquet")
    summary = {}
    for gene in (genes or PILOT_GENES):
        canon = ALIAS.get(gene, gene)
        out_cpd = CPD_DIR / f"{canon}_cpd.parquet"
        out_pairs = CPD_DIR / f"{canon}_pairs.parquet"
        if out_cpd.exists() and out_pairs.exists() and not force:
            summary[gene] = {"status": "cached"}
            continue
        sub = variants[(variants.gene_symbol == canon) & variants.aa_match]
        if sub.empty:
            summary[gene] = {"status": "no_variants"}
            continue
        try:
            gd = load_gene(canon)
        except Exception as exc:
            summary[gene] = {"status": "failed", "error": str(exc)}
            print(f"[fail] {gene}: {exc}")
            continue
        t0 = time.time()
        cpds = cpd_table(canon, gd, sub)
        cpds.to_parquet(out_cpd, index=False)
        contacts = pd.read_parquet(CONTACT_DIR / f"{canon}.parquet")
        pairs = pair_table(canon, gd, cpds, contacts, max_pagel=0)
        pairs.to_parquet(out_pairs, index=False)
        summary[gene] = {
            "status": "ok", "n_variants": int(len(sub)), "n_mapped": int(len(cpds)),
            "n_pathogenic": int((cpds.sig_class == "pathogenic").sum()),
            "n_benign": int((cpds.sig_class == "benign").sum()),
            "n_cpd_pathogenic": int((cpds.is_cpd & (cpds.sig_class == "pathogenic")).sum()),
            "n_cpd_benign": int((cpds.is_cpd & (cpds.sig_class == "benign")).sum()),
            "n_cpd": int((cpds.is_cpd & (cpds.sig_class == "pathogenic")).sum()),
            "n_pairs": int(len(pairs)),
            "n_pairs_screened": int((pairs.n_both >= 2).sum()) if not pairs.empty else 0,
            "n_tree_tested": int(pairs.p_tree.notna().sum()) if not pairs.empty else 0,
            "n_pagel": int(pairs.pagel_p.notna().sum()) if not pairs.empty else 0,
            "n_species": len(gd.species),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"[ok] {gene}: cpds={summary[gene]['n_cpd']}/{summary[gene]['n_pathogenic']} "
              f"pairs={summary[gene]['n_pairs']} ({summary[gene]['seconds']}s)")
    write_manifest("pilot_cpd", {"genes": summary, "generated": utc_now()})
    return summary


if __name__ == "__main__":
    import sys
    genes = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    print(json.dumps(run(genes), indent=1))
