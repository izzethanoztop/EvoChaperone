"""Phase 0 structural layer runner: AFDB + contacts for the 20-gene panel."""
from __future__ import annotations

import pandas as pd

from ..config import PILOT_GENES, PROCESSED_DIR
from ..etl.pilot_annotate import ALIAS
from ..util import utc_now, write_manifest
from .afdb import process_gene

STRUCT_SUMMARY = PROCESSED_DIR / "pilot_structures.json"


def run_pilot_structures(force: bool = False) -> dict:
    variants = pd.read_parquet(PROCESSED_DIR / "pilot_variants.parquet")
    summary = {}
    for gene in PILOT_GENES:
        canon = ALIAS.get(gene, gene)
        sub = variants[(variants.gene_symbol == canon) & variants.aa_match]
        if sub.empty:
            summary[gene] = {"status": "no_verified_variants"}
            continue
        acc = sub.uniprot_acc.iloc[0]
        # fetch canonical sequence via cached UniProt entry
        from ..etl.uniprot import fetch_uniprot
        try:
            up = fetch_uniprot(canon)
            summary[gene] = process_gene(canon, acc, up["sequence"], force=force)
        except Exception as exc:
            summary[gene] = {"status": "failed", "error": str(exc)}
            print(f"[fail] {gene}: {exc}")
            continue
        print(f"[ok] {gene}: pLDDT={summary[gene].get('plddt_mean', float('nan')):.1f} "
              f"contacts={summary[gene].get('n_contact_pairs')}")
    write_manifest("pilot_structures", {"genes": summary, "generated": utc_now()})
    return summary


if __name__ == "__main__":
    import json
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'contacts'}
                      for k, v in run_pilot_structures().items()}, indent=1))
