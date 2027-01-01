"""Phase 0 ESM-2 conditional epistasis on selected compensatory pairs + controls."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from ..config import PILOT_GENES, PROCESSED_DIR
from ..etl.pilot_annotate import ALIAS
from ..etl.uniprot import fetch_uniprot
from ..util import utc_now, write_manifest
from .cpd import CPD_DIR
from .plm import ESM2Scorer

PLM_DIR = PROCESSED_DIR / "plm"
PLM_DIR.mkdir(parents=True, exist_ok=True)


def select_pairs(pairs: pd.DataFrame, n_case: int = 15, n_control: int = 15,
                 seed: int = 20261129) -> pd.DataFrame:
    if pairs.empty:
        return pairs
    p = pairs.copy()
    p = p[p["comp_res"].notna()]
    if "cpd_sig" in p.columns:
        p = p[p.cpd_sig == "pathogenic"]
    key_cols = ["gene", "cpd_pos", "cpd_mut", "neighbor_pos", "comp_res"]
    p = p.drop_duplicates(subset=key_cols)
    case = p[(p.n_both >= 2) & (p.odds_ratio > 1)].sort_values(
        ["s_phylo", "n_both"], ascending=False).drop_duplicates(
        subset=["cpd_pos", "neighbor_pos"]).head(n_case).assign(group="case")
    # distance-matched controls from the same gene (±1 A), different CPD site,
    # never a case pair
    rng = np.random.default_rng(seed)
    case_keys = set(map(tuple, case[key_cols].to_numpy()))
    pool = p[[tuple(r) not in case_keys for r in p[key_cols].to_numpy()]]
    ctrl = []
    for _, r in case.iterrows():
        cand = pool[(pool.gene == r.gene) & (pool.cpd_pos != r.cpd_pos)
                    & ((pool.min_dist - r.min_dist).abs() <= 1.0)]
        if cand.empty:
            cand = pool[(pool.gene == r.gene) & (pool.cpd_pos != r.cpd_pos)]
        if cand.empty:
            continue
        pick = cand.iloc[int(rng.integers(0, len(cand)))]
        ctrl.append(pick)
    ctrl = pd.DataFrame(ctrl).assign(group="control") if ctrl else pd.DataFrame(columns=p.columns)
    ctrl = ctrl.head(n_control)
    return pd.concat([case, ctrl], ignore_index=True)


def run(genes: list[str] | None = None, max_pairs: int = 15, force: bool = False) -> dict:
    scorer = ESM2Scorer()
    summary = {}
    for gene in (genes or PILOT_GENES):
        canon = ALIAS.get(gene, gene)
        out = PLM_DIR / f"{canon}_pairs.parquet"
        if out.exists() and not force:
            summary[gene] = {"status": "cached"}
            continue
        pf = CPD_DIR / f"{canon}_pairs.parquet"
        if not pf.exists():
            summary[gene] = {"status": "no_pairs"}
            continue
        pairs = pd.read_parquet(pf)
        sel = select_pairs(pairs, n_case=max_pairs, n_control=max_pairs)
        if sel.empty:
            summary[gene] = {"status": "empty"}
            continue
        up = fetch_uniprot(canon)
        seq = up["sequence"]
        valid = sel[(sel.cpd_pos <= len(seq)) & (sel.neighbor_pos <= len(seq))]
        t0 = time.time()
        try:
            scores = scorer.score_pairs(seq, [
                (int(r.cpd_pos), r.cpd_wt, r.cpd_mut, int(r.neighbor_pos), r.comp_res)
                for r in valid.itertuples()])
        except Exception as exc:
            summary[gene] = {"status": "failed", "error": str(exc)}
            print(f"[fail] {gene}: {exc}")
            continue
        df = valid.reset_index(drop=True).copy()
        df["ddlogp"] = [s.ddlogp for s in scores]
        df["delta_single"] = [s.logp_mut_given_wt - s.logp_wt_given_wt for s in scores]
        df["logp_wt_given_wt"] = [s.logp_wt_given_wt for s in scores]
        df["model"] = scorer.model_name
        df.to_parquet(out, index=False)
        summary[gene] = {"status": "ok", "n_pairs": len(df),
                         "n_case": int((df.group == "case").sum()),
                         "n_control": int((df.group == "control").sum()),
                         "median_dist_case": float(df[df.group == "case"].min_dist.median()) if (df.group == "case").any() else None,
                         "median_dist_control": float(df[df.group == "control"].min_dist.median()) if (df.group == "control").any() else None,
                         "median_ncar_case": float(df[df.group == "case"].n_carriers_i.median()) if (df.group == "case").any() else None,
                         "median_ncar_control": float(df[df.group == "control"].n_carriers_i.median()) if (df.group == "control").any() else None,
                         "seconds": round(time.time() - t0, 1)}
        print(f"[ok] {gene}: {len(df)} pairs in {summary[gene]['seconds']}s")
    write_manifest("pilot_plm", {"genes": summary, "model": scorer.model_name,
                                 "generated": utc_now()})
    return summary


if __name__ == "__main__":
    import sys
    genes = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    print(json.dumps(run(genes), indent=1))
