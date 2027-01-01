"""Run P2Rank over pilot structures and persist annotated pocket tables."""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (ACTIVE_SITE_RADIUS_A, MIN_PLDDT, PILOT_GENES,
                      PROCESSED_DIR, RAW_DIR, ensure_dir)
from ..etl.pilot_annotate import ALIAS
from ..etl.uniprot import fetch_uniprot, functional_sites
from ..util import utc_now, write_manifest
from .pockets import POCKET_DIR, gate_pockets, run_p2rank

P2RANK_OUT = ensure_dir(PROCESSED_DIR / "p2rank_runs")


def parse_predictions(csv: Path, res_map: dict[tuple[str, int], int],
                      plddt: dict[int, float], contacts: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_csv(csv, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    rows = []
    for rec in df.to_dict("records"):
        tokens = str(rec.get("residue_ids", "")).split()
        residues, chains = [], []
        for token in tokens:
            m = re.match(r"([A-Za-z0-9\-]+)_(-?\d+)([A-Za-z]?)", token)
            if not m:
                continue
            chain, num = m.group(1), int(m.group(2))
            upos = res_map.get((chain, num))
            chains.append(chain)
            if upos is not None:
                residues.append(upos)
        if not residues:
            continue
        conf = np.array([plddt.get(p, np.nan) for p in residues], dtype=float)
        center = np.array([float(rec.get(f"center_{a}", np.nan)) for a in "xyz"])
        rows.append({
            "name": str(rec.get("name", "")).strip(),
            "rank": int(rec.get("rank")),
            "score": float(rec.get("score")),
            "probability": float(rec.get("probability")),
            "sas_points": int(rec.get("sas_points")),
            "surf_atoms": int(rec.get("surf_atoms")),
            "center_x": center[0], "center_y": center[1], "center_z": center[2],
            "residues": sorted(set(residues)),
            "chains": sorted(set(chains)),
            "n_residues": len(set(residues)),
            "mean_plddt": float(np.nanmean(conf)),
            "frac_plddt_ge70": float(np.nanmean(conf >= MIN_PLDDT)),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("rank").reset_index(drop=True)
    return out


def _load_map(gene: str, kind: str):
    suffix = "_residues.parquet" if kind == "afdb" else "_pdb_residues.parquet"
    df = pd.read_parquet(PROCESSED_DIR / "contacts" / f"{gene}{suffix}")
    res_map = {(str(r.chain), int(r.resseq)): int(r.upos) for r in df.itertuples()}
    if "plddt" in df.columns:
        plddt = {int(r.upos): float(r.plddt) for r in df.itertuples()}
    else:
        plddt = {int(r.upos): 100.0 for r in df.itertuples()}
    contacts = pd.read_parquet(PROCESSED_DIR / "contacts" / f"{gene}{'' if kind == 'afdb' else '_pdb'}.parquet")
    return res_map, plddt, contacts


def annotate(gene: str, kind: str, csv: Path) -> pd.DataFrame:
    res_map, plddt, contacts = _load_map(gene, kind)
    pk = parse_predictions(csv, res_map, plddt, contacts)
    up = fetch_uniprot(ALIAS.get(gene, gene))
    sites = functional_sites(up)
    site_pos = {p for s in sites for p in range(s["start"], s["end"] + 1)}
    if pk.empty:
        return pk
    out = []
    for r in pk.to_dict("records"):
        dmin = float("inf")
        if site_pos:
            sub = contacts[contacts["i"].isin(r["residues"]) & contacts["j"].isin(site_pos)]
            if not sub.empty:
                dmin = float(sub["min_dist"].min())
        r["dist_to_functional_site"] = dmin
        r["n_functional_site_residues"] = len(site_pos)
        if dmin <= ACTIVE_SITE_RADIUS_A:
            r["pocket_class"] = "IV"
        elif len(r["chains"]) >= 2:
            r["pocket_class"] = "II"
        else:
            r["pocket_class"] = "I"
        out.append(r)
    df = pd.DataFrame(out)
    df = gate_pockets(df)
    df["gene"] = gene
    df["structure_kind"] = kind
    return df


def _one(gene: str, pdb: Path, kind: str) -> dict:
    outdir = P2RANK_OUT / f"{gene}_{kind}"
    csv = outdir / f"{pdb.name}_predictions.csv"
    try:
        if not csv.exists():
            csv = run_p2rank(pdb, outdir, threads=1)
        df = annotate(gene, kind, csv)
        df.to_parquet(POCKET_DIR / f"{gene}_{kind}.parquet", index=False)
        return {"gene": gene, "kind": kind, "status": "ok", "n_pockets": len(df),
                "n_claimable": int(df.claimable.sum()) if not df.empty else 0,
                "classes": df.pocket_class.value_counts().to_dict() if not df.empty else {},
                "top_score": float(df.score.max()) if not df.empty else None}
    except Exception as exc:
        return {"gene": gene, "kind": kind, "status": "failed", "error": str(exc)}


def run_all(force: bool = False) -> dict:
    tasks = []
    variants = pd.read_parquet(PROCESSED_DIR / "pilot_variants.parquet")
    for gene in PILOT_GENES:
        canon = ALIAS.get(gene, gene)
        sub = variants[variants.gene_symbol == canon]
        if sub.empty:
            continue
        acc = sub.uniprot_acc.iloc[0]
        hits = sorted((RAW_DIR / "alphafold").glob(f"AF-{acc}-F1-model_v*.pdb"))
        if hits:
            tasks.append((canon, hits[-1], "afdb"))
    reg_path = PROCESSED_DIR / "pdb_assemblies.json"
    if reg_path.exists():
        reg = json.loads(reg_path.read_text())
        for gene, info in reg.items():
            p = Path(info["path"])
            if p.exists():
                tasks.append((gene, p, "pdb"))
    results = []
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_one, g, p, k) for g, p, k in tasks]
        for f in futs:
            results.append(f.result())
    write_manifest("pilot_pockets", {"results": results, "generated": utc_now()})
    return {"results": results}


if __name__ == "__main__":
    r = run_all()
    ok = [x for x in r["results"] if x["status"] == "ok"]
    print(f"{len(ok)} ok / {len(r['results'])}; pockets={sum(x['n_pockets'] for x in ok)}")
    for x in r["results"]:
        if x["status"] != "ok":
            print("FAIL", x)
