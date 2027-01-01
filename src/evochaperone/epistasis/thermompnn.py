"""ThermoMPNN stability predictions (single mutants; double-mutant epistasis optional)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from ..config import PROCESSED_DIR, THERMOMPNN_DIR, ensure_dir

THERMO = THERMOMPNN_DIR
OUT = ensure_dir(PROCESSED_DIR / "thermompnn")


def run_single(gene: str, pdb: Path, chain: str = "A") -> pd.DataFrame:
    csv = OUT / f"{gene}_single.csv"
    if csv.exists():
        return pd.read_csv(csv)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(THERMO) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, "v2_ssm.py",
           "--mode", "single", "--pdb", str(pdb), "--chains", chain,
           "--threshold", "100", "--out", str(OUT / f"{gene}_single")]
    res = subprocess.run(cmd, cwd=str(THERMO), env=env, capture_output=True,
                         text=True, timeout=3600)
    if not csv.exists():
        raise RuntimeError(f"ThermoMPNN failed for {gene}: {res.stdout[-400:]} {res.stderr[-400:]}")
    return pd.read_csv(csv)


def parse_single(df: pd.DataFrame) -> dict[tuple[int, str], float]:
    import re
    out = {}
    for r in df.to_dict("records"):
        mut = str(r["Mutation"]).strip()
        m = re.match(r"^([A-Z])(.+?)(-?\d+)([A-Z])$", mut)
        if not m:
            continue
        try:
            out[(int(m.group(3)), m.group(4))] = float(r["ddG (kcal/mol)"])
        except ValueError:
            continue
    return out


def annotate_pairs(gene: str, pairs: pd.DataFrame, res_map: dict[tuple[str, int], int],
                   ddg: dict[tuple[int, str], float]) -> pd.DataFrame:
    """Attach ddG(m) and ddG(c); positions are mapped PDB->UniProt."""
    if pairs.empty:
        return pairs
    inv = {}
    for (chain, resseq), upos in res_map.items():
        inv.setdefault(upos, resseq)
    rows = []
    for r in pairs.to_dict("records"):
        pdb_i = inv.get(int(r["cpd_pos"]))
        pdb_j = inv.get(int(r["neighbor_pos"]))
        d_m = ddg.get((pdb_i, r["cpd_mut"])) if pdb_i else None
        d_c = ddg.get((pdb_j, r["comp_res"])) if pdb_j else None
        rec = dict(r)
        rec["ddG_cpd"] = d_m
        rec["ddG_comp"] = d_c
        if d_m is not None and d_c is not None:
            rec["ddG_sum"] = d_m + d_c
            rec["rescue_proxy"] = -(d_m + d_c)
        else:
            rec["ddG_sum"] = None
            rec["rescue_proxy"] = None
        rows.append(rec)
    return pd.DataFrame(rows)
