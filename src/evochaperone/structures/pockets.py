"""P2Rank pocket detection and pocket-level annotation."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import JAVA_HOME, MIN_PLDDT, P2RANK_HOME, PROCESSED_DIR, ensure_dir

POCKET_DIR = ensure_dir(PROCESSED_DIR / "pockets")


def _env() -> dict:
    env = dict(os.environ)
    if JAVA_HOME is not None and JAVA_HOME.exists():
        env["JAVA_HOME"] = str(JAVA_HOME)
        env["PATH"] = f"{JAVA_HOME / 'bin'}{os.pathsep}{env.get('PATH', '')}"
    return env


def run_p2rank(pdb: Path, outdir: Path, threads: int = 1) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    exe_name = "prank.bat" if os.name == "nt" else "prank"
    prank_bin = P2RANK_HOME / exe_name
    if not prank_bin.exists():
        alt = P2RANK_HOME / "prank"
        if alt.exists():
            prank_bin = alt
    cmd = [str(prank_bin), "predict", "-f", str(pdb),
           "-o", str(outdir), "-threads", str(threads)]
    res = subprocess.run(cmd, capture_output=True, text=True, env=_env(),
                         cwd=str(P2RANK_HOME), timeout=1800)
    csv = outdir / f"{pdb.name}_predictions.csv"
    if not csv.exists():
        raise RuntimeError(f"P2Rank failed for {pdb.name}: {res.stdout[-500:]} {res.stderr[-500:]}")
    return csv


def parse_predictions(csv: Path, res_map: dict[tuple[str, int], int],
                      plddt: dict[int, float]) -> pd.DataFrame:
    df = pd.read_csv(csv, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    rows = []
    for rec in df.to_dict("records"):
        ids = str(rec.get("residue_ids", "")).split()
        residues = []
        for token in ids:
            m = re.match(r"([A-Za-z0-9]+)_(-?\d+)([A-Za-z]?)", token)
            if not m:
                continue
            chain, num, _icode = m.group(1), int(m.group(2)), m.group(3)
            upos = res_map.get((chain, num))
            if upos is not None:
                residues.append(upos)
        if not residues:
            continue
        conf = [plddt.get(p, np.nan) for p in residues]
        rows.append({
            "name": str(rec.get("name", "")).strip(),
            "rank": int(rec.get("rank")),
            "score": float(rec.get("score")),
            "probability": float(rec.get("probability")),
            "sas_points": int(rec.get("sas_points")),
            "surf_atoms": int(rec.get("surf_atoms")),
            "center_x": float(rec.get("center_x")),
            "center_y": float(rec.get("center_y")),
            "center_z": float(rec.get("center_z")),
            "residues": residues,
            "n_residues": len(residues),
            "mean_plddt": float(np.nanmean(conf)),
            "frac_plddt_ge70": float(np.nanmean(np.array(conf) >= MIN_PLDDT)),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("rank").reset_index(drop=True)
    return out


def gate_pockets(pockets: pd.DataFrame, min_residues: int = 6,
                 min_plddt: float = MIN_PLDDT) -> pd.DataFrame:
    """Apply the structural confidence gate; retained pockets are 'claimable'."""
    if pockets.empty:
        return pockets.assign(claimable=[])
    ok = (pockets["n_residues"] >= min_residues) & (pockets["mean_plddt"] >= min_plddt)
    return pockets.assign(claimable=ok)
