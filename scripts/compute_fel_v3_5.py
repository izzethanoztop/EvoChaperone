"""Compute dense 20-50 ns (1,800 frames/arm) 2D Boltzmann FELs from WP4.2 3x50 ns MD trajectories (v3.5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from openmm.app import PDBFile  # noqa: E402
from evochaperone.config import RESULTS_DIR, WORK_DIR  # noqa: E402
from evochaperone.md.footprint import compute_2d_fel  # noqa: E402
from evochaperone.md.mmgbsa import read_dcd_solute_frames  # noqa: E402
from md_worker_ligprep import _kabsch_rmsd, _parse_pocket_spec, _unwrap_complex  # noqa: E402

V35_MD_DIR = WORK_DIR / "v3_5" / "md_50ns"
V33_PREP_DIR = WORK_DIR / "v3_3_final" / "prep"
MD_V2_DIR = WORK_DIR / "v2_q1plus" / "md_v2"
MD_V6_DIR = WORK_DIR / "md_v6"

TTR_POCKET_SPEC = "A:15,A:17,A:108,A:110,A:117,A:119,C:15,C:17,C:108,C:110,C:117,C:119"
TP53_POCKET_SPEC = "A:145,A:147,A:151,A:155,A:220,A:221,A:222,A:223,A:228,A:229,A:230"


def _pocket_heavy_indices(pdb_path: Path, pocket_spec: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return 0-based atom indices of canonical pocket CA atoms and per-chain all-atom index arrays."""
    pocket_res = _parse_pocket_spec(pocket_spec)
    top = PDBFile(str(pdb_path)).topology
    pk_idx: list[int] = []
    chain_groups: list[np.ndarray] = []
    idx = 0
    for ch in top.chains():
        ch_atoms: list[int] = []
        for res in ch.residues():
            rname = res.name.strip().upper()
            rnum = int(res.id)
            in_pk = ((ch.id, rnum) in pocket_res) or ((None, rnum) in pocket_res)
            for atom in res.atoms():
                if rname not in ("HOH", "WAT", "NA", "CL"):
                    ch_atoms.append(idx)
                    if in_pk and atom.name.strip() == "CA":
                        pk_idx.append(idx)
                idx += 1
        if ch_atoms:
            chain_groups.append(np.array(ch_atoms, dtype=int))
    return np.array(pk_idx, dtype=int), chain_groups


def _unwrap_chains_min_image(pos_nm: np.ndarray, box_nm: np.ndarray, chain_groups: list[np.ndarray]) -> np.ndarray:
    if len(chain_groups) <= 1 or not np.all(box_nm > 1e-3):
        return pos_nm
    out = pos_nm.copy()
    ref_com = out[chain_groups[0]].mean(axis=0)
    for cg in chain_groups[1:]:
        com = out[cg].mean(axis=0)
        shift = np.round((com - ref_com) / box_nm) * box_nm
        out[cg] -= shift
    return out


def _extract_arm_rmsd_rg(
    arm: str,
    pdb_path: Path,
    pocket_spec: str,
    ref_pk_nm: np.ndarray | None = None,
    tail_frames: int = 600,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pk_idx, chain_groups = _pocket_heavy_indices(pdb_path, pocket_spec)
    rmsds: list[float] = []
    rgs: list[float] = []
    for rep in (1, 2, 3):
        dcd = V35_MD_DIR / f"{arm}_rep{rep}.dcd"
        ref_npy = V35_MD_DIR / f"{arm}_rep{rep}_ref_solute_nm.npy"
        if not dcd.exists():
            continue
        ref_sol = np.load(ref_npy)
        if ref_pk_nm is None:
            ref_pk_nm = ref_sol[pk_idx].copy()
        frames_nm, boxes_nm, _ = read_dcd_solute_frames(dcd, int(ref_sol.shape[0]), start_frac=0.0, max_frames=20000)
        # Use exact trailing 600 frames (= contiguous 20-50 ns equilibrated production)
        if len(frames_nm) > tail_frames:
            frames_nm = frames_nm[-tail_frames:]
            boxes_nm = boxes_nm[-tail_frames:]
        empty_lig = np.array([], dtype=int)
        for fr, bx in zip(frames_nm, boxes_nm):
            unw = _unwrap_complex(fr, bx, chain_groups, empty_lig, pk_idx)
            pk = unw[pk_idx]
            rmsd_nm, _ = _kabsch_rmsd(pk, ref_pk_nm)
            pk_c = pk - pk.mean(axis=0)
            rg_nm = float(np.sqrt(np.mean(np.sum(pk_c * pk_c, axis=1))))
            rmsds.append(float(rmsd_nm) * 10.0)
            rgs.append(rg_nm * 10.0)
    return np.array(rmsds, dtype=float), np.array(rgs, dtype=float), ref_pk_nm


def main() -> int:
    ttr_apo_pdb = MD_V6_DIR / "TTR_V30M_tetramer_apo.pdb"
    ttr_3tct_pdb = V33_PREP_DIR / "TTR_V30M_3TCT_tetramer.pdb"
    tp53_rez_pdb = MD_V2_DIR / "TP53_Y220C_Zn_Rezatapopt_pH74_prot.pdb"

    specs = {
        "TP53_Y220C_Zn": (
            TP53_POCKET_SPEC,
            [
                ("TP53_Y220C_Zn_Rezatapopt_pH74", tp53_rez_pdb),
                ("TP53_Y220C_Zn_Eslicarbazepine_decoy_pH74", tp53_rez_pdb),
            ],
        ),
        "TTR_V30M_tetramer": (
            TTR_POCKET_SPEC,
            [
                ("TTR_V30M_tetramer_Acoramidis_pH74", ttr_apo_pdb),
                ("TTR_V30M_tetramer_Tafamidis_pH74", ttr_3tct_pdb),
                ("TTR_V30M_tetramer_NIM_MolMIM_CF3Pyr_159_pH74", ttr_apo_pdb),
                ("TTR_V30M_tetramer_Probenecid_decoy_pH74", ttr_apo_pdb),
            ],
        ),
    }

    fel_out: dict[str, Any] = {}
    for tname, (pspec, arm_list) in specs.items():
        raw: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        ref_pk = None
        for arm, pdb_p in arm_list:
            # Align each arm against its own initial crystal/docked pocket reference (matching timeseries)
            r_arr, g_arr, _ = _extract_arm_rmsd_rg(arm, pdb_p, pspec, ref_pk_nm=None, tail_frames=600)
            raw[arm] = (r_arr, g_arr)
            print(f"[{tname}] {arm}: n={len(r_arr)}, RMSD={r_arr.mean():.3f}+/-{r_arr.std():.3f} A, Rg={g_arr.mean():.3f}+/-{g_arr.std():.3f} A", flush=True)
        all_r = np.concatenate([v[0] for v in raw.values()])
        all_g = np.concatenate([v[1] for v in raw.values()])
        r_lo, r_hi = float(np.percentile(all_r, 0.2)), float(np.percentile(all_r, 99.8))
        g_lo, g_hi = float(np.percentile(all_g, 0.2)), float(np.percentile(all_g, 99.8))
        r_range = (max(0.1, r_lo - 0.08), r_hi + 0.08)
        g_range = (g_lo - 0.08, g_hi + 0.08)
        arms_doc: dict[str, Any] = {}
        for arm, (r_arr, g_arr) in raw.items():
            arms_doc[arm] = {
                "n_samples": int(len(r_arr)),
                "pocket_rmsd_mean_A": round(float(r_arr.mean()), 4),
                "pocket_rmsd_sd_A": round(float(r_arr.std(ddof=1)), 4),
                "pocket_rg_mean_A": round(float(g_arr.mean()), 4),
                "pocket_rg_sd_A": round(float(g_arr.std(ddof=1)), 4),
                "fel_rmsd_rg": compute_2d_fel(r_arr, g_arr, bins=32, x_range=r_range, y_range=g_range),
            }
        fel_out[tname] = {
            "rmsd_rg_bounds": {
                "pocket_rmsd_A": [round(r_range[0], 3), round(r_range[1], 3)],
                "pocket_rg_A": [round(g_range[0], 3), round(g_range[1], 3)],
            },
            "arms": arms_doc,
        }

    payload = {
        "version": "3.5.0",
        "protocol": {
            "window_ns": "20-50 (trailing 600 contiguous frames/rep x 3 reps = 1,800 frames/arm)",
            "bins": 32,
            "temperature_k": 300.0,
            "array_layout": "row-major (ny, nx) matching numpy.meshgrid(x_centers, y_centers)",
        },
        "fel": fel_out,
    }
    out_p = RESULTS_DIR / "md_fel_v3_5.json"
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
