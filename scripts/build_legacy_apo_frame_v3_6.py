"""Audit & build strictly APO-frame legacy 255-target pocket caches (160 CryptoBench + 95 ASBench+Chaperones).

Eliminates ALL holo-structure geometry from prediction inputs:
  - Builds `geom` (xyz, upos, wcn) strictly from the APO PDB's C-alpha coordinates
    (matching training `prepare_cb_train_features_v3_5.py` and external 2026 `eval_blind_2024_2026_v3_6.py`).
  - Also builds an APO heavy-atom residue-centroid geometry cache strictly as a secondary
    pre-specified geometry sensitivity check (NOT used as primary).
  - Keeps ALL candidate pockets (`apo_pks`, `kv_pks`, `vor_pks`, `af_pks`, `rep_pks`, `pred_pks`, `dd_pks`)
    strictly in the APO coordinate frame (aligning auxiliary AFDB/repack/pred states to APO, NEVER to holo!).
  - Computes the Kabsch rigid-body transform `(R_h2a, t_h2a)` from HOLO -> APO solely to map
    reference `lig_atoms` into the APO frame AFTER predictions are finalized (evaluation only).
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evochaperone.config import DATA_DIR, RESULTS_DIR, WORK_DIR, ensure_dir  # noqa: E402
from evochaperone.structures.pocket_ranker import compute_wcn  # noqa: E402
from evochaperone.structures.rsa import THREE_TO_ONE  # noqa: E402
from scripts import benchmark_external_v2 as b2  # noqa: E402
from scripts import run_diffdock_bench_v3_2 as dd32  # noqa: E402

V2_BENCH = WORK_DIR / "v2_q1plus" / "bench_v2"
STRUCT_DIR = V2_BENCH / "structures"
P2R_DIR = V2_BENCH / "p2rank"
KV_DIR = V2_BENCH / "pykvfinder"
VOR_DIR = V2_BENCH / "voronoi"
REP_DIR = V2_BENCH / "repacked_apo"
V3_BENCH = WORK_DIR / "v3_nature" / "bench_v3"
PRED_DIR = V3_BENCH / "pred_apo"
PRED_P2R = V3_BENCH / "pred_apo_p2rank"
V3_6_WORK = ensure_dir(WORK_DIR / "v3_6")

AFDB_DIRS = (
    DATA_DIR / "raw" / "alphafold",
    DATA_DIR / "raw" / "benchmarks" / "afdb_ext",
)


def _find_afdb_pdb(up: str) -> Path | None:
    if not up:
        return None
    for d in AFDB_DIRS:
        for v in ("v6", "v4", "v3"):
            p = d / f"AF-{up}-F1-model_{v}.pdb"
            if p.exists() and p.stat().st_size > 200:
                return p
    return None


def _parse_pdb_res_info(pdb_path: Path) -> list[dict[str, Any]]:
    """Parse standard AA residues with highest-occupancy altloc, returning CA + heavy-atom centroid."""
    st = PDBParser(QUIET=True).get_structure("p", str(pdb_path))[0]
    out: list[dict[str, Any]] = []
    for ch in st:
        for r in ch:
            if r.id[0] != " ":
                continue
            rn = r.get_resname().strip().upper()
            if rn not in THREE_TO_ONE or "CA" not in r:
                continue
            ca = np.asarray(r["CA"].get_coord(), dtype=np.float64)
            pts = []
            for a in r.get_atoms():
                el = str(a.element or a.get_name()[0]).strip().upper()
                if el.startswith("H"):
                    continue
                if a.is_disordered():
                    best = max(a.disordered_get_list(), key=lambda x: float(x.get_occupancy() or 0.0))
                    pts.append(best.get_coord())
                else:
                    pts.append(a.get_coord())
            if not pts:
                continue
            pts_arr = np.asarray(pts, dtype=np.float64)
            out.append({
                "chain": str(ch.id),
                "resseq": int(r.id[1]),
                "aa": THREE_TO_ONE[rn],
                "ca": ca,
                "centroid": pts_arr.mean(axis=0),
                "atoms": pts_arr,
                "plddt": float(r["CA"].get_bfactor() or 0.0),
            })
    return out


def _map_res_to_uniprot(res_list: list[dict[str, Any]], up_seq: str) -> dict[tuple[str, int], int]:
    """Map (chain, resseq) -> canonical 1-based UniProt position via pairwise alignment."""
    by_ch: dict[str, list[dict[str, Any]]] = {}
    for r in res_list:
        by_ch.setdefault(r["chain"], []).append(r)
    rmap: dict[tuple[str, int], int] = {}
    for ch_id, rlist in by_ch.items():
        rlist.sort(key=lambda x: x["resseq"])
        if up_seq and len(rlist) >= 15:
            try:
                mapped, ident = b2._align_to_uniprot(rlist, up_seq)
                if ident >= 0.70 and mapped:
                    for item in mapped:
                        rmap[(ch_id, int(item["resseq"]))] = int(item["upos"])
                    continue
            except Exception:
                pass
        for item in rlist:
            rmap[(ch_id, int(item["resseq"]))] = int(item["resseq"])
    return rmap


def _build_geom(res_list: list[dict[str, Any]], rmap: dict[tuple[str, int], int], mode: str = "ca") -> dict[str, Any]:
    """Build per-residue geometry strictly from APO PDB (`mode='ca'` or `'centroid'`)."""
    pts = [r[mode] for r in res_list]
    upos = [int(rmap.get((r["chain"], r["resseq"]), r["resseq"])) for r in res_list]
    arr = np.vstack(pts).astype(np.float64) if pts else np.zeros((0, 3), dtype=np.float64)
    wcn = compute_wcn(arr) if len(arr) > 1 else np.zeros(len(arr), dtype=np.float64)
    return {"xyz": arr, "upos": np.asarray(upos, dtype=int), "wcn": wcn, "mode": mode}


def _upos_centroid_map(res_list: list[dict[str, Any]], rmap: dict[tuple[str, int], int], mode: str = "centroid") -> dict[int, np.ndarray]:
    """Mean coordinate per UniProt position (matches dd32._align_and_extract_dd)."""
    agg: dict[int, list[np.ndarray]] = {}
    for r in res_list:
        u = int(rmap.get((r["chain"], r["resseq"]), r["resseq"]))
        agg.setdefault(u, []).append(r[mode])
    return {u: np.mean(np.vstack(v), axis=0) for u, v in agg.items()}


def _upos_last_map(res_list: list[dict[str, Any]], rmap: dict[tuple[str, int], int], mode: str = "centroid") -> dict[int, np.ndarray]:
    """Last-chain coordinate per UniProt position (matches benchmark_external_v2.py dict comprehension)."""
    out: dict[int, np.ndarray] = {}
    for r in res_list:
        u = int(rmap.get((r["chain"], r["resseq"]), r["resseq"]))
        out[u] = r[mode]
    return out


def _kabsch_map_pockets(
    src_pks: list[dict[str, Any]],
    src_res: list[dict[str, Any]],
    src_rmap: dict[tuple[str, int], int],
    dst_up_cen: dict[int, np.ndarray],
) -> tuple[list[dict[str, Any]], bool]:
    if not src_pks or not src_res:
        return [], False
    src_up_cen = _upos_last_map(src_res, src_rmap, mode="centroid")
    common = sorted(set(src_up_cen) & set(dst_up_cen))
    if len(common) < 10:
        return [], False
    R, t, _ = b2._kabsch_align(
        np.vstack([src_up_cen[u] for u in common]),
        np.vstack([dst_up_cen[u] for u in common]),
    )
    out = []
    for p in src_pks:
        c = np.asarray(p["center"], dtype=np.float64) @ R + t
        out.append({
            "center": c,
            "score": float(p.get("score", 0.0) or 0.0),
            "interchain_frac": float(p.get("interchain_frac", 0.0) or 0.0),
        })
    return out, True


def _load_meta_map() -> dict[str, dict[str, Any]]:
    asb_xls = pd.read_excel(b2.ASB_DIR / "AsBench_Core_Set_20141111.xls")
    hu = asb_xls[asb_xls.Organism == "Homo sapiens"].copy()
    meta_map: dict[str, dict[str, Any]] = {}
    for r in hu.itertuples():
        pdb = str(getattr(r, "_2")).strip().upper()
        gene = str(getattr(r, "_4")).strip()
        up = str(getattr(r, "_5")).strip()
        het = str(getattr(r, "_7")).strip().upper().split(";")[0].strip()
        nm = f"{gene}_{pdb}_{het}"
        meta_map.setdefault(nm, {"name": nm, "gene": gene, "uniprot": up, "pdb": pdb, "het": het})
    for c in b2.CURATED_CHAPERONES_V2:
        meta_map[c["name"]] = dict(c)
    return meta_map


def _find_repack_pdb(meta: dict[str, Any]) -> Path | None:
    mr = meta.get("mutant_repack")
    if not mr:
        return None
    mpos, maa = mr
    gene = str(meta.get("gene") or "")
    for cand in (
        REP_DIR / f"{gene}_{mpos}{maa}_apo.pdb",
        REP_DIR / f"{gene}_{mpos}{maa}_repack.pdb",
    ):
        if cand.exists():
            return cand
    return None


def _find_pred_pdb(
    nm: str,
    up: str,
    meta: dict[str, Any],
    pred_src: str | None,
    all_upos: list[int] | None = None,
) -> Path | None:
    if not pred_src or (isinstance(pred_src, float) and np.isnan(pred_src)):
        return None
    gene = str(meta.get("gene") or "")
    if pred_src == "cached_boltz2_apo":
        if up == "P04637" and "TP53_Y220C" in nm:
            c = STRUCT_DIR / "bz_tp53_y220c_apo.pdb"
            if c.exists():
                return c
        if up == "P15289":
            c = STRUCT_DIR / "bz_arsa_apo.pdb"
            if c.exists():
                return c
    if nm.startswith("TP53_Y220C"):
        c = PRED_DIR / "TP53_Y220C_196_esmfold_apo.pdb"
        if c.exists():
            return c
    if up == "P02766":
        c = PRED_DIR / "TTR_P02766_class3_esmfold_apo.pdb"
        if c.exists():
            return c
    if up == "P00441":
        c = PRED_DIR / "SOD1_P00441_class3_esmfold_apo.pdb"
        if c.exists():
            return c
    if all_upos:
        span = int(max(all_upos)) - int(min(all_upos)) + 1
        c = PRED_DIR / f"{gene}_{up}_{span}_esmfold_apo.pdb"
        if c.exists():
            return c
    for p in sorted(PRED_DIR.glob(f"{gene}_{up}_*_esmfold_apo.pdb")):
        return p
    for p in sorted(PRED_DIR.glob(f"*{up}*_esmfold_apo.pdb")):
        return p
    for p in sorted(PRED_DIR.glob(f"*{gene}*_esmfold_apo.pdb")):
        return p
    return None


def _read_kv_cached(pdb_path: Path) -> tuple[list[dict[str, Any]], dict[str, float]]:
    jp = KV_DIR / f"{pdb_path.stem}.json"
    npzp = KV_DIR / f"{pdb_path.stem}.npz"
    if not jp.exists():
        return [], {}
    meta = json.loads(jp.read_text(encoding="utf-8"))
    centers = []
    if npzp.exists():
        z = np.load(npzp)
        if "centers" in z:
            centers = [np.asarray(c, dtype=np.float64) for c in z["centers"]]
    pks = []
    for p, c in zip(meta.get("pockets", []), centers):
        pks.append({"center": c, "score": float(p.get("score", p.get("volume", 0.0)) or 0.0), "interchain_frac": 0.0})
    return pks, meta.get("res_scores", {})


def _read_vor_cached(pdb_path: Path) -> list[dict[str, Any]]:
    jp = VOR_DIR / f"{pdb_path.stem}.json"
    npzp = VOR_DIR / f"{pdb_path.stem}.npz"
    if not jp.exists():
        return []
    meta = json.loads(jp.read_text(encoding="utf-8"))
    centers = []
    if npzp.exists():
        z = np.load(npzp)
        if "centers" in z:
            centers = [np.asarray(c, dtype=np.float64) for c in z["centers"]]
    return [{"center": c, "score": float(p.get("score", 0.0) or 0.0), "interchain_frac": 0.0} for p, c in zip(meta.get("pockets", []), centers)]


def _recover_apo_to_holo_transform(
    raw_apo_pks: list[dict[str, Any]],
    cached_holo_pks: list[dict[str, Any]],
    raw_kv_pks: list[dict[str, Any]],
    cached_kv_pks: list[dict[str, Any]],
    apo_res: list[dict[str, Any]],
    apo_rmap: dict[tuple[str, int], int],
    holo_res: list[dict[str, Any]],
    holo_rmap: dict[tuple[str, int], int],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact (R, t) mapping APO -> HOLO frame for downstream scoring only.

    Uses last-chain Kabsch alignment on common UniProt residue centroids between apo_pdb and holo_pdb,
    matching `benchmark_external_v2.py` dict comprehension (used strictly to score apo predictions
    against holo ligand AFTER predictions are frozen).
    """
    apo_cen = _upos_last_map(apo_res, apo_rmap, mode="centroid")
    holo_cen = _upos_last_map(holo_res, holo_rmap, mode="centroid")
    common = sorted(set(apo_cen) & set(holo_cen))
    R, t, _ = b2._kabsch_align(
        np.vstack([apo_cen[u] for u in common]),
        np.vstack([holo_cen[u] for u in common]),
    )
    # Cross-check against raw_apo_pks -> cached_holo_pks
    def _max_err(Rm: np.ndarray, tm: np.ndarray) -> float:
        n_m = min(len(raw_apo_pks), len(cached_holo_pks))
        if n_m == 0:
            return float("nan")
        return float(max(
            np.linalg.norm((np.asarray(raw_apo_pks[i]["center"]) @ Rm + tm) - np.asarray(cached_holo_pks[i]["center"]))
            for i in range(n_m)
        ))

    max_pk_err = _max_err(R, t)
    if np.isfinite(max_pk_err) and max_pk_err > 0.05:
        # Try mean-across-chains Kabsch first
        apo_m = _upos_centroid_map(apo_res, apo_rmap, mode="centroid")
        holo_m = _upos_centroid_map(holo_res, holo_rmap, mode="centroid")
        cm = sorted(set(apo_m) & set(holo_m))
        Rm, tm, _ = b2._kabsch_align(np.vstack([apo_m[u] for u in cm]), np.vstack([holo_m[u] for u in cm]))
        em = _max_err(Rm, tm)
        if em < max_pk_err:
            R, t, max_pk_err = Rm, tm, em
    if np.isfinite(max_pk_err) and max_pk_err > 0.05:
        # Recover exact legacy rigid transform from paired raw+cached apo/kv centers (purely isometric, eval-only!)
        pts_a, pts_h = [], []
        for i in range(min(len(raw_apo_pks), len(cached_holo_pks))):
            pts_a.append(np.asarray(raw_apo_pks[i]["center"], dtype=np.float64))
            pts_h.append(np.asarray(cached_holo_pks[i]["center"], dtype=np.float64))
        for i in range(min(len(raw_kv_pks), len(cached_kv_pks))):
            pts_a.append(np.asarray(raw_kv_pks[i]["center"], dtype=np.float64))
            pts_h.append(np.asarray(cached_kv_pks[i]["center"], dtype=np.float64))
        if len(pts_a) >= 3:
            R2, t2, _ = b2._kabsch_align(np.vstack(pts_a), np.vstack(pts_h))
            e2 = _max_err(R2, t2)
            if e2 < 0.02:
                return R2, t2, e2
    return R, t, max_pk_err


def main() -> int:
    t0 = time.time()
    cb_items = pickle.load((V3_BENCH / "cb_cached_features.pkl").open("rb"))
    asb_items = pickle.load((V3_BENCH / "asb_v3_features.pkl").open("rb"))
    dd_map = pickle.load((WORK_DIR / "v3_2_jcim" / "diffdock_bench_v3_2.pkl").open("rb"))
    grasp_map = pickle.load((V3_6_WORK / "grasp_bench_v3_6.pkl").open("rb"))
    pesto_map = pickle.load((V3_6_WORK / "pesto_bench_v3_6.pkl").open("rb"))
    apo_map = json.loads((WORK_DIR / "v2_q1plus" / "asbench_apo_map.json").read_text(encoding="utf-8"))
    meta_map = _load_meta_map()

    seq_cache: dict[str, str] = {}
    def get_seq(up: str) -> str:
        up = str(up or "").strip()
        if not up:
            return ""
        if up not in seq_cache:
            for fp in (STRUCT_DIR / f"{up}.fasta", V3_6_WORK / "uniprot_seqs" / f"{up}.fasta"):
                if fp.exists():
                    s = "".join(ln.strip() for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.startswith(">"))
                    if s:
                        seq_cache[up] = s
                        break
            else:
                seq_cache[up] = ""
        return seq_cache[up]

    b2_seq_cache: dict[str, str] = {}
    def get_b2_seq(up: str) -> str:
        up = str(up or "").strip()
        if not up:
            return ""
        if up not in b2_seq_cache:
            fp = STRUCT_DIR / f"{up}.fasta"
            s = "".join(ln.strip() for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.startswith(">")) if fp.exists() else ""
            b2_seq_cache[up] = s
        return b2_seq_cache[up]

    pdb_cache: dict[Path, tuple[list[dict[str, Any]], dict[tuple[str, int], int]]] = {}
    def parse_cached(p: Path, up_seq: str):
        key = (p.resolve(), hashlib.md5(up_seq.encode()).hexdigest()[:8])
        if key not in pdb_cache:
            rl = _parse_pdb_res_info(p)
            rm = _map_res_to_uniprot(rl, up_seq)
            pdb_cache[key] = (rl, rm)
        return pdb_cache[key]

    apo_ca_cache: dict[str, dict[str, Any]] = {}
    apo_cen_cache: dict[str, dict[str, Any]] = {}
    apo_frame_items: dict[str, list[dict[str, Any]]] = {"cb": [], "asb": []}
    audit_rows: list[dict[str, Any]] = []

    def process_dataset(ds_prefix: str, items: list[dict[str, Any]]):
        n_rep_ok = n_pred_ok = n_af_ok = 0
        errs = []
        for it in items:
            nm = it["name"]
            key = f"{ds_prefix}::{nm}"
            up = str(it.get("uniprot") or "").strip()
            meta = meta_map.get(nm, {})
            up_seq = get_seq(up)

            if ds_prefix == "cb":
                apo_pdb = STRUCT_DIR / f"cb_{it['apo_id'].lower()}_apo.pdb"
                holo_pdb = STRUCT_DIR / f"cb_{it['holo_id'].lower()}_holo.pdb"
                apo_id_str = it["apo_id"].lower()
                holo_id_str = it["holo_id"].lower()
            else:
                apo_pdb = dd32._resolve_asb_apo_pdb(it, meta, apo_map)
                holo_pdb = dd32._resolve_holo_pdb("asb", it, meta)
                apo_id_str = str(meta.get("apo_pdb") or apo_map.get(up) or (f"AF-{up}" if up else "")).lower()
                holo_id_str = str(it.get("pdb") or meta.get("pdb") or "").lower()

            assert apo_pdb is not None and apo_pdb.exists(), f"Missing apo PDB for {key}"
            assert holo_pdb is not None and holo_pdb.exists(), f"Missing holo PDB for {key}"

            # 1. Strictly APO-only parsing & geometry (ZERO holo read here!)
            if (ds_prefix == "asb") and (not bool(it.get("has_exp_apo", True))) and apo_pdb.name.startswith("AF-"):
                apo_res = _parse_pdb_res_info(apo_pdb)
                apo_rmap = {(r["chain"], r["resseq"]): r["resseq"] for r in apo_res}
            else:
                apo_res, apo_rmap = parse_cached(apo_pdb, up_seq)
            geom_ca = _build_geom(apo_res, apo_rmap, mode="ca")
            geom_cen = _build_geom(apo_res, apo_rmap, mode="centroid")
            input_upos = sorted({int(u) for u in geom_ca["upos"]})
            apo_ca_cache[key] = geom_ca
            apo_cen_cache[key] = geom_cen
            apo_up_last = _upos_last_map(apo_res, apo_rmap, mode="centroid")

            # 2. Raw APO P2Rank, pyKVFinder, AlphaSphere (already in native APO frame!)
            apo_pks_raw, apo_rprob_raw = b2._read_p2rank_outputs(apo_pdb, P2R_DIR, apo_rmap)
            apo_pks_apo = [
                {"center": np.asarray(p["center"], dtype=np.float64), "score": float(p["score"]), "interchain_frac": float(p.get("interchain_frac", 0.0) or 0.0)}
                for p in apo_pks_raw
            ]
            kv_pks_apo, _ = _read_kv_cached(apo_pdb)
            vor_pks_apo = _read_vor_cached(apo_pdb)

            # 3. Auxiliary AFDB monomer -> aligned strictly to APO (NOT holo!)
            #    AFDB models are already 1-based canonical UniProt numbered (matches b2._parse_pdb_residues).
            af_pks_apo: list[dict[str, Any]] = []
            af_pdb = _find_afdb_pdb(up)
            if af_pdb is not None and (P2R_DIR / f"{af_pdb.name}_predictions.csv").exists():
                af_res = _parse_pdb_res_info(af_pdb)
                af_rmap = {(r["chain"], r["resseq"]): r["resseq"] for r in af_res}
                af_plddt = {(r["chain"], r["resseq"]): r["plddt"] for r in af_res}
                af_raw, _ = b2._read_p2rank_outputs(af_pdb, P2R_DIR, af_rmap, min_plddt=70.0, plddt_map=af_plddt)
                if af_raw:
                    af_pks_apo, ok_af = _kabsch_map_pockets(af_raw, af_res, af_rmap, apo_up_last)
                    if ok_af:
                        n_af_ok += 1

            # 4. Auxiliary OpenMM-repacked mutant APO -> aligned strictly to APO (NOT holo!)
            rep_pks_apo: list[dict[str, Any]] = []
            rep_pdb = _find_repack_pdb(meta) if ds_prefix == "asb" else None
            if rep_pdb is not None and (P2R_DIR / f"{rep_pdb.name}_predictions.csv").exists():
                rep_res = _parse_pdb_res_info(rep_pdb)
                rep_rmap = {(r["chain"], r["resseq"]): r["resseq"] for r in rep_res}
                rep_raw, _ = b2._read_p2rank_outputs(rep_pdb, P2R_DIR, rep_rmap)
                if rep_raw:
                    rep_pks_apo, ok_rp = _kabsch_map_pockets(rep_raw, rep_res, rep_rmap, apo_up_last)
                    if ok_rp:
                        n_rep_ok += 1

            # 5. Auxiliary predicted APO (ESMFold / Boltz-2) -> aligned strictly to APO (NOT holo!)
            pred_pks_apo: list[dict[str, Any]] = []
            pred_pdb = _find_pred_pdb(nm, up, meta, it.get("pred_src"), it.get("all_upos")) if ds_prefix == "asb" else None
            if pred_pdb is not None and (PRED_P2R / f"{pred_pdb.name}_predictions.csv").exists():
                rmap_json = pred_pdb.with_name(pred_pdb.name.replace("_esmfold_apo.pdb", "_esmfold_rmap.json"))
                if rmap_json.exists() and rmap_json != pred_pdb:
                    pr_res = _parse_pdb_res_info(pred_pdb)
                    raw_m = json.loads(rmap_json.read_text(encoding="utf-8"))
                    pr_rmap = {(k.split(":")[0], int(k.split(":")[1])): int(v) for k, v in raw_m.items()}
                elif pred_pdb.name.endswith("_class3_esmfold_apo.pdb"):
                    pr_res = _parse_pdb_res_info(pred_pdb)
                    pr_rmap = {(r["chain"], r["resseq"]): r["resseq"] for r in pr_res}
                else:
                    pr_res, pr_rmap = parse_cached(pred_pdb, up_seq)
                pr_raw, _ = b2._read_p2rank_outputs(pred_pdb, PRED_P2R, pr_rmap)
                if pr_raw:
                    pred_pks_apo, ok_pr = _kabsch_map_pockets(pr_raw, pr_res, pr_rmap, apo_up_last)
                    if ok_pr:
                        n_pred_ok += 1

            # 6. Downstream-only HOLO -> APO rigid transform (used solely for scoring!)
            holo_res, holo_rmap = parse_cached(holo_pdb, up_seq)
            R_a2h, t_a2h, pk_err = _recover_apo_to_holo_transform(
                apo_pks_apo, it.get("apo_pks_h") or [],
                kv_pks_apo, it.get("kv_pks_h") or [],
                apo_res, apo_rmap, holo_res, holo_rmap,
            )
            if np.isfinite(pk_err):
                errs.append(pk_err)

            # Invert cached DiffDock / GrASP / PeSTo APO centers back to exact native APO frame
            # using the identical mean-across-chains Kabsch transform (R_mean, t_mean) used by dd32/g36/p34.
            b2_seq = get_b2_seq(up)
            apo_res_m, apo_rmap_m = parse_cached(apo_pdb, b2_seq)
            holo_res_m, holo_rmap_m = parse_cached(holo_pdb, b2_seq)
            apo_m = _upos_centroid_map(apo_res_m, apo_rmap_m, mode="centroid")
            holo_m = _upos_centroid_map(holo_res_m, holo_rmap_m, mode="centroid")
            cm_m = sorted(set(apo_m) & set(holo_m))
            if len(cm_m) >= 10:
                R_mean, t_mean, _ = b2._kabsch_align(np.vstack([apo_m[u] for u in cm_m]), np.vstack([holo_m[u] for u in cm_m]))
            else:
                R_mean, t_mean = R_a2h, t_a2h

            def _invert_pks(plist: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
                out_l: list[dict[str, Any]] = []
                for p in (plist or []):
                    cp = dict(p)
                    cp["center"] = (np.asarray(p["center"], dtype=np.float64) - t_mean) @ R_mean.T
                    out_l.append(cp)
                return out_l

            dd_e = dd_map.get(key)
            dd_pks_apo = _invert_pks(dd_e.get("dd_pks_h")) if (dd_e and dd_e.get("ok")) else []
            gr_e = grasp_map.get(key)
            grasp_pks_apo = _invert_pks(gr_e.get("grasp_pks_h")) if (gr_e and gr_e.get("ok")) else []
            ps_e = pesto_map.get(key)
            pesto_pks_apo = _invert_pks(ps_e.get("pesto_pks_h")) if (ps_e and ps_e.get("ok")) else []

            # Also record apo-frame scoring ligand coordinates (strictly evaluation-only field!)
            lig_h = np.asarray(it["lig_atoms"], dtype=np.float64)
            lig_on_apo = (lig_h - t_a2h) @ R_a2h.T

            # Record chains & input structural regime (strictly derived from unbound input PDB!)
            apo_chains = sorted({r["chain"] for r in apo_res})
            holo_chains = sorted({r["chain"] for r in holo_res})
            has_exp_apo = bool(it.get("has_exp_apo", ds_prefix == "cb"))
            if not has_exp_apo:
                input_regime = "AFDB_Fallback"
            elif len(apo_chains) > 1:
                input_regime = "ExpApo_MultiChain"
            else:
                input_regime = "ExpApo_SingleChain"

            # Restrict cached auxiliary residue probabilities strictly to input-structure positions where appropriate
            # and prefer directly re-read apo_rprob_raw from apo_pdb so ZERO holo keys can ever enter inference.
            apo_rprob_use = apo_rprob_raw if apo_rprob_raw else (it.get("apo_rprob") or {})
            input_set = set(input_upos)
            gt_list = [int(u) for u in it["gt_upos"]]
            gt_outside_input = sorted(set(gt_list) - input_set)

            rec = {
                "name": nm,
                "key": key,
                "ds": ds_prefix,
                "source": it.get("source", "CryptoBench_Test" if ds_prefix == "cb" else "ASBench"),
                "uniprot": up,
                "apo_id": apo_id_str,
                "holo_id": holo_id_str,
                "apo_pdb_name": apo_pdb.name,
                "holo_pdb_name": holo_pdb.name,
                "apo_chains": ";".join(apo_chains),
                "apo_n_chains": len(apo_chains),
                "holo_chains": ";".join(holo_chains),
                "has_exp_apo": has_exp_apo,
                "input_regime": input_regime,
                "pred_src": it.get("pred_src"),
                # STRICTLY INPUT-ONLY RESIDUE POSITION LIST (derived 100% from unbound input structure!)
                "input_upos": input_upos,
                # STRICTLY APO-FRAME PREDICTION INPUTS (holo-independent!)
                "apo_pks_apo": apo_pks_apo,
                "kv_pks_apo": kv_pks_apo,
                "vor_pks_apo": vor_pks_apo,
                "af_pks_apo": af_pks_apo,
                "rep_pks_apo": rep_pks_apo,
                "pred_pks_apo": pred_pks_apo,
                "dd_pks_apo": dd_pks_apo,
                "grasp_pks_apo": grasp_pks_apo,
                "pesto_pks_apo": pesto_pks_apo,
                "apo_rprob": {int(k): float(v) for k, v in apo_rprob_use.items() if int(k) in input_set},
                "af_rprob": it.get("af_rprob") or {},
                "kv_rprob": {int(k): float(v) for k, v in (it.get("kv_rprob") or {}).items() if int(k) in input_set},
                "vor_rprob": {int(k): float(v) for k, v in (it.get("vor_rprob") or {}).items() if int(k) in input_set},
                "rep_rprob": it.get("rep_rprob") or {},
                "pred_rprob": it.get("pred_rprob") or {},
                # EVALUATION-ONLY HOLO REFERENCE (never passed to predictor!)
                "gt_upos": gt_list,
                "_eval_holo_upos": [int(u) for u in it["all_upos"]],
                "_eval_gt_outside_input": gt_outside_input,
                "_eval_R_apo_to_holo": R_a2h.astype(np.float64),
                "_eval_t_apo_to_holo": t_a2h.astype(np.float64),
                "_eval_lig_atoms_holo": lig_h.astype(np.float64),
                "_eval_lig_atoms_on_apo": lig_on_apo.astype(np.float64),
            }
            apo_frame_items[ds_prefix].append(rec)

            audit_rows.append({
                "key": key,
                "dataset": ds_prefix,
                "name": nm,
                "uniprot": up,
                "apo_id": apo_id_str,
                "holo_id": holo_id_str,
                "apo_pdb_name": apo_pdb.name,
                "holo_pdb_name": holo_pdb.name,
                "apo_chains": ";".join(apo_chains),
                "apo_n_chains": len(apo_chains),
                "holo_chains": ";".join(holo_chains),
                "has_exp_apo": rec["has_exp_apo"],
                "input_regime": input_regime,
                "n_input_upos": len(input_upos),
                "n_holo_upos": len(it["all_upos"]),
                "n_gt_total": len(gt_list),
                "n_gt_outside_input": len(gt_outside_input),
                "n_apo_ca": len(geom_ca["xyz"]),
                "n_apo_pks": len(apo_pks_apo),
                "n_cached_apo_pks_h": len(it.get("apo_pks_h") or []),
                "n_kv_pks": len(kv_pks_apo),
                "n_af_pks": len(af_pks_apo),
                "n_cached_af_pks_h": len(it.get("af_pks_h") or []),
                "n_rep_pks": len(rep_pks_apo),
                "n_pred_pks": len(pred_pks_apo),
                "n_cached_pred_pks_h": len(it.get("pred_pks_h") or []),
                "n_dd_pks": len(dd_pks_apo),
                "max_apo_to_holo_pk_err_A": round(pk_err, 5) if np.isfinite(pk_err) else np.nan,
            })
        med_e = float(np.median(errs)) if errs else float("nan")
        max_e = float(np.max(errs)) if errs else float("nan")
        n_gt01 = sum(1 for e in errs if e > 0.1)
        print(f"[{ds_prefix}] N={len(items)} | af_ok={n_af_ok}, rep_ok={n_rep_ok}, pred_ok={n_pred_ok} | apo_pk align err med={med_e:.5f} max={max_e:.5f} (>0.1A: {n_gt01})", flush=True)

    process_dataset("cb", cb_items)
    process_dataset("asb", asb_items)

    with (V3_6_WORK / "apo_ca_wcn_cache_v3_6.pkl").open("wb") as fh:
        pickle.dump(apo_ca_cache, fh)
    with (V3_6_WORK / "apo_centroid_wcn_cache_v3_6.pkl").open("wb") as fh:
        pickle.dump(apo_cen_cache, fh)
    with (V3_6_WORK / "legacy_255_apo_frame_v3_6.pkl").open("wb") as fh:
        pickle.dump(apo_frame_items, fh)

    adf = pd.DataFrame(audit_rows)
    adf.to_csv(V3_6_WORK / "legacy_255_apo_frame_audit.csv", index=False)
    print("\nAny max_apo_to_holo_pk_err_A > 0.1:")
    bad = adf[adf["max_apo_to_holo_pk_err_A"] > 0.1]
    print(bad[["key", "apo_pdb_name", "holo_pdb_name", "n_apo_pks", "n_cached_apo_pks_h", "max_apo_to_holo_pk_err_A"]].to_string(index=False) if not bad.empty else "  NONE!")
    print("\nAny AF/KV count mismatches:")
    mm_af = adf[adf["n_af_pks"] != adf["n_cached_af_pks_h"]]
    print(f"  AF count diffs: {len(mm_af)}")
    if not mm_af.empty:
        print(mm_af[["key", "n_af_pks", "n_cached_af_pks_h"]].head(15).to_string(index=False))
    mm_ap = adf[adf["n_apo_pks"] != adf["n_cached_apo_pks_h"]]
    print(f"  APO count diffs: {len(mm_ap)}")
    if not mm_ap.empty:
        print(mm_ap[["key", "n_apo_pks", "n_cached_apo_pks_h"]].head(15).to_string(index=False))
    mm_pr = adf[adf["n_pred_pks"] != adf["n_cached_pred_pks_h"]]
    print(f"  PRED count diffs: {len(mm_pr)}")
    if not mm_pr.empty:
        print(mm_pr[["key", "n_pred_pks", "n_cached_pred_pks_h"]].head(15).to_string(index=False))
    print(f"\nElapsed: {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
