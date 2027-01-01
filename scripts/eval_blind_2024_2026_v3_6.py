"""Track C.5 / B.4 (v3.6.0): Single-Shot Pre-Registered Blind Evaluation on Blind2024_2026_ApoHolo.

Evaluates the FROZEN model (`data/models/evopocket_ranker_v3_6.json`, selected strictly on
CryptoBench train-0..3 FAM30 family-disjoint CV) ONCE on completely unseen 2024-2026
protein families (<30% BLASTP identity to ALL prior datasets; 1 target per family).

Runs strictly on CPU (zero GPU contention with OpenMM MD/PMF):
  - P2Rank_Apo (P2Rank 2.5.1)
  - pyKVFinder_Apo
  - GrASP_Apo (zero-truncation + official site_metrics.py atom clustering)
  - PeSTo_Apo (zero-truncation, ligand channel 3)
  - ESM2_pLM_NN (CPU embeddings -> evopocket_esm2_head_v3_3.npz)
  - EvoPocketRanker_Offline (frozen Exp3 model, Gate ON & Gate OFF)

Outputs:
  - results/blind_2024_2026_benchmark_v3_6.json
  - results/blind_2024_2026_per_target_v3_6.csv
"""
from __future__ import annotations

import json
import pickle
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evochaperone.analyzer import _compute_structure_rsa_from_model, _detect_cavities_pykvfinder, _detect_pockets_p2rank, _p2rank_available  # noqa: E402
from evochaperone.config import PROJECT_ROOT, RESULTS_DIR, WORK_DIR, ensure_dir  # noqa: E402
from evochaperone.structures.pocket_ranker import (  # noqa: E402
    DEFAULT_ESM2_HEAD_NPZ,
    ESM2CrypticHead,
    EvoPocketRanker,
    compute_wcn,
    get_cached_esm2_embeddings_with_status,
)
from scripts import benchmark_external_v2 as b2  # noqa: E402
from scripts import benchmark_sota_v3_2 as s32  # noqa: E402
from scripts import benchmark_sota_v3_6 as s36  # noqa: E402
from scripts import run_grasp_bench_v3_5 as g35  # noqa: E402
from scripts import run_grasp_bench_v3_6 as g36  # noqa: E402
from scripts import run_pesto_bench_v3_4 as p34  # noqa: E402
from scripts import run_pesto_bench_v3_6 as p36  # noqa: E402

BLIND_DIR = WORK_DIR / "v3_6" / "blind_2024_2026"
CFG_V36 = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_6.json"


def _build_geom_from_apo_pdb(apo_pdb: Path, target_chain: str) -> dict[str, Any]:
    st = PDBParser(QUIET=True).get_structure("a", str(apo_pdb))[0]
    xyz, upos = [], []
    if target_chain in st:
        for res in st[target_chain]:
            if res.id[0] == " " and "CA" in res:
                xyz.append(np.asarray(res["CA"].get_coord(), dtype=float))
                upos.append(int(res.id[1]))
    arr = np.vstack(xyz) if xyz else np.zeros((0, 3), dtype=float)
    wcn = compute_wcn(arr) if len(arr) > 1 else np.zeros(len(arr), dtype=float)
    return {"xyz": arr, "upos": np.asarray(upos, dtype=int), "wcn": wcn}


def _pockets_to_rprob(pks: list[dict[str, Any]], geom: dict[str, Any], radius_A: float = 8.0) -> dict[int, float]:
    xyz = geom["xyz"]
    upos = geom["upos"]
    if len(xyz) == 0 or not pks:
        return {}
    out = {int(u): 0.0 for u in upos}
    max_s = max([float(p.get("score", 0.0) or 0.0) for p in pks] + [1e-3])
    for rk, pk in enumerate(pks[:10], start=1):
        c = np.asarray(pk["center"], dtype=float)
        prob = float(pk.get("probability") or min(0.99, float(pk.get("score", 0.0) or 0.0) / max_s * 0.85 + 0.10 / rk))
        ds = np.linalg.norm(xyz - c[None, :], axis=1)
        for u, d in zip(upos, ds):
            if d <= radius_A:
                w = prob * float(np.exp(-0.5 * (d / 5.0) ** 2))
                if w > out[int(u)]:
                    out[int(u)] = w
    return out


def _map_res_probs_by_nearest(res_cens: np.ndarray, res_probs: np.ndarray, geom: dict[str, Any]) -> dict[int, float]:
    if len(res_cens) == 0 or len(geom["xyz"]) == 0:
        return {}
    tree = cKDTree(res_cens)
    ds, idxs = tree.query(geom["xyz"], k=1)
    out = {}
    for u, d, idx in zip(geom["upos"], ds, idxs):
        out[int(u)] = float(res_probs[int(idx)]) if d <= 4.0 else 0.0
    return out


def _cluster_pesto_pockets(res_cens: np.ndarray, res_probs: np.ndarray, max_sites: int = 8) -> list[dict[str, Any]]:
    if len(res_cens) == 0:
        return []
    m = res_probs >= 0.30
    if m.sum() < 3:
        top = np.argsort(-res_probs)[: min(12, len(res_probs))]
        m = np.zeros(len(res_probs), dtype=bool)
        m[top] = True
    pts, prs = res_cens[m], res_probs[m]
    order = np.argsort(-prs)
    clusters = []
    for i in order:
        c = pts[i]
        placed = False
        for cl in clusters:
            if float(np.linalg.norm(c - cl["center"])) <= 10.0:
                cl["pts"].append(c); cl["prs"].append(float(prs[i]))
                ws = np.asarray(cl["prs"], dtype=float)
                cl["center"] = (np.vstack(cl["pts"]) * ws[:, None]).sum(axis=0) / ws.sum()
                placed = True
                break
        if not placed:
            clusters.append({"pts": [c], "prs": [float(prs[i])], "center": c.copy()})
    sites = [{"center": cl["center"], "score": float(np.sum(np.asarray(cl["prs"]) ** 2))} for cl in clusters]
    sites.sort(key=lambda d: -d["score"])
    return sites[:max_sites]


def _pk_center(p: dict[str, Any]) -> np.ndarray:
    if "center" in p and p["center"] is not None:
        return np.asarray(p["center"], dtype=float)
    return np.array([float(p["center_x"]), float(p["center_y"]), float(p["center_z"])], dtype=float)


def _eval_one_method(pks: list[dict[str, Any]], rprob: dict[int, float], lig_atoms: np.ndarray, gt_upos: set[int], all_upos: list[int]) -> dict[str, Any]:
    pm = s32._eval_pocket_list(pks, lig_atoms) if pks else {"t1_4": 0, "t3_4": 0, "t1_5": 0, "t3_5": 0}
    auc, ap = s32._compute_residue_metrics_for_target(gt_upos, all_upos, rprob) if rprob else (float("nan"), float("nan"))
    return {**pm, "auroc": auc, "auprc": ap}


def _mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n11 = int(((a == 1) & (b == 1)).sum())
    n00 = int(((a == 0) & (b == 0)).sum())
    p = float(binomtest(min(n10, n01), n10 + n01, 0.5, alternative="two-sided").pvalue) if (n10 + n01) > 0 else 1.0
    return {"wins": n10, "losses": n01, "both_hit": n11, "both_miss": n00, "p": p}


def _boot_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 20000, seed: int = 1729) -> tuple[float, float, float]:
    m = np.isfinite(a) & np.isfinite(b)
    d = np.asarray(a[m] - b[m], dtype=float)
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return round(float(d.mean()), 4), round(float(np.quantile(ms, 0.025)), 4), round(float(np.quantile(ms, 0.975)), 4)


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(6)
    items = pickle.load((BLIND_DIR / "blind_panel_items.pkl").open("rb"))
    print(f"[Blind2024-2026 Eval] Single-shot evaluation on N={len(items)} strictly <30% family-disjoint targets (CPU-only)", flush=True)
    assert _p2rank_available(), "P2Rank 2.5.1 must be available"

    prod_ranker = EvoPocketRanker(config_path=CFG_V36)
    esm_head = ESM2CrypticHead(DEFAULT_ESM2_HEAD_NPZ)
    assert esm_head.loaded
    from torch_geometric.nn import GATv2Conv

    grasp_model = g35.GAT_model(
        input_dim=60, hidden_dim=64, output_dim=2, weight_groups=1, group_layers=12,
        GAT_heads=4, drop_prob=0.1, GAT_aggr="multi",
        GAT_fill_value=torch.Tensor([0, 0, 0, 0, 0, 0, 1]), GAT_style=GATv2Conv,
    )
    grasp_model.load_state_dict(torch.load(str(g35.GRASP_CKPT), map_location="cpu", weights_only=False))
    grasp_model.eval()

    pesto_model = p34.Model(p34.config_model)
    pesto_model.load_state_dict(torch.load(str(p34.SAVE_PATH / "model_ckpt.pt"), map_location="cpu", weights_only=False))
    pesto_model.eval()

    methods = ["P2Rank_Apo", "pyKVFinder_Apo", "PeSTo_Apo", "GrASP_Apo", "ESM2_pLM_NN", "EvoPocketRanker_Offline_NoGate", "EvoPocketRanker_Offline"]
    timings = {m: 0.0 for m in methods}
    coverage = {m: 0 for m in methods}
    per_target_rows = []
    p2r_dir = ensure_dir(BLIND_DIR / "p2rank_out")
    cache_dir = ensure_dir(BLIND_DIR / "eval_cache")

    for idx, it in enumerate(items, start=1):
        nm = it["name"]
        c_file = cache_dir / f"{nm}.json"
        if c_file.exists():
            cached = json.loads(c_file.read_text(encoding="utf-8"))
            per_target_rows.append(cached["row"])
            for m, dt in cached.get("timings", {}).items():
                timings[m] += float(dt)
            for m, cv in cached.get("coverage", {}).items():
                coverage[m] += int(cv)
            if idx % 10 == 0 or idx == len(items):
                row = cached["row"]
                print(f"  [{idx:2d}/{len(items)}] {nm} (cached) | P2R_T3={row['P2Rank_Apo_t3_4']} GrASP_T3={row['GrASP_Apo_t3_4']} Evo_T3={row['EvoPocketRanker_Offline_t3_4']}", flush=True)
            continue

        t_item = {m: 0.0 for m in methods}
        c_item = {m: 0 for m in methods}
        apo_pdb = Path(it["apo_pdb"])
        lig = np.asarray(it["lig_atoms"], dtype=float)
        gt_set = set(int(u) for u in it["gt_upos"])
        all_upos = [int(u) for u in it["all_upos"]]
        geom = _build_geom_from_apo_pdb(apo_pdb, it["apo_chain"])

        # 1. P2Rank_Apo
        ts = time.time()
        p2_out = p2r_dir / nm
        p2_pks = _detect_pockets_p2rank(apo_pdb, p2_out)
        apo_pks_h = [{"center": _pk_center(p), "score": float(p.get("score", 0.0) or 0.0), "probability": float(p.get("probability", 0.0) or 0.0), "interchain_frac": float(p.get("interchain_frac", 0.0) or 0.0)} for p in p2_pks]
        rmap_apo = {(it["apo_chain"], int(u)): int(u) for u in all_upos}
        _, apo_rprob = b2._read_p2rank_outputs(apo_pdb, p2_out, rmap_apo)
        if not apo_rprob:
            apo_rprob = _pockets_to_rprob(apo_pks_h, geom)
        t_item["P2Rank_Apo"] = time.time() - ts
        if apo_pks_h:
            c_item["P2Rank_Apo"] = 1

        # 2. pyKVFinder_Apo
        ts = time.time()
        st_m = PDBParser(QUIET=True).get_structure("a", str(apo_pdb))[0]
        rsa_df = _compute_structure_rsa_from_model(st_m)
        kv_raw = _detect_cavities_pykvfinder(apo_pdb, rsa_df, step=0.8)
        kv_pks_h = [{"center": _pk_center(p), "score": float(p.get("volume", p.get("score", 0.0)) or 0.0), "interchain_frac": 0.0} for p in kv_raw]
        kv_rprob = _pockets_to_rprob(kv_pks_h, geom)
        t_item["pyKVFinder_Apo"] = time.time() - ts
        if kv_pks_h:
            c_item["pyKVFinder_Apo"] = 1

        # 3. GrASP_Apo (full untruncated + official site_metrics.py atom clustering)
        ts = time.time()
        gr_pks_h, gr_rprob = [], {}
        try:
            gr = g36._run_grasp_single_full(apo_pdb, grasp_model)
            gr_pks_h = [{"center": np.asarray(s["center_apo"], dtype=float), "score": float(s["score"])} for s in gr["atom_sites"]]
            gr_rprob = _map_res_probs_by_nearest(gr["res_cens"], gr["res_probs"], geom)
            c_item["GrASP_Apo"] = 1
        except Exception as exc:
            print(f"  [WARN GrASP {nm}] {exc}", flush=True)
        t_item["GrASP_Apo"] = time.time() - ts

        # 4. PeSTo_Apo (full untruncated CPU)
        ts = time.time()
        ps_pks_h, ps_rprob = [], {}
        try:
            rc, rp = p36._run_pesto_full_cpu(apo_pdb, pesto_model)
            ps_pks_h = _cluster_pesto_pockets(rc, rp)
            ps_rprob = _map_res_probs_by_nearest(rc, rp, geom)
            c_item["PeSTo_Apo"] = 1
        except Exception as exc:
            print(f"  [WARN PeSTo {nm}] {exc}", flush=True)
        t_item["PeSTo_Apo"] = time.time() - ts

        # 5. ESM2_pLM_NN (CPU-only to leave RTX 4050 100% free for OpenMM MD!)
        ts = time.time()
        emb, est = get_cached_esm2_embeddings_with_status(it["seq"], allow_compute=True, use_fp16_gpu=False)
        esm_rprob = {}
        if emb is not None and len(emb) == len(all_upos):
            pr = esm_head.predict_proba(emb)
            esm_rprob = {int(u): float(p) for u, p in zip(all_upos, pr)}
            c_item["ESM2_pLM_NN"] = 1
        t_item["ESM2_pLM_NN"] = time.time() - ts

        # 6. Frozen EvoPocketRanker_Offline (Gate ON & Gate OFF, zero test touching!)
        ts = time.time()
        it_eval = {
            "name": nm, "apo_pks_h": apo_pks_h, "af_pks_h": [], "kv_pks_h": kv_pks_h,
            "rep_pks_h": [], "pred_pks_h": [], "apo_rprob": apo_rprob, "af_rprob": {},
            "kv_rprob": kv_rprob, "rep_rprob": {}, "pred_rprob": {}, "all_upos": all_upos,
        }
        cls = s36._extract_v36_clusters(it_eval, esm_rprob, None, geom, use_diffdock=False)
        pk_on = prod_ranker.rank_multistate_clusters(cls, use_diffdock=False)
        if cls:
            X = np.vstack([np.asarray(c["feat"], dtype=np.float64) for c in cls])
            p_cb = prod_ranker.predict_monomer_cryptic_prob(X, use_diffdock=False)
            pk_off = sorted([{"center": c["center"], "score": float(pr)} for c, pr in zip(cls, p_cb)], key=lambda d: -d["score"])
        else:
            pk_off = []
        max_apo = max([float(p["score"]) for p in apo_pks_h] + [0.0])
        n_c2 = sum(1 for p in apo_pks_h[:3] if float(p.get("interchain_frac", 0.0)) >= 0.5)
        is_c2 = (n_c2 >= 1 and max_apo >= 3.0) or (len(apo_pks_h) >= 14 and max_apo >= 12.0)
        rp_ev = prod_ranker.score_residues(
            all_upos, p2rank_apo=apo_rprob, p2rank_afdb={}, esm2_cryptic=esm_rprob,
            kv_apo=kv_rprob, repack_apo={}, pred_apo={}, diffdock_apo=None,
            is_oligomer=is_c2, has_repack=False, use_diffdock=False,
        )
        t_item["EvoPocketRanker_Offline"] = time.time() - ts
        if pk_on:
            c_item["EvoPocketRanker_Offline"] = 1
            c_item["EvoPocketRanker_Offline_NoGate"] = 1

        row = {"name": nm, "uniprot": it["uniprot"], "apo_id": it["apo_id"], "holo_id": it["holo_id"], "lig_ccd": it["lig_ccd"], "max_pident_to_prior": it["max_pident_to_prior"]}
        for mname, pks_m, rp_m in [
            ("P2Rank_Apo", apo_pks_h, apo_rprob),
            ("pyKVFinder_Apo", kv_pks_h, kv_rprob),
            ("PeSTo_Apo", ps_pks_h, ps_rprob),
            ("GrASP_Apo", gr_pks_h, gr_rprob),
            ("ESM2_pLM_NN", [], esm_rprob),
            ("EvoPocketRanker_Offline_NoGate", pk_off, rp_ev),
            ("EvoPocketRanker_Offline", pk_on, rp_ev),
        ]:
            ev = _eval_one_method(pks_m, rp_m, lig, gt_set, all_upos)
            for k in ("t1_4", "t3_4", "t1_5", "t3_5", "auroc", "auprc"):
                row[f"{mname}_{k}"] = round(ev[k], 4) if isinstance(ev[k], float) and np.isfinite(ev[k]) else ev[k]
        for m in methods:
            timings[m] += t_item[m]
            coverage[m] += c_item[m]
        c_file.write_text(json.dumps({"row": row, "timings": t_item, "coverage": c_item}), encoding="utf-8")
        per_target_rows.append(row)
        if idx % 10 == 0 or idx == len(items):
            print(f"  [{idx:2d}/{len(items)}] {nm} | P2R_T3={row['P2Rank_Apo_t3_4']} GrASP_T3={row['GrASP_Apo_t3_4']} Evo_T3={row['EvoPocketRanker_Offline_t3_4']} | P2R_AUC={row['P2Rank_Apo_auroc']} Evo_AUC={row['EvoPocketRanker_Offline_auroc']}", flush=True)

    df = pd.DataFrame(per_target_rows)
    df.to_csv(RESULTS_DIR / "blind_2024_2026_per_target_v3_6.csv", index=False)

    summary_methods = {}
    for m in methods:
        summary_methods[m] = {
            "n_targets": len(df),
            "coverage_n": coverage[m],
            "wall_s_total": round(timings[m], 2),
            "top1_dca4_pct": round(100.0 * float(df[f"{m}_t1_4"].mean()), 2) if m != "ESM2_pLM_NN" else None,
            "top3_dca4_pct": round(100.0 * float(df[f"{m}_t3_4"].mean()), 2) if m != "ESM2_pLM_NN" else None,
            "top3_dca5_pct": round(100.0 * float(df[f"{m}_t3_5"].mean()), 2) if m != "ESM2_pLM_NN" else None,
            "per_protein_auroc_mean": round(float(df[f"{m}_auroc"].mean()), 4),
            "per_protein_auprc_mean": round(float(df[f"{m}_auprc"].mean()), 4),
        }

    # Paired tests vs P2Rank_Apo, GrASP_Apo, PeSTo_Apo
    paired = {}
    for base in ("P2Rank_Apo", "GrASP_Apo", "PeSTo_Apo", "pyKVFinder_Apo"):
        mc4 = _mcnemar_exact(df["EvoPocketRanker_Offline_t3_4"].to_numpy(int), df[f"{base}_t3_4"].to_numpy(int))
        mc5 = _mcnemar_exact(df["EvoPocketRanker_Offline_t3_5"].to_numpy(int), df[f"{base}_t3_5"].to_numpy(int))
        d4 = _boot_diff(df["EvoPocketRanker_Offline_t3_4"].to_numpy(float) * 100.0, df[f"{base}_t3_4"].to_numpy(float) * 100.0)
        da = _boot_diff(df["EvoPocketRanker_Offline_auroc"].to_numpy(float), df[f"{base}_auroc"].to_numpy(float))
        dp = _boot_diff(df["EvoPocketRanker_Offline_auprc"].to_numpy(float), df[f"{base}_auprc"].to_numpy(float))
        diff_auc = df["EvoPocketRanker_Offline_auroc"].to_numpy(float) - df[f"{base}_auroc"].to_numpy(float)
        diff_auc = diff_auc[np.isfinite(diff_auc)]
        w_auc = float(wilcoxon(diff_auc).pvalue) if len(diff_auc) >= 5 and np.any(np.abs(diff_auc) > 1e-12) else 1.0
        paired[f"Offline_vs_{base}"] = {
            "mcnemar_top3_4A": mc4,
            "mcnemar_top3_5A": mc5,
            "delta_top3_4A_pp_boot95": d4,
            "delta_auroc_boot95": da,
            "wilcoxon_auroc_p": float(w_auc),
            "delta_auprc_boot95": dp,
        }

    out_doc = {
        "protocol": "results/pocket_eval_protocol_v3_6.md",
        "model_config": "data/models/evopocket_ranker_v3_6.json",
        "n_independent_families": len(df),
        "max_pident_to_prior_max": float(df["max_pident_to_prior"].max()),
        "methods": summary_methods,
        "paired_tests": paired,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_DIR / "blind_2024_2026_benchmark_v3_6.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("\n=== PRE-REGISTERED BLIND 2024-2026 BENCHMARK (N={} UNSEEN <30% FAMILIES) ===".format(len(df)))
    for m, v in summary_methods.items():
        print(f"  {m:32s} T1_4={str(v['top1_dca4_pct']):>6s}%  T3_4={str(v['top3_dca4_pct']):>6s}%  T3_5={str(v['top3_dca5_pct']):>6s}%  AUROC={v['per_protein_auroc_mean']:.4f}  AUPRC={v['per_protein_auprc_mean']:.4f}  cov={v['coverage_n']}/{len(df)}  t={v['wall_s_total']}s")
    print("\nPaired tests:", json.dumps(paired, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
