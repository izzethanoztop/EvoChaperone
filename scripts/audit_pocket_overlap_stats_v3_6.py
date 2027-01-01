"""Track B & C (v3.6.0): Overlap-Stratified & Holm-Adjusted Pocket Evaluation (20,000-Resample Paired Bootstrap).

Produces `results/benchmark_sota_v3_6_overlap_stratified.csv` and `results/benchmark_sota_v3_6_stats_audit.json`
reporting exact equal-UniProt metrics across:
  - CryptoBench_Test (N=160 / 160 UP; plus 144 strictly <30% BLASTP to train)
  - ASBench+Chaperones Full (N=95 / 67 UP)
  - ASBench+Chaperones Excl. 14 Train-Overlapping UP (53 UP)
  - ASBench+Chaperones Excl. Train + 5 CryptoBench-Test UP (48 UP)
  - ASBench+Chaperones Strictly <30% BLASTP Family-Disjoint from Train (31 UP)
  - ASBench+Chaperones Strictly <30% BLASTP Family-Disjoint from Train+CBTest (21 UP)
  - Curated_Chaperones Subset (N=38 / 22 UP; explicitly labeled as a subset of ASBench+Chaperones!)
  - Curated_Chaperones Excl. 4 Train-Overlapping UP (18 UP)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evochaperone.config import RESULTS_DIR  # noqa: E402


def _mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n_disc = n10 + n01
    p = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"wins_a": n10, "wins_b": n01, "p": p}


def _paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 20000, seed: int = 1729) -> tuple[float, float, float]:
    m = np.isfinite(a) & np.isfinite(b)
    d = np.asarray(a[m] - b[m], dtype=float)
    if len(d) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.ones(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def _eval_slice(
    label: str,
    df_sub: pd.DataFrame,
    *,
    is_single_complex_per_up: bool = False,
) -> dict[str, Any]:
    # Equal-UniProt aggregation first (eliminates target-level pseudoreplication)
    up_cols = [
        "P2Rank_AFDB_t3_4", "P2Rank_Apo_t1_4", "P2Rank_Apo_t3_4", "P2Rank_Apo_t3_5", "P2Rank_Apo_auroc", "P2Rank_Apo_auprc",
        "GrASP_Apo_t3_4", "GrASP_Apo_auroc", "PeSTo_Apo_t3_4", "PeSTo_Apo_auroc",
        "EvoPocketRanker_Offline_NoGate_t3_4", "EvoPocketRanker_Offline_NoGate_t3_5",
        "EvoPocketRanker_Offline_t1_4", "EvoPocketRanker_Offline_t3_4", "EvoPocketRanker_Offline_t3_5",
        "EvoPocketRanker_Offline_auroc", "EvoPocketRanker_Offline_auprc",
    ]
    for c_opt in ("P2Rank_Apo_auroc_common", "EvoPocketRanker_Offline_auroc_common"):
        if c_opt in df_sub.columns:
            up_cols.append(c_opt)
    g = df_sub.groupby("uniprot", as_index=False)[up_cols].mean()
    n_up = len(g)
    n_cx = len(df_sub)

    off_t3_4 = g["EvoPocketRanker_Offline_t3_4"].to_numpy(dtype=float)
    apo_t3_4 = g["P2Rank_Apo_t3_4"].to_numpy(dtype=float)
    off_t3_5 = g["EvoPocketRanker_Offline_t3_5"].to_numpy(dtype=float)
    apo_t3_5 = g["P2Rank_Apo_t3_5"].to_numpy(dtype=float)
    off_t1_4 = g["EvoPocketRanker_Offline_t1_4"].to_numpy(dtype=float)
    apo_t1_4 = g["P2Rank_Apo_t1_4"].to_numpy(dtype=float)
    off_auc = g["EvoPocketRanker_Offline_auroc"].to_numpy(dtype=float)
    apo_auc = g["P2Rank_Apo_auroc"].to_numpy(dtype=float)
    off_ap = g["EvoPocketRanker_Offline_auprc"].to_numpy(dtype=float)
    apo_ap = g["P2Rank_Apo_auprc"].to_numpy(dtype=float)
    grasp_t3_4 = g["GrASP_Apo_t3_4"].to_numpy(dtype=float)
    pesto_t3_4 = g["PeSTo_Apo_t3_4"].to_numpy(dtype=float)

    d_t3_4, lo_t3_4, hi_t3_4 = _paired_bootstrap_diff(off_t3_4 * 100.0, apo_t3_4 * 100.0)
    d_t3_5, lo_t3_5, hi_t3_5 = _paired_bootstrap_diff(off_t3_5 * 100.0, apo_t3_5 * 100.0)
    d_auc, lo_auc, hi_auc = _paired_bootstrap_diff(off_auc, apo_auc)
    d_ap, lo_ap, hi_ap = _paired_bootstrap_diff(off_ap, apo_ap)
    d_gr, lo_gr, hi_gr = _paired_bootstrap_diff(off_t3_4 * 100.0, grasp_t3_4 * 100.0)

    # Exact McNemar if 1 complex per UniProt, else paired bootstrap / Wilcoxon on equal-UniProt means
    if is_single_complex_per_up or n_cx == n_up:
        mc4 = _mcnemar_exact(np.round(off_t3_4), np.round(apo_t3_4))
        mc5 = _mcnemar_exact(np.round(off_t3_5), np.round(apo_t3_5))
        mc1 = _mcnemar_exact(np.round(off_t1_4), np.round(apo_t1_4))
        mc_gr = _mcnemar_exact(np.round(off_t3_4), np.round(grasp_t3_4))
        mc_ps = _mcnemar_exact(np.round(off_t3_4), np.round(pesto_t3_4))
        p_t3_4, w4, l4 = mc4["p"], mc4["wins_a"], mc4["wins_b"]
        p_t3_5, w5, l5 = mc5["p"], mc5["wins_a"], mc5["wins_b"]
        p_t1_4 = mc1["p"]
        p_gr = mc_gr["p"]
        p_ps = mc_ps["p"]
        holm_4_5 = _holm_bonferroni([p_t3_4, p_t3_5])
    else:
        def _w_p(x, y):
            diff = x - y
            if np.all(np.abs(diff) < 1e-12):
                return 1.0
            return float(wilcoxon(diff, alternative="two-sided").pvalue)
        p_t3_4, w4, l4 = _w_p(off_t3_4, apo_t3_4), int((off_t3_4 > apo_t3_4 + 1e-9).sum()), int((off_t3_4 < apo_t3_4 - 1e-9).sum())
        p_t3_5, w5, l5 = _w_p(off_t3_5, apo_t3_5), int((off_t3_5 > apo_t3_5 + 1e-9).sum()), int((off_t3_5 < apo_t3_5 - 1e-9).sum())
        p_t1_4 = _w_p(off_t1_4, apo_t1_4)
        p_gr = _w_p(off_t3_4, grasp_t3_4)
        p_ps = _w_p(off_t3_4, pesto_t3_4)
        holm_4_5 = _holm_bonferroni([p_t3_4, p_t3_5])

    def _wilc(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        dd = x[m] - y[m]
        return 1.0 if len(dd) < 3 or np.all(np.abs(dd) < 1e-12) else float(wilcoxon(dd, alternative="two-sided").pvalue)

    return {
        "slice": label,
        "n_complexes": n_cx,
        "n_unique_uniprots": n_up,
        "afdb_t3_4_pct": round(100.0 * float(g["P2Rank_AFDB_t3_4"].mean()), 2),
        "p2rank_apo_t3_4_pct": round(100.0 * float(apo_t3_4.mean()), 2),
        "offline_nogate_t3_4_pct": round(100.0 * float(g["EvoPocketRanker_Offline_NoGate_t3_4"].mean()), 2),
        "offline_t3_4_pct": round(100.0 * float(off_t3_4.mean()), 2),
        "delta_t3_4_pp": round(d_t3_4, 2),
        "delta_t3_4_ci95_lo": round(lo_t3_4, 2),
        "delta_t3_4_ci95_hi": round(hi_t3_4, 2),
        "wins_losses_t3_4": f"{w4}/{l4}",
        "p_t3_4_vs_apo": float(p_t3_4),
        "p_t3_4_holm2": float(holm_4_5[0]),
        "p2rank_apo_t3_5_pct": round(100.0 * float(apo_t3_5.mean()), 2),
        "offline_t3_5_pct": round(100.0 * float(off_t3_5.mean()), 2),
        "delta_t3_5_pp": round(d_t3_5, 2),
        "delta_t3_5_ci95_lo": round(lo_t3_5, 2),
        "delta_t3_5_ci95_hi": round(hi_t3_5, 2),
        "wins_losses_t3_5": f"{w5}/{l5}",
        "p_t3_5_vs_apo": float(p_t3_5),
        "p_t3_5_holm2": float(holm_4_5[1]),
        "grasp_t3_4_pct": round(100.0 * float(grasp_t3_4.mean()), 2),
        "p_vs_grasp_t3_4": float(p_gr),
        "pesto_t3_4_pct": round(100.0 * float(pesto_t3_4.mean()), 2),
        "p_vs_pesto_t3_4": float(p_ps),
        "p2rank_apo_auroc": round(float(np.nanmean(apo_auc)), 4),
        "offline_auroc": round(float(np.nanmean(off_auc)), 4),
        "delta_auroc": round(d_auc, 4),
        "delta_auroc_ci95_lo": round(lo_auc, 4),
        "delta_auroc_ci95_hi": round(hi_auc, 4),
        "p_auroc_vs_apo": float(_wilc(off_auc, apo_auc)),
        "p2rank_apo_auprc": round(float(np.nanmean(apo_ap)), 4),
        "offline_auprc": round(float(np.nanmean(off_ap)), 4),
        "delta_auprc": round(d_ap, 4),
        "delta_auprc_ci95_lo": round(lo_ap, 4),
        "delta_auprc_ci95_hi": round(hi_ap, 4),
        "p_auprc_vs_apo": float(_wilc(off_ap, apo_ap)),
        "p2rank_apo_auroc_common": round(float(np.nanmean(g["P2Rank_Apo_auroc_common"].to_numpy(dtype=float))), 4) if "P2Rank_Apo_auroc_common" in g.columns else np.nan,
        "offline_auroc_common": round(float(np.nanmean(g["EvoPocketRanker_Offline_auroc_common"].to_numpy(dtype=float))), 4) if "EvoPocketRanker_Offline_auroc_common" in g.columns else np.nan,
        "p_auroc_common_vs_apo": float(_wilc(g["EvoPocketRanker_Offline_auroc_common"].to_numpy(dtype=float), g["P2Rank_Apo_auroc_common"].to_numpy(dtype=float))) if ("EvoPocketRanker_Offline_auroc_common" in g.columns and "P2Rank_Apo_auroc_common" in g.columns) else np.nan,
    }


def main() -> int:
    pt = pd.read_csv(RESULTS_DIR / "benchmark_sota_v3_6_per_target.csv")
    man = pd.read_csv(RESULTS_DIR / "pocket_split_manifest_v3_6.csv")

    cb_man = man[man["in_cb_test"]].set_index("name")
    ext_man = man[man["in_external_panel"]].set_index("name")

    cb = pt[pt["dataset"] == "CryptoBench_Test"].copy()
    cb["train_overlap_type"] = cb["name"].map(cb_man["train_overlap_type"])
    ext = pt[pt["dataset"] == "ASBench_Chaperones"].copy()
    ext["train_overlap_type"] = ext["name"].map(ext_man["train_overlap_type"])
    ext["cb_test_overlap_type"] = ext["name"].map(ext_man["cb_test_overlap_type"])

    rows = [
        _eval_slice("CryptoBench_Test_All (N=160/160 UP)", cb, is_single_complex_per_up=True),
        _eval_slice("CryptoBench_Test_StrictLt30pctTrain (N=144/144 UP)", cb[cb["train_overlap_type"] == "none"], is_single_complex_per_up=True),
        _eval_slice("External_All (N=95/67 UP)", ext),
        _eval_slice("External_ExclTrainUP (53 UP)", ext[ext["train_overlap_type"] != "exact_uniprot"]),
        _eval_slice("External_ExclTrainAndCBTestUP (48 UP)", ext[(ext["train_overlap_type"] != "exact_uniprot") & (ext["cb_test_overlap_type"] != "exact_uniprot")]),
        _eval_slice("External_StrictLt30pctTrain (31 UP)", ext[ext["train_overlap_type"] == "none"]),
        _eval_slice("External_StrictLt30pctTrainAndCBTest (21 UP)", ext[(ext["train_overlap_type"] == "none") & (ext["cb_test_overlap_type"] == "none")]),
        _eval_slice("Subset_CuratedChaperones_All (38/22 UP)", ext[ext["source"] == "Curated_Chaperone"]),
        _eval_slice("Subset_CuratedChaperones_ExclTrainUP (18 UP)", ext[(ext["source"] == "Curated_Chaperone") & (ext["train_overlap_type"] != "exact_uniprot")]),
    ]
    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "benchmark_sota_v3_6_overlap_stratified.csv", index=False)
    print(out_df[[
        "slice", "n_unique_uniprots", "p2rank_apo_t3_4_pct", "offline_t3_4_pct", "delta_t3_4_pp", "wins_losses_t3_4", "p_t3_4_vs_apo", "p_t3_4_holm2",
        "offline_t3_5_pct", "p_t3_5_vs_apo", "p2rank_apo_auroc", "offline_auroc", "delta_auroc", "delta_auroc_ci95_lo", "delta_auroc_ci95_hi",
    ]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
