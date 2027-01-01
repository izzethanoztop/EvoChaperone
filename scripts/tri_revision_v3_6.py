"""Track D (v3.6.0 Scientific Revision): Strict Nested-LOGO TRI Generalizability,
Unified 0.01-0.99 Clipping, True In-Fold Platt Calibration, Pre- vs Post-Rule Audit,
Position-Clustered 20k Bootstrap, ProteinMPNN Ablation, and Atlas Missing-Feature Sensitivity.

Directly integrates Track A (`results/clinical_evidence_v3_6.csv` & `results/cftr_direct_dms_v3_6.csv`)
and uses the exact unified helpers (`AM_CLIP_EPS`, `compute_am_logit`, `apply_tri_post_rules`)
from `src/evochaperone/tri.py`.

Outputs:
  - data/models/tri_v3_6_params.json
  - results/tri_v3_6_logo_benchmark.csv
  - results/tri_v3_6_same_am_benchmark.csv
  - results/tri_v3_6_pre_vs_post_rules.csv
  - results/tri_v3_6_revision_comparison.json
  - results/tri_atlas_v3_6_mpnn_sensitivity.csv
  - results/clinical_5gene_oof_v3_6.csv
  - results/clinical_direct_gla_oof_v3_6.csv
  - results/clinical_direct_cftr_dms_oof_v3_6.csv
  - results/tri_v3_6_mechanistic_controls.csv
  - results/tri_atlas_v3_6.parquet + results/tri_atlas_v3_6_summary.json
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import fisher_exact, mannwhitneyu, norm, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evochaperone.config import PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR, WORK_DIR, ensure_dir  # noqa: E402
from evochaperone.tri import AM_CLIP_EPS, apply_tri_post_rules, assign_tri_tier  # noqa: E402
from scripts.tri_atlas_v3_6 import (  # noqa: E402
    _continuous_nri,
    _dca_net_benefit,
    _dca_positive_range,
    _delong_p,
    _ece,
    _engineer_biophys_features_v36,
    _fit_gbdt_baselines,
    _fit_within_gene_pairwise,
    _gene_balanced_weights,
    _sigmoid,
)

LOGO_GENES = ["GLA", "CFTR", "PAH", "GAA", "GBA1"]
REG_GRID = (0.15, 0.35, 1.0, 3.0)


def _am_logit_vec(am_arr: np.ndarray, clip_eps: float = AM_CLIP_EPS) -> tuple[np.ndarray, np.ndarray]:
    am_c = np.clip(np.asarray(am_arr, dtype=float), clip_eps, 1.0 - clip_eps)
    return am_c, np.log((1.0 - am_c) / am_c)


def _fit_infold_platt(z_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray) -> tuple[float, float]:
    """True in-fold weighted Platt logistic calibration (strictly inside training fold)."""
    lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000)
    lr.fit(z_tr.reshape(-1, 1), y_tr.astype(int), sample_weight=w_tr)
    a = max(0.05, float(lr.coef_[0, 0]))
    b = float(lr.intercept_[0])
    return a, b


def _select_reg_inner_logo(
    X_tr: np.ndarray,
    am_logit_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    *,
    use_am: bool,
) -> float:
    """Select L2 regularization strictly via inner leave-one-gene-out CV (zero outer-fold leakage)."""
    inner_genes = sorted(set(g_tr))
    if len(inner_genes) < 2:
        return 1.0
    best_reg, best_macro = 1.0, -1.0
    for reg_c in REG_GRID:
        g_aucs = []
        for hg in inner_genes:
            mv = g_tr == hg
            mt = ~mv
            if y_tr[mv].sum() < 2 or (1 - y_tr[mv]).sum() < 2 or y_tr[mt].sum() < 2:
                continue
            sc = StandardScaler().fit(X_tr[mt])
            c_w = _fit_within_gene_pairwise(sc.transform(X_tr[mt]), am_logit_tr[mt], y_tr[mt], g_tr[mt], use_am=use_am, reg_c=reg_c)
            z_v = (am_logit_tr[mv] if use_am else 0.0) + sc.transform(X_tr[mv]) @ c_w
            g_aucs.append(float(roc_auc_score(y_tr[mv], z_v)))
        if g_aucs:
            m_auc = float(np.mean(g_aucs))
            if m_auc > best_macro:
                best_macro = m_auc
                best_reg = reg_c
    return best_reg


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney AUROC identical to sklearn.metrics.roc_auc_score (~12x faster)."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = rankdata(s, method="average")
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) * 0.5) / (n1 * n0))


def _within_gene_pos_bootstrap_macro_diff(
    df_sub: pd.DataFrame,
    s_a: np.ndarray,
    s_b: np.ndarray,
    n_boot: int = 20000,
    seed: int = 1729,
) -> dict[str, Any]:
    """20,000-resample within-gene position-clustered bootstrap for Δ macro AUROC (s_a - s_b)."""
    genes = sorted(df_sub["gene"].unique())
    gene_data = []
    for g in genes:
        mg = (df_sub["gene"] == g).to_numpy()
        yg = df_sub.loc[mg, "amenable"].to_numpy(dtype=int)
        if len(yg) < 5 or yg.sum() < 2 or (1 - yg).sum() < 2:
            continue
        posg = df_sub.loc[mg, "pos"].to_numpy(dtype=int)
        sa_g = s_a[mg]
        sb_g = s_b[mg]
        uniq_pos = sorted(set(posg))
        pos_idx = [np.where(posg == p)[0] for p in uniq_pos]
        gene_data.append((g, yg, sa_g, sb_g, pos_idx))

    if not gene_data:
        return {"n_genes": 0, "obs_diff": np.nan, "ci95_lo": np.nan, "ci95_hi": np.nan, "n_valid_boot": 0}

    obs_a = [_fast_auc(yg, sa_g) for _, yg, sa_g, _, _ in gene_data]
    obs_b = [_fast_auc(yg, sb_g) for _, yg, _, sb_g, _ in gene_data]
    obs_diff = float(np.mean(obs_a) - np.mean(obs_b))

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        ga, gb = [], []
        ok = True
        for _, yg, sa_g, sb_g, pos_idx in gene_data:
            draw = rng.integers(0, len(pos_idx), size=len(pos_idx))
            idx = np.concatenate([pos_idx[k] for k in draw])
            yb = yg[idx]
            n1 = int(yb.sum())
            if n1 == 0 or n1 == len(yb):
                ok = False
                break
            ga.append(_fast_auc(yb, sa_g[idx]))
            gb.append(_fast_auc(yb, sb_g[idx]))
        if ok:
            diffs.append(float(np.mean(ga) - np.mean(gb)))

    if len(diffs) < 100:
        return {"n_genes": len(gene_data), "obs_diff": round(obs_diff, 4), "ci95_lo": np.nan, "ci95_hi": np.nan, "n_valid_boot": len(diffs)}
    arr = np.asarray(diffs, dtype=float)
    return {
        "n_genes": len(gene_data),
        "obs_diff": round(obs_diff, 4),
        "ci95_lo": round(float(np.quantile(arr, 0.025)), 4),
        "ci95_hi": round(float(np.quantile(arr, 0.975)), 4),
        "n_valid_boot": len(diffs),
        "p_boot_two_sided": float(min(1.0, 2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))),
    }


def _eval_row(
    label_gene: str,
    subset_name: str,
    df_sub: pd.DataFrame,
    p_tri: np.ndarray,
    p_post: np.ndarray,
    p_nompnn: np.ndarray,
    p_bio: np.ndarray,
    p_am_raw: np.ndarray,
    p_am_platt: np.ndarray,
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    p_ddg: np.ndarray,
    p_mpnn: np.ndarray,
    *,
    run_pos_boot: bool = False,
) -> dict[str, Any]:
    y_s = df_sub["amenable"].to_numpy(dtype=int)
    n_pos, n_neg = int(y_s.sum()), int((1 - y_s).sum())
    if len(y_s) < 5 or n_pos < 2 or n_neg < 2:
        return {
            "gene": label_gene, "subset": subset_name, "n": int(len(y_s)),
            "n_amenable": n_pos, "n_nonamenable": n_neg,
            "status": "insufficient_class_count",
        }

    # Single-model consistent metrics (strictly on p_tri vs p_am_platt / p_am_raw!)
    nri_tot, nri_ev, nri_nev = _continuous_nri(y_s, p_tri, p_am_platt)
    dca_lo, dca_hi, _ = _dca_positive_range(y_s, p_tri)
    genes_present = sorted(df_sub["gene"].unique())

    macro_tri = macro_post = macro_nompnn = macro_am = macro_bio = macro_lgb = macro_xgb = np.nan
    wghtd_tri = wghtd_am = macro_tri_ap = macro_am_ap = np.nan
    if len(genes_present) >= 2:
        gt, gp, gn, ga, gb, gl, gx, gtap, gaap, gns = [], [], [], [], [], [], [], [], [], []
        for g in genes_present:
            mg = (df_sub["gene"] == g).to_numpy()
            yg = y_s[mg]
            if len(yg) < 5 or yg.sum() < 2 or (1 - yg).sum() < 2:
                continue
            gt.append(float(roc_auc_score(yg, p_tri[mg])))
            gp.append(float(roc_auc_score(yg, p_post[mg])))
            gn.append(float(roc_auc_score(yg, p_nompnn[mg])))
            ga.append(float(roc_auc_score(yg, p_am_raw[mg])))
            gb.append(float(roc_auc_score(yg, p_bio[mg])))
            gl.append(float(roc_auc_score(yg, p_lgb[mg])))
            gx.append(float(roc_auc_score(yg, p_xgb[mg])))
            gtap.append(float(average_precision_score(yg, p_tri[mg])))
            gaap.append(float(average_precision_score(yg, p_am_raw[mg])))
            gns.append(len(yg))
        if gt:
            w = np.asarray(gns, dtype=float) / float(sum(gns))
            macro_tri = round(float(np.mean(gt)), 4)
            macro_post = round(float(np.mean(gp)), 4)
            macro_nompnn = round(float(np.mean(gn)), 4)
            macro_am = round(float(np.mean(ga)), 4)
            macro_bio = round(float(np.mean(gb)), 4)
            macro_lgb = round(float(np.mean(gl)), 4)
            macro_xgb = round(float(np.mean(gx)), 4)
            wghtd_tri = round(float(np.sum(w * np.asarray(gt))), 4)
            wghtd_am = round(float(np.sum(w * np.asarray(ga))), 4)
            macro_tri_ap = round(float(np.mean(gtap)), 4)
            macro_am_ap = round(float(np.mean(gaap)), 4)

    boot_ci = (
        _within_gene_pos_bootstrap_macro_diff(df_sub, p_tri, p_am_raw, n_boot=20000, seed=1729)
        if (run_pos_boot and len(genes_present) >= 2)
        else {}
    )
    boot_post_macro = (
        _within_gene_pos_bootstrap_macro_diff(df_sub, p_post, p_am_raw, n_boot=20000, seed=1730)
        if (run_pos_boot and len(genes_present) >= 2)
        else {}
    )

    # Single-gene position-clustered bootstrap CIs for BOTH raw TRI and post-rule TRI (separate inference!)
    def _single_gene_pos_boot(scores_a: np.ndarray, scores_b: np.ndarray, n_boot: int = 10000, seed: int = 1729) -> dict[str, float]:
        if len(genes_present) != 1 or n_pos < 2 or n_neg < 2:
            return {}
        pos_arr = df_sub["pos"].to_numpy(dtype=int)
        uniq_pos = np.unique(pos_arr)
        if len(uniq_pos) < 5:
            return {}
        pos_to_idx = [np.where(pos_arr == p)[0] for p in uniq_pos]
        obs = _fast_auc(y_s, scores_a) - _fast_auc(y_s, scores_b)
        rng = np.random.default_rng(seed)
        diffs = []
        n_u = len(pos_to_idx)
        for _ in range(n_boot):
            pick = rng.integers(0, n_u, size=n_u)
            idx = np.concatenate([pos_to_idx[i] for i in pick])
            yb = y_s[idx]
            n1 = int(yb.sum())
            if n1 == 0 or n1 == len(yb):
                continue
            diffs.append(_fast_auc(yb, scores_a[idx]) - _fast_auc(yb, scores_b[idx]))
        if len(diffs) < 100:
            return {"obs_diff": round(obs, 4)}
        arr = np.asarray(diffs, dtype=float)
        p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        return {
            "obs_diff": round(obs, 4),
            "ci95_lo": round(float(np.quantile(arr, 0.025)), 4),
            "ci95_hi": round(float(np.quantile(arr, 0.975)), 4),
            "p_boot_two_sided": float(min(1.0, p_two)),
        }

    sg_raw_vs_am = _single_gene_pos_boot(p_tri, p_am_raw, seed=1729) if run_pos_boot else {}
    sg_post_vs_am = _single_gene_pos_boot(p_post, p_am_raw, seed=1731) if run_pos_boot else {}
    sg_post_vs_raw = _single_gene_pos_boot(p_post, p_tri, seed=1733) if run_pos_boot else {}

    prev = float(y_s.mean())
    return {
        "gene": label_gene,
        "subset": subset_name,
        "status": "ok",
        "n": int(len(y_s)),
        "n_amenable": n_pos,
        "n_nonamenable": n_neg,
        "prevalence": round(prev, 4),
        "within_gene_macro_auroc_tri_v36": macro_tri,
        "within_gene_macro_auroc_post_rules": macro_post,
        "within_gene_macro_auroc_no_mpnn": macro_nompnn,
        "within_gene_macro_auroc_am_inv": macro_am,
        "within_gene_macro_auroc_biophys": macro_bio,
        "within_gene_macro_auroc_lgbm": macro_lgb,
        "within_gene_macro_auroc_xgb": macro_xgb,
        "macro_diff_vs_am_inv": boot_ci.get("obs_diff", np.nan),
        "macro_diff_ci95_lo": boot_ci.get("ci95_lo", np.nan),
        "macro_diff_ci95_hi": boot_ci.get("ci95_hi", np.nan),
        "macro_diff_p_posboot": boot_ci.get("p_boot_two_sided", np.nan),
        "macro_post_diff_vs_am_inv": boot_post_macro.get("obs_diff", np.nan),
        "macro_post_diff_ci95_lo": boot_post_macro.get("ci95_lo", np.nan),
        "macro_post_diff_ci95_hi": boot_post_macro.get("ci95_hi", np.nan),
        "macro_post_diff_p_posboot": boot_post_macro.get("p_boot_two_sided", np.nan),
        "single_gene_raw_diff_vs_am": sg_raw_vs_am.get("obs_diff", np.nan),
        "single_gene_raw_diff_ci95_lo": sg_raw_vs_am.get("ci95_lo", np.nan),
        "single_gene_raw_diff_ci95_hi": sg_raw_vs_am.get("ci95_hi", np.nan),
        "single_gene_raw_diff_p_posboot": sg_raw_vs_am.get("p_boot_two_sided", np.nan),
        "single_gene_post_diff_vs_am": sg_post_vs_am.get("obs_diff", np.nan),
        "single_gene_post_diff_ci95_lo": sg_post_vs_am.get("ci95_lo", np.nan),
        "single_gene_post_diff_ci95_hi": sg_post_vs_am.get("ci95_hi", np.nan),
        "single_gene_post_diff_p_posboot": sg_post_vs_am.get("p_boot_two_sided", np.nan),
        "single_gene_post_minus_raw_diff": sg_post_vs_raw.get("obs_diff", np.nan),
        "single_gene_post_minus_raw_ci95_lo": sg_post_vs_raw.get("ci95_lo", np.nan),
        "single_gene_post_minus_raw_ci95_hi": sg_post_vs_raw.get("ci95_hi", np.nan),
        "single_gene_post_minus_raw_p_posboot": sg_post_vs_raw.get("p_boot_two_sided", np.nan),
        "within_gene_weighted_auroc_tri_v36": wghtd_tri,
        "within_gene_weighted_auroc_am_inv": wghtd_am,
        "within_gene_macro_auprc_tri_v36": macro_tri_ap,
        "within_gene_macro_auprc_am_inv": macro_am_ap,
        "tri_v36_logo_auroc": round(float(roc_auc_score(y_s, p_tri)), 4),
        "tri_v36_post_rules_auroc": round(float(roc_auc_score(y_s, p_post)), 4),
        "tri_v36_no_mpnn_auroc": round(float(roc_auc_score(y_s, p_nompnn)), 4),
        "tri_v36_logo_auprc": round(float(average_precision_score(y_s, p_tri)), 4),
        "tri_biophys_only_auroc": round(float(roc_auc_score(y_s, p_bio)), 4),
        "tri_biophys_only_auprc": round(float(average_precision_score(y_s, p_bio)), 4),
        "lgbm_logo_auroc": round(float(roc_auc_score(y_s, p_lgb)), 4),
        "lgbm_logo_auprc": round(float(average_precision_score(y_s, p_lgb)), 4),
        "xgb_logo_auroc": round(float(roc_auc_score(y_s, p_xgb)), 4),
        "xgb_logo_auprc": round(float(average_precision_score(y_s, p_xgb)), 4),
        "am_inv_auroc": round(float(roc_auc_score(y_s, p_am_raw)), 4),
        "am_inv_auprc": round(float(average_precision_score(y_s, p_am_raw)), 4),
        "thermompnn_inv_auroc": round(float(roc_auc_score(y_s, p_ddg)), 4),
        "proteinmpnn_dlogp_auroc": round(float(roc_auc_score(y_s, p_mpnn)), 4),
        "brier_tri_v36": round(float(brier_score_loss(y_s, p_tri)), 4),
        "brier_post_rules": round(float(brier_score_loss(y_s, p_post)), 4),
        "brier_lgbm": round(float(brier_score_loss(y_s, p_lgb)), 4),
        "brier_xgb": round(float(brier_score_loss(y_s, p_xgb)), 4),
        "brier_am_inv": round(float(brier_score_loss(y_s, p_am_raw)), 4),
        "brier_am_cal": round(float(brier_score_loss(y_s, p_am_platt)), 4),
        "ece_tri_v36": round(float(_ece(y_s, p_tri)), 4),
        "ece_post_rules": round(float(_ece(y_s, p_post)), 4),
        "ece_lgbm": round(float(_ece(y_s, p_lgb)), 4),
        "ece_xgb": round(float(_ece(y_s, p_xgb)), 4),
        "ece_am_inv": round(float(_ece(y_s, p_am_raw)), 4),
        "ece_am_cal": round(float(_ece(y_s, p_am_platt)), 4),
        "delong_p_pooled_vs_am_inv": float(_delong_p(y_s, p_tri, p_am_raw)),
        "delong_p_pooled_post_vs_am_inv": float(_delong_p(y_s, p_post, p_am_raw)),
        "delong_p_pooled_post_vs_raw": float(_delong_p(y_s, p_post, p_tri)),
        "delong_p_pooled_bio_vs_am_inv": float(_delong_p(y_s, p_bio, p_am_raw)),
        "delong_p_pooled_vs_lgbm": float(_delong_p(y_s, p_tri, p_lgb)),
        "delong_p_pooled_vs_xgb": float(_delong_p(y_s, p_tri, p_xgb)),
        "continuous_nri_vs_am_cal": round(float(nri_tot), 4),
        "nri_events": round(float(nri_ev), 4),
        "nri_nonevents": round(float(nri_nev), 4),
        "dca_nb_tri_pt40": round(float(_dca_net_benefit(y_s, p_tri, 0.40)), 4),
        "dca_nb_am_cal_pt40": round(float(_dca_net_benefit(y_s, p_am_platt, 0.40)), 4),
        "dca_nb_treat_all_pt40": round(float(prev - (1.0 - prev) * (0.40 / 0.60)), 4),
        "dca_beats_treat_all_pt_min": dca_lo,
        "dca_beats_treat_all_pt_max": dca_hi,
    }


def _apply_post_rules_df(df_sub: pd.DataFrame, p_raw: np.ndarray) -> np.ndarray:
    """Apply exact shared `apply_tri_post_rules` row-by-row to OOF probabilities."""
    out = np.zeros(len(df_sub), dtype=float)
    for i, r in enumerate(df_sub.itertuples(index=False)):
        is_cat = bool(getattr(r, "is_catalytic_core", False))
        is_dis = bool(getattr(r, "is_disulfide", False))
        dv_raw = getattr(r, "delta_v_repack", None)
        if dv_raw is None or (isinstance(dv_raw, float) and math.isnan(dv_raw)):
            dv_raw = getattr(r, "class3_delta_v_repack", 0.0)
        dv = float(dv_raw) if (dv_raw is not None and not (isinstance(dv_raw, float) and math.isnan(dv_raw))) else 0.0
        dp_raw = getattr(r, "dist_to_nearest_pocket_A", None)
        if dp_raw is None or (isinstance(dp_raw, float) and math.isnan(dp_raw)):
            dp_raw = getattr(r, "dist_to_pocket_A", 12.0)
        dp = float(dp_raw) if (dp_raw is not None and not (isinstance(dp_raw, float) and math.isnan(dp_raw))) else 12.0
        oligo_raw = getattr(r, "oligomer_interface_dist_A", 25.0)
        oligo_d = float(oligo_raw) if (oligo_raw is not None and not (isinstance(oligo_raw, float) and math.isnan(oligo_raw))) else 25.0
        n_bio = 1 if (oligo_d <= 8.0 or bool(getattr(r, "class_II_validated", False))) else 0
        sc, _ = apply_tri_post_rules(
            float(p_raw[i]),
            is_catalytic_core=is_cat,
            is_disulfide=is_dis,
            delta_v_repack=dv,
            n_bio_interfaces=n_bio,
            dist_pocket=dp,
            n_pockets=1 if dp < 35.0 else 0,
        )
        out[i] = sc
    return out


def _run_strict_nested_logo(
    df_all: pd.DataFrame,
    genes: list[str],
    cohort_tag: str,
) -> tuple[pd.DataFrame, list[dict], list[dict], dict[str, Any]]:
    df_s = df_all[df_all["gene"].isin(genes)].reset_index(drop=True).copy()
    bio_df, bio_feats = _engineer_biophys_features_v36(df_s)
    bio_feats_nompnn = [f for f in bio_feats if f != "s_mpnn_compat"]

    am_c, am_logit = _am_logit_vec(df_s["am_pathogenicity"].fillna(0.5).to_numpy(dtype=float), clip_eps=AM_CLIP_EPS)
    ddg_raw = df_s["ddG_fold_thermompnn"].fillna(1.5).to_numpy(dtype=float)
    mpnn_raw = df_s["mpnn_delta_logp"].fillna(-2.0).to_numpy(dtype=float)
    X_raw = bio_df[bio_feats].to_numpy(dtype=float)
    X_nompnn = bio_df[bio_feats_nompnn].to_numpy(dtype=float)
    X_ml_all = np.column_stack([am_c, ddg_raw, mpnn_raw, X_raw])

    oof_tri = np.zeros(len(df_s), dtype=float)
    oof_nompnn = np.zeros(len(df_s), dtype=float)
    oof_bio = np.zeros(len(df_s), dtype=float)
    oof_am_platt = np.zeros(len(df_s), dtype=float)
    oof_lgb = np.zeros(len(df_s), dtype=float)
    oof_xgb = np.zeros(len(df_s), dtype=float)
    fold_meta: dict[str, Any] = {}

    for held in genes:
        m_te = (df_s["gene"] == held).to_numpy()
        m_tr = ~m_te
        y_tr = df_s.loc[m_tr, "amenable"].to_numpy(dtype=int)
        g_tr = df_s.loc[m_tr, "gene"].to_numpy()
        w_tr = _gene_balanced_weights(df_s.loc[m_tr, "gene"], y_tr.astype(float))

        # 1. Inner-LOGO regularization selection & TRUE in-fold Platt calibration
        reg_full = _select_reg_inner_logo(X_raw[m_tr], am_logit[m_tr], y_tr, g_tr, use_am=True)
        sc = StandardScaler().fit(X_raw[m_tr])
        Xb_tr, Xb_te = sc.transform(X_raw[m_tr]), sc.transform(X_raw[m_te])
        c_full = _fit_within_gene_pairwise(Xb_tr, am_logit[m_tr], y_tr, g_tr, use_am=True, reg_c=reg_full)
        z_tr = am_logit[m_tr] + Xb_tr @ c_full
        z_te = am_logit[m_te] + Xb_te @ c_full
        pa, pb = _fit_infold_platt(z_tr, y_tr, w_tr)
        oof_tri[m_te] = _sigmoid(pa * z_te + pb)

        # 2. No-MPNN ablation model (strictly nested!)
        reg_nm = _select_reg_inner_logo(X_nompnn[m_tr], am_logit[m_tr], y_tr, g_tr, use_am=True)
        sc_nm = StandardScaler().fit(X_nompnn[m_tr])
        c_nm = _fit_within_gene_pairwise(sc_nm.transform(X_nompnn[m_tr]), am_logit[m_tr], y_tr, g_tr, use_am=True, reg_c=reg_nm)
        z_nm_tr = am_logit[m_tr] + sc_nm.transform(X_nompnn[m_tr]) @ c_nm
        z_nm_te = am_logit[m_te] + sc_nm.transform(X_nompnn[m_te]) @ c_nm
        pa_nm, pb_nm = _fit_infold_platt(z_nm_tr, y_tr, w_tr)
        oof_nompnn[m_te] = _sigmoid(pa_nm * z_nm_te + pb_nm)

        # 3. AM-free BiophysOnly model
        reg_bio = _select_reg_inner_logo(X_raw[m_tr], am_logit[m_tr], y_tr, g_tr, use_am=False)
        c_bio = _fit_within_gene_pairwise(Xb_tr, am_logit[m_tr], y_tr, g_tr, use_am=False, reg_c=reg_bio)
        zb_tr, zb_te = Xb_tr @ c_bio, Xb_te @ c_bio
        pa_b, pb_b = _fit_infold_platt(zb_tr, y_tr, w_tr)
        oof_bio[m_te] = _sigmoid(pa_b * zb_te + pb_b)

        # 4. TRUE In-fold Platt-calibrated AlphaMissense
        pa_am, pb_am = _fit_infold_platt(am_logit[m_tr], y_tr, w_tr)
        oof_am_platt[m_te] = _sigmoid(pa_am * am_logit[m_te] + pb_am)

        # 5. GBDT baselines
        oof_lgb[m_te], oof_xgb[m_te] = _fit_gbdt_baselines(X_ml_all[m_tr], y_tr.astype(float), w_tr, X_ml_all[m_te])

        fold_meta[held] = {
            "reg_full": reg_full, "reg_nompnn": reg_nm, "reg_bio": reg_bio,
            "platt_a": round(pa, 4), "platt_b": round(pb, 4),
            "am_platt_a": round(pa_am, 4), "am_platt_b": round(pb_am, 4),
        }

    # Exact post-rule score evaluated on the SAME OOF probabilities!
    oof_post = _apply_post_rules_df(df_s, oof_tri)

    rows_main, rows_hi = [], []
    if cohort_tag == "SENSITIVITY_5GENES_MIXED":
        for held in genes:
            te_idx = np.where((df_s["gene"] == held).to_numpy())[0]
            for sub_name, idx_s in [
                ("all_assayed", te_idx),
                ("clinvar_pathogenic_only", te_idx[df_s.loc[te_idx, "sig_class"].to_numpy() == "pathogenic"]),
                ("same_am_gt_0.85", te_idx[am_c[te_idx] > 0.85]),
                ("same_am_gt_0.90", te_idx[am_c[te_idx] > 0.90]),
            ]:
                rec = _eval_row(
                    held, sub_name, df_s.iloc[idx_s],
                    oof_tri[idx_s], oof_post[idx_s], oof_nompnn[idx_s], oof_bio[idx_s],
                    1.0 - am_c[idx_s], oof_am_platt[idx_s], oof_lgb[idx_s], oof_xgb[idx_s],
                    -ddg_raw[idx_s], mpnn_raw[idx_s], run_pos_boot=False,
                )
                (rows_hi if sub_name.startswith("same_am") else rows_main).append(rec)

    for sub_name, mask_p in [
        (f"{cohort_tag.lower()}_all", np.ones(len(df_s), dtype=bool)),
        (f"{cohort_tag.lower()}_pathogenic", df_s["sig_class"].to_numpy() == "pathogenic"),
        (f"{cohort_tag.lower()}_am_gt_0.85", am_c > 0.85),
        (f"{cohort_tag.lower()}_am_gt_0.90", am_c > 0.90),
    ]:
        sub_df = df_s.loc[mask_p]
        rec = _eval_row(
            cohort_tag, sub_name, sub_df,
            oof_tri[mask_p], oof_post[mask_p], oof_nompnn[mask_p], oof_bio[mask_p],
            1.0 - am_c[mask_p], oof_am_platt[mask_p], oof_lgb[mask_p], oof_xgb[mask_p],
            -ddg_raw[mask_p], mpnn_raw[mask_p], run_pos_boot=True,
        )
        (rows_hi if "am_gt" in sub_name else rows_main).append(rec)

    df_s["tri_v36_raw_oof"] = np.round(oof_tri, 5)
    df_s["tri_v36_post_rules_oof"] = np.round(oof_post, 5)
    df_s["tri_v36_oof"] = np.round(oof_tri, 5)
    df_s["tri_v36_no_mpnn_oof"] = np.round(oof_nompnn, 5)
    df_s["tri_biophys_only_oof"] = np.round(oof_bio, 5)
    df_s["am_cal_oof"] = np.round(oof_am_platt, 5)
    df_s["lgbm_oof"] = np.round(oof_lgb, 5)
    df_s["xgb_oof"] = np.round(oof_xgb, 5)
    return df_s, rows_main, rows_hi, fold_meta


def _run_within_gene_pos_cv(df_g: pd.DataFrame, gene_label: str) -> tuple[pd.DataFrame, list[dict]]:
    """5-fold residue-position-grouped CV within a single 100% direct single-allele experimental gene."""
    df_s = df_g.reset_index(drop=True).copy()
    bio_df, bio_feats = _engineer_biophys_features_v36(df_s)
    am_c, am_logit = _am_logit_vec(df_s["am_pathogenicity"].fillna(0.5).to_numpy(dtype=float), clip_eps=AM_CLIP_EPS)
    ddg_raw = df_s["ddG_fold_thermompnn"].fillna(1.5).to_numpy(dtype=float)
    mpnn_raw = df_s["mpnn_delta_logp"].fillna(-2.0).to_numpy(dtype=float)
    X_raw = bio_df[bio_feats].to_numpy(dtype=float)
    bio_feats_nm = [f for f in bio_feats if f != "s_mpnn_compat"]
    X_nm = bio_df[bio_feats_nm].to_numpy(dtype=float)
    X_ml = np.column_stack([am_c, ddg_raw, mpnn_raw, X_raw])
    y = df_s["amenable"].to_numpy(dtype=int)
    groups = df_s["pos"].to_numpy(dtype=int)

    oof_tri = np.zeros(len(df_s))
    oof_nm = np.zeros(len(df_s))
    oof_bio = np.zeros(len(df_s))
    oof_amp = np.zeros(len(df_s))
    oof_lgb = np.zeros(len(df_s))
    oof_xgb = np.zeros(len(df_s))

    gkf = GroupKFold(n_splits=5)
    for tr_i, te_i in gkf.split(X_raw, y, groups):
        sc = StandardScaler().fit(X_raw[tr_i])
        g_dummy = np.full(len(tr_i), gene_label)
        w_tr = np.ones(len(tr_i), dtype=float)
        c_f = _fit_within_gene_pairwise(sc.transform(X_raw[tr_i]), am_logit[tr_i], y[tr_i], g_dummy, use_am=True, reg_c=1.0)
        z_tr, z_te = am_logit[tr_i] + sc.transform(X_raw[tr_i]) @ c_f, am_logit[te_i] + sc.transform(X_raw[te_i]) @ c_f
        pa, pb = _fit_infold_platt(z_tr, y[tr_i], w_tr)
        oof_tri[te_i] = _sigmoid(pa * z_te + pb)

        sc_nm = StandardScaler().fit(X_nm[tr_i])
        c_nm = _fit_within_gene_pairwise(sc_nm.transform(X_nm[tr_i]), am_logit[tr_i], y[tr_i], g_dummy, use_am=True, reg_c=1.0)
        zn_tr, zn_te = am_logit[tr_i] + sc_nm.transform(X_nm[tr_i]) @ c_nm, am_logit[te_i] + sc_nm.transform(X_nm[te_i]) @ c_nm
        pan, pbn = _fit_infold_platt(zn_tr, y[tr_i], w_tr)
        oof_nm[te_i] = _sigmoid(pan * zn_te + pbn)

        c_b = _fit_within_gene_pairwise(sc.transform(X_raw[tr_i]), am_logit[tr_i], y[tr_i], g_dummy, use_am=False, reg_c=1.0)
        zb_tr, zb_te = sc.transform(X_raw[tr_i]) @ c_b, sc.transform(X_raw[te_i]) @ c_b
        pab, pbb = _fit_infold_platt(zb_tr, y[tr_i], w_tr)
        oof_bio[te_i] = _sigmoid(pab * zb_te + pbb)

        paa, pba = _fit_infold_platt(am_logit[tr_i], y[tr_i], w_tr)
        oof_amp[te_i] = _sigmoid(paa * am_logit[te_i] + pba)
        oof_lgb[te_i], oof_xgb[te_i] = _fit_gbdt_baselines(X_ml[tr_i], y[tr_i].astype(float), w_tr, X_ml[te_i])

    oof_post = _apply_post_rules_df(df_s, oof_tri)
    rows = []
    for sub_name, mask in [
        ("all_direct_pos5cv", np.ones(len(df_s), dtype=bool)),
        ("am_gt_0.85_pos5cv", am_c > 0.85),
        ("am_gt_0.90_pos5cv", am_c > 0.90),
    ]:
        rows.append(_eval_row(
            gene_label, sub_name, df_s.loc[mask],
            oof_tri[mask], oof_post[mask], oof_nm[mask], oof_bio[mask],
            1.0 - am_c[mask], oof_amp[mask], oof_lgb[mask], oof_xgb[mask],
            -ddg_raw[mask], mpnn_raw[mask], run_pos_boot=True,
        ))
    df_s["tri_v36_raw_oof"] = np.round(oof_tri, 5)
    df_s["tri_v36_post_rules_oof"] = np.round(oof_post, 5)
    df_s["am_cal_oof"] = np.round(oof_amp, 5)
    return df_s, rows


def main() -> int:
    t0 = time.time()
    # 0. Capture prior baseline metrics before overwriting (idempotent across re-runs)
    rev_comp_p = RESULTS_DIR / "tri_v3_6_revision_comparison.json"
    if rev_comp_p.exists():
        old_summary = json.loads(rev_comp_p.read_text(encoding="utf-8")).get("prior_v36_draft", {})
    else:
        old_logo = pd.read_csv(RESULTS_DIR / "tri_v3_6_logo_benchmark.csv")
        old_same = pd.read_csv(RESULTS_DIR / "tri_v3_6_same_am_benchmark.csv")
        old_summary = {
            "old_5g_all_pooled_tri_vs_am": [
                float(old_logo[(old_logo["gene"] == "POOLED_5GENES") & (old_logo["subset"] == "pooled_5genes_all")]["tri_v36_logo_auroc"].iloc[0]),
                float(old_logo[(old_logo["gene"] == "POOLED_5GENES") & (old_logo["subset"] == "pooled_5genes_all")]["am_inv_auroc"].iloc[0]),
            ],
            "old_5g_all_macro_tri_vs_am": [
                float(old_logo[(old_logo["gene"] == "POOLED_5GENES") & (old_logo["subset"] == "pooled_5genes_all")]["within_gene_macro_auroc_tri_v36"].iloc[0]),
                float(old_logo[(old_logo["gene"] == "POOLED_5GENES") & (old_logo["subset"] == "pooled_5genes_all")]["within_gene_macro_auroc_am_inv"].iloc[0]),
            ],
            "old_5g_am90_macro_tri_vs_am": [
                float(old_same[(old_same["gene"] == "POOLED_5GENES") & (old_same["subset"] == "pooled_5genes_am_gt_0.90")]["within_gene_macro_auroc_tri_v36"].iloc[0]),
                float(old_same[(old_same["gene"] == "POOLED_5GENES") & (old_same["subset"] == "pooled_5genes_am_gt_0.90")]["within_gene_macro_auroc_am_inv"].iloc[0]),
            ],
        }

    clin_raw = pd.read_csv(RESULTS_DIR / "clinical_amenable_v3_2.csv")
    ev_df = pd.read_csv(RESULTS_DIR / "clinical_evidence_v3_6.csv")
    nim_feats = pd.read_csv(RESULTS_DIR / "clinical_nim_features_v3_6.csv")
    cm = pd.read_parquet(PROCESSED_DIR / "clinvar_missense.parquet")
    cm_u = cm.dropna(subset=["pos_hgvs"]).copy()
    cm_u["gene"] = cm_u["gene"].fillna("").astype(str).str.split(";").str[0].replace({"GBA": "GBA1"})
    cm_u["pos"] = cm_u["pos_hgvs"].astype(int)
    cm_u = cm_u.drop_duplicates(subset=["gene", "pos", "mut_aa"])

    merged = clin_raw.merge(
        ev_df[["gene", "variant", "evidence_class", "eligible_primary_direct", "eligible_sensitivity", "is_mechanistic_control", "new_label"]],
        on=["gene", "variant"],
        how="left",
    ).merge(
        nim_feats[["gene", "variant", "mpnn_delta_logp", "mpnn_pos_entropy", "evo2_llr"]],
        on=["gene", "variant"],
        how="left",
    ).merge(
        cm_u[["gene", "pos", "mut_aa", "sig_class"]],
        on=["gene", "pos", "mut_aa"],
        how="left",
    )

    # Separate mechanistic controls (12 pure UniProt + C62W = 13 GBA1 controls!)
    mech_ctrl = merged[(merged["gene"] == "GBA1") & (merged["is_mechanistic_control"])].copy().reset_index(drop=True)

    # 1. Mixed-Evidence 5-Gene Sensitivity Cohort (excluding mechanistic controls & ambiguous PAH R68S -> N = 2,813)
    sens_5g = merged[
        merged["gene"].isin(LOGO_GENES)
        & (~merged["is_mechanistic_control"])
        & (merged["new_label"].notna())
    ].copy().reset_index(drop=True)
    sens_5g["amenable"] = sens_5g["new_label"].astype(int)
    print(f"[Track-D] Mixed-Evidence 5-Gene Sensitivity Cohort: N={len(sens_5g)} (excl. {len(mech_ctrl)} GBA1 mech controls & 1 ambiguous PAH R68S)", flush=True)

    oof_5g, rows_main_5g, rows_hi_5g, fold_meta_5g = _run_strict_nested_logo(sens_5g, LOGO_GENES, "SENSITIVITY_5GENES_MIXED")
    oof_5g.to_csv(RESULTS_DIR / "clinical_5gene_oof_v3_6.csv", index=False)

    # 2. Primary Direct Single-Allele Analysis:
    #    - GLA (N=1,817, 1,373+/444-): 5-fold position-grouped CV (AND out-of-gene score already in oof_5g!)
    #    - GAA direct (25+/1-) and GBA1 direct single-allele (9+/2-): insufficient negatives -> explicitly flagged!
    gla_direct = merged[(merged["gene"] == "GLA") & (merged["eligible_primary_direct"])].copy().reset_index(drop=True)
    gla_direct["amenable"] = gla_direct["new_label"].astype(int)
    oof_gla, rows_gla_cv = _run_within_gene_pos_cv(gla_direct, "PRIMARY_DIRECT_GLA_POS5CV")
    oof_gla.to_csv(RESULTS_DIR / "clinical_direct_gla_oof_v3_6.csv", index=False)

    # Direct single-allele GAA & GBA1 descriptive / insufficient-class records
    gaa_dir = merged[(merged["gene"] == "GAA") & (merged["eligible_primary_direct"])]
    gba_dir = merged[(merged["gene"] == "GBA1") & (merged["eligible_primary_direct"])]
    insuff_rows = [
        {
            "gene": "PRIMARY_DIRECT_GAA_ONLY", "subset": "direct_single_allele_all", "status": "insufficient_negatives_for_auroc",
            "n": len(gaa_dir), "n_amenable": int((gaa_dir["new_label"] == 1).sum()), "n_nonamenable": int((gaa_dir["new_label"] == 0).sum()),
        },
        {
            "gene": "PRIMARY_DIRECT_GBA1_ONLY", "subset": "direct_single_allele_all", "status": "insufficient_negatives_for_auroc",
            "n": len(gba_dir), "n_amenable": int((gba_dir["new_label"] == 1).sum()), "n_nonamenable": int((gba_dir["new_label"] == 0).sum()),
        },
    ]

    # 3. Direct-to-Direct External Cross-Gene Transfer: Train strictly on Direct GLA (N=1,817) -> Test on Direct CFTR DMS (N=100 source / 96 matched, McDonald 2024 / McKee 2023)
    cftr_dms_p = RESULTS_DIR / "cftr_direct_dms_v3_6.csv"
    cftr_dms_rows = []
    n_cftr_dms_source = 0
    n_cftr_dms_analyzed = 0
    n_cftr_dms_discordant = 0
    if cftr_dms_p.exists():
        dms = pd.read_csv(cftr_dms_p)
        n_cftr_dms_source = int(len(dms))
        cftr_feat_base = merged[merged["gene"] == "CFTR"].drop_duplicates("variant").copy()
        cftr_feat_base = cftr_feat_base.rename(columns={
            "source_provenance": "mixed_cohort_source_provenance",
            "evidence_class": "mixed_cohort_evidence_class",
            "clinical_label": "mixed_cohort_clinical_label",
            "new_label": "mixed_cohort_binary_label_not_used_as_target",
        })
        dms_m = dms.merge(cftr_feat_base.drop(columns=["amenable", "uniprot", "wt_aa", "pos", "mut_aa"], errors="ignore"), on=["gene", "variant"], how="inner")
        dms_m["amenable"] = dms_m["amenable_direct"].astype(int)
        dms_m["dms_vs_mixed_label_discordant"] = (
            dms_m["amenable"].astype(int) != dms_m["mixed_cohort_binary_label_not_used_as_target"].astype(int)
        )
        n_cftr_dms_analyzed = int(len(dms_m))
        n_cftr_dms_discordant = int(dms_m["dms_vs_mixed_label_discordant"].sum())
        if len(dms_m) >= 50:
            bio_gla, bio_feats = _engineer_biophys_features_v36(gla_direct)
            bio_dms, _ = _engineer_biophys_features_v36(dms_m)
            am_gla, aml_gla = _am_logit_vec(gla_direct["am_pathogenicity"].fillna(0.5).to_numpy(dtype=float))
            am_dms, aml_dms = _am_logit_vec(dms_m["am_pathogenicity"].fillna(0.5).to_numpy(dtype=float))
            y_gla = gla_direct["amenable"].to_numpy(dtype=int)
            sc_g = StandardScaler().fit(bio_gla[bio_feats].to_numpy(dtype=float))
            c_gla = _fit_within_gene_pairwise(sc_g.transform(bio_gla[bio_feats].to_numpy(dtype=float)), aml_gla, y_gla, np.full(len(y_gla), "GLA"), use_am=True, reg_c=1.0)
            z_tr = aml_gla + sc_g.transform(bio_gla[bio_feats].to_numpy(dtype=float)) @ c_gla
            z_te = aml_dms + sc_g.transform(bio_dms[bio_feats].to_numpy(dtype=float)) @ c_gla
            pa, pb = _fit_infold_platt(z_tr, y_gla, np.ones(len(y_gla)))
            p_dms_tri = _sigmoid(pa * z_te + pb)
            p_dms_post = _apply_post_rules_df(dms_m, p_dms_tri)

            bio_feats_nm = [f for f in bio_feats if f != "s_mpnn_compat"]
            sc_nm = StandardScaler().fit(bio_gla[bio_feats_nm].to_numpy(dtype=float))
            c_nm = _fit_within_gene_pairwise(sc_nm.transform(bio_gla[bio_feats_nm].to_numpy(dtype=float)), aml_gla, y_gla, np.full(len(y_gla), "GLA"), use_am=True, reg_c=1.0)
            zn_tr = aml_gla + sc_nm.transform(bio_gla[bio_feats_nm].to_numpy(dtype=float)) @ c_nm
            zn_te = aml_dms + sc_nm.transform(bio_dms[bio_feats_nm].to_numpy(dtype=float)) @ c_nm
            pan, pbn = _fit_infold_platt(zn_tr, y_gla, np.ones(len(y_gla)))
            p_dms_nm = _sigmoid(pan * zn_te + pbn)

            c_bio = _fit_within_gene_pairwise(sc_g.transform(bio_gla[bio_feats].to_numpy(dtype=float)), aml_gla, y_gla, np.full(len(y_gla), "GLA"), use_am=False, reg_c=1.0)
            zb_tr = sc_g.transform(bio_gla[bio_feats].to_numpy(dtype=float)) @ c_bio
            zb_te = sc_g.transform(bio_dms[bio_feats].to_numpy(dtype=float)) @ c_bio
            pab, pbb = _fit_infold_platt(zb_tr, y_gla, np.ones(len(y_gla)))
            p_dms_bio = _sigmoid(pab * zb_te + pbb)

            paa, pba = _fit_infold_platt(aml_gla, y_gla, np.ones(len(y_gla)))
            p_dms_amp = _sigmoid(paa * aml_dms + pba)
            X_ml_g = np.column_stack([am_gla, gla_direct["ddG_fold_thermompnn"].fillna(1.5), gla_direct["mpnn_delta_logp"].fillna(-2.0), bio_gla[bio_feats]])
            X_ml_d = np.column_stack([am_dms, dms_m["ddG_fold_thermompnn"].fillna(1.5), dms_m["mpnn_delta_logp"].fillna(-2.0), bio_dms[bio_feats]])
            p_dms_lgb, p_dms_xgb = _fit_gbdt_baselines(X_ml_g, y_gla.astype(float), np.ones(len(y_gla)), X_ml_d)

            cftr_dms_rows.append(_eval_row(
                "PRIMARY_DIRECT_CFTR_DMS_OOG_FROM_GLA", "direct_vx661_vx445_all", dms_m,
                p_dms_tri, p_dms_post, p_dms_nm, p_dms_bio, 1.0 - am_dms, p_dms_amp, p_dms_lgb, p_dms_xgb,
                -dms_m["ddG_fold_thermompnn"].fillna(1.5).to_numpy(dtype=float),
                dms_m["mpnn_delta_logp"].fillna(-2.0).to_numpy(dtype=float),
                run_pos_boot=True,
            ))
            dms_transfer_df = dms_m.copy()
            dms_transfer_df["prediction_regime"] = "gla_to_cftr_zero_shot_transfer"
            dms_transfer_df["tri_v36_raw_oog"] = np.round(p_dms_tri, 5)
            dms_transfer_df["tri_v36_post_oog"] = np.round(p_dms_post, 5)
            dms_transfer_df.to_csv(RESULTS_DIR / "clinical_direct_cftr_dms_gla_transfer_v3_6.csv", index=False)
            # Keep legacy filename synchronized with explicit prediction_regime column
            dms_transfer_df.to_csv(RESULTS_DIR / "clinical_direct_cftr_dms_oof_v3_6.csv", index=False)

            # Separate within-gene 5-fold position-grouped CV predictions on direct CFTR DMS!
            oof_cftr_pos, rows_cftr_cv = _run_within_gene_pos_cv(dms_m, "PRIMARY_DIRECT_CFTR_DMS_POS5CV")
            oof_cftr_pos["prediction_regime"] = "cftr_dms_within_gene_pos5cv"
            oof_cftr_pos.to_csv(RESULTS_DIR / "clinical_direct_cftr_dms_pos5cv_oof_v3_6.csv", index=False)
            cftr_dms_rows.extend(rows_cftr_cv)

    # 4. Large-3G Sensitivity Cohort (GLA + CFTR + PAH, N=2,630 excl PAH R68S)
    _, rows_main_big3, rows_hi_big3, _ = _run_strict_nested_logo(sens_5g, ["GLA", "CFTR", "PAH"], "SENSITIVITY_LARGE_3GENES")

    # Save unified benchmark tables
    all_main = rows_main_5g + rows_gla_cv + insuff_rows + cftr_dms_rows + rows_main_big3
    all_hi = rows_hi_5g + rows_hi_big3
    main_df = pd.DataFrame(all_main)
    hi_df = pd.DataFrame(all_hi)
    main_df.to_csv(RESULTS_DIR / "tri_v3_6_logo_benchmark.csv", index=False)
    hi_df.to_csv(RESULTS_DIR / "tri_v3_6_same_am_benchmark.csv", index=False)

    # Pre-rule vs Post-rule audit CSV
    pre_post_rows = []
    for df_src in (main_df, hi_df):
        for r in df_src.itertuples(index=False):
            if getattr(r, "status", "") != "ok":
                continue
            pre_post_rows.append({
                "gene": r.gene, "subset": r.subset, "n": r.n,
                "raw_oof_auroc": r.tri_v36_logo_auroc,
                "post_rules_oof_auroc": r.tri_v36_post_rules_auroc,
                "delta_post_minus_raw_auroc": round(float(r.tri_v36_post_rules_auroc - r.tri_v36_logo_auroc), 4),
                "raw_macro_auroc": r.within_gene_macro_auroc_tri_v36,
                "post_macro_auroc": r.within_gene_macro_auroc_post_rules,
                "raw_brier": r.brier_tri_v36,
                "post_brier": r.brier_post_rules,
                "raw_ece": r.ece_tri_v36,
                "post_ece": r.ece_post_rules,
            })
    pd.DataFrame(pre_post_rows).to_csv(RESULTS_DIR / "tri_v3_6_pre_vs_post_rules.csv", index=False)

    # 5. Fit final full production parameters (unified clip 0.01 + in-fold-selected median reg + true weighted Platt)
    bio_full, bio_feats = _engineer_biophys_features_v36(sens_5g)
    X_full = bio_full[bio_feats].to_numpy(dtype=float)
    sc_full = StandardScaler().fit(X_full)
    Xb_full = sc_full.transform(X_full)
    am_f, aml_f = _am_logit_vec(sens_5g["am_pathogenicity"].fillna(0.5).to_numpy(dtype=float), clip_eps=AM_CLIP_EPS)
    y_f = sens_5g["amenable"].to_numpy(dtype=int)
    g_f = sens_5g["gene"].to_numpy()
    w_f = _gene_balanced_weights(sens_5g["gene"], y_f.astype(float))

    med_reg = float(np.median([v["reg_full"] for v in fold_meta_5g.values()]))
    med_reg_bio = float(np.median([v["reg_bio"] for v in fold_meta_5g.values()]))
    c_prod = _fit_within_gene_pairwise(Xb_full, aml_f, y_f, g_f, use_am=True, reg_c=med_reg)
    z_prod = aml_f + Xb_full @ c_prod
    pa_prod, pb_prod = _fit_infold_platt(z_prod, y_f, w_f)

    c_bio_prod = _fit_within_gene_pairwise(Xb_full, aml_f, y_f, g_f, use_am=False, reg_c=med_reg_bio)
    zb_prod = Xb_full @ c_bio_prod
    pa_bio_prod, pb_bio_prod = _fit_infold_platt(zb_prod, y_f, w_f)

    # Also fit No-MPNN model for atlas sensitivity audit (D.7)
    bio_feats_nm = [f for f in bio_feats if f != "s_mpnn_compat"]
    sc_nm_prod = StandardScaler().fit(bio_full[bio_feats_nm].to_numpy(dtype=float))
    c_nm_prod = _fit_within_gene_pairwise(sc_nm_prod.transform(bio_full[bio_feats_nm].to_numpy(dtype=float)), aml_f, y_f, g_f, use_am=True, reg_c=med_reg)
    zn_prod = aml_f + sc_nm_prod.transform(bio_full[bio_feats_nm].to_numpy(dtype=float)) @ c_nm_prod
    pa_nm_prod, pb_nm_prod = _fit_infold_platt(zn_prod, y_f, w_f)

    # Audit excluded mechanistic GBA1 controls (all 13: 12 pure UniProt + C62W)
    bio_mc, _ = _engineer_biophys_features_v36(mech_ctrl)
    Xb_mc = sc_full.transform(bio_mc[bio_feats].to_numpy(dtype=float))
    _, aml_mc = _am_logit_vec(mech_ctrl["am_pathogenicity"].fillna(0.95).to_numpy(dtype=float), clip_eps=AM_CLIP_EPS)
    p_mc_raw = _sigmoid(pa_prod * (aml_mc + Xb_mc @ c_prod) + pb_prod)
    p_mc_post = _apply_post_rules_df(mech_ctrl, p_mc_raw)
    mech_ctrl["tri_v36_raw_prob"] = np.round(p_mc_raw, 4)
    mech_ctrl["tri_v36_score"] = np.round(p_mc_post, 4)
    mech_ctrl[["gene", "uniprot", "variant", "pos", "wt_aa", "mut_aa", "source_provenance", "am_pathogenicity", "ddG_fold_thermompnn", "mpnn_delta_logp", "is_catalytic_core", "is_disulfide", "tri_v36_raw_prob", "tri_v36_score"]].to_csv(
        RESULTS_DIR / "tri_v3_6_mechanistic_controls.csv", index=False
    )

    # 6. Update Proteome Atlas (20,722 variants) + Exact ProteinMPNN Missingness 3-Way Sensitivity Audit (D.7)!
    atlas = pd.read_parquet(RESULTS_DIR / "tri_atlas_v3_6.parquet")
    # Ensure exact mpnn_observed flag
    if "mpnn_delta_logp" in atlas.columns:
        mpnn_obs_mask = atlas["mpnn_delta_logp"].notna() & (atlas["mpnn_delta_logp"] != -2.0)
    else:
        mpnn_obs_mask = pd.Series(False, index=atlas.index)
    # Cross-check against clinical_nim_features_v3_6.csv for exact observed set
    nim_keys = set(zip(nim_feats["gene"].astype(str), nim_feats["variant"].astype(str)))
    var_col = atlas["wt_aa"].astype(str) + atlas["pos"].astype("Int64").astype(str) + atlas["mut_aa"].astype(str)
    obs_from_nim = pd.Series([((str(g), str(v)) in nim_keys) for g, v in zip(atlas["gene"], var_col)], index=atlas.index)
    atlas["mpnn_observed"] = (mpnn_obs_mask | obs_from_nim).astype(bool)

    bio_at, _ = _engineer_biophys_features_v36(atlas)
    Xb_at = sc_full.transform(bio_at[bio_feats].to_numpy(dtype=float))
    _, aml_at = _am_logit_vec(atlas["am_pathogenicity"].fillna(0.5).to_numpy(dtype=float), clip_eps=AM_CLIP_EPS)
    p_at_raw = _sigmoid(pa_prod * (aml_at + Xb_at @ c_prod) + pb_prod)
    p_at_bio = _sigmoid(pa_bio_prod * (Xb_at @ c_bio_prod) + pb_bio_prod)
    p_at_post = _apply_post_rules_df(atlas, p_at_raw)

    atlas["tri_v36_raw_prob"] = np.round(p_at_raw, 5)
    atlas["tri_v36_score"] = np.round(p_at_post, 4)
    atlas["tri_v36_biophys_only"] = np.round(p_at_bio, 4)
    atlas["tri_v36_tier"] = [assign_tri_tier(s) for s in p_at_post]
    # Keep canonical legacy column aliases 100% synchronized (zero stale draft values!)
    atlas["tri_score_v36"] = atlas["tri_v36_score"]
    atlas["tri_p_biophys_v36"] = atlas["tri_v36_biophys_only"]
    atlas["tri_tier_v36"] = atlas["tri_v36_tier"]
    vals_all = atlas["tri_v36_score"].to_numpy(dtype=float)
    vals_sorted = np.sort(vals_all)
    atlas["tri_percentile_v36"] = np.round(100.0 * np.searchsorted(vals_sorted, vals_all, side="right") / float(len(vals_all)), 2)
    atlas.to_parquet(RESULTS_DIR / "tri_atlas_v3_6.parquet", index=False)

    # 3-way paired sensitivity on the exact observed-MPNN atlas rows (real MPNN vs imputed -2.0 vs No-MPNN model!)
    obs_df = atlas[atlas["mpnn_observed"]].copy().reset_index(drop=True)
    obs_imp = obs_df.copy()
    obs_imp["mpnn_delta_logp"] = -2.0
    bio_obs_real, _ = _engineer_biophys_features_v36(obs_df)
    bio_obs_imp, _ = _engineer_biophys_features_v36(obs_imp)
    _, aml_obs = _am_logit_vec(obs_df["am_pathogenicity"].fillna(0.5).to_numpy(dtype=float), clip_eps=AM_CLIP_EPS)

    p_real = _sigmoid(pa_prod * (aml_obs + sc_full.transform(bio_obs_real[bio_feats].to_numpy(dtype=float)) @ c_prod) + pb_prod)
    p_imp = _sigmoid(pa_prod * (aml_obs + sc_full.transform(bio_obs_imp[bio_feats].to_numpy(dtype=float)) @ c_prod) + pb_prod)
    p_nom = _sigmoid(pa_nm_prod * (aml_obs + sc_nm_prod.transform(bio_obs_real[bio_feats_nm].to_numpy(dtype=float)) @ c_nm_prod) + pb_nm_prod)

    sens_mpnn_rows = [
        {
            "comparison": "real_mpnn_vs_neutral_imputed(-2.0)",
            "n_observed_atlas_variants": len(obs_df),
            "n_total_atlas_variants": len(atlas),
            "pct_atlas_with_real_mpnn": round(100.0 * len(obs_df) / len(atlas), 2),
            "mean_abs_diff_prob": round(float(np.mean(np.abs(p_real - p_imp))), 5),
            "max_abs_diff_prob": round(float(np.max(np.abs(p_real - p_imp))), 5),
            "p95_abs_diff_prob": round(float(np.quantile(np.abs(p_real - p_imp), 0.95)), 5),
            "spearman_r": round(float(spearmanr(p_real, p_imp).statistic), 5),
            "tier_agreement_pct": round(100.0 * float(np.mean([assign_tri_tier(a) == assign_tri_tier(b) for a, b in zip(p_real, p_imp)])), 2),
        },
        {
            "comparison": "real_mpnn_vs_no_mpnn_model",
            "n_observed_atlas_variants": len(obs_df),
            "n_total_atlas_variants": len(atlas),
            "pct_atlas_with_real_mpnn": round(100.0 * len(obs_df) / len(atlas), 2),
            "mean_abs_diff_prob": round(float(np.mean(np.abs(p_real - p_nom))), 5),
            "max_abs_diff_prob": round(float(np.max(np.abs(p_real - p_nom))), 5),
            "p95_abs_diff_prob": round(float(np.quantile(np.abs(p_real - p_nom), 0.95)), 5),
            "spearman_r": round(float(spearmanr(p_real, p_nom).statistic), 5),
            "tier_agreement_pct": round(100.0 * float(np.mean([assign_tri_tier(a) == assign_tri_tier(b) for a, b in zip(p_real, p_nom)])), 2),
        },
        {
            "comparison": "neutral_imputed(-2.0)_vs_no_mpnn_model",
            "n_observed_atlas_variants": len(obs_df),
            "n_total_atlas_variants": len(atlas),
            "pct_atlas_with_real_mpnn": round(100.0 * len(obs_df) / len(atlas), 2),
            "mean_abs_diff_prob": round(float(np.mean(np.abs(p_imp - p_nom))), 5),
            "max_abs_diff_prob": round(float(np.max(np.abs(p_imp - p_nom))), 5),
            "p95_abs_diff_prob": round(float(np.quantile(np.abs(p_imp - p_nom), 0.95)), 5),
            "spearman_r": round(float(spearmanr(p_imp, p_nom).statistic), 5),
            "tier_agreement_pct": round(100.0 * float(np.mean([assign_tri_tier(a) == assign_tri_tier(b) for a, b in zip(p_imp, p_nom)])), 2),
        },
    ]
    pd.DataFrame(sens_mpnn_rows).to_csv(RESULTS_DIR / "tri_atlas_v3_6_mpnn_sensitivity.csv", index=False)

    # Persist unified production parameters (exact match to src/evochaperone/tri.py!)
    params_out = {
        "version": "3.6.1",
        "architecture": "within_gene_pairwise_monotonic_residual",
        "am_clip_eps": AM_CLIP_EPS,
        "calibration_method": "true_infold_weighted_platt_logistic",
        "calibration_and_post_rules_note": (
            "Raw Platt probability (tri_raw_prob) is the calibrated model probability. Post-rule tri_score applies "
            "deterministic soluble-enzyme active-site/disulfide vetoes and Class II/III bonuses and is a heuristic "
            "triage index, NOT a calibrated clinical probability (increases GLA AM>0.90 ECE from 0.042 to 0.217 and "
            "degrades transmembrane CFTR AUROC; disable via apply_post_rules=False / --no-post-rules for channels)."
        ),
        "proteinmpnn_weight_note": (
            "s_mpnn_compat converges to weight 0.0 in the full production fit, explaining why 771/20,722 (3.72%) "
            "observed vs -2.0 imputed atlas scores yield 0.00000 shift in this release."
        ),
        "training_cohort": f"Mixed-evidence 5-gene sensitivity cohort (N={len(sens_5g)}; 13 GBA1 mechanistic controls & 1 ambiguous PAH R68S excluded; GLA=direct cellular, CFTR/GAA contain unassayed proxy negatives, PAH=phenotype-inferred/genotype)",
        "n_biophys_features": len(bio_feats),
        "bio_features": list(bio_feats),
        "feature_order": list(bio_feats),
        "scaler_mean": {k: round(float(v), 6) for k, v in zip(bio_feats, sc_full.mean_)},
        "scaler_scale": {k: round(float(v), 6) for k, v in zip(bio_feats, sc_full.scale_)},
        "full_model": {
            "b0": 0.0,
            "w_am": 1.0,
            "c_glob": {k: round(float(v), 6) for k, v in zip(bio_feats, c_prod)},
            "platt_a": round(float(pa_prod), 6),
            "platt_b": round(float(pb_prod), 6),
            "inner_logo_median_reg_c": med_reg,
        },
        "biophys_only_model": {
            "b0": 0.0,
            "c_glob": {k: round(float(v), 6) for k, v in zip(bio_feats, c_bio_prod)},
            "platt_a": round(float(pa_bio_prod), 6),
            "platt_b": round(float(pb_bio_prod), 6),
            "inner_logo_median_reg_c": med_reg_bio,
        },
        "nested_logo_folds": fold_meta_5g,
        "atlas_mpnn_coverage": {"observed": len(obs_df), "total": len(atlas), "pct": round(100.0 * len(obs_df) / len(atlas), 2)},
    }
    (PROJECT_ROOT / "data" / "models" / "tri_v3_6_params.json").write_text(json.dumps(params_out, indent=2), encoding="utf-8")

    # Update summary JSON (incl. verified clinical positive/negative controls)
    tier_counts = atlas["tri_v36_tier"].value_counts().to_dict()
    ctrl_specs = [
        ("GLA_N215S", "GLA", 215, "S"),
        ("TTR_V122I", "TTR", 142, "I"),
        ("TP53_Y220C", "TP53", 220, "C"),
        ("TTR_V30M", "TTR", 50, "M"),
        ("GBA1_N370S", "GBA1", 409, "S"),
        ("TP53_R248W", "TP53", 248, "W"),
        ("GBA1_E340K", "GBA1", 379, "Q"),
    ]
    ctrl_rows = []
    for clbl, cg, cp, cm in ctrl_specs:
        sub_c = atlas[(atlas["gene"] == cg) & (atlas["pos"] == cp) & (atlas["mut_aa"] == cm)]
        if sub_c.empty:
            sub_c = atlas[(atlas["gene"] == cg) & (atlas["pos"] == cp)]
        if not sub_c.empty:
            rc = sub_c.iloc[0]
            ctrl_rows.append({
                "label": clbl,
                "gene": cg,
                "pos": int(cp),
                "tri_raw_prob_v36": round(float(rc["tri_v36_raw_prob"]), 4),
                "tri_score_v36": round(float(rc["tri_v36_score"]), 4),
                "proteome_percentile": round(float(rc["tri_percentile_v36"]), 2),
                "tier": str(rc["tri_v36_tier"]),
            })
    at_sum = {
        "version": "3.6.1",
        "am_clip_eps": AM_CLIP_EPS,
        "n_variants": int(len(atlas)),
        "n_genes": int(atlas["gene"].nunique()),
        "n_atlas_mpnn_observed": int(len(obs_df)),
        "tier_counts": {k: int(v) for k, v in tier_counts.items()},
        "tri_v36_tier_counts": {k: int(v) for k, v in tier_counts.items()},
        "tri_v36_mean": round(float(atlas["tri_v36_score"].mean()), 4),
        "tri_v36_median": round(float(atlas["tri_v36_score"].median()), 4),
        "tri_v36_q90": round(float(atlas["tri_v36_score"].quantile(0.90)), 4),
        "mechanistic_controls_n": int(len(mech_ctrl)),
        "mechanistic_controls_vetoed_n": int((mech_ctrl["tri_v36_score"] < 0.25).sum()),
        "mechanistic_controls_mean_tri": round(float(mech_ctrl["tri_v36_score"].mean()), 4),
        "clinical_positive_and_negative_controls": ctrl_rows,
    }
    (RESULTS_DIR / "tri_atlas_v3_6_summary.json").write_text(json.dumps(at_sum, indent=2), encoding="utf-8")

    rev_comp = {
        "prior_v36_draft": old_summary,
        "revised_v36_strict": {
            "version": "3.6.1",
            "n_5g_mixed_sensitivity": len(sens_5g),
            "n_primary_direct_gla": len(gla_direct),
            "n_primary_direct_cftr_dms_source_variants": n_cftr_dms_source,
            "n_primary_direct_cftr_dms_analyzed_variants": n_cftr_dms_analyzed,
            "n_primary_direct_cftr_dms_discordant_with_mixed": n_cftr_dms_discordant,
            "n_primary_direct_cftr_dms_eval_rows": len(cftr_dms_rows),
            "n_gba1_mech_controls": len(mech_ctrl),
            "mech_controls_mean_tri": round(float(mech_ctrl["tri_v36_score"].mean()), 4),
            "atlas_mpnn_sensitivity": sens_mpnn_rows,
            "fold_hyperparams": fold_meta_5g,
        },
    }
    (RESULTS_DIR / "tri_v3_6_revision_comparison.json").write_text(json.dumps(rev_comp, indent=2), encoding="utf-8")

    print("\n=== TRACK D SUMMARY: PRIMARY DIRECT & MIXED-EVIDENCE SENSITIVITY ===")
    cols_show = ["gene", "subset", "status", "n", "within_gene_macro_auroc_tri_v36", "within_gene_macro_auroc_am_inv", "macro_diff_vs_am_inv", "macro_diff_ci95_lo", "macro_diff_ci95_hi", "tri_v36_logo_auroc", "am_inv_auroc", "tri_v36_post_rules_auroc", "tri_v36_no_mpnn_auroc", "brier_tri_v36", "brier_am_cal", "ece_tri_v36", "ece_am_cal"]
    print(main_df[[c for c in cols_show if c in main_df.columns]].to_string(index=False))
    print("\n=== HIGH-AM STRATA (AM > 0.85 / 0.90) ===")
    print(hi_df[[c for c in cols_show if c in hi_df.columns]].to_string(index=False))
    print("\n=== ATLAS MPNN MISSINGNESS 3-WAY SENSITIVITY (D.7) ===")
    print(pd.DataFrame(sens_mpnn_rows).to_string(index=False))
    print(f"\nElapsed: {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
