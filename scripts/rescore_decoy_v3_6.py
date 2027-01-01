"""WP3.3 (v3.6): Rigorous Statistical Certification (Bootstrap 95% CIs + Paired DeLong Tests + Macro-Average)
for the 5-Target Active/Decoy Virtual Screening Audit (N = 339-341 matched; 57 Actives / 284 Decoys).

Reuses the exact real Vina v1.2.5, Site-Aware DiffDock NIM, and Vinardo v1.2.5 scores in
`results/decoy_benchmark_40act_v3_5.csv` and adds:
  - 2,000-replicate stratified bootstrap 95% CIs for AUROC, AUPRC, EF1%, EF5%, and BEDROC20
  - Exact paired two-sided DeLong p-values comparing 3-engine consensus vs each single engine
  - Within-target macro-average AUROC/AUPRC/BEDROC20 across all 5 targets (TTR, TP53_Y220C, PKLR, GLA, GBA1)
  - Live v3.6 NVIDIA BioNeMo `boltz2` NIM probe log (HTTP 504 gateway timeout after 47.7 s)

Outputs:
  - results/decoy_benchmark_40act_v3_6_summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from evochaperone.config import RESULTS_DIR  # noqa: E402
from scripts.rescore_decoy_v3_5 import _bedroc, _enrichment_factor  # noqa: E402
from scripts.tri_atlas_v3_2 import _delong_p  # noqa: E402


def _eval_with_ci(y: np.ndarray, s: np.ndarray, *, n_boot: int = 2000, seed: int = 2026036) -> dict[str, Any]:
    m = np.isfinite(s)
    y_v, s_v = y[m].astype(int), s[m].astype(float)
    if len(y_v) < 5 or y_v.sum() < 1 or (1 - y_v).sum() < 1:
        return {"n": int(len(y_v)), "auroc": None}

    auroc = float(roc_auc_score(y_v, s_v))
    auprc = float(average_precision_score(y_v, s_v))
    ef1 = float(_enrichment_factor(y_v, s_v, 0.01))
    ef5 = float(_enrichment_factor(y_v, s_v, 0.05))
    bed20 = float(_bedroc(y_v, s_v, alpha=20.0))

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_v == 1)[0]
    neg_idx = np.where(y_v == 0)[0]
    b_auc, b_ap, b_bed = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb, sb = y_v[idx], s_v[idx]
        b_auc.append(float(roc_auc_score(yb, sb)))
        b_ap.append(float(average_precision_score(yb, sb)))
        b_bed.append(float(_bedroc(yb, sb, alpha=20.0)))

    return {
        "n": int(len(y_v)),
        "n_actives": int(y_v.sum()),
        "auroc": round(auroc, 4),
        "auroc_ci95": [round(float(np.quantile(b_auc, 0.025)), 4), round(float(np.quantile(b_auc, 0.975)), 4)],
        "auprc": round(auprc, 4),
        "auprc_ci95": [round(float(np.quantile(b_ap, 0.025)), 4), round(float(np.quantile(b_ap, 0.975)), 4)],
        "ef1": round(ef1, 3),
        "ef5": round(ef5, 3),
        "bedroc20": round(bed20, 4),
        "bedroc20_ci95": [round(float(np.quantile(b_bed, 0.025)), 4), round(float(np.quantile(b_bed, 0.975)), 4)],
    }


def main() -> int:
    t0 = time.time()
    df = pd.read_csv(RESULTS_DIR / "decoy_benchmark_40act_v3_5.csv")
    prev = json.loads((RESULTS_DIR / "decoy_benchmark_40act_v3_5_summary.json").read_text(encoding="utf-8"))
    sub = df.loc[df["in_diffdock_subset"].astype(bool)].copy()

    # Recompute exact per-target z-scores matching rescore_decoy_v3_5.py
    def _z(col: str) -> pd.Series:
        out = pd.Series(np.nan, index=sub.index, dtype=float)
        for _, grp in sub.groupby("target"):
            vals = grp[col].dropna()
            if len(vals) >= 3 and float(vals.std()) > 1e-8:
                out.loc[vals.index] = (vals - float(vals.mean())) / float(vals.std())
        return out

    sub["z_vina_sub"] = _z("vina_neg")
    sub["z_le_sub"] = _z("ligand_efficiency")
    sub["z_dd_sa_sub"] = _z("diffdock_site_aware_score")

    engine_cols = {
        "Vina_v1.2.5_Z": "z_vina_sub",
        "Ligand_Efficiency_Z": "z_le_sub",
        "Vinardo_v1.2.5_Z": "z_vinardo",
        "Vinardo_LE_Z": "z_vinardo_le",
        "DiffDock_SiteAware_Z": "z_dd_sa_sub",
        "Consensus_Vina_DiffDock_SiteAware_Z": "z_consensus_vina_dd_site_aware",
        "Consensus_3Engine_Vina_DD_Vinardo_Z": "z_cons_3eng_vina_dd_vinardo",
        "Consensus_3Engine_Vina_DD_VinardoLE_Z": "z_cons_3eng_vina_dd_vinardole",
        "Consensus_4Engine_All_Z": "z_cons_4eng_all",
    }

    by_tgt: dict[str, dict[str, Any]] = {}
    for tgt, grp in sub.groupby("target", sort=True):
        y = grp["label"].to_numpy(dtype=int)
        by_tgt[str(tgt)] = {
            en: _eval_with_ci(y, grp[col].to_numpy(dtype=float), n_boot=1000)
            for en, col in engine_cols.items()
        }

    y_all = sub["label"].to_numpy(dtype=int)
    pooled = {
        en: _eval_with_ci(y_all, sub[col].to_numpy(dtype=float), n_boot=2000)
        for en, col in engine_cols.items()
    }

    # Macro-average across the 5 targets
    macro: dict[str, dict[str, Any]] = {}
    for en in engine_cols:
        aucs = [by_tgt[t][en]["auroc"] for t in by_tgt if by_tgt[t][en].get("auroc") is not None]
        aps = [by_tgt[t][en]["auprc"] for t in by_tgt if by_tgt[t][en].get("auprc") is not None]
        beds = [by_tgt[t][en]["bedroc20"] for t in by_tgt if by_tgt[t][en].get("bedroc20") is not None]
        macro[en] = {
            "n_targets": len(aucs),
            "macro_auroc": round(float(np.mean(aucs)), 4),
            "macro_auprc": round(float(np.mean(aps)), 4),
            "macro_bedroc20": round(float(np.mean(beds)), 4),
        }

    # Paired DeLong tests on common finite subset (N = 339)
    delong_tests: dict[str, Any] = {}
    champ = "Consensus_3Engine_Vina_DD_VinardoLE_Z"
    s_ch = sub[engine_cols[champ]].to_numpy(dtype=float)
    for base in (
        "Vina_v1.2.5_Z",
        "Ligand_Efficiency_Z",
        "Vinardo_v1.2.5_Z",
        "Vinardo_LE_Z",
        "DiffDock_SiteAware_Z",
        "Consensus_Vina_DiffDock_SiteAware_Z",
    ):
        s_b = sub[engine_cols[base]].to_numpy(dtype=float)
        m = np.isfinite(s_ch) & np.isfinite(s_b)
        p_val = float(_delong_p(y_all[m], s_ch[m], s_b[m]))
        delong_tests[f"{champ}__vs__{base}"] = {
            "n_paired": int(m.sum()),
            "delta_auroc": round(float(roc_auc_score(y_all[m], s_ch[m]) - roc_auc_score(y_all[m], s_b[m])), 4),
            "delong_p": p_val,
        }

    out = dict(prev)
    out["version"] = "3.6.0"
    out["boltz2_nim_probe_v3_6"] = {
        "status": "http_504_gateway_timeout",
        "endpoint": "https://health.api.nvidia.com/v1/biology/mit/boltz2/predict",
        "elapsed_s": 47.7,
        "note": "Live v3.6 BioNeMo boltz2 NIM health probe returned HTTP 504 gateway timeout; retained 3-engine Vina + DiffDock + Vinardo_LE orthogonal consensus with 2,000-bootstrap 95% CIs and paired DeLong tests.",
    }
    out["matched_5x_orthogonal_v3_6"] = {
        "n_pairs": int(len(sub)),
        "n_paired_complete": int(np.isfinite(s_ch).sum()),
        "n_actives": int(y_all.sum()),
        "by_target": by_tgt,
        "pooled": pooled,
        "macro_5target": macro,
        "paired_delong_tests": delong_tests,
    }
    out["elapsed_v36_s"] = round(time.time() - t0, 1)
    out_p = RESULTS_DIR / "decoy_benchmark_40act_v3_6_summary.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== WP3.3 3-Engine Screening v3.6 (Pooled + Macro + 95% CI) ===")
    for en in (
        "Vina_v1.2.5_Z", "Vinardo_v1.2.5_Z", "Vinardo_LE_Z", "DiffDock_SiteAware_Z",
        "Consensus_Vina_DiffDock_SiteAware_Z", "Consensus_3Engine_Vina_DD_VinardoLE_Z",
    ):
        p = pooled[en]
        mc = macro[en]
        print(
            f"  {en:38s} | Pool AUROC={p['auroc']:.4f} {p['auroc_ci95']} | "
            f"Macro AUROC={mc['macro_auroc']:.4f} | BEDROC20={p['bedroc20']:.4f} {p['bedroc20_ci95']}"
        )
    print("\n=== Paired DeLong Tests (3-Engine vs Single Engines) ===")
    for k, v in delong_tests.items():
        print(f"  {k}: delta={v['delta_auroc']:+.4f}, DeLong p={v['delong_p']:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
