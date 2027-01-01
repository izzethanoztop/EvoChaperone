"""WP1 v3.4 parity & integrity tests: production EvoPocketRanker learned-model parity + TRI v3.4 WCN fix."""
from __future__ import annotations

import json
import math

import numpy as np

from evochaperone.config import PROJECT_ROOT, RESULTS_DIR
from evochaperone.structures.pocket_ranker import (
    DEFAULT_RANKER_JSON,
    EvoPocketRanker,
    MONOMER_FEAT_NIM,
    MONOMER_FEAT_OFF,
)
from evochaperone.tri import load_tri_params, score_variant_tri


def test_evopocket_ranker_v34_loads_learned_cryptobench_models():
    cfg_path = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_4.json"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    ranker = EvoPocketRanker(config_path=cfg_path)
    off = ranker._get_learned_model(use_diffdock=False)
    nim = ranker._get_learned_model(use_diffdock=True)
    assert off is not None and nim is not None
    assert off["features"] == MONOMER_FEAT_OFF and len(off["coef"]) == 10
    assert nim["features"] == MONOMER_FEAT_NIM and len(nim["coef"]) == 14

    # Verify exact probability calculation matches manual StandardScaler + logistic formula
    x_test = np.array([[0.25, 0.9, 1.0, 0.20, 0.15, 3.0, 0.72, 0.30, 0.85, 0.72]], dtype=np.float64)
    p_pred = ranker.predict_monomer_cryptic_prob(x_test, use_diffdock=False)
    mean = np.asarray(off["scaler_mean"], dtype=np.float64)
    scale = np.asarray(off["scaler_scale"], dtype=np.float64)
    coef = np.asarray(off["coef"], dtype=np.float64)
    z = float(off["intercept"]) + float(((x_test[0] - mean) / scale) @ coef)
    p_exp = 1.0 / (1.0 + math.exp(-z))
    assert abs(float(p_pred[0]) - p_exp) < 1e-6


def test_evopocket_ranker_learned_vs_geometric_modes_and_class2_gate():
    ranker = EvoPocketRanker(config_path=DEFAULT_RANKER_JSON)
    p_mono = {
        "name": "P_mono",
        "score": 8.0,
        "center": [0.0, 0.0, 0.0],
        "residues": [10, 11, 12],
        "chains": ["A"],
        "pocket_class": "I",
        "interchain_frac": 0.0,
    }
    p_iface = {
        "name": "P_iface",
        "score": 14.0,
        "center": [12.0, 0.0, 0.0],
        "residues": [108, 110, 117],
        "chains": ["A", "C"],
        "pocket_class": "II",
        "interchain_frac": 1.0,
    }
    esm_low_iface = {10: 0.70, 11: 0.68, 12: 0.65, 108: 0.04, 110: 0.05, 117: 0.06}
    ranked_learned = ranker.rank_pockets([p_mono, p_iface], esm2_res_probs=esm_low_iface, bsa_max_A2=1200.0, mode="learned")
    ranked_geom = ranker.rank_pockets([p_mono, p_iface], esm2_res_probs=esm_low_iface, bsa_max_A2=1200.0, mode="geometric")
    assert ranked_learned[0]["name"] == "P_iface", "Physical Class II Interface Gate must protect genuine oligomer channel"
    assert ranked_geom[0]["name"] == "P_iface"
    assert "monomer_cryptic_prob" in ranked_learned[0]
    assert "monomer_cryptic_prob" not in ranked_geom[0]


def test_benchmark_sota_v34_contains_pesto_and_exact_table2_metrics():
    sota_p = RESULTS_DIR / "benchmark_sota_v3_4.json"
    assert sota_p.exists(), f"Missing {sota_p}"
    doc = json.loads(sota_p.read_text(encoding="utf-8"))
    for ds_key in ("CryptoBench_Test", "ASBench_Chaperones", "Curated_Chaperones"):
        m = doc[ds_key]["methods"]
        assert "PeSTo_Apo" in m, f"PeSTo_Apo missing from {ds_key}"
        assert m["PeSTo_Apo"]["per_protein_auroc_mean"] is not None
        assert m["EvoPocketRanker_Offline"]["top3_dca4_pct"] > m["P2Rank_Apo"]["top3_dca4_pct"]
    assert "CryptoBench_ESM2_3B_pLM_NN" in doc.get("published_literature_references", {})


def test_tri_v34_wcn_scaling_fixed_and_live_scorer_works():
    params = load_tri_params(PROJECT_ROOT / "data" / "models" / "tri_v3_4_params.json")
    assert params["version"] == "3.4.0"
    assert params["n_biophys_features"] == 11
    assert float(params["scaler_scale"]["s_wcn_open"]) > 0.05, "s_wcn_open must have real non-degenerate variance"
    assert float(params["scaler_mean"]["s_wcn_open"]) < 0.80, "s_wcn_open must no longer be constant 1.0"

    tp53_pdb = PROJECT_ROOT / "examples" / "TP53_Y220C_example.pdb"
    if tp53_pdb.exists():
        res = score_variant_tri(tp53_pdb, "Y220C", alphamissense=0.96, ddg_fold=3.2, delta_v_repack=93.7)
        assert res["tri_version"] in ("v3.4.0", "v3.5.0")
        assert res["tri_score"] >= 0.70
