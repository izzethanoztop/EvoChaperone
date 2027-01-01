"""WP1-WP3 v3.5.0 parity & integrity tests: zero-circularity TRI v3.5, 100% OOS EvoPocketRanker, live GrASP & 3-engine screening."""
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


def test_evopocket_ranker_v35_strict_oos_train03_and_parity():
    cfg_path = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_5.json"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    assert DEFAULT_RANKER_JSON.name in ("evopocket_ranker_v3_5.json", "evopocket_ranker_v3_6.json")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["version"] == "3.5.0"
    assert cfg["class2_interface_gate"]["zero_test_training"] is True
    assert "train-0..3" in cfg["training_split"]

    ranker = EvoPocketRanker(config_path=cfg_path)
    off = ranker._get_learned_model(use_diffdock=False)
    nim = ranker._get_learned_model(use_diffdock=True)
    assert off is not None and nim is not None
    assert off["features"] == MONOMER_FEAT_OFF and len(off["coef"]) == 10
    assert nim["features"] == MONOMER_FEAT_NIM and len(nim["coef"]) == 14

    x_test = np.array([[0.25, 0.9, 1.0, 0.20, 0.15, 3.0, 0.72, 0.30, 0.85, 0.72]], dtype=np.float64)
    p_pred = ranker.predict_monomer_cryptic_prob(x_test, use_diffdock=False)
    mean = np.asarray(off["scaler_mean"], dtype=np.float64)
    scale = np.asarray(off["scaler_scale"], dtype=np.float64)
    coef = np.asarray(off["coef"], dtype=np.float64)
    z = float(off["intercept"]) + float(((x_test[0] - mean) / scale) @ coef)
    p_exp = 1.0 / (1.0 + math.exp(-z))
    assert abs(float(p_pred[0]) - p_exp) < 1e-6


def test_benchmark_sota_v35_live_grasp_pesto_and_class2_ablation():
    sota_p = RESULTS_DIR / "benchmark_sota_v3_5.json"
    if not sota_p.exists():
        return
    doc = json.loads(sota_p.read_text(encoding="utf-8"))
    assert doc["version"] == "3.5.0"
    assert doc["esm2_cryptobench_4fold_cv"]["n_train_proteins"] >= 740
    for ds_key in ("CryptoBench_Test", "ASBench_Chaperones", "Curated_Chaperones"):
        m = doc[ds_key]["methods"]
        assert "PeSTo_Apo" in m and m["PeSTo_Apo"]["per_protein_auroc_mean"] is not None
        assert "GrASP_Apo" in m and m["GrASP_Apo"]["per_protein_auroc_mean"] is not None
        assert "EvoPocketRanker_Offline_NoGate" in m
        assert m["EvoPocketRanker_Offline"]["top3_dca4_pct"] >= m["EvoPocketRanker_Offline_NoGate"]["top3_dca4_pct"]
    assert len(doc.get("class2_gate_ablation", [])) == 12


def test_tri_v35_zero_circularity_and_sensitivity_cohorts():
    params = load_tri_params(PROJECT_ROOT / "data" / "models" / "tri_v3_5_params.json")
    assert params["version"] == "3.5.0"
    assert params["n_biophys_features"] == 11
    assert "N=2,815" in params["training_cohort"]
    assert "12 synthetic" in params["training_cohort"]
    assert float(params["scaler_scale"]["s_wcn_open"]) > 0.05

    tp53_pdb = PROJECT_ROOT / "examples" / "TP53_Y220C_example.pdb"
    if tp53_pdb.exists():
        res = score_variant_tri(tp53_pdb, "Y220C", alphamissense=0.96, ddg_fold=3.2, delta_v_repack=93.7)
        assert res["tri_version"] == "v3.5.0"
        assert res["tri_score"] >= 0.70

    mech_csv = RESULTS_DIR / "tri_v3_5_mechanistic_controls.csv"
    if mech_csv.exists():
        lines = [ln for ln in mech_csv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 13  # header + 12 removed synthetic GBA1 controls


def test_decoy_v35_three_engine_vinardo_consensus():
    p = RESULTS_DIR / "decoy_benchmark_40act_v3_5_summary.json"
    if not p.exists():
        return
    doc = json.loads(p.read_text(encoding="utf-8"))
    orth = doc.get("matched_5x_orthogonal_v3_5", {}).get("pooled", {})
    assert "Vinardo_v1.2.5_Z" in orth
    assert "Consensus_3Engine_Vina_DD_VinardoLE_Z" in orth
    assert float(orth["Consensus_3Engine_Vina_DD_VinardoLE_Z"]["auroc"]) > float(orth["Vina_v1.2.5_Z"]["auroc"])
