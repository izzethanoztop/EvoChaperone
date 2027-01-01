"""WP1-WP4 + Scientific Revision v3.6.0 parity, provenance & negative-control test suite.

Separates:
  - Lightweight install / algorithmic parity tests (always run, never skip)
  - 4 mandatory negative-control audit tests (always run, never skip):
      1. Unverified / indirect clinical label marked `eligible_primary_direct` -> FAIL
      2. Train/eval UniProt or >=30% sequence overlap in independent split -> FAIL
      3. Cross-model metric mismatch (AUROC vs p-value / ECE / NRI) -> FAIL
      4. Missing v3.6 artifact silently falling back to v3.5 -> FAIL
  - Full scientific verification tests:
      When `EVOCHAP_FULL_AUDIT=1`, missing benchmark artifacts FAIL immediately.
      In lightweight installs without full benchmark results, skips with an explicit reason
      (NEVER silently returning PASS).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evochaperone.analyzer import analyze_structure, scan_class3_mutation
from evochaperone.cli import main as cli_main
from evochaperone.config import PROJECT_ROOT, RESULTS_DIR
from evochaperone.structures.pocket_ranker import (
    DEFAULT_RANKER_JSON,
    EvoPocketRanker,
    MONOMER_FEAT_NIM,
    MONOMER_FEAT_OFF,
    project_esm_hotspot_outward,
)
from evochaperone.tri import (
    AM_CLIP_EPS,
    apply_tri_post_rules,
    compute_am_logit,
    load_tri_params,
    score_variant_tri,
)
from evochaperone.validation_guards import (
    resolve_artifact_no_silent_fallback,
    validate_clinical_evidence_table,
    validate_independent_pocket_split,
    validate_model_metric_pairing,
)


def _require_full_or_skip(path: Path, desc: str) -> Path:
    if path.exists():
        return path
    if os.environ.get("EVOCHAP_FULL_AUDIT") == "1":
        pytest.fail(f"EVOCHAP_FULL_AUDIT=1: required scientific artifact missing ({desc}): {path}")
    pytest.skip(f"Optional full-audit artifact not present in lightweight install ({desc}): {path.name}")


# ---------------------------------------------------------------------------
# 1. Core Software & Algorithmic Parity Tests (Always Active)
# ---------------------------------------------------------------------------
def test_evopocket_ranker_v36_strict_nonneg_oos_and_noisy_or_parity():
    cfg_path = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_6.json"
    assert cfg_path.exists(), f"Missing {cfg_path}"
    assert DEFAULT_RANKER_JSON.name == "evopocket_ranker_v3_6.json"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["version"] == "3.6.2"
    assert cfg["class2_interface_gate"]["zero_test_training"] is True
    assert "train-0..3" in cfg["training_split"]

    ranker = EvoPocketRanker(config_path=cfg_path)
    off = ranker._get_learned_model(use_diffdock=False)
    nim = ranker._get_learned_model(use_diffdock=True)
    assert off is not None and nim is not None
    assert off["features"] == MONOMER_FEAT_OFF and len(off["coef"]) == 10
    assert nim["features"] == MONOMER_FEAT_NIM and len(nim["coef"]) == 14
    assert all(float(c) >= 0.0 for c in off["coef"]), f"Found negative coef: {off['coef']}"
    assert float(off["scaler_scale"][3]) > 0.01, "af_rrf feature scale must be non-degenerate"

    # 1. Exact <1e-6 pocket probability parity
    x_test = np.array([[0.25, 0.9, 1.0, 0.20, 0.15, 3.0, 0.72, 0.30, 0.85, 0.72]], dtype=np.float64)
    p_pred = ranker.predict_monomer_cryptic_prob(x_test, use_diffdock=False)
    mean = np.asarray(off["scaler_mean"], dtype=np.float64)
    scale = np.asarray(off["scaler_scale"], dtype=np.float64)
    coef = np.asarray(off["coef"], dtype=np.float64)
    z = float(off["intercept"]) + float(((x_test[0] - mean) / scale) @ coef)
    p_exp = 1.0 / (1.0 + math.exp(-z))
    assert abs(float(p_pred[0]) - p_exp) < 1e-6

    # 2. Exact <1e-6 Noisy-OR residue scoring parity
    rw = cfg["residue_weights"]
    uni = [10, 20, 30]
    apo = {10: 0.8, 20: 0.2, 30: 0.0}
    af = {10: 0.6, 20: 0.1, 30: 0.0}
    esm = {10: 0.7, 20: 0.5, 30: 0.1}
    kv = {10: 0.4, 20: 0.0, 30: 0.2}
    res_p = ranker.score_residues(uni, p2rank_apo=apo, p2rank_afdb=af, esm2_cryptic=esm, kv_apo=kv, is_oligomer=False)
    for u in uni:
        q_miss = (
            (1.0 - 0.58 * (apo[u] ** 0.65))
            * (1.0 - float(rw["w_kv"]) * kv[u])
            * (1.0 - float(rw["w_af_mono"]) * (af[u] ** 0.65))
            * (1.0 - float(rw["w_esm_mono"]) * esm[u])
        )
        exp_v = round(1.0 - q_miss, 5)
        assert abs(res_p[u] - exp_v) < 1e-6

    # 3. Outward solvent-normal projection shifts surface patch away from interior C-alpha cloud
    pts = np.array([[0, 0, 0], [3, 0, 0], [-3, 0, 0], [0, 3, 0], [0, -3, 0], [0, 0, -4]], dtype=float)
    cen = np.array([0.0, 0.0, 2.0])
    proj = project_esm_hotspot_outward(cen, pts, offset_A=3.2)
    assert proj[2] > cen[2] + 2.5


def test_tri_v36_real_examples_unified_clip_and_pre_post_rules(tmp_path: Path):
    params = load_tri_params(PROJECT_ROOT / "data" / "models" / "tri_v3_6_params.json")
    assert params["version"] == "3.6.1"
    assert params["n_biophys_features"] == 12
    assert "s_mpnn_compat" in params["bio_features"]
    assert float(params["scaler_scale"]["s_wcn_open"]) > 0.05

    # Unified AM clipping (0.01 - 0.99)
    am_lo, lg_lo = compute_am_logit(0.00001)
    am_hi, lg_hi = compute_am_logit(0.99999)
    assert abs(am_lo - AM_CLIP_EPS) < 1e-12
    assert abs(am_hi - (1.0 - AM_CLIP_EPS)) < 1e-12
    assert abs(lg_lo + lg_hi) < 1e-12

    # Real bundled example PDBs — NEVER skipped!
    tp53_wt = PROJECT_ROOT / "examples" / "TP53_1TUP_wt.pdb"
    tp53_mut = PROJECT_ROOT / "examples" / "TP53_37ZA_y220c.pdb"
    assert tp53_wt.exists(), f"Bundled example missing: {tp53_wt}"
    assert tp53_mut.exists(), f"Bundled example missing: {tp53_mut}"

    res_y220c = score_variant_tri(tp53_wt, "Y220C", alphamissense=0.96, ddg_fold=3.2, delta_v_repack=93.7)
    assert res_y220c["tri_version"] == "v3.6.1"
    assert res_y220c["post_rules_applied"] is True
    assert "score_calibration_note" in res_y220c
    assert "tri_raw_prob" in res_y220c
    assert "missing_features" in res_y220c
    assert "mpnn_delta_logp" in res_y220c["missing_features"]
    assert res_y220c["mpnn_observed"] is False
    # Exact pre-rule -> post-rule consistency
    exp_post, _ = apply_tri_post_rules(
        res_y220c["tri_raw_prob"],
        is_catalytic_core=res_y220c["is_catalytic_core"],
        is_disulfide=res_y220c["is_disulfide"],
        delta_v_repack=res_y220c["delta_v_repack_A3"],
        n_bio_interfaces=res_y220c["features"]["n_biological_interfaces"],
        dist_pocket=res_y220c["features"]["dist_to_pocket_A"],
        n_pockets=res_y220c["features"]["n_pockets_detected"],
    )
    assert abs(res_y220c["tri_score"] - round(exp_post, 4)) <= 1e-4
    assert res_y220c["tri_score"] >= 0.70
    assert res_y220c["tri_tier"] == "TRI_High_Actionable"

    # CLI == Python API exact parity
    cli_json = tmp_path / "cli_tri.json"
    rc = cli_main([
        "score-tri", "--pdb", str(tp53_wt), "--mutation", "Y220C",
        "--alphamissense", "0.96", "--ddg", "3.2", "--delta-v", "93.7", "--out", str(cli_json),
    ])
    assert rc == 0 and cli_json.is_file()
    cli_res = json.loads(cli_json.read_text(encoding="utf-8"))
    assert cli_res["tri_raw_prob"] == res_y220c["tri_raw_prob"]
    assert cli_res["tri_score"] == res_y220c["tri_score"]

    res_r248w = score_variant_tri(tp53_wt, "R248W", alphamissense=0.99, ddg_fold=0.8, is_catalytic_core=True)
    assert res_r248w["tri_score"] < 0.25
    assert res_r248w["tri_tier"] == "TRI_Minimal_Refractory"

    # --no-post-rules returns calibrated raw probability without soluble-enzyme heuristic rules
    res_raw = score_variant_tri(tp53_wt, "Y220C", alphamissense=0.96, ddg_fold=3.2, delta_v_repack=93.7, apply_post_rules=False)
    assert res_raw["post_rules_applied"] is False
    assert abs(res_raw["tri_score"] - round(res_raw["tri_raw_prob"], 4)) <= 1e-4
    cli_raw_json = tmp_path / "cli_tri_raw.json"
    rc_raw = cli_main([
        "score-tri", "--pdb", str(tp53_wt), "--mutation", "Y220C",
        "--alphamissense", "0.96", "--ddg", "3.2", "--delta-v", "93.7",
        "--no-post-rules", "--out", str(cli_raw_json),
    ])
    assert rc_raw == 0 and cli_raw_json.is_file()
    cli_raw = json.loads(cli_raw_json.read_text(encoding="utf-8"))
    assert cli_raw["post_rules_applied"] is False
    assert cli_raw["tri_score"] == res_raw["tri_score"]


def test_pocket_ranker_feature_context_matches_log1p_contract_and_holo_invariance():
    """Production _build_pocket_feature_context must match benchmark_sota_v3_6 log1p scaling and stay invariant to holo changes."""
    ranker = EvoPocketRanker()
    pockets = [
        {"center": [1.0, 2.0, 3.0], "score": 12.0, "source": "p2rank", "interchain_frac": 0.0},
        {"center": [10.0, 2.0, 3.0], "score": 4.0, "source": "p2rank", "interchain_frac": 0.5},
    ]
    ctx = ranker._build_pocket_feature_context(pockets)
    assert abs(float(ctx[0]["feat"][1]) - math.log1p(12.0)) < 1e-9
    assert abs(float(ctx[1]["feat"][1]) - math.log1p(4.0)) < 1e-9

    # Also verify DiffDock NIM 14-feature contract: dd_raw = log1p(sc_d), dd_rel * apo_rel
    ctx_dd = ranker._build_pocket_feature_context(
        pockets, diffdock_centers=[{"center": [1.0, 2.0, 3.0], "score": 8.0}]
    )
    assert ctx_dd[0]["feat"].shape == (14,)
    assert abs(float(ctx_dd[0]["feat"][11]) - math.log1p(8.0)) < 1e-9
    assert abs(float(ctx_dd[0]["feat"][13]) - 1.0) < 1e-9

    # Holo-invariance unit check: modifying non-apo reference metadata must NOT alter apo-only ranking
    cls_a = ranker.rank_pockets(pockets, mode="learned")
    pockets_alt = [dict(p, _unused_holo_tag="REPLACED_HOLO_9999") for p in pockets]
    cls_b = ranker.rank_pockets(pockets_alt, mode="learned")
    assert len(cls_a) == len(cls_b)
    for a, b in zip(cls_a, cls_b):
        assert abs(float(a["evopocket_score"]) - float(b["evopocket_score"])) < 1e-12
        assert np.allclose(np.asarray(a["center"], float), np.asarray(b["center"], float), atol=1e-12)


def test_cli_out_file_vs_directory_consistency(tmp_path: Path):
    tp53_wt = PROJECT_ROOT / "examples" / "TP53_1TUP_wt.pdb"
    assert tp53_wt.exists()

    an_json = tmp_path / "an_out.json"
    rc = cli_main(["analyze-structure", "--pdb", str(tp53_wt), "--no-p2rank", "--ranker", "geometric", "--out", str(an_json), "--format", "json"])
    assert rc == 0
    assert an_json.is_file(), "--out .json must create a file, not a directory"
    assert json.loads(an_json.read_text(encoding="utf-8"))["structure"] == tp53_wt.name

    sc_json = tmp_path / "c3_out.json"
    scan_class3_mutation(tp53_wt, "Y220C", repack=False, out_dir=sc_json)
    assert sc_json.is_file()
    assert json.loads(sc_json.read_text(encoding="utf-8"))["mutation"] == "Y220C"

    an_dir = tmp_path / "an_bundle"
    analyze_structure(tp53_wt, use_p2rank=False, ranker="geometric", out_dir=an_dir)
    assert (an_dir / "analysis_report.json").is_file()
    assert (an_dir / "pockets.csv").is_file()


# ---------------------------------------------------------------------------
# 2. Four Mandatory Negative-Control Audit Tests (Always Active)
# ---------------------------------------------------------------------------
def test_negative_unverified_clinical_label_rejected():
    """Injecting an unverified or phenotype-inferred record marked eligible_primary_direct MUST FAIL."""
    bad_df = pd.DataFrame([
        {"gene": "GLA", "variant": "N215S", "evidence_class": "direct_cellular_assay", "eligible_primary_direct": True},
        {"gene": "PAH", "variant": "R408W", "evidence_class": "phenotype_inferred", "eligible_primary_direct": True},
    ])
    with pytest.raises(AssertionError, match="eligible_primary_direct"):
        validate_clinical_evidence_table(bad_df)

    unv_df = pd.DataFrame([
        {"gene": "GBA1", "variant": "X1Y", "evidence_class": "unverified", "eligible_primary_direct": False},
    ])
    with pytest.raises(AssertionError, match="Unverified"):
        validate_clinical_evidence_table(unv_df)


def test_negative_protein_split_overlap_caught():
    """Real ID/sequence overlap checks MUST fail when an allegedly independent split shares a train protein or >=30% homolog."""
    train_ups = {"P02766", "P04637", "P00441"}
    leaky_id = pd.DataFrame([
        {"uniprot": "Q99999", "max_pident_to_train": 0.0},
        {"uniprot": "P02766", "max_pident_to_train": 100.0},
    ])
    with pytest.raises(AssertionError, match="UniProt overlap"):
        validate_independent_pocket_split(train_ups, leaky_id)

    leaky_seq = pd.DataFrame([
        {"uniprot": "Q88888", "max_pident_to_train": 38.5},
    ])
    with pytest.raises(AssertionError, match="Sequence-identity overlap"):
        validate_independent_pocket_split(train_ups, leaky_seq, max_allowed_pident=30.0)

    missing_id = pd.DataFrame([{"uniprot": "", "max_pident_to_train": 0.0}])
    with pytest.raises(AssertionError, match="missing UniProt"):
        validate_independent_pocket_split(train_ups, missing_id)


def test_negative_mismatched_model_metric_pairing_caught():
    """Pairing BiophysOnly AUROC with full TRI p-value/NRI MUST FAIL."""
    bad_claim = [{
        "cohort": "AM>0.90",
        "auroc_model": "TRI_BiophysOnly",
        "pvalue_model": "TRI_v3.6",
        "calibration_model": "TRI_v3.6",
        "nri_model": "TRI_v3.6",
    }]
    with pytest.raises(AssertionError, match="Cross-model metric mismatch"):
        validate_model_metric_pairing(bad_claim)


def test_negative_silent_v35_fallback_caught(tmp_path: Path):
    """Missing v3.6 artifact MUST fail rather than silently falling back to an older v3.5 file."""
    v35_file = tmp_path / "pmf_ttr_unbind_v3_5.json"
    v35_file.write_text("{}", encoding="utf-8")
    v36_missing = tmp_path / "pmf_ttr_unbind_v3_6.json"

    with pytest.raises(FileNotFoundError, match="silent fallback forbidden"):
        resolve_artifact_no_silent_fallback(v36_missing)

    # Explicit allowlist succeeds ONLY with explicit inherited provenance tag & SHA-256
    p, tag, digest = resolve_artifact_no_silent_fallback(
        v36_missing,
        inherited_allowlist={v36_missing.name: {"path": str(v35_file), "source_version": "v3.5.0"}},
    )
    assert p == v35_file and tag == "inherited_v3.5.0" and len(digest) == 64


# ---------------------------------------------------------------------------
# 3. Full Scientific Verification Tests (Strict FAIL under EVOCHAP_FULL_AUDIT=1)
# ---------------------------------------------------------------------------
def test_clinical_evidence_v36_provenance_and_cohort_flow():
    ev_p = _require_full_or_skip(RESULTS_DIR / "clinical_evidence_v3_6.csv", "Track A clinical evidence table")
    flow_p = _require_full_or_skip(RESULTS_DIR / "clinical_cohort_flow_v3_6.csv", "Track A cohort flow table")
    ev_df = pd.read_csv(ev_p)
    validate_clinical_evidence_table(ev_df)
    # Zero PAH APV-only rows may be marked eligible_primary_direct
    pah_apv = ev_df[(ev_df["gene"] == "PAH") & (ev_df["evidence_class"] == "phenotype_inferred")]
    assert len(pah_apv) == 240 and not pah_apv["eligible_primary_direct"].any()
    flow_df = pd.read_csv(flow_p)
    assert "Old_DirectExp_3G_N2127_reconciliation" in set(flow_df["cohort_scope"])


def test_pocket_split_manifest_real_overlap_verification():
    man_p = _require_full_or_skip(RESULTS_DIR / "pocket_split_manifest_v3_6.csv", "Track C pocket split manifest")
    man = pd.read_csv(man_p)
    assert man["uniprot"].notna().all() and (man["seq_len"] > 0).all()
    tr_ups = set(man.loc[man["in_esm2_train"], "uniprot"])
    cb_df = man[man["in_cb_test"]]
    # CryptoBench official test has 0 exact UniProt overlap with train-0..3
    assert len(tr_ups & set(cb_df["uniprot"])) == 0
    # Strict <30% external subset passes real ID + BLASTP <30% check
    ext_lt30 = man[man["in_external_panel"] & (man["train_overlap_type"] == "none")]
    validate_independent_pocket_split(tr_ups, ext_lt30, max_allowed_pident=30.0)
    # Zero blank pdb_id / chain in external panel rows
    ext_all = man[man["in_external_panel"]]
    assert ext_all["pdb_id"].fillna("").astype(str).str.strip().ne("").all()
    assert ext_all["chain"].fillna("").astype(str).str.strip().ne("").all()


def test_benchmark_sota_v36_zero_truncation_and_unique_uniprot():
    sota_p = _require_full_or_skip(RESULTS_DIR / "benchmark_sota_v3_6.json", "SOTA pocket benchmark v3.6.2")
    inp_p = _require_full_or_skip(RESULTS_DIR / "benchmark_sota_v3_6_input_stratified.csv", "External 95 input-regime stratification CSV")
    doc = json.loads(sota_p.read_text(encoding="utf-8"))
    assert doc["version"] == "3.6.2"
    assert doc.get("primary_geometry") == "apo_ca"
    assert "input_structure_residues_only" in str(doc.get("residue_universe", ""))
    hi = doc.get("holo_invariance_audit", {})
    assert hi.get("passed") is True
    assert int(hi.get("n_input_upos_exact_match", 0)) == 255
    assert int(hi.get("n_total_target_config_checks", 0)) == 1020
    assert float(hi["max_center_diff_A"]) < 1e-12
    assert float(hi["max_score_diff"]) < 1e-12
    assert float(hi["max_residue_prob_diff"]) < 1e-12
    for ds_key, exp_up in (("CryptoBench_Test", 160), ("ASBench_Chaperones", 67), ("Curated_Chaperones", 22)):
        ds = doc[ds_key]
        assert ds["n_unique_uniprots"] == exp_up
        m = ds["methods"]
        assert "PeSTo_Apo" in m and m["PeSTo_Apo"]["per_protein_auroc_mean"] is not None
        assert "GrASP_Apo" in m and m["GrASP_Apo"]["per_protein_auroc_mean"] is not None
        assert "unique_uniprot_deduplicated" in ds
    assert len(doc.get("class2_gate_ablation", [])) == 12
    # Verify exact 35 / 33 / 27 input-type stratification of the 95 external complexes
    idf = pd.read_csv(inp_p).set_index("regime")
    assert int(idf.loc["ExpApo_SingleChain", "n_complexes"]) == 35
    assert int(idf.loc["ExpApo_MultiChain", "n_complexes"]) == 33
    assert int(idf.loc["AFDB_Fallback", "n_complexes"]) == 27
    assert int(idf.loc["ExpApo_MultiChain", "evo_t3_4_hits"]) == 16
    assert int(idf.loc["ExpApo_MultiChain", "p2rank_afdb_t3_4_hits"]) == 2


def test_blind_2026_panel_audit_and_full_precision_pvalues():
    bp = _require_full_or_skip(RESULTS_DIR / "blind_2024_2026_benchmark_v3_6.json", "External 2026 panel benchmark")
    ep = _require_full_or_skip(RESULTS_DIR / "blind_2024_2026_eligibility_audit_v3_6.csv", "External 2026 eligibility audit")
    bd = json.loads(bp.read_text(encoding="utf-8"))
    assert bd["version"] in ("3.6.1", "3.6.2")
    assert bd["n_independent_families"] == 45
    assert "P2Rank_AFDB" in bd["methods"]
    assert "EvoPocketRanker_v3_5_Base" in bd["methods"]
    for ck, cv in bd["paired_tests"].items():
        assert float(cv["wilcoxon_auroc_p"]) > 0.0, f"Truncated zero p-value in {ck}"
        assert float(cv["mcnemar_top3_4A"]["p"]) > 0.0, f"Truncated zero McNemar p in {ck}"
    # Verify Table 3B post-hoc sensitivity slices match exact recomputed Wilcoxon p-values
    phs = bd["post_hoc_sensitivity"]
    assert abs(float(phs["excl_2_buffers_and_2_comp_cofactors_N41"]["Offline_vs_P2Rank_Apo"]["wilcoxon_auroc_p"]) - 0.003387) < 1e-4
    assert abs(float(phs["excl_buffers_comp_cofactors_and_glycan_N40"]["Offline_vs_P2Rank_Apo"]["wilcoxon_auroc_p"]) - 0.005726) < 1e-4
    assert abs(float(phs["strict_clean_only"]["Offline_vs_P2Rank_Apo"]["wilcoxon_auroc_p"]) - 0.176853) < 1e-4
    edf = pd.read_csv(ep)
    assert len(edf) == 45
    assert int(edf["is_buffer_ligand"].sum()) == 2
    assert int(edf["is_competitive_cofactor_occupied_apo"].sum()) == 2


def test_cftr_dms_separate_oof_files_and_revision_counts():
    rp = _require_full_or_skip(RESULTS_DIR / "tri_v3_6_revision_comparison.json", "TRI revision comparison JSON")
    cp = _require_full_or_skip(RESULTS_DIR / "cftr_dms_coverage_flow_v3_6.csv", "CFTR DMS coverage flow CSV")
    p_tr = _require_full_or_skip(RESULTS_DIR / "clinical_direct_cftr_dms_gla_transfer_v3_6.csv", "CFTR GLA-transfer CSV")
    p_cv = _require_full_or_skip(RESULTS_DIR / "clinical_direct_cftr_dms_pos5cv_oof_v3_6.csv", "CFTR pos5cv OOF CSV")
    rev = json.loads(rp.read_text(encoding="utf-8"))["revised_v36_strict"]
    assert rev["n_primary_direct_cftr_dms_source_variants"] == 100
    assert rev["n_primary_direct_cftr_dms_analyzed_variants"] == 96
    assert rev["n_primary_direct_cftr_dms_discordant_with_mixed"] == 19
    assert len(pd.read_csv(cp)) == 100
    assert len(pd.read_csv(p_tr)) == 96
    assert len(pd.read_csv(p_cv)) == 96


def test_decoy_v36_three_engine_bootstrap_and_delong():
    p = _require_full_or_skip(RESULTS_DIR / "decoy_benchmark_40act_v3_6_summary.json", "3-engine virtual screening summary")
    doc = json.loads(p.read_text(encoding="utf-8"))
    orth = doc.get("matched_5x_orthogonal_v3_6", {})
    pooled = orth.get("pooled", {})
    assert "Consensus_3Engine_Vina_DD_VinardoLE_Z" in pooled
    assert len(pooled["Consensus_3Engine_Vina_DD_VinardoLE_Z"]["auroc_ci95"]) == 2
    dl = orth.get("paired_delong_tests", {}).get("Consensus_3Engine_Vina_DD_VinardoLE_Z__vs__Vina_v1.2.5_Z", {})
    assert float(dl.get("delong_p", 1.0)) < 0.01
