"""End-to-end verification tests for EvoChaperone Atlas v5 deliverables."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def _req(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path.name} not yet generated")
    return path


def test_tsuboyama_v5_unsubsampled():
    d = json.loads(_req(RESULTS / "tsuboyama_v5_summary.json").read_text(encoding="utf-8"))
    assert d["n_domains"] == 20
    assert d["n_doubles"] == 22456
    assert d["leakage"]["train_test_overlap"] == 0
    assert d["pooled_0.5"]["auroc_thermo"] > d["pooled_0.5"]["auroc_thermo_additive_null"]
    assert d["pooled_0.5"]["auroc_thermo"] > 0.60


def test_pagel_100pairs_zero_failures():
    d = json.loads(_req(RESULTS / "pagel_top_pairs_summary.json").read_text(encoding="utf-8"))
    assert d["n_tested"] == 100
    assert d["n_failed"] == 0
    assert d["n_q_lt_0.05"] >= 15
    assert d["median_lrt_case"] > d["median_lrt_control"]


def test_class2_bsa_resores_ttr_gla_and_separates_fragments():
    d = json.loads(_req(RESULTS / "class2_bsa_summary.json").read_text(encoding="utf-8"))
    by_gene = {r["gene"]: r for r in d["results"]}
    assert by_gene["TTR"]["status"] == "ok" and by_gene["TTR"]["n_bsa400"] == 2
    assert by_gene["TTR"]["is_fragment"] is False
    assert by_gene["GLA"]["status"] == "ok" and by_gene["GLA"]["n_bsa400"] == 1
    assert by_gene["GLA"]["is_fragment"] is False
    assert by_gene["CFTR"]["is_fragment"] is True
    assert by_gene["ALPL"]["status"] == "ok" and by_gene["GJB2"]["status"] == "ok"
    assert d["class_II_bsa400_full_domain_genes"] == 45


def test_boltz_oligomers_claimable_vs_raw():
    d = json.loads(_req(RESULTS / "boltz_oligomers.json").read_text(encoding="utf-8"))
    qc_pass = [v for v in d.values() if isinstance(v, dict) and v.get("qc_pass")]
    assert len(qc_pass) == 5
    assert sum(v["class_II"] for v in qc_pass) == 42
    assert sum(v["class_II_raw"] for v in qc_pass) == 45


def test_atlas_v5_fixes_all_v4_defects():
    atlas = pd.read_parquet(_req(RESULTS / "evochaperone_atlas_v5.parquet"))
    genes = pd.read_csv(_req(RESULTS / "evochaperone_genes_v5.csv"))
    pockets = pd.read_parquet(_req(RESULTS / "evochaperone_pockets_v5.parquet"))
    asum = json.loads(_req(RESULTS / "atlas_v5_summary.json").read_text(encoding="utf-8"))

    assert not atlas.duplicated(subset=["gene", "pos", "mut_aa"]).any()
    assert len(atlas) == asum["rows"]
    assert len(genes) == asum["genes"]
    assert not pockets.empty
    assert asum["genes_with_plddt"] >= 1665
    # Zero pocketed AFDB genes may have missing plddt_mean (only experimental PDB-only >2700aa genes lack AFDB)
    missing_plddt_with_pockets = genes[(genes.n_pockets > 0) & (genes.plddt_mean.isna())]
    assert len(missing_plddt_with_pockets) <= 5

    gmap = genes.set_index("gene")
    assert int(gmap.loc["TTR", "class_II_full_domain"]) == 2
    assert int(gmap.loc["GLA", "class_II_full_domain"]) == 1
    assert bool(gmap.loc["CFTR", "class_II_is_fragment"]) is True
    assert int(gmap.loc["TP53", "class_III"]) == 1
    assert "priority_tier" in genes.columns


def test_external_benchmarks_v5_scale_and_signal():
    asb = json.loads(_req(RESULTS / "benchmark_asbench_chaperone_v5_summary.json").read_text(encoding="utf-8"))
    assert asb["n_total"] >= 50
    assert asb["state_dependent"]["top3_le5A"] > asb["afdb_static"]["top3_le5A"]
    assert asb["mcnemar_any"]["p"] < 0.01

    cb = json.loads(_req(RESULTS / "benchmark_cryptobench_v5_summary.json").read_text(encoding="utf-8"))
    assert cb["n_evaluated"] >= 50
    assert cb["holo_state"]["top3_le5A"] > cb["afdb_static"]["top3_le5A"]


def test_class3_v5_experimental_boltz_and_scan():
    exp = json.loads(_req(RESULTS / "class3_experimental_pairs_v5.json").read_text(encoding="utf-8"))
    emap = {r["pair"]: r for r in exp}
    assert len(exp) == 8
    assert emap["TP53_Y220C_apo"]["delta_cavity_vol"] > 40.0
    assert emap["T4Lys_L99A"]["delta_cavity_vol"] > 80.0
    assert emap["T4Lys_L99F_ctrl"]["delta_cavity_vol"] < 15.0
    assert emap["T4Lys_F153V"]["delta_cavity_vol"] < 0.0

    bif = json.loads(_req(RESULTS / "tp53_boltz_induced_fit_v5.json").read_text(encoding="utf-8"))
    assert bif["Y220C_Rezatapopt"]["dist_to_220_A"] < 5.0
    assert bif["Y220C_Rezatapopt"]["cavity_volume_220"] > 200.0
    assert bif["WT_Rezatapopt_ctrl"]["dist_to_220_A"] > 10.0
    assert bif["WT_Rezatapopt_ctrl"]["cavity_volume_220"] < 100.0

    c3s = json.loads(_req(RESULTS / "class3_scan_v5_summary.json").read_text(encoding="utf-8"))
    assert c3s["n_scanned"] >= 50
    assert c3s["n_repack_gain_ge10"] >= 15


def test_chaperone_design_and_md_v5():
    vsum = json.loads(_req(RESULTS / "vina_screen_v5_summary.json").read_text(encoding="utf-8"))
    assert len(vsum) >= 4
    for g, rec in vsum.items():
        assert rec["n_rescue"] >= 100

    cf = pd.read_parquet(_req(RESULTS / "chaperone_cofold_v5.parquet"))
    assert len(cf) >= 6
    assert cf["affinity_pic50"].notna().any()

    md = pd.read_csv(_req(RESULTS / "md_rescue_v5_summary.csv"))
    assert len(md) >= 10
    assert (md["native_Q_mean"] > 0.5).all()
    assert (md["pocket_rmsf_mean_A"] > 0.0).all()


def test_v5_figures_and_audit():
    na = pd.read_csv(_req(RESULTS / "number_audit_v5.tsv"), sep="\t")
    assert len(na) >= 40
    fig_dir = ROOT / "figures"
    for stem in (
        "Fig2_landscape", "Fig3_evolution", "Fig4_benchmarks",
        "Fig5_class2", "Fig6_class3", "Fig7_design",
    ):
        png = fig_dir / f"{stem}.png"
        pdf = fig_dir / f"{stem}.pdf"
        if not png.exists():
            pytest.skip(f"{stem} not yet generated")
        assert png.stat().st_size > 10_000 and pdf.stat().st_size > 5_000
