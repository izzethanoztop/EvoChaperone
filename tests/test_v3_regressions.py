"""Portable regression and schema verification tests for EvoChaperone v3.0 deliverables."""
from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from evochaperone import __atlas_version__, __version__
from evochaperone.cli import main as cli_main
from evochaperone.config import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR


def _req(path):
    if not path.exists():
        pytest.skip(f"{path.name} not yet generated")
    return path


def test_v3_version_and_cli_benchmark_summary(capsys):
    assert __version__ == "3.6.2"
    assert __atlas_version__ == "v3.6"
    rc = cli_main(["benchmark-summary", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    for k in (
        "nim_v3_health",
        "clinical_amenable_summary_v3",
        "evo2_clinical_summary_v3",
        "tri_atlas_v3",
        "asbench_chaperones_v3",
        "cryptobench_v3",
        "class3_scan_v3",
        "design_v3",
    ):
        assert k in data, f"Missing v3 benchmark summary key: {k}"


def test_v3_clinical_tri_and_evo2_metrics():
    tri = json.loads(_req(RESULTS_DIR / "tri_atlas_v3_summary.json").read_text(encoding="utf-8"))
    assert tri["n_variants"] == 20722
    assert tri["n_genes"] == 1710
    logo = pd.read_csv(_req(RESULTS_DIR / "tri_logo_benchmark_v3.csv"))
    gla = logo[(logo["gene"] == "GLA") & (logo["subset"] == "all_assayed")].iloc[0]
    pah = logo[(logo["gene"] == "PAH") & (logo["subset"] == "all_assayed")].iloc[0]
    assert gla["tri_v3_logo_auroc"] > 0.80
    assert gla["q4_vs_q1_or"] > 10.0
    assert pah["tri_v3_logo_auroc"] > pah["am_inv_auroc"]

    evo2 = json.loads(_req(RESULTS_DIR / "evo2_clinical_summary_v3.json").read_text(encoding="utf-8"))
    assert evo2["n_evaluated"] >= 20


def test_v3_multistate_beats_baselines_and_class3_scale():
    asb = json.loads(_req(RESULTS_DIR / "benchmark_asbench_chaperone_v3_summary.json").read_text(encoding="utf-8"))
    m_a = asb["methods"]
    assert m_a["evochaperone_multistate"]["top3_dca_le4A"] > m_a["p2rank_apo"]["top3_dca_le4A"]
    assert m_a["evochaperone_multistate"]["top3_dca_le4A"] > m_a["p2rank_afdb"]["top3_dca_le4A"]
    assert m_a["evochaperone_multistate"]["residue_auroc"] > m_a["p2rank_apo"]["residue_auroc"]

    cb = json.loads(_req(RESULTS_DIR / "benchmark_cryptobench_v3_summary.json").read_text(encoding="utf-8"))
    m_c = cb["methods"]
    assert m_c["evochaperone_multistate"]["top3_dca_le4A"] > m_c["p2rank_apo"]["top3_dca_le4A"]
    assert m_c["evochaperone_multistate"]["top3_dca_le5A"] > m_c["p2rank_afdb"]["top3_dca_le5A"]

    c3 = json.loads(_req(RESULTS_DIR / "class3_scan_v3_summary.json").read_text(encoding="utf-8"))
    assert c3["n_scanned"] >= 750
    assert c3["n_repack_gain_ge10"] >= 400


def test_v3_pareto_fda_md_and_clean_references():
    des = json.loads(_req(RESULTS_DIR / "design_v3_summary.json").read_text(encoding="utf-8"))
    assert des["n_pareto_optimal_leads"] >= 1
    mp_gate_p = RESULTS_DIR / "miniprotein_gate_v3_1.json"
    if mp_gate_p.exists():
        mp_gate = json.loads(mp_gate_p.read_text(encoding="utf-8"))
        assert mp_gate["decision"] == "EXCLUDED_FROM_MAIN_CLAIMS"

    fda3 = json.loads(_req(RESULTS_DIR / "fda_screen_v3_summary.json").read_text(encoding="utf-8"))
    assert fda3["fluorescein_excluded"] is True
    assert fda3["ldlr_w490g_fix"]["fixed_v3_mean_kcal_mol"] < 0.0

    md3 = json.loads(_req(RESULTS_DIR / "md_v3_summary.json").read_text(encoding="utf-8"))
    assert md3["n_trajectories_analyzed"] >= 30
    assert md3["total_simulation_ns"] >= 300.0

    refs = json.loads(_req(PROJECT_ROOT / "manuscript" / "references_strict.json").read_text(encoding="utf-8"))
    assert len(refs["verified"]) >= 62
    assert len(refs["failed"]) == 0


def test_v3_nature_figures_and_abstract_length():
    tex_p = PROJECT_ROOT / "manuscript" / "manuscript.tex"
    if tex_p.exists():
        tex = tex_p.read_text(encoding="utf-8")
        m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
        if m:
            body = re.sub(r"\\(textbf|textit|emph|textrm|texttt)\{([^}]*)\}", r"\2", m.group(1))
            body = re.sub(r"\$([^$]+)\$", r" \1 ", body)
            body = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", body)
            wc = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9\-./+%]*", body))
            assert 100 <= wc <= 185, f"Nature Abstract word count {wc} outside target range"

    for stem in ("Fig1_architecture", "Fig7_design", "Fig8_md_dynamics", "Fig9_structural_mechanism", "FigS1_md_fel", "FigS2_pmf_allostery", "FigS3_fda_crossscore"):
        p_png = FIGURES_DIR / f"{stem}.png"
        p_pdf = FIGURES_DIR / f"{stem}.pdf"
        if not p_png.exists():
            pytest.skip(f"{stem}.png not yet rebuilt")
        assert p_png.stat().st_size > 10_000 and p_pdf.stat().st_size > 5_000
