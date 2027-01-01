"""Regression tests for EvoChaperone v1.1 deliverables, MedChem QC, MD/MM-GBSA/footprint, and figures."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from evochaperone.config import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR


def _req(path):
    if not path.exists():
        pytest.skip(f"{path.name} not present")
    return path


def test_v6_md_summary_and_timeseries():
    md = pd.read_csv(_req(RESULTS_DIR / "md_rescue_v6_summary.csv"))
    assert len(md) == 24
    assert (md["ns"] >= 10.0).all()
    assert set(md["oligomeric_state"]) == {"monomer", "dimer", "tetramer"}
    holo = md[md["ligand_sdf"].notna()]
    assert len(holo) == 18
    assert set(holo["formal_charge"].astype(int)) == {1, 0, -1}
    assert holo["contact_occupancy_pct"].notna().all()
    assert holo["interaction_energy_kcal_mol_mean"].notna().all()
    assert holo["mmgbsa_dg_bind_mean"].notna().all()
    tet_holo = holo[holo["oligomeric_state"] == "tetramer"]
    assert len(tet_holo) == 8
    tet_non_met = tet_holo[~tet_holo["arm"].str.contains("Metformin")]
    assert (tet_non_met["contact_occupancy_pct"] == 100.0).all()
    if (RESULTS_DIR / "md_rescue_v6_timeseries").exists():
        for rel in md["timeseries_csv"]:
            p = PROJECT_ROOT / rel
            assert p.exists() and p.stat().st_size > 1000
    mmgbsa = pd.read_csv(_req(RESULTS_DIR / "md_mmgbsa_summary.csv"))
    assert len(mmgbsa) == 18
    assert (mmgbsa["split_check_err_kcal_mol"] < 0.05).all()
    fp = pd.read_csv(_req(RESULTS_DIR / "md_per_residue_footprint.csv"))
    assert len(fp) >= 500
    assert "TTR_V30M_tetramer_Metformin_decoy_pH74" in set(fp["arm"])
    fel = json.loads(_req(RESULTS_DIR / "md_fel_and_stats.json").read_text(encoding="utf-8"))
    assert "TTR4_Gen3_vs_Met_mmgbsa" in fel.get("block_stats", {})


def test_v6_medchem_cofold_table():
    cf = pd.read_csv(_req(RESULTS_DIR / "chaperone_cofold_v6.csv"))
    assert len(cf) >= 11
    by_cand = cf.set_index("candidate")
    assert bool(by_cand.loc["Gen_TTR_1_MolMIM", "reactive_ring_flag"]) is True
    assert bool(by_cand.loc["Gen_TTR_2_MolMIM", "reactive_ring_flag"]) is True
    assert bool(by_cand.loc["Gen_TTR_3_MolMIM", "passes_medchem_qc"]) is True
    assert bool(by_cand.loc["Gen_TP53_2_MolMIM", "passes_medchem_qc"]) is True


def test_v6_figures_and_audit():
    na = pd.read_csv(_req(RESULTS_DIR / "number_audit_v6.tsv"), sep="\t")
    assert len(na) >= 200
    for stem in (
        "Fig1_architecture", "Fig2_landscape", "Fig3_evolution", "Fig4_benchmarks",
        "Fig5_class2", "Fig6_class3", "Fig7_design", "Fig8_md_dynamics",
        "Fig9_structural_mechanism", "FigS1_md_fel",
    ):
        for ext in (".png", ".pdf"):
            fp = _req(FIGURES_DIR / f"{stem}{ext}")
            assert fp.stat().st_size > 5000

    bundle_dir = PROJECT_ROOT / "manuscript" / "submission_bundle_ISCLS"
    if bundle_dir.exists():
        assert (bundle_dir / "01_Manuscript_PDF" / "EvoChaperone_ISCLS_Manuscript.pdf").stat().st_size > 100000
        assert (bundle_dir / "04_Supplementary_Material" / "FigS1_md_fel.pdf").stat().st_size > 5000
        assert (bundle_dir / "05_Editorial_Docs" / "README_BUNDLE.txt").exists()

    supp_dir = PROJECT_ROOT / "manuscript" / "supplementary_tables"
    if supp_dir.exists():
        files = {p.name for p in supp_dir.glob("TableS*.csv*") if p.is_file()}
        assert len(files) == 18
        assert "TableS11a_chaperone_cofold_v5.csv" not in files
        assert "TableS17_md_per_residue_footprint.csv" in files


def test_v6_references_all_verified():
    ref_p = PROJECT_ROOT / "manuscript" / "references_strict.json"
    if not ref_p.exists():
        pytest.skip("references_strict.json not present")
    refs = json.loads(ref_p.read_text(encoding="utf-8"))
    assert len(refs["verified"]) >= 47
    assert len(refs["failed"]) == 0
