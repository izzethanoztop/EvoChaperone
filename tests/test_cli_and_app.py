"""Portable unit, CLI, live-analysis, protonation, and 5-tab Streamlit AppTest checks."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from evochaperone.cli import main as cli_main
from evochaperone.config import EXAMPLES_DIR, PROJECT_ROOT


def test_no_hardcoded_personal_paths():
    import re
    rx = re.compile(r"[CDE]:[/\\]+(?:evo" + r"chaperone|afde|Users[/\\]+ihank)", re.I)
    check_dirs = [
        PROJECT_ROOT / d
        for d in ("src", "app", "tests", "docs", "results", "scripts", "examples", "manuscript/supplementary_tables")
    ]
    check_files = [PROJECT_ROOT / f for f in ("Makefile", "Dockerfile", "README.md", "pyproject.toml")]
    files = list(check_files)
    for d in check_dirs:
        if d.exists():
            files.extend(
                p for p in d.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
                and p.suffix in (".py", ".csv", ".tsv", ".json", ".md", ".tex", ".yml", ".ps1", "")
            )
    hits = []
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if rx.search(txt):
            hits.append(str(p.relative_to(PROJECT_ROOT)))
    assert not hits, f"Hardcoded paths found: {hits}"


def test_cli_help_and_query(capsys):
    with pytest.raises(SystemExit) as exc:
        cli_main(["--help"])
    assert exc.value.code == 0
    capsys.readouterr()

    rc = cli_main(["query", "--gene", "TP53", "--format", "json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_genes_matched"] == 1
    assert out["genes"][0]["gene"] == "TP53"


def test_cli_analyze_structure_ttr_example(tmp_path, capsys):
    pdb = EXAMPLES_DIR / "TTR_1F41_dimer.pdb"
    assert pdb.exists()
    out_dir = tmp_path / "ttr_out"
    rc = cli_main(["analyze-structure", "--pdb", str(pdb), "--no-p2rank", "--out", str(out_dir), "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["n_biological_interfaces"] >= 1
    assert payload["class_counts"]["II"] >= 1
    assert (out_dir / "analysis_report.json").exists()
    assert (out_dir / "pockets.csv").exists()
    assert (out_dir / "interfaces.csv").exists()


def test_cli_scan_class3_tp53_example(tmp_path, capsys):
    pdb = EXAMPLES_DIR / "TP53_1TUP_wt.pdb"
    assert pdb.exists()
    out_dir = tmp_path / "c3_out"
    rc = cli_main(["scan-class3", "--pdb", str(pdb), "--mutation", "Y220C", "--out", str(out_dir), "--format", "json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mutation"] == "Y220C"
    assert payload["delta_cavity_vol_A3"] > 20.0
    assert payload["is_class3_opener"] is True
    assert (out_dir / "class3_scan.json").exists()


def test_cli_benchmark_summary(capsys):
    rc = cli_main(["benchmark-summary", "--format", "json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert "asbench_chaperones" in data
    assert "cryptobench" in data
    assert "tsuboyama_epistasis" in data
    # v2.0 flagship summaries when persisted in results/
    for k in (
        "tri_atlas",
        "proteome_enrichment_v2",
        "pagel_full_v2",
        "tsuboyama_v2",
        "asbench_chaperones_v2",
        "cryptobench_v2",
        "class3_scan_v2",
        "fda_screen_v2",
        "pmf_ttr_dissociation_v2",
    ):
        assert k in data, f"Missing v2 summary key {k}"


def test_protonation_rules_ph74():
    pytest.importorskip("rdkit")
    from evochaperone.md.protonation import protonate_smiles_ph74

    rez = protonate_smiles_ph74("CNC(=O)C1=CC(=C(C=C1)NCC#CC2=CC3=C(C=CC=C3N2CC(F)(F)F)NC4CCN(CC4F)C)OC")
    assert rez.formal_charge == 1

    taf = protonate_smiles_ph74("C1=CC2=C(C=C1C(=O)O)OC(=N2)C3=CC(=CC(=C3)Cl)Cl")
    assert taf.formal_charge == -1

    gen1 = protonate_smiles_ph74("O=C1C=CC(c2c(Cl)c(Cl)cc3cc(C(=O)O)ccc23)=C1")
    assert gen1.formal_charge == -1

    gen2 = protonate_smiles_ph74("CN1c2ccccc2CC[C@H]1CNc1cccc(C(F)(F)F)c1C#N")
    assert gen2.formal_charge == 0

    gen3 = protonate_smiles_ph74("O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1")
    assert gen3.formal_charge == -1

    # Conjugated biguanides stay strictly monoprotonated (+1) and idempotent at pH 7.4
    for met_smi in (
        "CN(C)C(=N)NC(=N)N",
        "CN(C)C(N)=NC(=N)N",
        "CN(C)C(=[NH2+])NC(=N)N",
    ):
        met = protonate_smiles_ph74(met_smi)
        assert met.formal_charge == 1
        assert protonate_smiles_ph74(met.smiles_ph74).formal_charge == 1


def test_cli_medchem_qc(tmp_path, capsys):
    pytest.importorskip("rdkit")
    # Clean v2 lead PASS: TTR_Bioiso_CF3Pip
    rc = cli_main([
        "medchem-qc",
        "--smiles", "O=C(O)c1ccc2ccc(C(=O)N3CCC(C(F)(F)F)CC3)cc2c1",
        "--format", "json",
    ])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["passes_medchem_qc"] is True
    assert out["medchem_verdict"] == "PASS"

    # Legacy Gen_TTR_3_MolMIM caught by vinyl-halide alert in v2.0
    rc_v = cli_main([
        "medchem-qc",
        "--smiles", "O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1",
        "--format", "json",
    ])
    assert rc_v == 0
    out_v = json.loads(capsys.readouterr().out)
    assert out_v["passes_medchem_qc"] is False
    assert out_v["vinyl_halide_flag"] is True

    # Reactive ring FAIL: Gen_TTR_1_MolMIM (cyclopentadienone)
    out_csv = tmp_path / "mc.csv"
    rc2 = cli_main([
        "medchem-qc",
        "--smiles", "O=C1C=CC(c2c(Cl)c(Cl)cc3cc(C(=O)O)ccc23)=C1",
        "--format", "csv",
        "--out", str(out_csv),
    ])
    assert rc2 == 0
    txt = capsys.readouterr().out
    assert "cyclopentadienone" in txt
    assert out_csv.exists()


def test_streamlit_apptest_five_tabs_and_live_analysis():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at = st_testing.AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=60)
        at.run()
        assert not at.exception, f"AppTest init exception: {at.exception}"
        assert len(at.tabs) == 5

        run_btns = [b for b in at.button if b.label == "Run Live Analysis"]
        assert len(run_btns) == 1
        run_btns[0].click().run()
        assert not at.exception, f"Tab 5 live analysis exception: {at.exception}"
        assert not at.error, f"Tab 5 reported error: {[e.value for e in at.error]}"
        assert any("Analyzed" in s.value for s in at.success), "Live analysis success banner missing"

        mc_btns = [b for b in at.button if b.label == "Run MedChem QC"]
        assert len(mc_btns) == 1
        mc_btns[0].click().run()
        assert not at.exception, f"Tab 5 MedChem QC exception: {at.exception}"
        assert any("MedChem Verdict: PASS" in s.value for s in at.success), "MedChem QC PASS banner missing"

        depr = [
            str(w.message)
            for w in caught
            if "deprecat" in str(w.message).lower() and "streamlit" in str(w.filename).lower()
        ]
        assert not depr, f"Streamlit deprecation warnings: {depr}"


def test_quickstart_script_runs():
    proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "examples" / "quickstart.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"quickstart failed: {proc.stderr}"
    assert "Biological interfaces (BSA >= 400 A^2): 1" in proc.stdout
