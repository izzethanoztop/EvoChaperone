"""Portable tests for HTML reporting, mocked PDB/UniProt remote fetch, and CLI batch-analyze."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

from evochaperone.analyzer import batch_analyze, fetch_structure
from evochaperone.cli import main as cli_main
from evochaperone.config import PROJECT_ROOT


def test_fetch_structure_mocked_cache(monkeypatch, tmp_path):
    pdb_cif = PROJECT_ROOT / "examples" / "TTR_1F41_dimer.pdb"
    sample_cif = (
        "data_1F41\n_atom_site.group_PDB\n" + pdb_cif.read_text(encoding="utf-8")
    ).encode("utf-8")
    calls = []

    def _fake_get(url, timeout=35):
        calls.append(url)
        if "assembly1.cif" in url:
            return SimpleNamespace(status_code=200, text=sample_cif.decode("utf-8"), content=sample_cif, json=lambda: [])
        if "alphafold.ebi.ac.uk/api/prediction" in url:
            return SimpleNamespace(
                status_code=200,
                text="ok",
                content=b"ok",
                json=lambda: [{"pdbUrl": "https://alphafold.ebi.ac.uk/files/AF-P02766-F1-model_v4.pdb", "latestVersion": 4}],
            )
        return SimpleNamespace(
            status_code=200,
            text=pdb_cif.read_text(encoding="utf-8"),
            content=pdb_cif.read_bytes(),
            raise_for_status=lambda: None,
        )

    import requests
    monkeypatch.setattr(requests, "get", _fake_get)

    p1 = fetch_structure(pdb_id="1F41", cache_dir=tmp_path)
    assert p1.exists() and p1.name == "1F41-assembly1.cif"
    # Second call hits local cache with zero additional HTTP GETs
    n_before = len(calls)
    p2 = fetch_structure(pdb_id="1F41", cache_dir=tmp_path)
    assert p2 == p1 and len(calls) == n_before

    af1 = fetch_structure(uniprot="P02766", cache_dir=tmp_path)
    assert af1.exists() and af1.name == "AF-P02766-F1-model_v4.pdb"


def test_cli_analyze_html_report_and_batch_demo(tmp_path, capsys):
    rep_html = tmp_path / "ttr_report.html"
    rc = cli_main([
        "analyze-structure",
        "--pdb", str(PROJECT_ROOT / "examples" / "TTR_1F41_dimer.pdb"),
        "--no-p2rank",
        "--smiles", "O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1",
        "--report-html", str(rep_html),
        "--format", "json",
    ])
    assert rc == 0
    _ = json.loads(capsys.readouterr().out)
    assert rep_html.exists()
    htxt = rep_html.read_text(encoding="utf-8")
    assert "3Dmol" in htxt or "py3Dmol" in htxt
    assert "BSA" in htxt and "Pocket Centroid Projection" in htxt
    assert "<svg" in htxt

    batch_out = tmp_path / "batch_out"
    rc2 = cli_main([
        "batch-analyze",
        "--input", str(PROJECT_ROOT / "examples" / "batch_demo.csv"),
        "--out", str(batch_out),
        "--no-p2rank",
        "--format", "json",
    ])
    assert rc2 == 0
    _ = json.loads(capsys.readouterr().out)
    assert (batch_out / "batch_summary.csv").exists()
    assert (batch_out / "batch_summary.json").exists()
    assert (batch_out / "batch_report.html").exists()
    with open(batch_out / "batch_summary.csv", "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    assert rows[0]["name"] == "TTR_1F41_dimer"
    assert float(rows[1]["delta_cavity_vol_A3"]) > 50.0


def test_batch_analyze_api_direct(tmp_path):
    res = batch_analyze(
        PROJECT_ROOT / "examples" / "batch_demo.csv",
        tmp_path / "api_batch",
        use_p2rank=False,
    )
    assert res["n_targets"] == 3
    assert Path(res["batch_html"]).exists()
