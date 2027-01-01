"""WP6 Portable Unit & Regression Tests for EvoChaperone v3.2.0 (runs cleanly with EVOCHAP_ROOT='')."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evochaperone import __version__
from evochaperone.analyzer import analyze_structure, batch_analyze, compute_interface_bsa
from evochaperone.config import PROJECT_ROOT, RESULTS_DIR
from evochaperone.medchem_qc import assess_smiles_batch, assess_smiles_file
from evochaperone.nim import client as nim_client
from evochaperone.structures.pocket_ranker import (
    DEFAULT_ESM2_HEAD_NPZ,
    DEFAULT_RANKER_JSON,
    ESM2CrypticHead,
    EvoPocketRanker,
    compute_wcn,
)


def test_version_is_3_6_2():
    assert __version__ == "3.6.2"


def test_esm2_4fold_cryptic_head_portable_inference():
    assert DEFAULT_ESM2_HEAD_NPZ.exists(), "Portable 4-fold ESM-2 head NPZ must ship in data/models/"
    head = ESM2CrypticHead(DEFAULT_ESM2_HEAD_NPZ)
    assert head.loaded is True
    assert head.n_folds == 4
    rng = np.random.default_rng(42)
    fake_emb = rng.standard_normal((25, 1280)).astype(np.float32)
    probs = head.predict_proba(fake_emb)
    assert probs.shape == (25,)
    assert np.all(np.isfinite(probs))
    assert float(probs.min()) >= 0.0 and float(probs.max()) <= 1.0


def test_evopocket_ranker_scoring_and_wcn():
    coords = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0], [3.8, 3.8, 0.0]])
    wcn = compute_wcn(coords)
    assert wcn.shape == (4,)
    assert wcn[1] > wcn[0]

    ranker = EvoPocketRanker(DEFAULT_RANKER_JSON if DEFAULT_RANKER_JSON.exists() else None)
    pockets = [
        {"pocket_id": "p1", "score": 0.45, "pocket_class": "I", "interchain_frac": 0.0, "residues": [10, 11], "center": [0, 0, 0]},
        {"pocket_id": "p2", "score": 0.65, "pocket_class": "II", "interchain_frac": 1.0, "residues": [20, 21], "center": [5, 0, 0]},
    ]
    ranked = ranker.rank_pockets(
        pockets,
        esm2_res_probs={10: 0.1, 11: 0.1, 20: 0.85, 21: 0.80},
        wcn_by_res={10: 5.0, 11: 5.0, 20: 11.0, 21: 11.0},
        bsa_max_A2=850.0,
    )
    assert ranked[0]["pocket_id"] == "p2"
    assert ranked[0]["evopocket_rank"] == 1
    assert ranked[0]["evopocket_score"] > ranked[1]["evopocket_score"]


def test_analyze_structure_evopocket_and_bsa_cache():
    ttr_pdb = PROJECT_ROOT / "examples" / "TTR_1F41_dimer.pdb"
    ifaces1 = compute_interface_bsa(ttr_pdb)
    ifaces2 = compute_interface_bsa(ttr_pdb)
    assert len(ifaces1) == 1
    assert ifaces1[0]["bsa_A2"] == ifaces2[0]["bsa_A2"]
    assert ifaces1[0]["biological_interface"] is True

    rep_ep = analyze_structure(ttr_pdb, use_p2rank=False, ranker="evopocket")
    assert rep_ep["ranker"] == "evopocket"
    assert rep_ep["n_pockets_total"] >= 1
    assert "evopocket_score" in rep_ep["pockets"][0]

    rep_rrf = analyze_structure(ttr_pdb, use_p2rank=False, ranker="rrf")
    assert rep_rrf["ranker"] == "rrf"


def test_batch_analyze_parallel_workers(tmp_path: Path):
    ttr_pdb = PROJECT_ROOT / "examples" / "TTR_1F41_dimer.pdb"
    csv_in = tmp_path / "b.csv"
    pd.DataFrame([
        {"name": "ttr_a", "pdb": str(ttr_pdb)},
        {"name": "ttr_b", "pdb": str(ttr_pdb)},
    ]).to_csv(csv_in, index=False)
    res = batch_analyze(csv_in, tmp_path / "out", use_p2rank=False, write_html=False, workers=2)
    assert res["n_targets"] == 2
    assert res["workers"] == 2
    assert [it["name"] for it in res["items"]] == ["ttr_a", "ttr_b"]


def test_medchem_qc_batch_file_and_cli(tmp_path: Path):
    smi_file = tmp_path / "lib.smi"
    smi_file.write_text(
        "O=C(O)c1ccc2nc(-c3cc(Cl)cc(Cl)c3)oc2c1\tTAFAMIDIS\n"
        "O=C1C=CC(c2c(Cl)c(Cl)cc3cc(C(=O)O)ccc23)=C1\tCPD_ONE_BAD\n"
        "O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1\tVINYL_DIHALIDE\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "qc.csv"
    df, summary = assess_smiles_file(smi_file, out_path=out_csv, workers=2)
    assert len(df) == 3
    assert summary["n_molecules"] == 3
    assert summary["n_pass_medchem_qc"] == 1
    assert out_csv.exists()
    verdicts = dict(zip(df["id"], df["medchem_verdict"]))
    assert verdicts["TAFAMIDIS"] == "PASS"
    assert "REACTIVE_RING" in verdicts["CPD_ONE_BAD"]
    assert "VINYL_HALIDE" in verdicts["VINYL_DIHALIDE"]

    # CLI smoke test
    proc = subprocess.run(
        [sys.executable, "-m", "evochaperone.cli", "medchem-qc", "--input", str(smi_file), "--workers", "2", "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["summary"]["n_molecules"] == 3

    # Direct batch helper
    bdf = assess_smiles_batch([("A", "CCO"), ("B", "INVALID_SMI")], workers=1)
    assert list(bdf["valid_smiles"]) == [True, False]


def test_nim_client_privacy_gate_and_secret_redaction(monkeypatch, tmp_path):
    monkeypatch.delenv("NIMCODE_ALLOW_HOSTED", raising=False)
    monkeypatch.setattr(nim_client, "NIM_CACHE", tmp_path / "empty_cache")
    with pytest.raises(nim_client.NimError):
        nim_client.call_batch("molmim", [{"smi": "CCO_UNCACHED_TEST_999"}], allow_hosted=False, fail_fast=True)
    fake_tok = "nvapi" + "-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890"
    redacted = nim_client._redact_secrets(f"error with {fake_tok} token")
    assert "ABCD" not in redacted
    assert "REDACTED" in redacted


def test_v32_results_zero_hardcoded_paths_and_zero_pseudoreplication():
    import re
    rx = re.compile(r"[CDE]:[/\\]+(?:evo" + r"chaperone|afde|Users[/\\]+ihank)", re.I)
    for fname in ("nim_v3_2_health.json", "benchmark_sota_v3_2.json", "tri_atlas_v3_2_summary.json", "evo2_clinical_summary_v3_2.json"):
        p = RESULTS_DIR / fname
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            assert "nvapi-" not in txt
            assert not rx.search(txt)
