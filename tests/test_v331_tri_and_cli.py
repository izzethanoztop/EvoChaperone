"""Offline unit tests for EvoChaperone v3.3.1 upgrades: live TRI scorer, v3.3 benchmark-summary, and ESM-2 transparency."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from evochaperone.analyzer import analyze_structure
from evochaperone.cli import main as cli_main
from evochaperone.config import EXAMPLES_DIR
from evochaperone.structures.pocket_ranker import _ESM2_MEM_CACHE
from evochaperone.tri import score_variant_tri


def test_score_variant_tri_separates_tp53_y220c_from_r248w() -> None:
    """Live TRI v3.2 scorer separates rescuable TP53 Y220C from DNA-contact refractory R248W."""
    tp53_pdb = EXAMPLES_DIR / "TP53_1TUP_wt.pdb"
    assert tp53_pdb.exists()

    y220c = score_variant_tri(
        tp53_pdb,
        "Y220C",
        alphamissense=0.96,
        ddg_fold=3.2,
        active_site_residues="248,273,280",
        delta_v_repack=93.7,
    )
    r248w = score_variant_tri(
        tp53_pdb,
        "R248W",
        alphamissense=0.99,
        ddg_fold=1.2,
        active_site_residues="248,273,280",
    )

    assert y220c["is_catalytic_core"] is False
    assert r248w["is_catalytic_core"] is True
    assert y220c["features"]["dist_to_active_site_A"] > 15.0
    assert r248w["features"]["dist_to_active_site_A"] == 0.0
    assert y220c["tri_score"] > 0.50
    assert r248w["tri_tier"] == "TRI_Minimal_Refractory"
    assert y220c["tri_score"] > r248w["tri_score"] + 0.40
    assert y220c["tri_biophys_only"] > r248w["tri_biophys_only"] + 0.15
    assert y220c["tri_biophys_only"] > 3.5 * r248w["tri_biophys_only"]


def test_score_variant_tri_am_free_and_oligomer_ttr() -> None:
    """When AlphaMissense is omitted, score_variant_tri returns AM-free TRI_BiophysOnly and detects TTR oligomer interface."""
    ttr_pdb = EXAMPLES_DIR / "TTR_1F41_dimer.pdb"
    assert ttr_pdb.exists()

    res = score_variant_tri(ttr_pdb, "V30M", ddg_fold=2.4)
    assert res["alphamissense_provided"] is False
    assert res["p_calibrated_v32"] == res["tri_biophys_only"]
    assert res["s_handle"] == 0.9
    assert 0.0 <= res["tri_biophys_only"] <= 1.0
    assert res["tri_score"] > 0.50
    assert res["features"]["n_biological_interfaces"] >= 1
    assert res["features"]["oligomer_interface_dist_A"] < 25.0
    assert res["features"]["wcn_packing"] > 0.0


def test_cli_score_tri_json_and_out_file(tmp_path: Path, capsys) -> None:
    """CLI `evochaperone score-tri` runs offline and serializes JSON cleanly."""
    tp53_pdb = EXAMPLES_DIR / "TP53_1TUP_wt.pdb"
    out_json = tmp_path / "tri_y220c.json"
    rc = cli_main([
        "score-tri",
        "--pdb", str(tp53_pdb),
        "--mutation", "Y220C",
        "--alphamissense", "0.96",
        "--ddg", "3.2",
        "--active-site", "248,273,280",
        "--format", "json",
        "--out", str(out_json),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mutation"] == "Y220C"
    assert payload["tri_version"] == "v3.6.1"
    assert "tri_biophys_only" in payload and "tri_tier" in payload
    assert out_json.exists()


def test_esm2_status_transparency_across_modes(tmp_path: Path, monkeypatch) -> None:
    """analyze_structure exposes explicit esm2_used and esm2_status for geometric, fallback, and cached modes."""
    ttr_pdb = EXAMPLES_DIR / "TTR_1F41_dimer.pdb"

    # 1. Fast geometric mode skips ESM-2 explicitly
    rep_geo = analyze_structure(ttr_pdb, ranker="geometric", use_p2rank=False)
    assert rep_geo["esm2_used"] is False
    assert rep_geo["esm2_status"] == "skipped_ranker_mode"

    # 2. Missing local weights + empty cache reports explicit fallback_geometric_weights_missing
    empty_cache = tmp_path / "empty_esm2_cache"
    empty_cache.mkdir()
    monkeypatch.setenv("EVOCHAP_ESM2_CACHE", str(empty_cache))
    monkeypatch.setattr("evochaperone.structures.pocket_ranker._resolve_esm2_model_dir", lambda: None)
    _ESM2_MEM_CACHE.clear()

    rep_fb = analyze_structure(ttr_pdb, ranker="evopocket", use_p2rank=False)
    assert rep_fb["esm2_used"] is False
    assert rep_fb["esm2_status"] == "fallback_geometric_weights_missing"

    # 3. Pre-populated SHA-256 disk cache reports cached_disk then cached_ram
    from Bio.PDB import PDBParser
    from evochaperone.structures.rsa import THREE_TO_ONE

    st = PDBParser(QUIET=True).get_structure("t", str(ttr_pdb))[0]
    ch0 = next(iter(st))
    seq = "".join(THREE_TO_ONE[r.get_resname().strip().upper()] for r in ch0 if r.id[0] == " " and r.get_resname().strip().upper() in THREE_TO_ONE)
    key = hashlib.sha256(seq.encode("utf-8")).hexdigest()[:20]
    np.save(empty_cache / f"{key}.npy", np.zeros((len(seq), 1280), dtype=np.float16))
    _ESM2_MEM_CACHE.clear()

    rep_disk = analyze_structure(ttr_pdb, ranker="evopocket", use_p2rank=False)
    assert rep_disk["esm2_used"] is True
    assert rep_disk["esm2_status"] == "cached_disk"

    rep_ram = analyze_structure(ttr_pdb, ranker="evopocket", use_p2rank=False)
    assert rep_ram["esm2_used"] is True
    assert rep_ram["esm2_status"] == "cached_ram"


def test_cli_benchmark_summary_table_uses_v35_metrics(capsys) -> None:
    """`evochaperone benchmark-summary` prints canonical zero-pseudoreplication v3.6 metrics."""
    rc = cli_main(["benchmark-summary", "--format", "table"])
    assert rc == 0
    out = capsys.readouterr().out
    assert ("v3.6.2 CryptoBench Test Retrospective APO (N=160)" in out) or ("v3.6.1 CryptoBench Test Retrospective APO (N=160)" in out) or ("v3.6 CryptoBench Test" in out)
    assert "PeSTo" in out
    assert "GrASP" in out
    assert "Offline(LF)" in out
    assert "+NIM(CCD)" in out
    assert "AM>0.90" in out
    assert "PMFs" in out
    assert "v2 ASBench" not in out
    assert "ASBench + Chaperones v1" not in out
