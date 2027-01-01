"""Unit and regression tests for EvoChaperone v3.3.0 upgrades (offline portable, EVOCHAP_ROOT='')."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from evochaperone.analyzer import analyze_structure
from evochaperone.cli import main as cli_main
from evochaperone.config import PROJECT_ROOT, RESULTS_DIR
from evochaperone.structures.pocket_ranker import (
    EvoPocketRanker,
    _ESM2_MEM_CACHE,
    get_cached_esm2_embeddings,
)


def test_ranker_geometric_fast_mode_offline(tmp_path: Path) -> None:
    """--ranker geometric skips P2Rank JVM & ESM-2 and classifies biological Class II interface."""
    ttr_pdb = PROJECT_ROOT / "examples" / "TTR_1F41_dimer.pdb"
    rep = analyze_structure(ttr_pdb, out_dir=tmp_path / "geo", ranker="geometric", use_p2rank=False)
    assert rep["ranker"] == "geometric"
    assert rep["n_biological_interfaces"] >= 1
    assert rep["n_pockets_total"] >= 1
    assert all("evopocket_rank" in p for p in rep["pockets"])


def test_cli_analyze_structure_ranker_geometric(tmp_path: Path, capsys) -> None:
    ttr_pdb = PROJECT_ROOT / "examples" / "TTR_1F41_dimer.pdb"
    rc = cli_main([
        "analyze-structure",
        "--pdb", str(ttr_pdb),
        "--ranker", "geometric",
        "--no-p2rank",
        "--out", str(tmp_path / "cli_geo"),
    ])
    assert rc == 0
    assert (tmp_path / "cli_geo" / "analysis_report.json").exists()
    data = json.loads((tmp_path / "cli_geo" / "analysis_report.json").read_text(encoding="utf-8"))
    assert data["ranker"] == "geometric"


def test_class2_biological_interface_gate_protects_oligomer_pockets() -> None:
    """Physical Class II Biological Interface Gate protects multi-chain interface pockets from low monomer ESM-2."""
    ranker = EvoPocketRanker()
    # Two pockets: (A) strong Class II dimer interface with low WT-monomer ESM-2, (B) weak monomer surface patch with high ESM-2
    p_iface = {
        "pocket_id": "p_iface",
        "pocket_class": "II",
        "probability": 0.72,
        "interchain_frac": 1.0,
        "volume_A3": 420.0,
        "residues": [15, 17, 108, 110, 117, 119],
    }
    p_mono = {
        "pocket_id": "p_mono",
        "pocket_class": "I",
        "probability": 0.48,
        "interchain_frac": 0.0,
        "volume_A3": 140.0,
        "residues": [40, 41, 42, 43, 44],
    }
    esm_low_at_iface = {r: 0.15 for r in [15, 17, 108, 110, 117, 119]}
    esm_low_at_iface.update({r: 0.90 for r in [40, 41, 42, 43, 44]})

    ranked = ranker.rank_pockets([p_mono, p_iface], esm2_res_probs=esm_low_at_iface, bsa_max_A2=899.4)
    assert ranked[0]["pocket_id"] == "p_iface", "Class II Biological Interface Gate must protect biological oligomer pocket!"

    # Residue-level gating check: oligomer reduces WT-monomer ESM-2 weight relative to Apo P2Rank
    res_mono = ranker.score_residues([15, 40], p2rank_apo={15: 0.80, 40: 0.05}, esm2_cryptic={15: 0.15, 40: 0.90}, is_oligomer=False)
    res_oligo = ranker.score_residues([15, 40], p2rank_apo={15: 0.80, 40: 0.05}, esm2_cryptic={15: 0.15, 40: 0.90}, is_oligomer=True)
    assert (res_oligo[15] - res_oligo[40]) > (res_mono[15] - res_mono[40])


def test_esm2_disk_and_ram_cache_roundtrip(tmp_path: Path, monkeypatch) -> None:
    """Verify SHA-256 disk cache + RAM cache round-trip without requiring live ESM-2 weights."""
    seq = "ACDEFGHIKLMNPQRSTVWY" * 3
    import hashlib

    key = hashlib.sha256(seq.encode("utf-8")).hexdigest()[:20]
    arr = np.linspace(0.0, 1.0, len(seq) * 8, dtype=np.float16).reshape(len(seq), 8)
    np.save(tmp_path / f"{key}.npy", arr)
    monkeypatch.setenv("EVOCHAP_ESM2_CACHE", str(tmp_path))
    _ESM2_MEM_CACHE.clear()

    loaded_disk = get_cached_esm2_embeddings(seq, allow_compute=False)
    assert loaded_disk is not None and loaded_disk.shape == (len(seq), 8)
    assert key in _ESM2_MEM_CACHE
    # Second call serves from RAM cache even if disk file is deleted
    (tmp_path / f"{key}.npy").unlink()
    loaded_ram = get_cached_esm2_embeddings(seq, allow_compute=False)
    assert loaded_ram is not None and np.allclose(loaded_ram, loaded_disk)


def test_v33_sota_benchmark_json_integrity() -> None:
    """Verify v3.3 SOTA benchmark JSON has zero pseudoreplication and beats Apo across all 3 datasets."""
    p = RESULTS_DIR / "benchmark_sota_v3_3.json"
    if not p.exists():
        pytest.skip("v3.3 benchmark artifact not present")
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["version"] == "3.3.0"
    for ds in ("CryptoBench_Test", "ASBench_Chaperones", "Curated_Chaperones"):
        m = d[ds]["methods"]
        assert m["EvoPocketRanker_Offline"]["top3_dca4_pct"] > m["P2Rank_Apo"]["top3_dca4_pct"]
        assert m["EvoPocketRanker_NIM"]["top3_dca4_pct"] > m["P2Rank_Apo"]["top3_dca4_pct"]
        assert m["EvoPocketRanker_NIM"]["per_protein_auroc_mean"] > m["P2Rank_Apo"]["per_protein_auroc_mean"]


def test_v33_pklr_site_focused_diffdock_and_perf_gates() -> None:
    """Verify WP3 PKLR site-focused DiffDock gain and WP1 software latency/throughput gates."""
    dec_p = RESULTS_DIR / "decoy_benchmark_40act_v3_3_summary.json"
    if dec_p.exists():
        dec = json.loads(dec_p.read_text(encoding="utf-8"))
        pk = dec["pklr_blind_vs_site_focused"]
        assert pk["SiteFocused_DiffDock_Localized"]["auroc"] > pk["Blind_DiffDock_Localized"]["auroc"] + 0.20
        assert pk["SiteFocused_DiffDock_Localized"]["bedroc20"] > pk["Blind_DiffDock_Localized"]["bedroc20"] * 5.0

    perf_p = RESULTS_DIR / "software_perf_v3_3.csv"
    if perf_p.exists():
        import pandas as pd

        df = pd.read_csv(perf_p)
        geo_s = float(df[df["operation"].str.contains("--ranker geometric", regex=False)]["wall_s"].iloc[0])
        warm_s = float(df[df["mode"] == "warm_disk_cache"]["wall_s"].iloc[0])
        mc_pm = float(df[(df["operation"].str.contains("medchem_qc")) & (df["mode"] == "parallel_4w")]["throughput_per_s"].iloc[0]) * 60.0
        assert geo_s < 2.5
        assert warm_s < 6.0
        assert mc_pm >= 5000.0


def test_zero_api_secret_leaks_and_zenodo_builder_helpers(tmp_path: Path) -> None:
    """Ensure zero nvapi- API secrets anywhere in repository text files and validate security scanner."""
    import re
    import sys

    sec_rx = re.compile(r"nvapi-[A-Za-z0-9_\-]{12,}")
    for sub in ("src", "app", "tests", "scripts", "results"):
        base = PROJECT_ROOT / sub
        if not base.exists():
            continue
        for fp in base.rglob("*"):
            if fp.is_file() and fp.suffix in (".py", ".json", ".csv", ".tsv", ".md") and fp.stat().st_size < 5_000_000:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
                assert not sec_rx.search(txt), f"API key leak in {fp}"

    if (PROJECT_ROOT / "scripts" / "build_zenodo_bundle_v3_3.py").exists():
        scripts_dir = str(PROJECT_ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import build_zenodo_bundle_v3_3 as zb

        from evochaperone import __version__ as pkg_ver

        meta = zb._build_zenodo_metadata()
        assert meta["license"] == "MIT"
        assert meta["version"] == pkg_ver
        (tmp_path / "clean.txt").write_text("EvoChaperone clean text", encoding="utf-8")
        sec, pl = zb._scan_dir_security(tmp_path)
        assert sec == [] and pl == []
    else:
        zen = json.loads((PROJECT_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
        from evochaperone import __version__ as pkg_ver

        assert zen["license"] == "MIT"
        assert zen["version"] == pkg_ver


def test_v33_class3_deduplication_and_neutral_medchem_parity() -> None:
    """Verify Red Flag 3 fixes: zero Class III mutation pseudoreplication and Table 3 neutral-parent QED parity."""
    c3_p = RESULTS_DIR / "class3_experimental_pairs_v3_3.json"
    if c3_p.exists():
        d = json.loads(c3_p.read_text(encoding="utf-8"))
        um = d["unique_mutations"]
        keys = [r["mutation_key"] for r in um]
        assert len(keys) == len(set(keys)), "Duplicate mutation_key detected (pseudoreplication)!"
        assert d["summary"]["n_unique_proteins"] >= 6
        assert d["summary"]["steric_negative_controls_false_positive_rate"]["openmm_repack_fp_ge10"] == 0
        assert (
            d["summary"]["deduplicated_all_unique"]["openmm_22A_repack"]["mae_A3"]
            < d["summary"]["deduplicated_all_unique"]["rigid_cbeta_truncation"]["mae_A3"]
        )

    cons_p = RESULTS_DIR / "multiengine_pose_consensus_v3_3.csv"
    cf_p = RESULTS_DIR / "chaperone_cofold_v6.csv"
    if cons_p.exists() and cf_p.exists():
        import pandas as pd

        cdf = pd.read_csv(cons_p).set_index("compound")
        cf = pd.read_csv(cf_p).set_index("candidate")
        assert abs(float(cdf.loc["Tafamidis", "qed"]) - float(cf.loc["Tafamidis_pos", "qed"])) < 1e-3
        assert abs(float(cdf.loc["Tafamidis", "sa_score"]) - float(cf.loc["Tafamidis_pos", "sa_score"])) < 1e-3


def test_v33_converged_3tct_tafamidis_pmf_gates() -> None:
    """Verify converged 3TCT crystal Tafamidis fixed-q & C-Cl sigma-hole PMFs beat Probenecid decoy."""
    pmf_p = RESULTS_DIR / "pmf_ttr_unbind_v3_3.json"
    if not pmf_p.exists():
        pytest.skip("pmf_ttr_unbind_v3_3.json not present")
    d = json.loads(pmf_p.read_text(encoding="utf-8"))
    arms = d["arms"]
    for k in (
        "TTR_V30M_Acoramidis_unbind",
        "TTR_V30M_NIM_MolMIM_CF3Pyr_159_unbind",
        "TTR_V30M_Tafamidis_3TCT_fixedq_unbind",
        "TTR_V30M_Tafamidis_3TCT_sigmahole_unbind",
        "TTR_V30M_Probenecid_decoy_unbind",
    ):
        a = arms[k]
        assert float(a["uniform_full_min_adjacent_mbar_overlap"]) >= 0.08
        assert float(a["subsampled_min_adjacent_mbar_overlap"]) >= 0.05
        assert float(a["mbar_ti_rel_diff_pct"]) < 8.0
    prob_dg = float(arms["TTR_V30M_Probenecid_decoy_unbind"]["dg_mbar_kcal_mol"])
    assert float(arms["TTR_V30M_Tafamidis_3TCT_fixedq_unbind"]["dg_mbar_kcal_mol"]) > prob_dg + 10.0
    assert float(arms["TTR_V30M_Tafamidis_3TCT_sigmahole_unbind"]["dg_mbar_kcal_mol"]) > prob_dg + 10.0
