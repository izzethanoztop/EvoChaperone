"""Portable regression tests for EvoChaperone release metadata, controls, privacy, and display assets."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def test_version_and_metadata_v31():
    import evochaperone

    assert evochaperone.__version__ == "3.6.2"

    codemeta = json.loads((REPO_ROOT / "codemeta.json").read_text(encoding="utf-8"))
    assert codemeta["version"] == evochaperone.__version__
    assert codemeta["license"] == "https://spdx.org/licenses/MIT"

    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"version: {evochaperone.__version__}" in cff

    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "test:" in makefile and "cli_smoke:" in makefile


def test_tri_v31_same_am_and_controls():
    summary = json.loads((REPO_ROOT / "results" / "tri_atlas_v3_summary.json").read_text(encoding="utf-8"))
    assert summary["logo_clinical_validation"]["tri_version"] == "v3.1"

    same_am = summary["logo_clinical_validation"]["same_pathogenicity_am_gt_090_metrics"]
    gla_row = next(r for r in same_am if r["gene"] == "GLA")
    assert gla_row["tri_v3_logo_auroc"] >= 0.75
    assert gla_row["tri_v3_logo_auroc"] > gla_row["am_inv_auroc"]
    assert gla_row["delong_p_vs_am_inv"] < 0.01

    controls = {c["label"]: c for c in summary["clinical_positive_and_negative_controls"]}
    assert controls["GLA_N215S"]["tri_score_v3"] > 0.90
    assert controls["TTR_V122I(p.Val142Ile)"]["tri_score_v3"] > 0.90
    assert controls["TP53_Y220C"]["tri_score_v3"] > 0.80
    assert controls["TP53_R248W (DNA-contact control)"]["tri_score_v3"] < 0.05


def test_miniprotein_gate_and_cofold_validation():
    gate = json.loads((REPO_ROOT / "results" / "miniprotein_gate_v3_1.json").read_text(encoding="utf-8"))
    assert gate["decision"] == "EXCLUDED_FROM_MAIN_CLAIMS"
    assert all(d["passed_gate"] is False for d in gate["evaluated_designs"])

    cofold_csv = REPO_ROOT / "results" / "cofold_validation_v3_1.csv"
    with cofold_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 12
    by_name = {r["ligand_name"]: r for r in rows}
    assert "Rezatapopt" in by_name
    assert float(by_name["Rezatapopt"]["boltz2_pic50"]) > 8.0
    assert float(by_name["Rezatapopt"]["centroid_dist_vs_dock_A"]) < 2.0
    assert "PhiKan083_pos" in by_name
    assert float(by_name["PhiKan083_pos"]["centroid_dist_vs_dock_A"]) < 2.0
    assert "Gen_TP53_2_MolMIM" in by_name
    assert float(by_name["Gen_TP53_2_MolMIM"]["boltz2_pic50"]) > 7.5
    assert float(by_name["Gen_TP53_2_MolMIM"]["pocket_ca_85A_frac"]) >= 0.9


def test_nim_privacy_gate_default_blocks_uncached_hosted(monkeypatch):
    from evochaperone.nim.client import NimError, call

    monkeypatch.delenv("NIMCODE_ALLOW_HOSTED", raising=False)
    with pytest.raises(NimError, match="allow_hosted=True"):
        call("molmim", {"smi": "c1ccccc1", "num_molecules": 1}, use_cache=False, allow_hosted=False)


def test_display_assets():
    fig_dir = REPO_ROOT / "figures"
    if not fig_dir.exists() or not list(fig_dir.glob("MainFig1_*.pdf")):
        pytest.skip("Display figures not bundled in lightweight source-only repo")
    for idx in range(1, 7):
        assert list(fig_dir.glob(f"MainFig{idx}_*.pdf")), f"Missing MainFig{idx} PDF"
        assert list(fig_dir.glob(f"MainFig{idx}_*.png")), f"Missing MainFig{idx} PNG"
    for idx in range(1, 7):
        assert list(fig_dir.glob(f"FigS{idx}_*.pdf")), f"Missing FigS{idx} PDF"

    ga_png = fig_dir / "Graphical_Abstract.png"
    assert ga_png.exists(), "Missing Graphical_Abstract.png"
    im = Image.open(ga_png)
    assert im.mode == "RGB"
    assert im.size == (2500, 1000)
    assert (fig_dir / "Graphical_Abstract.pdf").exists()
