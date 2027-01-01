"""Regression tests for the v2 audit fixes."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from evochaperone.config import PROCESSED_DIR, PROJECT_ROOT

ROOT = PROJECT_ROOT
DATA = PROCESSED_DIR


@pytest.mark.local_data
def test_pilot_gene_symbols_are_canonical():
    p = DATA / "pilot_variants.parquet"
    if not p.exists():
        pytest.skip("pilot_variants.parquet not present under EVOCHAP_ROOT")
    df = pd.read_parquet(p)
    assert df["gene_symbol"].nunique() == 20
    assert not df["gene_symbol"].astype(str).str.contains(";").any()


def test_enrichment_output_has_no_multigene_symbols():
    path = ROOT / "results" / "phase0_variant_pocket_distances.parquet"
    if not path.exists():
        pytest.skip("enrichment output not built")
    df = pd.read_parquet(path)
    assert "gene_symbol" in df.columns
    assert not df["gene_symbol"].astype(str).str.contains(";").any()
    assert df["gene_symbol"].nunique() == 20


def test_heavy_atom_metric_present():
    path = ROOT / "results" / "phase0_variant_pocket_distances.parquet"
    if not path.exists():
        pytest.skip("enrichment output not built")
    df = pd.read_parquet(path)
    assert {"dist_to_pocket_ha", "dist_to_pocket_ca", "pocket_metric"} <= set(df.columns)
    assert (df["pocket_metric"] == "heavy_atom").sum() > 1000
    # heavy-atom distances cannot exceed the Cα distance to the same pocket lining
    ok = df.dropna(subset=["dist_to_pocket_ha", "dist_to_pocket_ca"])
    assert (ok.dist_to_pocket_ha <= ok.dist_to_pocket_ca + 1e-6).mean() > 0.99


@pytest.mark.local_data
def test_tp53_pathogenic_cpd_fraction():
    """Fig 4C must not mix benign variants: TP53 pathogenic-only CPD fraction."""
    p = DATA / "cpd" / "TP53_cpd.parquet"
    if not p.exists():
        pytest.skip("TP53_cpd.parquet not present under EVOCHAP_ROOT")
    cpd = pd.read_parquet(p)
    path = cpd[cpd.sig_class == "pathogenic"]
    frac = path.is_cpd.mean()
    assert 0.0 < frac < 0.15, f"TP53 pathogenic CPD fraction {frac:.3f} outside expected range"
    mixed = cpd.is_cpd.mean()
    assert mixed > frac * 1.5, "benign contamination not detectable"


def test_strict_references_all_verified():
    path = ROOT / "manuscript" / "references_strict.json"
    if not path.exists():
        pytest.skip("strict reference verification not run")
    d = json.loads(path.read_text())
    assert not d["failed"], f"unverified references: {list(d['failed'])}"
    assert len(d["verified"]) >= 28
    for k, v in d["verified"].items():
        assert (v["title_ratio"] >= 0.80 or v["title_contained"] or v["title_recall"] >= 0.85)
        assert v["first_author_match"] and v["year_match"]


def test_alignment_manifest_uses_analysed_species():
    path = ROOT / "data" / "manifests" / "pilot_alignments.json"
    if not path.exists():
        pytest.skip("alignment manifest missing")
    d = json.loads(path.read_text())
    assert "n_species_kept" not in json.dumps(d), "stale n_species_kept field"
    for gene, v in d["genes"].items():
        if v.get("status") == "ok":
            assert v["n_species_analysed"] == v["n_tree_leaves"]


def test_atlas_v2_schema_and_scale():
    path = ROOT / "results" / "evochaperone_atlas_v2.parquet"
    if not path.exists():
        pytest.skip("atlas v2 not built")
    df = pd.read_parquet(path)
    assert not df.duplicated(subset=["gene", "pos", "mut_aa"]).any()
    assert df.gene.nunique() > 1500
    assert (df.n_carriers >= 1).sum() > 1000
    for c in ["class_I", "class_II", "class_III", "class_IV", "evolution_source"]:
        assert c in df.columns


def test_permutation_50k_summary():
    path = ROOT / "results" / "phase0_permutation_50k_summary.json"
    if not path.exists():
        pytest.skip("50k permutation summary missing")
    d = json.loads(path.read_text())
    assert d["n_tested"] == 1733 and d["n_perm"] == 50000
    assert d["n_q_lt_0.05"] <= 1
    assert d["n_q_lt_0.05_without_top_gene"] == 0


def test_gnomad_summary():
    path = ROOT / "results" / "atlas_v2_gnomad_summary.json"
    if not path.exists():
        pytest.skip("gnomAD summary missing")
    d = json.loads(path.read_text())
    assert d["n_cpds"] > 1000
    assert d["n_gnomad_found"] > 100
