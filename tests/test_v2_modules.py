"""Unit & regression tests for EvoChaperone v2.0 physics, stats, and medchem modules."""
from __future__ import annotations

import numpy as np
import pytest

from evochaperone.epistasis.tree import _prune_loglik_flat, pagel_lrt
from evochaperone.medchem_qc import assess_molecule_medchem, detect_vinyl_halides
from rdkit import Chem


def test_vinyl_halide_gate_rejects_genttr3_and_passes_bioisosteres():
    # Gen_TTR_3 carries vicinal 1,2-dichlorovinyl tetrahydropyridine
    g3 = assess_molecule_medchem("O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1")
    assert g3["vinyl_halide_flag"] is True
    assert "vic_vinyl_dihalide" in g3["vinyl_halide_alerts"]
    assert g3["passes_medchem_qc"] is False
    assert g3["medchem_verdict"].startswith("FAIL_VINYL_HALIDE:")

    # Optional backward-compat flag preserves v1 verdict when explicitly disabled
    g3_v1 = assess_molecule_medchem("O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1", flag_vinyl_halides=False)
    assert g3_v1["passes_medchem_qc"] is True

    # Aryl chlorides (Tafamidis) must NEVER trigger vinyl-halide alert
    taf = assess_molecule_medchem("O=C(O)c1ccc2nc(-c3cc(Cl)cc(Cl)c3)oc2c1")
    assert taf["vinyl_halide_flag"] is False
    assert taf["passes_medchem_qc"] is True

    # New v2 vinyl-free bioisosteres pass strictly
    for smi in (
        "O=C(O)c1ccc2ccc(C(=O)N3CCC(C(F)(F)F)CC3)cc2c1",
        "O=C(O)c1ccc2ccc(C(=O)N3CCC(F)(F)CC3)cc2c1",
    ):
        r = assess_molecule_medchem(smi)
        assert r["vinyl_halide_flag"] is False
        assert r["reactive_ring_flag"] is False
        assert r["n_pains"] == 0 and r["n_brenk"] == 0 and r["n_nih"] == 0
        assert r["passes_medchem_qc"] is True

    assert detect_vinyl_halides(Chem.MolFromSmiles("ClC=C(Cl)Cl")) != []


def test_vectorized_pagel_tree_pruning_matches_naive_reference():
    # Deterministic synthetic tree of 24 leaves with correlated binary traits
    def _build(depth: int, prefix: str, state: int) -> dict:
        if depth == 0:
            return {"_key": prefix, "branch_length": 0.12}
        return {
            "branch_length": 0.15,
            "children": [
                _build(depth - 1, prefix + "0", state),
                _build(depth - 1, prefix + "1", state),
            ],
        }

    tree = _build(5, "sp_", 0)  # 32 tips
    rng = np.random.default_rng(42)
    ti, tj = {}, {}
    for idx in range(32):
        k = "sp_" + format(idx, "05b")
        x = bool((idx // 8) % 2 == 0 or rng.random() < 0.15)
        y = bool(x if rng.random() < 0.85 else not x)
        ti[k] = x
        tj[k] = y

    res = pagel_lrt(tree, ti, tj, max_tips=32, n_starts=2, maxiter=100)
    assert res["ok"] is True
    assert res["n_tips"] == 32
    assert res["LRT"] >= 0.0 and 0.0 <= res["p"] <= 1.0

    # Verify vectorized _prune_loglik_flat agrees identically with unvectorized path (levels=None)
    from evochaperone.epistasis.tree import _encode, _flatten, _q_dependent, leaf_keys

    flat = _flatten(tree, _encode(ti, tj, leaf_keys(tree)), max_tips=32)
    q = _q_dependent(np.full(8, -1.2))
    rf = np.full(4, 0.25)
    ll_vec = _prune_loglik_flat(flat, q, rf)
    flat_naive = {k: v for k, v in flat.items() if k != "levels"}
    ll_naive = _prune_loglik_flat(flat_naive, q, rf)
    assert abs(ll_vec - ll_naive) < 1e-12


def test_pmf_mbar_synthetic_harmonic_recovery_and_zn_placement(tmp_path):
    pymbar = pytest.importorskip("pymbar")
    _ = pymbar
    from evochaperone.md.pmf import compute_mbar_pmf, place_tp53_tetrahedral_zn

    # Recover linear PMF U(x) = slope * (x - x0) across biased harmonic windows
    rng = np.random.default_rng(2026)
    k_kj = 4000.0
    rt = 8.314462618e-3 * 300.0
    slope_kj_nm = 10.0  # +10 kJ/(mol*nm) across 1.0 nm -> +2.39 kcal/mol
    centers = np.linspace(2.2, 3.2, 31)
    trajs = []
    for c in centers:
        # Boltzmann mean under total V = 0.5*k*(x-c)^2 + slope*x is c - slope/k
        mu = c - slope_kj_nm / k_kj
        sd = np.sqrt(rt / k_kj)
        trajs.append(rng.normal(mu, sd, size=300))

    pmf = compute_mbar_pmf(centers, np.full_like(centers, k_kj), trajs, temperature_k=300.0, n_bins=24)
    assert pmf["n_windows"] == 31
    assert pmf["min_adjacent_mbar_overlap"] is not None and pmf["min_adjacent_mbar_overlap"] >= 0.08
    assert pmf["delta_g_dissoc_kcal_mol"] is not None
    assert 1.5 <= pmf["delta_g_dissoc_kcal_mol"] <= 2.8
    assert abs(pmf["delta_g_dissoc_kcal_mol"] - pmf["ti_dg_dissoc_kcal_mol"]) < 0.35

    # Synthetic tetrahedral TP53 coordination PDB
    pdb_txt = "\n".join([
        "ATOM      1  CA  CYS A 176       2.000   0.000   0.000  1.00 50.00           C  ",
        "ATOM      2  SG  CYS A 176       1.340   1.340   1.340  1.00 50.00           S  ",
        "ATOM      3  CA  HIS A 179      -2.000   0.000   2.000  1.00 50.00           C  ",
        "ATOM      4  ND1 HIS A 179      -1.160  -1.160   1.160  1.00 50.00           N  ",
        "ATOM      5  HD1 HIS A 179      -1.500  -1.500   1.500  1.00 50.00           H  ",
        "ATOM      6  CA  CYS A 238      -2.000   2.000  -2.000  1.00 50.00           C  ",
        "ATOM      7  SG  CYS A 238      -1.340   1.340  -1.340  1.00 50.00           S  ",
        "ATOM      8  CA  CYS A 242       2.000  -2.000  -2.000  1.00 50.00           C  ",
        "ATOM      9  SG  CYS A 242       1.340  -1.340  -1.340  1.00 50.00           S  ",
        "END",
    ]) + "\n"
    src_p = tmp_path / "tp_in.pdb"
    out_p = tmp_path / "tp_zn.pdb"
    src_p.write_text(pdb_txt, encoding="utf-8")
    info = place_tp53_tetrahedral_zn(src_p, out_p)
    out_txt = out_p.read_text(encoding="utf-8")
    assert "CYM A 176" in out_txt and "HIE A 179" in out_txt and "ZN    ZN M 999" in out_txt
    assert "HD1 HIS A 179" not in out_txt
    assert info["donor_distances_A"]["179:ND1"] < 2.2
