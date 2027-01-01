"""Portable unit tests for State-Aware RRF fusion (`fuse_multistate_pockets`) and v3 analyzer fields."""
from __future__ import annotations

import numpy as np

from evochaperone.analyzer import analyze_structure, fuse_multistate_pockets
from evochaperone.config import PROJECT_ROOT


def test_fuse_multistate_pockets_preserves_ml_anchor_and_rewards_quorum():
    assert fuse_multistate_pockets([]) == []

    sources = [
        {
            "name": "apo",
            "weight": 3.6,
            "use_conf": True,
            "pockets": [
                {"center": [10.0, 20.0, 30.0], "score": 12.0, "interchain_frac": 0.9},
                {"center": [50.0, 50.0, 50.0], "score": 6.0, "interchain_frac": 0.0},
            ],
        },
        {
            "name": "kv",
            "weight": 0.72,
            "use_conf": False,
            "pockets": [
                # Nearby geometric pocket (2 A away) must boost score without shifting ML anchor
                {"center": [12.0, 20.0, 30.0], "score": 1.0, "interchain_frac": 0.8},
            ],
        },
        {
            "name": "vr",
            "weight": 0.68,
            "use_conf": False,
            "pockets": [
                {"center": [11.0, 21.0, 30.0], "score": 1.0, "interchain_frac": 0.7},
            ],
        },
    ]
    fused = fuse_multistate_pockets(sources, radius=5.5, k_rrf=3.0, interchain_boost=0.20)
    assert len(fused) == 2
    top = fused[0]
    assert np.allclose(top["center"], [10.0, 20.0, 30.0])
    assert top["n_states_consensus"] == 3
    assert set(top["consensus_sources"]) == {"apo", "kv", "vr"}
    assert top["rrf_score"] > fused[1]["rrf_score"]


def test_analyze_structure_stamps_multistate_rrf_on_ttr_example():
    ttr_pdb = PROJECT_ROOT / "examples" / "TTR_1F41_dimer.pdb"
    res = analyze_structure(ttr_pdb, use_p2rank=False, ranker="rrf")
    pockets = res.get("pockets") or []
    assert pockets, "Expected cavities on TTR dimer"
    assert all("multistate_rrf_score" in p and "n_states_consensus" in p for p in pockets)
    scores = [float(p["multistate_rrf_score"]) for p in pockets]
    assert scores == sorted(scores, reverse=True)
