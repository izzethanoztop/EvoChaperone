"""Portable unit tests for pure-NumPy footprint math, 2D Boltzmann FEL, and block-averaged stats."""
from __future__ import annotations

import numpy as np

from evochaperone.md.footprint import (
    block_means,
    compare_block_distributions,
    compute_2d_fel,
    compute_cliffs_delta,
    compute_pair_lj_coulomb_kcal,
    kabsch_align,
)


def test_cliffs_delta_and_block_stats():
    x = np.array([-33.0, -34.0, -31.5, -35.2, -32.8, -33.4, -34.1, -31.9, -32.2, -33.8])
    y = np.array([-8.0, -7.2, -9.1, -6.5, -8.4, -7.9, -8.8, -9.2, -7.5, -8.1])
    delta = compute_cliffs_delta(x, y)
    assert delta == -1.0
    res = compare_block_distributions(x, y)
    assert res["n_x"] == 10 and res["n_y"] == 10
    assert res["p_value"] < 0.001
    assert res["cliffs_delta"] == -1.0

    # Block splitting preserves global mean closely for equal sizes
    series = np.arange(50, dtype=float)
    b = block_means(series, n_blocks=5)
    assert len(b) == 5
    assert np.isclose(b.mean(), series.mean())


def test_compute_2d_fel_properties():
    rng = np.random.default_rng(42)
    x = rng.normal(1.2, 0.2, size=500)
    y = rng.normal(10.5, 0.3, size=500)
    fel = compute_2d_fel(x, y, bins=20, temperature_k=300.0)
    assert fel["n_samples"] == 500
    assert abs(fel["min_xy"][0] - 1.2) < 0.35
    assert abs(fel["min_xy"][1] - 10.5) < 0.45
    flat = [v for row in fel["free_energy_kcal_mol"] for v in row if v is not None]
    assert min(flat) == 0.0
    assert max(flat) > 0.5


def test_pair_lj_coulomb_and_kabsch_align():
    # Two unit-charge atoms at 10.0 A separation -> k_coul / 10 = +33.206 kcal/mol (eps=0)
    e_vdw, e_elec = compute_pair_lj_coulomb_kcal(
        np.array([[0.0, 0.0, 0.0]]),
        np.array([1.0]),
        np.array([3.0]),
        np.array([0.0]),
        np.array([[10.0, 0.0, 0.0]]),
        np.array([1.0]),
        np.array([3.0]),
        np.array([0.0]),
    )
    assert e_vdw == 0.0
    assert abs(e_elec - 33.20637) < 0.05

    # Exact rigid rotation + translation recovery
    ref = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [1.0, 1.0, 2.5]])
    theta = 0.7
    R = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    moved = ref @ R.T + np.array([12.0, -5.0, 8.0])
    rmsd, aligned = kabsch_align(moved, ref)
    assert rmsd < 1e-6
    assert np.allclose(aligned, ref, atol=1e-6)
