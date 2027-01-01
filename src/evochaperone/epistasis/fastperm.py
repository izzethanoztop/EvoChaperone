"""Vectorized tree-aware permutation test (>=50,000 permutations).

Simulates both binary traits on the fixed tree with their observed number of
gains (branch flips, no reversals), using descendant-tip masks and chunked
matrix multiplication. Returns a tip-level phi p-value with resolution 1/(n+1).
"""
from __future__ import annotations

import numpy as np

from .tree import edges, leaf_keys


class TreeSimulator:
    def __init__(self, tree: dict):
        self.tree = tree
        self.tips = leaf_keys(tree)
        self.tip_index = {t: i for i, t in enumerate(self.tips)}
        self.edge_list = list(edges(tree))
        self.n_edges = len(self.edge_list)
        lengths = np.array([max(float(ch.get("branch_length") or 0.0), 1e-6)
                            for _, ch in self.edge_list])
        self.weights = lengths / lengths.sum()
        self.cum = np.cumsum(self.weights)
        # descendant tip masks (n_edges x n_tips)
        masks = np.zeros((self.n_edges, len(self.tips)), dtype=np.float32)
        for e, (_, child) in enumerate(self.edge_list):
            stack = [child]
            while stack:
                node = stack.pop()
                kids = node.get("children") or []
                if not kids:
                    key = node.get("_key")
                    if key in self.tip_index:
                        masks[e, self.tip_index[key]] = 1.0
                else:
                    stack.extend(kids)
        self.masks = masks

    def simulate(self, n_gains: int, rng: np.random.Generator,
                 n_perm: int, chunk: int = 5000) -> np.ndarray:
        """Return (n_perm, n_tips) uint8 matrix of simulated tip states."""
        out = np.empty((n_perm, len(self.tips)), dtype=np.uint8)
        n_gains = max(int(n_gains), 1)
        for start in range(0, n_perm, chunk):
            m = min(chunk, n_perm - start)
            u = rng.random((m, n_gains))
            idx = np.searchsorted(self.cum, u)
            f = np.zeros((m, self.n_edges), dtype=np.float32)
            rows = np.repeat(np.arange(m), n_gains)
            np.add.at(f, (rows, idx.ravel()), 1.0)
            states = (f @ self.masks) % 2
            out[start:start + m] = states.astype(np.uint8)
        return out


def phi_from_states(si: np.ndarray, sj: np.ndarray) -> np.ndarray:
    a = (si * sj).sum(axis=1).astype(float)
    b = (si * (1 - sj)).sum(axis=1).astype(float)
    c = ((1 - si) * sj).sum(axis=1).astype(float)
    d = ((1 - si) * (1 - sj)).sum(axis=1).astype(float)
    denom = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    out = np.zeros_like(a)
    nz = denom > 0
    out[nz] = (a[nz] * d[nz] - b[nz] * c[nz]) / denom[nz]
    return out


def permutation_test(sim: TreeSimulator, ti: dict[str, bool], tj: dict[str, bool],
                     n_perm: int = 50000, seed: int = 20261129) -> dict:
    keys = [t for t in sim.tips if t in ti and t in tj]
    if len(keys) < 20:
        return {"ok": False, "reason": f"only {len(keys)} shared tips"}
    idx = [sim.tip_index[k] for k in keys]
    si_obs = np.array([ti[k] for k in keys], dtype=np.uint8)
    sj_obs = np.array([tj[k] for k in keys], dtype=np.uint8)
    obs = float(phi_from_states(si_obs[None, :], sj_obs[None, :])[0])

    # observed gains via the parsimony reconstruction already computed by callers
    from .tree import sankoff_binary
    gi = max(sankoff_binary(sim.tree, ti)["gains"], 1)
    gj = max(sankoff_binary(sim.tree, tj)["gains"], 1)
    rng = np.random.default_rng(seed)
    Si = sim.simulate(gi, rng, n_perm)
    Sj = sim.simulate(gj, rng, n_perm)
    # restrict to shared tips
    Si = Si[:, idx]
    Sj = Sj[:, idx]
    null = phi_from_states(Si, Sj)
    p = float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + n_perm))
    return {"ok": True, "p": p, "observed_phi": obs,
            "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "n_perm": n_perm, "n_tips": len(keys),
            "gains_i": gi, "gains_j": gj}
