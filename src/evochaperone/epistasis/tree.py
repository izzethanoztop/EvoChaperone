"""Tree utilities: parsimony ancestral states, pruning likelihood, Pagel correlation test.

The tree is the pruned Ensembl gene tree (nested dict with `children`,
`branch_length`, leaf `_key`). All inference is conditional on this topology;
branch lengths come from Ensembl (substitutions/site).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


# ---------------------------------------------------------------------------
# basic traversal
# ---------------------------------------------------------------------------
def leaves(node: dict) -> list[dict]:
    kids = node.get("children") or []
    if not kids:
        return [node]
    out = []
    for k in kids:
        out.extend(leaves(k))
    return out


def leaf_keys(tree: dict) -> list[str]:
    return [lf["_key"] for lf in leaves(tree) if lf.get("_key")]


def edges(node: dict):
    for k in node.get("children") or []:
        yield node, k
        yield from edges(k)


def _bl(node: dict, default: float = 1.0) -> float:
    b = node.get("branch_length")
    try:
        b = float(b)
        return max(b, 1e-5) if b > 0 else default
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# binary parsimony (Sankoff) with deterministic tie-breaking
# ---------------------------------------------------------------------------
def sankoff_binary(tree: dict, tip_states: dict[str, bool]) -> dict:
    """Minimum-change reconstruction for a binary character.

    Returns number of 0->1 gains, 1->0 losses and the node state map.
    Ambiguity is resolved toward the parent state (standard parsimony
    convention), which is documented as a limitation for polytomies.
    """
    costs: dict[int, np.ndarray] = {}
    order: list[dict] = []

    def post(node: dict) -> np.ndarray:
        order.append(node)
        kids = node.get("children") or []
        if not kids:
            st = tip_states.get(node.get("_key"))
            if st is None:
                c = np.array([0.0, 0.0])          # unknown: free
            else:
                c = np.array([0.0, 1e6]) if not st else np.array([1e6, 0.0])
        else:
            c = np.zeros(2)
            for k in kids:
                ck = post(k)
                c += np.array([min(ck[0], ck[1] + 1), min(ck[1], ck[0] + 1)])
        costs[id(node)] = c
        return c

    post(tree)
    states: dict[int, int] = {}

    def pre(node: dict, parent_state: int | None) -> None:
        c = costs[id(node)]
        if parent_state is None:
            s = int(np.argmin(c))
        else:
            # stay in parent state if it is optimal
            alt = 1 - parent_state
            s = parent_state if c[parent_state] <= c[alt] + 1e-12 else alt
        states[id(node)] = s
        for k in node.get("children") or []:
            pre(k, s)

    pre(tree, None)
    gains = losses = 0
    changes = []
    for parent, child in edges(tree):
        ps, cs = states[id(parent)], states[id(child)]
        if ps != cs:
            changes.append((id(parent), id(child), ps, cs))
        if ps == 0 and cs == 1:
            gains += 1
        elif ps == 1 and cs == 0:
            losses += 1
    return {"gains": gains, "losses": losses, "states": states,
            "changes": changes, "tip_n": len(tip_states),
            "n_pos": int(sum(tip_states.values()))}


# ---------------------------------------------------------------------------
# Felsenstein pruning for k-state CTMC
# ---------------------------------------------------------------------------
def _pvec(q: np.ndarray, t: float, v: np.ndarray) -> np.ndarray:
    """exp(Q t) @ v via uniformization (no eigendecomposition)."""
    k = q.shape[0]
    lam = float(-np.min(np.diag(q)))
    if lam <= 0 or t <= 0:
        return v.copy()
    R = np.eye(k) + q / lam
    rt = lam * t
    x = v.copy()
    out = np.exp(-rt) * x
    coef = 1.0
    for i in range(1, 80):
        x = R @ x
        coef *= rt / i
        out = out + np.exp(-rt) * coef * x
        if coef < 1e-15:
            break
    return out


def _p_matrix(q: np.ndarray, t: float) -> np.ndarray:
    """Transition matrix via a C-level 4x4 matrix exponential."""
    return expm(q * max(float(t), 1e-8))


def pruning_loglik(tree: dict, tip_states: dict[str, int], q: np.ndarray,
                   root_freq: np.ndarray | None = None) -> float:
    k = q.shape[0]
    if root_freq is None:
        root_freq = np.full(k, 1.0 / k)

    def rec(node: dict) -> np.ndarray:
        kids = node.get("children") or []
        if not kids:
            v = np.zeros(k)
            st = tip_states.get(node.get("_key"))
            if st is None:
                v[:] = 1.0
            else:
                v[st] = 1.0
            return v
        lik = np.ones(k)
        for child in kids:
            cl = rec(child)
            p = _p_matrix(q, _bl(child))
            lik *= p @ cl
        return lik

    lik = root_freq * rec(tree)
    return float(np.log(max(lik.sum(), 1e-300)))


def _q_independent(p: np.ndarray) -> np.ndarray:
    a, b, c, d = np.clip(np.exp(p), 1e-4, 50.0)
    q = np.zeros((4, 4))
    # states: 0=00 1=01 2=10 3=11 ; first bit = trait i, second = trait j
    q[0, 1] = a; q[1, 0] = b        # j 0<->1 with i=0
    q[2, 3] = a; q[3, 2] = b        # j 0<->1 with i=1
    q[0, 2] = c; q[2, 0] = d        # i 0<->1 with j=0
    q[1, 3] = c; q[3, 1] = d        # i 0<->1 with j=1
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def _q_dependent(p: np.ndarray) -> np.ndarray:
    # 8 free rates: j-transitions (0<->1, 2<->3), i-transitions (0<->2, 1<->3)
    a, b, c, d, e, f, g, h = np.clip(np.exp(p), 1e-4, 50.0)
    q = np.zeros((4, 4))
    q[0, 1] = a; q[1, 0] = b
    q[2, 3] = c; q[3, 2] = d
    q[0, 2] = e; q[2, 0] = f
    q[1, 3] = g; q[3, 1] = h
    np.fill_diagonal(q, 0.0)
    np.fill_diagonal(q, -q.sum(axis=1))
    return q


def _encode(ti: dict[str, bool], tj: dict[str, bool], keys: list[str]) -> dict[str, int]:
    out = {}
    for k in keys:
        if k not in ti or k not in tj:
            continue
        out[k] = (int(ti[k]) << 1) | int(tj[k])
    return out


def _flatten(tree: dict, tips: dict[str, int], max_tips: int = 80) -> dict:
    keys = [k for k in leaf_keys(tree) if k in tips]
    if len(keys) > max_tips:
        step = len(keys) / max_tips
        keys = [keys[int(i * step)] for i in range(max_tips)]
    tree = _prune_to(tree, set(keys))
    children: list[list[int]] = []
    bl: list[float] = []
    is_leaf: list[bool] = []
    tstate: list[int] = []
    tip_names: list[str] = []

    def rec(node: dict) -> int:
        idx = len(children)
        children.append([]); bl.append(0.0); is_leaf.append(False); tstate.append(-1)
        kids = node.get("children") or []
        if not kids:
            is_leaf[idx] = True
            tstate[idx] = tips[node["_key"]]
            tip_names.append(str(node["_key"]))
        else:
            for k in kids:
                c = rec(k)
                children[idx].append(c)
                bl[c] = _bl(k)
        return idx

    rec(tree)
    n = len(children)
    is_leaf_arr = np.array(is_leaf, dtype=bool)
    tstate_arr = np.array(tstate, dtype=np.int64)
    bl_arr = np.array(bl, dtype=np.float64)
    h = np.zeros(n, dtype=np.int32)
    for i in range(n - 1, -1, -1):
        if not is_leaf_arr[i] and children[i]:
            h[i] = 1 + max(int(h[c]) for c in children[i])
    max_h = int(h.max()) if n else 0
    levels = []
    for lv in range(1, max_h + 1):
        nodes = [i for i in range(n) if h[i] == lv and not is_leaf_arr[i]]
        b_p, b_c1, b_c2, other = [], [], [], []
        for p in nodes:
            cs = children[p]
            if len(cs) == 2:
                b_p.append(p); b_c1.append(cs[0]); b_c2.append(cs[1])
            else:
                other.append((p, cs))
        levels.append((
            np.array(b_p, dtype=np.int64),
            np.array(b_c1, dtype=np.int64),
            np.array(b_c2, dtype=np.int64),
            other,
        ))
    leaf_idx = np.where(is_leaf_arr)[0]
    leaf_st = tstate_arr[leaf_idx]
    return {
        "children": children,
        "bl": bl_arr,
        "bls_clipped": np.maximum(bl_arr, 1e-8),
        "is_leaf": is_leaf_arr,
        "tstate": tstate_arr,
        "tip_names": tip_names,
        "levels": levels,
        "leaf_idx": leaf_idx,
        "leaf_st": leaf_st,
        "n": n,
        "n_tips": len(keys),
    }


def _edge_matrices(q: np.ndarray, bls: np.ndarray) -> np.ndarray:
    """Compute transition matrices exp(q * t) for all edges; eig fast-path with expm fallback."""
    try:
        vals, vecs = np.linalg.eig(q)
        inv = np.linalg.inv(vecs)
        if np.linalg.norm(vecs) * np.linalg.norm(inv) < 1e7:
            eb = np.exp(bls[:, None] * vals[None, :])
            mats = np.einsum("ij,ej,jk->eik", vecs, eb, inv).real
            return np.clip(mats, 0.0, 1.0)
    except np.linalg.LinAlgError:
        pass
    return np.array([_p_matrix(q, float(t)) for t in bls])


def _prune_loglik_flat(flat: dict, q: np.ndarray, root_freq: np.ndarray) -> float:
    n = flat["n"]
    k = q.shape[0]
    part = np.zeros((n, k), dtype=np.float64)
    levels = flat.get("levels")
    if levels is not None:
        leaf_idx = flat["leaf_idx"]
        leaf_st = flat["leaf_st"]
        valid = leaf_st >= 0
        part[leaf_idx[valid], leaf_st[valid]] = 1.0
        pmats = _edge_matrices(q, flat["bls_clipped"])
        for b_p, b_c1, b_c2, other in levels:
            if len(b_p):
                m1 = np.einsum("nij,nj->ni", pmats[b_c1], part[b_c1])
                m2 = np.einsum("nij,nj->ni", pmats[b_c2], part[b_c2])
                part[b_p] = m1 * m2
            for p, cs in other:
                v = np.ones(k, dtype=np.float64)
                for c in cs:
                    v *= pmats[c] @ part[c]
                part[p] = v
    else:
        pmats = _edge_matrices(q, np.maximum(flat["bl"], 1e-8))
        for i in range(n - 1, -1, -1):
            if flat["is_leaf"][i]:
                part[i, flat["tstate"][i]] = 1.0
            else:
                v = np.ones(k)
                for c in flat["children"][i]:
                    v *= pmats[c] @ part[c]
                part[i] = v
    return float(np.log(max(root_freq @ part[0], 1e-300)))


def pagel_lrt(tree: dict, ti: dict[str, bool], tj: dict[str, bool],
              max_tips: int = 80, n_starts: int = 2, maxiter: int = 300) -> dict:
    """Pagel (1994) likelihood-ratio test for correlated binary evolution.

    Returns lnL_independent, lnL_dependent, LRT statistic (df=4) and p-value.
    Optimization is multi-start; failures are returned explicitly.
    """
    keys = [k for k in leaf_keys(tree) if k in ti and k in tj]
    if len(keys) < 20:
        return {"ok": False, "reason": f"only {len(keys)} shared tips"}
    tips = _encode(ti, tj, keys)
    flat = _flatten(tree, tips, max_tips=max_tips)
    counts = np.bincount([v for v in flat["tstate"] if v >= 0], minlength=4).astype(float)
    freq = (counts + 1.0) / (counts.sum() + 4.0)

    def nll(p, dep: bool):
        q = _q_dependent(p) if dep else _q_independent(p)
        return -_prune_loglik_flat(flat, q, freq)

    best = {}
    for dep in (False, True):
        k = 8 if dep else 4
        cands = []
        for scale in (0.05, 0.5):
            rng = np.random.default_rng(1000 + int(dep))
            x0 = np.log(scale) + rng.normal(0, 0.3, k)
            try:
                bounds = [(np.log(1e-4), np.log(50.0))] * k
                r = minimize(nll, x0, args=(dep,), method="L-BFGS-B",
                             bounds=bounds,
                             options={"maxiter": maxiter, "ftol": 1e-8})
                cands.append(r)
            except Exception:
                continue
        if not cands:
            return {"ok": False, "reason": "optimizer failed"}
        best[dep] = min(cands, key=lambda r: r.fun)

    lnl_ind = -best[False].fun
    lnl_dep = -best[True].fun
    lrt = max(2.0 * (lnl_dep - lnl_ind), 0.0)
    from scipy.stats import chi2
    p = float(chi2.sf(lrt, df=4))
    return {"ok": True, "lnL_independent": float(lnl_ind),
            "lnL_dependent": float(lnl_dep), "LRT": float(lrt), "p": p,
            "n_tips": flat["n_tips"],
            "converged": bool(best[True].success and best[False].success)}


def _prune_to(node: dict, keep: set[str]) -> dict:
    kids = node.get("children") or []
    if not kids:
        return node if node.get("_key") in keep else None  # type: ignore[return-value]
    new_kids = [c for c in (_prune_to(k, keep) for k in kids) if c is not None]
    if not new_kids:
        return None  # type: ignore[return-value]
    return {**{k: v for k, v in node.items() if k != "children"}, "children": new_kids}


def prune_to_keys(tree: dict, keep: set[str]) -> dict:
    """Prune a tree to exactly `keep` leaves, collapsing unary nodes.

    Branch lengths of collapsed edges are summed so that the total path length
    from root to leaf is preserved.
    """
    def _bl_or_zero(node: dict) -> float:
        try:
            b = float(node.get("branch_length"))
            return b if b > 0 else 0.0
        except (TypeError, ValueError):
            return 0.0

    def rec(node: dict) -> dict | None:
        kids = node.get("children") or []
        if not kids:
            return node if node.get("_key") in keep else None
        new_kids = [c for c in (rec(k) for k in kids) if c is not None]
        if not new_kids:
            return None
        if len(new_kids) == 1:
            child = dict(new_kids[0])
            child["branch_length"] = _bl_or_zero(node) + _bl_or_zero(new_kids[0])
            return child
        return {**{k: v for k, v in node.items() if k != "children"}, "children": new_kids}

    out = rec(tree)
    if out is None:
        raise ValueError("tree pruning removed all leaves")
    return out


# ---------------------------------------------------------------------------
# tree-aware association test (fast, used at proteome scale)
# ---------------------------------------------------------------------------
@dataclass
class AssociationResult:
    n_tips: int
    n_m: int
    n_c: int
    n_both: int
    odds_ratio: float
    p_fisher: float
    p_tree: float | None


def _phi(ti: dict[str, bool], tj: dict[str, bool]) -> float:
    keys = [k for k in ti if k in tj]
    if not keys:
        return 0.0
    a = sum(1 for k in keys if ti[k] and tj[k])
    b = sum(1 for k in keys if ti[k] and not tj[k])
    c = sum(1 for k in keys if not ti[k] and tj[k])
    d = len(keys) - a - b - c
    denom = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    return 0.0 if denom == 0 else (a * d - b * c) / denom


def simulate_binary(tree: dict, n_gains: int, rng: np.random.Generator) -> dict[str, bool]:
    """Simulate a binary character with `n_gains` switch events on random branches."""
    all_edges = list(edges(tree))
    if not all_edges or n_gains <= 0:
        return {lf["_key"]: False for lf in leaves(tree) if lf.get("_key")}
    weights = np.array([_bl(ch) for _, ch in all_edges], dtype=float)
    weights = weights / weights.sum()
    idx = rng.choice(len(all_edges), size=min(n_gains, len(all_edges)), replace=False, p=weights)
    flip = {id(all_edges[i][1]) for i in idx}
    out = {}

    def rec(node: dict, state: bool) -> None:
        if id(node) in flip:
            state = not state
        kids = node.get("children") or []
        if not kids:
            if node.get("_key"):
                out[node["_key"]] = state
        for k in kids:
            rec(k, state)

    rec(tree, False)
    return out


def tree_association_test(tree: dict, ti: dict[str, bool], tj: dict[str, bool],
                          n_perm: int = 2000, seed: int = 20261129) -> AssociationResult:
    from scipy.stats import fisher_exact
    keys = [k for k in ti if k in tj]
    a = sum(1 for k in keys if ti[k] and tj[k])
    b = sum(1 for k in keys if ti[k] and not tj[k])
    c = sum(1 for k in keys if not ti[k] and tj[k])
    d = len(keys) - a - b - c
    try:
        or_, p_f = fisher_exact([[a, b], [c, d]])
    except Exception:
        or_, p_f = float("nan"), float("nan")
    obs = _phi(ti, tj)
    rng = np.random.default_rng(seed)
    n_gains_i = max(1, sankoff_binary(tree, ti)["gains"])
    n_gains_j = max(1, sankoff_binary(tree, tj)["gains"])
    null = []
    for _ in range(n_perm):
        si = simulate_binary(tree, n_gains_i, rng)
        sj = simulate_binary(tree, n_gains_j, rng)
        null.append(_phi(si, sj))
    null = np.array(null)
    p_tree = float((1 + np.sum(np.abs(null) >= abs(obs))) / (1 + len(null)))
    return AssociationResult(len(keys), int(sum(ti.values())), int(sum(tj.values())),
                             a, float(or_), float(p_f), p_tree)
