"""Compensated Pathogenic Deviation (CPD) detection and 3D compensatory pairs.

Definitions (fixed before analysis):
- CPD: a human P/LP missense allele m at position i whose amino acid is observed
  as the wild-type state in >= 1 intact one-to-one ortholog.
- Compensatory neighbour: a residue j with min heavy-atom distance <= 10 A to i
  whose derived state c is enriched in CPD carriers relative to non-carriers,
  supported by ancestral-state reconstruction on the gene tree.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from ..config import (CACHE_DIR, PROCESSED_DIR,
                      STRUCT_COUPLING_A, ensure_dir)
from ..epistasis.tree import (edges, leaf_keys, pagel_lrt, sankoff_binary,
                              tree_association_test)

ALIGN_DIR = PROCESSED_DIR / "alignments"
CONTACT_DIR = PROCESSED_DIR / "contacts"
CPD_DIR = ensure_dir(PROCESSED_DIR / "cpd")


@dataclass
class GeneData:
    gene: str
    species: list[str]
    meta: dict[str, dict]
    matrix: dict[int, np.ndarray]
    human: dict[int, str]
    tree: dict


def load_species_meta(gene: str) -> dict[str, dict]:
    path = CACHE_DIR / "http" / f"ensembl_homology_{gene}.json"
    if not path.exists():
        return {}
    d = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for h in d["data"][0]["homologies"]:
        if h.get("type") != "ortholog_one2one":
            continue
        t = h["target"]
        sp = (t.get("species") or "").lower().replace(" ", "_")
        out[sp] = {"taxon_id": t.get("taxon_id"), "species": t.get("species"),
                   "taxonomy_level": h.get("taxonomy_level"),
                   "perc_id": h.get("perc_id")}
    return out


def load_gene(gene: str) -> GeneData:
    mat = pd.read_parquet(ALIGN_DIR / f"{gene}.parquet")
    all_species = [c for c in mat.columns if c not in ("pos", "human")]
    arr = mat[all_species].to_numpy()
    human = {int(p): h for p, h in zip(mat.pos, mat.human)}
    tree = json.loads((ALIGN_DIR / f"{gene}.tree.json").read_text(encoding="utf-8"))
    from ..epistasis.tree import prune_to_keys
    tree = prune_to_keys(tree, set(all_species))
    leaves = set(leaf_keys(tree))
    # exact equality both ways: matrix restricted to the tree's species
    species = [s for s in all_species if s in leaves]
    idx = [all_species.index(s) for s in species]
    matrix = {int(p): arr[k][idx] for k, p in enumerate(mat["pos"].to_numpy())}
    if leaves != set(species):
        missing = leaves - set(species)
        raise RuntimeError(f"{gene}: tree leaves absent from matrix: {sorted(missing)[:5]}")
    return GeneData(gene, species, load_species_meta(gene), matrix, human, tree)


def cpd_table(gene: str, gd: GeneData, variants: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for v in variants.to_dict("records"):
        pos = v.get("pos_uniprot")
        if pos is None or pd.isna(pos) or int(pos) not in gd.matrix:
            continue
        pos = int(pos)
        arr = gd.matrix[pos]
        if gd.human[pos] != v["wt_aa"]:
            continue
        valid = arr != "-"
        carriers = valid & (arr == v["mut_aa"])
        n_valid = int(valid.sum())
        if n_valid == 0:
            continue
        n_car = int(carriers.sum())
        tips = {sp: bool(carriers[k]) for k, sp in enumerate(gd.species) if valid[k]}
        asr = sankoff_binary(gd.tree, tips)
        carrier_species = [gd.species[k] for k in np.where(carriers)[0]]
        rows.append({
            "gene": gene, "pos": pos, "wt_aa": v["wt_aa"], "mut_aa": v["mut_aa"],
            "sig_class": v["sig_class"], "stars": v["stars"],
            "hgvs_p": v["hgvs_p"], "transcript": v.get("transcript"),
            "n_species": n_valid, "n_carriers": n_car,
            "carrier_frac": n_car / n_valid,
            "n_gains": asr["gains"], "n_losses": asr["losses"],
            "root_has_mut": bool(asr["states"][id(gd.tree)]),
            "carriers": ";".join(carrier_species[:12]),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["is_cpd"] = out["n_carriers"] >= 1
        out["recurrent_gain_cpd"] = out["is_cpd"] & (~out["root_has_mut"])
        out["ancestral_reversion_cpd"] = out["is_cpd"] & out["root_has_mut"]
    return out


def _compensatory_candidates(arr_j: np.ndarray, carriers: np.ndarray,
                             human_j: str, min_count: int) -> list[tuple[str, int]]:
    vals, counts = np.unique(arr_j[carriers], return_counts=True)
    cands = [(str(v), int(c)) for v, c in zip(vals, counts)
             if v not in ("-", human_j) and c >= min_count]
    cands.sort(key=lambda x: -x[1])
    return cands


def pair_table(gene: str, gd: GeneData, cpds: pd.DataFrame,
               contacts: pd.DataFrame, *,
               min_carriers: int = 2, min_comp_count: int = 2,
               sig_filter: str | None = "pathogenic",
               max_tree_tests: int = 120, max_pagel: int = 0,
               tree_perms: int = 200, seed: int = 20261129) -> pd.DataFrame:
    if contacts.empty or cpds.empty:
        return pd.DataFrame()
    contacts = contacts[contacts["min_dist"] <= STRUCT_COUPLING_A + 2.0]
    contacts = contacts.groupby(["i", "j"], as_index=False).agg(
        min_dist=("min_dist", "min"), ca_dist=("ca_dist", "min"))
    by_i = {i: g for i, g in contacts.groupby("i")}
    sub = cpds[(cpds.is_cpd) & (cpds.n_carriers >= min_carriers)]
    if sig_filter:
        sub = sub[sub.sig_class == sig_filter]
    n_edges_total = sum(1 for _ in edges(gd.tree))
    rows = []
    for v in sub.to_dict("records"):
        i = int(v["pos"])
        if i not in by_i or i not in gd.matrix:
            continue
        arr_i = gd.matrix[i]
        carriers = arr_i == v["mut_aa"]
        tips_i = {sp: bool(carriers[k]) for k, sp in enumerate(gd.species)
                  if arr_i[k] != "-"}
        asr_i = sankoff_binary(gd.tree, tips_i)
        edges_i = {(a, b) for a, b, ps, cs in asr_i["changes"] if ps == 0 and cs == 1}
        for nb in by_i[i].to_dict("records"):
            j = int(nb["j"])
            if j not in gd.matrix:
                continue
            arr_j = gd.matrix[j]
            for c, n_c in _compensatory_candidates(arr_j, carriers, gd.human[j],
                                                   min_comp_count)[:3]:
                tj = {sp: bool(arr_j[k] == c) for k, sp in enumerate(gd.species)
                      if arr_j[k] != "-"}
                both = sum(1 for sp in tj if tips_i.get(sp) and tj[sp])
                a = both
                b = sum(1 for sp in tips_i if tips_i[sp]) - both
                cc = sum(1 for sp in tj if tj[sp]) - both
                d = len(tj) - a - b - cc
                try:
                    or_, p_f = fisher_exact([[a, b], [cc, max(d, 0)]])
                except Exception:
                    or_, p_f = np.nan, np.nan
                asr_c = sankoff_binary(gd.tree, tj)
                edges_c = {(x, y) for x, y, ps, cs in asr_c["changes"] if ps == 0 and cs == 1}
                co = len(edges_i & edges_c)
                expected = asr_i["gains"] * asr_c["gains"] / max(n_edges_total, 1)
                s_phylo = float(np.log2((co + 0.5) / (expected + 0.5)))
                rows.append({
                    "gene": gene, "cpd_pos": i, "cpd_wt": v["wt_aa"],
                    "cpd_mut": v["mut_aa"], "cpd_sig": v["sig_class"],
                    "n_carriers_i": int(carriers.sum()),
                    "neighbor_pos": j, "neighbor_human": gd.human[j],
                    "comp_res": c, "n_carriers_c": int(sum(tj.values())),
                    "n_both": int(both), "gains_i": asr_i["gains"],
                    "gains_c": asr_c["gains"], "co_gains": int(co),
                    "odds_ratio": float(or_), "p_fisher": float(p_f),
                    "s_phylo": s_phylo,
                    "min_dist": float(nb["min_dist"]),
                    "ca_dist": float(nb["ca_dist"]),
                })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["cpd_pos", "cpd_mut", "neighbor_pos", "comp_res"])
    # screen -> tree-aware permutation -> Pagel LRT on the strongest candidates
    df = df.sort_values(["odds_ratio", "n_both"], ascending=False).reset_index(drop=True)
    df["p_tree"] = np.nan
    df["pagel_p"] = np.nan
    df["pagel_lrt"] = np.nan
    testable = df[(df.n_both >= 2) & (df.odds_ratio >= 2)
                  & (df.gains_i >= 2) & (df.gains_c >= 2)].head(max_tree_tests)
    for idx in testable.index:
        r = df.loc[idx]
        arr_i = gd.matrix[int(r.cpd_pos)]
        arr_j = gd.matrix[int(r.neighbor_pos)]
        ti = {sp: bool(arr_i[k] == r.cpd_mut) for k, sp in enumerate(gd.species)
              if arr_i[k] != "-"}
        tj = {sp: bool(arr_j[k] == r.comp_res) for k, sp in enumerate(gd.species)
              if arr_j[k] != "-"}
        res = tree_association_test(gd.tree, ti, tj, n_perm=tree_perms, seed=seed)
        df.at[idx, "p_tree"] = res.p_tree
    for idx in df[(df.n_both >= 2) & (df.odds_ratio >= 2)
                  & (df.gains_i >= 2) & (df.gains_c >= 2)].head(max_pagel).index:
        r = df.loc[idx]
        arr_i = gd.matrix[int(r.cpd_pos)]
        arr_j = gd.matrix[int(r.neighbor_pos)]
        ti = {sp: bool(arr_i[k] == r.cpd_mut) for k, sp in enumerate(gd.species)
              if arr_i[k] != "-"}
        tj = {sp: bool(arr_j[k] == r.comp_res) for k, sp in enumerate(gd.species)
              if arr_j[k] != "-"}
        pg = pagel_lrt(gd.tree, ti, tj)
        if pg.get("ok"):
            df.at[idx, "pagel_p"] = pg["p"]
            df.at[idx, "pagel_lrt"] = pg["LRT"]
    return df
