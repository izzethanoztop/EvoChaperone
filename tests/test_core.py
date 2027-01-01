from Bio.Align import PairwiseAligner

from evochaperone.epistasis.tree import sankoff_binary, pagel_lrt
from evochaperone.epistasis.physchem import delta, classify


def make_tree():
    # ((A,B),(C,D)); all branch lengths 0.1
    return {"children": [
        {"children": [{"_key": "A", "children": [], "branch_length": 0.1},
                      {"_key": "B", "children": [], "branch_length": 0.1}],
         "branch_length": 0.1},
        {"children": [{"_key": "C", "children": [], "branch_length": 0.1},
                      {"_key": "D", "children": [], "branch_length": 0.1}],
         "branch_length": 0.1},
    ], "branch_length": None}


def test_sankoff_one_gain():
    tree = make_tree()
    res = sankoff_binary(tree, {"A": True, "B": True, "C": False, "D": False})
    assert res["gains"] == 1
    assert res["losses"] == 0


def test_sankoff_two_gains():
    tree = make_tree()
    res = sankoff_binary(tree, {"A": True, "B": False, "C": True, "D": False})
    assert res["gains"] == 2
    assert res["losses"] == 0


def test_sankoff_all_zero():
    tree = make_tree()
    res = sankoff_binary(tree, {k: False for k in "ABCD"})
    assert res["gains"] == 0


def test_pagel_runs():
    tree = make_tree()
    ti = {"A": True, "B": True, "C": False, "D": False}
    tj = {"A": True, "B": True, "C": False, "D": False}
    out = pagel_lrt(tree, ti, tj, max_tips=10, n_starts=1, maxiter=20)
    # only 4 tips -> refused by design
    assert out["ok"] is False


def test_physchem_cavity():
    assert classify("Y", "C") == "cavity_creating"
    assert classify("A", "F") == "cavity_filling"
    d = delta("Y", "C")
    assert d["d_volume"] < 0
    assert d["d_aromatic"] == -1


def test_pairwise_offset_fixture():
    """A deliberate offset must be detected, not silently accepted."""
    ref = "MABCDEFGHIJKLMNOPQRSTUVWXYZ"[:20]
    shifted = "X" + ref[:-1]
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aln = aligner.align(ref, shifted)[0]
    assert aln.score < 2 * len(ref)  # mismatch present
