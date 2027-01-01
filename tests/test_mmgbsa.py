"""Unit tests for pure-NumPy MM-GBSA helpers (SASA, DCD parsing, unwrapping)."""
from __future__ import annotations

import copy
import struct

import numpy as np
import pytest
from Bio.PDB import PDBParser
from Bio.PDB.SASA import ShrakeRupley

from evochaperone.config import EXAMPLES_DIR
from evochaperone.md.mmgbsa import (
    _box_from_dcd_unitcell,
    compute_complex_delta_sasa,
    read_dcd_solute_frames,
    scale_coulomb_dielectric,
    shrake_rupley_sasa,
    unwrap_solute_frame,
)


def test_shrake_rupley_matches_biopython():
    pdb = EXAMPLES_DIR / "TP53_37ZA_y220c.pdb"
    st = PDBParser(QUIET=True).get_structure("tp", str(pdb))[0]
    atoms = [a for a in st.get_atoms() if a.get_parent().id[0] == " "]
    xyz = np.array([a.get_coord() for a in atoms], dtype=float)
    elems = [a.element for a in atoms]

    sasa_fast = shrake_rupley_sasa(xyz, elems, probe_radius=1.40, n_points=100)
    # Strip heterogens for clean comparison with Biopython ShrakeRupley
    st_clean = copy.deepcopy(st)
    for ch in st_clean:
        for rid in [r.id for r in list(ch) if r.id[0] != " "]:
            ch.detach_child(rid)
    sr = ShrakeRupley(probe_radius=1.40, n_points=100)
    sr.compute(st_clean, level="M")
    assert sasa_fast == pytest.approx(st_clean.sasa, rel=1e-4)


def test_complex_delta_sasa_matches_direct_difference():
    rng = np.random.default_rng(7)
    prot_xyz = rng.normal(0.0, 2.0, size=(14, 3))
    lig_xyz = np.array([[0.5, 0.0, 0.0], [1.9, 0.2, -0.3], [1.2, 1.4, 0.4]])
    com_xyz = np.vstack([prot_xyz, lig_xyz])
    elems = ["C"] * 10 + ["N", "O", "C", "S"] + ["C", "O", "N"]

    s_rec = shrake_rupley_sasa(prot_xyz, elems[:14])
    s_lig = shrake_rupley_sasa(lig_xyz, elems[14:])
    s_com = shrake_rupley_sasa(com_xyz, elems)
    expected_delta = s_com - s_rec - s_lig

    _, _, _, fast_delta = compute_complex_delta_sasa(com_xyz, 14, elems)
    assert fast_delta == pytest.approx(expected_delta, abs=1e-6)


def test_read_synthetic_dcd_and_unwrap(tmp_path):
    dcd = tmp_path / "tiny.dcd"
    n_atoms = 4
    n_frames = 3
    box_A = 30.0
    # Write standard OpenMM-compatible DCD with unitcell block
    with open(dcd, "wb") as fh:
        hdr = b"CORD" + struct.pack("<20i", n_frames, 1, 1, n_frames, 0, 0, 0, 0, 0, 0, 1, *([0] * 9))
        fh.write(struct.pack("<i", len(hdr)) + hdr + struct.pack("<i", len(hdr)))
        title = b"EVO_TEST"
        fh.write(struct.pack("<i", len(title)) + title + struct.pack("<i", len(title)))
        fh.write(struct.pack("<iii", 4, n_atoms, 4))
        for f in range(n_frames):
            fh.write(struct.pack("<i6di", 48, box_A, 0.0, box_A, 0.0, 0.0, box_A, 48))
            pts = np.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [32.0 + f, 1.0, 1.0], [31.5 + f, 1.0, 1.0]], dtype="<f4")
            for dim in range(3):
                col = pts[:, dim].tobytes()
                fh.write(struct.pack("<i", len(col)) + col + struct.pack("<i", len(col)))

    coords_nm, boxes_nm, fidx = read_dcd_solute_frames(dcd, n_solute_atoms=4, start_frac=0.0, max_frames=3)
    assert coords_nm.shape == (3, 4, 3)
    assert boxes_nm.shape == (3, 3, 3)
    assert list(fidx) == [0, 1, 2]
    assert np.allclose(boxes_nm[0], np.diag([3.0, 3.0, 3.0]))

    # Verify wrapped second chain / ligand shifts back by -3.0 nm box vector
    unw = unwrap_solute_frame(
        coords_nm[0],
        boxes_nm[0],
        [np.array([0, 1]), np.array([2, 3])],
        np.array([3]),
        np.array([1]),
    )
    assert np.linalg.norm(unw[2] - unw[1]) < 0.3
    assert _box_from_dcd_unitcell((40.0, 0.0, 40.0, 0.0, 0.0, 40.0))[2, 2] == pytest.approx(4.0)


def test_coulomb_dielectric_scaling_consistent_with_gbn2():
    assert scale_coulomb_dielectric(-120.0, 1.0) == pytest.approx(-120.0)
    assert scale_coulomb_dielectric(-120.0, 2.0) == pytest.approx(-60.0)
    assert scale_coulomb_dielectric(-120.0, 4.0) == pytest.approx(-30.0)
    assert scale_coulomb_dielectric(80.0, 0.5) == pytest.approx(80.0)
