"""Single-trajectory OpenMM GBn2 + Shrake-Rupley MM-GBSA free-energy decomposition.

Computes equilibrated binding free-energy estimates across explicit-solvent MD
trajectories (solvent/ions stripped):

    Delta G_MM-GBSA = <E_complex - E_receptor - E_ligand>_{5-10 ns}
                    = Delta E_vdW + Delta E_elec + Delta G_GB + Delta G_SA

where:
- Protein parameters use ``amber/ff14SB.xml`` and ligands use ``OpenFF 2.1.0``
  with pH 7.4 SMARTS standardization and OpenFF NAGL AM1-BCC partial charges.
- Polar solvation uses OpenMM ``implicit/gbn2.xml`` (``GBSAGBn2Force``,
  ``soluteDielectric=1.0``, ``solventDielectric=78.5``, Debye-Huckel salt
  screening ``kappa=1.272 nm^-1`` corresponding to 0.15 M NaCl at 300 K, with
  OpenMM's internal ACE term disabled via ``sasaMethod=None`` to avoid double
  counting).
- Nonpolar solvation uses explicit Shrake-Rupley SASA (100 golden-spiral
  points per atom, Bondi/Mantina vdW radii, 1.40 A solvent probe) with
  ``G_SA(X) = gamma * SASA(X) + beta`` (``gamma = 0.00542 kcal/(mol*A^2)``,
  ``beta = 0.92 kcal/mol`` per state).
"""
from __future__ import annotations

import copy
import math
import os
import struct
from pathlib import Path
from typing import Iterable

import numpy as np

_KJ_TO_KCAL = 1.0 / 4.184
_SHIFTS = np.array(
    [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=float,
)

# Standard Bondi (1964) / Mantina et al. (2009) atomic vdW radii (Angstroms), matching Bio.PDB.SASA
ATOMIC_RADII_A: dict[str, float] = {
    "H": 1.200,
    "HE": 1.400,
    "C": 1.700,
    "N": 1.550,
    "O": 1.520,
    "F": 1.470,
    "NA": 2.270,
    "MG": 1.730,
    "P": 1.800,
    "S": 1.800,
    "CL": 1.750,
    "K": 2.750,
    "CA": 2.310,
    "ZN": 1.390,
    "SE": 1.900,
    "BR": 1.850,
    "I": 1.980,
}


def _golden_spiral_sphere(n_points: int = 100) -> np.ndarray:
    """Return ``(n_points, 3)`` uniformly distributed points on the unit sphere."""
    dl = np.pi * (3.0 - 5.0**0.5)
    dz = 2.0 / n_points
    idx = np.arange(n_points, dtype=np.float64)
    z = 1.0 - dz * 0.5 - idx * dz
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    lon = idx * dl
    return np.column_stack([np.cos(lon) * r, np.sin(lon) * r, z])


def shrake_rupley_sasa(
    coords_A: np.ndarray,
    elements: Iterable[str],
    probe_radius: float = 1.40,
    n_points: int = 100,
) -> float:
    """Compute molecular SASA in A^2 via vectorized Golden-Spiral Shrake-Rupley."""
    xyz = np.asarray(coords_A, dtype=np.float64)
    if len(xyz) == 0:
        return 0.0
    radii = np.array(
        [ATOMIC_RADII_A.get(str(el).strip().upper(), 2.0) for el in elements],
        dtype=np.float64,
    ) + float(probe_radius)
    max_r = float(radii.max())
    sphere = _golden_spiral_sphere(n_points)
    max_cutoff2 = (radii + max_r) ** 2

    # Precompute all squared pairwise inter-atomic distances once per snapshot
    diff_atoms = xyz[:, None, :] - xyz[None, :, :]
    d2_atoms = np.einsum("ijk,ijk->ij", diff_atoms, diff_atoms)

    total_sasa = 0.0
    four_pi_over_n = 4.0 * math.pi / n_points
    for i in range(len(xyz)):
        ri = radii[i]
        # Candidate neighbors j != i with d(i, j) < r_i + r_j
        nbr_mask = (d2_atoms[i] < max_cutoff2[i])
        nbr_mask[i] = False
        nbrs = np.where(nbr_mask)[0]
        if len(nbrs) == 0:
            total_sasa += 4.0 * math.pi * ri * ri
            continue
        r_nbrs = radii[nbrs]
        valid = d2_atoms[i, nbrs] < (ri + r_nbrs) ** 2
        nbrs = nbrs[valid]
        if len(nbrs) == 0:
            total_sasa += 4.0 * math.pi * ri * ri
            continue
        pts = xyz[i][None, :] + ri * sphere  # (n_points, 3)
        nbr_xyz = xyz[nbrs]
        r_n2 = (radii[nbrs] ** 2)[None, :]  # (1, k)
        d2_pn = np.sum((pts[:, None, :] - nbr_xyz[None, :, :]) ** 2, axis=2)
        exposed = ~np.any(d2_pn < r_n2, axis=1)
        n_free = int(np.count_nonzero(exposed))
        total_sasa += (ri * ri) * four_pi_over_n * n_free
    return float(total_sasa)


def compute_complex_delta_sasa(
    complex_coords_A: np.ndarray,
    n_prot: int,
    elements: list[str],
    probe_radius: float = 1.40,
    n_points: int = 100,
) -> tuple[float, float, float, float]:
    """Return ``(sasa_complex, sasa_receptor, sasa_ligand, delta_sasa)`` in A^2.

    Identifies protein interface atoms whose neighbor sphere can intersect any
    ligand atom so non-interface protein atoms cancel algebraically and only the
    changed surface region + full ligand need re-evaluation (mathematically exact).
    """
    xyz = np.asarray(complex_coords_A, dtype=np.float64)
    radii = np.array(
        [ATOMIC_RADII_A.get(str(el).strip().upper(), 2.0) for el in elements],
        dtype=np.float64,
    ) + float(probe_radius)
    sphere = _golden_spiral_sphere(n_points)
    four_pi_over_n = 4.0 * math.pi / n_points

    prot_xyz = xyz[:n_prot]
    lig_xyz = xyz[n_prot:]
    prot_r = radii[:n_prot]
    lig_r = radii[n_prot:]

    # Determine which protein atoms are close enough to ANY ligand atom for SASA change
    max_lig_r = float(lig_r.max()) if len(lig_r) else 0.0
    pl_d2 = np.sum((prot_xyz[:, None, :] - lig_xyz[None, :, :]) ** 2, axis=2)
    near_prot_mask = np.any(pl_d2 < ((prot_r[:, None] + lig_r[None, :]) ** 2), axis=1)
    near_prot_idx = np.where(near_prot_mask)[0]

    def _subset_atom_sasa(atom_indices: Iterable[int], env_xyz: np.ndarray, env_r: np.ndarray, skip_self_offset: int = 0) -> float:
        s = 0.0
        for idx in atom_indices:
            ri = radii[idx]
            xi = xyz[idx]
            d2 = np.sum((env_xyz - xi) ** 2, axis=1)
            cutoff2 = (ri + env_r) ** 2
            mask = d2 < cutoff2
            self_i = idx - skip_self_offset
            if 0 <= self_i < len(mask):
                mask[self_i] = False
            nbrs = np.where(mask)[0]
            if len(nbrs) == 0:
                s += 4.0 * math.pi * ri * ri
                continue
            pts = xi[None, :] + ri * sphere
            d2_pn = np.sum((pts[:, None, :] - env_xyz[nbrs][None, :, :]) ** 2, axis=2)
            exposed = ~np.any(d2_pn < (env_r[nbrs] ** 2)[None, :], axis=1)
            s += (ri * ri) * four_pi_over_n * int(np.count_nonzero(exposed))
        return float(s)

    # Full ligand isolated vs in complex
    sasa_lig_iso = _subset_atom_sasa(range(n_prot, len(xyz)), lig_xyz, lig_r, skip_self_offset=n_prot)
    sasa_lig_com = _subset_atom_sasa(range(n_prot, len(xyz)), xyz, radii, skip_self_offset=0)

    # Protein atoms untouched by ligand cancel cleanly between complex and receptor
    sasa_prot_near_iso = 0.0
    sasa_prot_near_com = 0.0
    for idx in near_prot_idx:
        ri = radii[idx]
        xi = xyz[idx]
        # In isolated receptor
        d2_rec = np.sum((prot_xyz - xi) ** 2, axis=1)
        m_rec = d2_rec < (ri + prot_r) ** 2
        m_rec[idx] = False
        nbrs_rec = np.where(m_rec)[0]
        pts = xi[None, :] + ri * sphere
        if len(nbrs_rec) == 0:
            s_rec_i = 4.0 * math.pi * ri * ri
        else:
            d2_pn_rec = np.sum((pts[:, None, :] - prot_xyz[nbrs_rec][None, :, :]) ** 2, axis=2)
            s_rec_i = (ri * ri) * four_pi_over_n * int(np.count_nonzero(~np.any(d2_pn_rec < (prot_r[nbrs_rec] ** 2)[None, :], axis=1)))
        sasa_prot_near_iso += s_rec_i

        # In complex (reuse m_rec protein neighbors + ligand neighbors!)
        m_lig = pl_d2[idx] < (ri + lig_r) ** 2
        nbr_lig_idx = np.where(m_lig)[0]
        if len(nbr_lig_idx) == 0:
            sasa_prot_near_com += s_rec_i
        else:
            env_comb_xyz = np.vstack([prot_xyz[nbrs_rec], lig_xyz[nbr_lig_idx]]) if len(nbrs_rec) else lig_xyz[nbr_lig_idx]
            env_comb_r = np.concatenate([prot_r[nbrs_rec], lig_r[nbr_lig_idx]]) if len(nbrs_rec) else lig_r[nbr_lig_idx]
            d2_pn_com = np.sum((pts[:, None, :] - env_comb_xyz[None, :, :]) ** 2, axis=2)
            s_com_i = (ri * ri) * four_pi_over_n * int(np.count_nonzero(~np.any(d2_pn_com < (env_comb_r ** 2)[None, :], axis=1)))
            sasa_prot_near_com += s_com_i

    _ = max_lig_r  # keep explicit radius ref clean
    delta_sasa = (sasa_prot_near_com + sasa_lig_com) - (sasa_prot_near_iso + sasa_lig_iso)
    return (
        float(sasa_prot_near_com + sasa_lig_com),
        float(sasa_prot_near_iso),
        float(sasa_lig_iso),
        float(delta_sasa),
    )


def _box_from_dcd_unitcell(uc6: tuple[float, float, float, float, float, float]) -> np.ndarray:
    """Convert OpenMM DCD 6-double unitcell ``(a_A, cos_gamma, b_A, cos_beta, cos_alpha, c_A)`` to ``(3,3)`` nm."""
    a_A, cos_gamma, b_A, cos_beta, cos_alpha, c_A = uc6
    a_nm, b_nm, c_nm = a_A * 0.1, b_A * 0.1, c_A * 0.1
    sin_gamma = math.sqrt(max(1e-12, 1.0 - cos_gamma * cos_gamma))
    cx = c_nm * cos_beta
    cy = c_nm * (cos_alpha - cos_beta * cos_gamma) / sin_gamma
    cz = math.sqrt(max(1e-12, c_nm * c_nm - cx * cx - cy * cy))
    return np.array(
        [
            [a_nm, 0.0, 0.0],
            [b_nm * cos_gamma, b_nm * sin_gamma, 0.0],
            [cx, cy, cz],
        ],
        dtype=np.float64,
    )


def read_dcd_solute_frames(
    dcd_path: Path,
    n_solute_atoms: int,
    start_frac: float = 0.5,
    max_frames: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read evenly spaced equilibrated solute frames ``(coords_nm, boxes_nm, frame_indices)`` from an OpenMM DCD."""
    with open(dcd_path, "rb") as fh:
        l1 = struct.unpack("<i", fh.read(4))[0]
        hdr = fh.read(l1)
        fh.read(4)
        if hdr[:4] != b"CORD":
            raise ValueError(f"Unsupported DCD magic in {dcd_path}: {hdr[:4]!r}")
        icntrl = struct.unpack("<20i", hdr[4:84])
        n_total_frames = int(icntrl[0])
        has_box = bool(icntrl[10])

        l2 = struct.unpack("<i", fh.read(4))[0]
        fh.seek(l2 + 4, 1)
        l3 = struct.unpack("<i", fh.read(4))[0]
        n_dcd_atoms = int(struct.unpack("<i", fh.read(l3))[0])
        fh.read(4)
        if n_solute_atoms > n_dcd_atoms:
            raise ValueError(f"n_solute_atoms={n_solute_atoms} > DCD n_atoms={n_dcd_atoms}")

        data_start = fh.tell()
        coord_rec_bytes = 3 * (4 + 4 * n_dcd_atoms + 4)
        box_bytes = (4 + 48 + 4) if has_box else 0
        frame_bytes = box_bytes + coord_rec_bytes
        file_size = os.fstat(fh.fileno()).st_size
        n_complete_bytes = max(0, (file_size - data_start) // frame_bytes)
        n_total_frames = min(n_total_frames, n_complete_bytes) if n_total_frames > 0 else n_complete_bytes
        if n_total_frames <= 0:
            return (
                np.zeros((0, n_solute_atoms, 3), dtype=np.float64),
                np.zeros((0, 3, 3), dtype=np.float64),
                np.zeros(0, dtype=int),
            )

        start_idx = max(0, min(n_total_frames - 1, int(round(n_total_frames * start_frac))))
        avail = np.arange(start_idx, n_total_frames, dtype=int)
        if len(avail) > max_frames:
            sel_pos = np.linspace(0, len(avail) - 1, max_frames, dtype=int)
            frame_indices = avail[sel_pos]
        else:
            frame_indices = avail

        coords_nm = np.zeros((len(frame_indices), n_solute_atoms, 3), dtype=np.float64)
        boxes_nm = np.zeros((len(frame_indices), 3, 3), dtype=np.float64)
        for out_i, fidx in enumerate(frame_indices):
            fh.seek(data_start + int(fidx) * frame_bytes, 0)
            if has_box:
                lb = struct.unpack("<i", fh.read(4))[0]
                uc6 = struct.unpack("<6d", fh.read(lb))
                fh.read(4)
                boxes_nm[out_i] = _box_from_dcd_unitcell(uc6)
            for dim in range(3):
                lx = struct.unpack("<i", fh.read(4))[0]
                arr = np.frombuffer(fh.read(lx), dtype="<f4")[:n_solute_atoms]
                coords_nm[out_i, :, dim] = arr * 0.1
                fh.read(4)
    return coords_nm, boxes_nm, frame_indices


def unwrap_solute_frame(
    pos_nm: np.ndarray,
    box_nm: np.ndarray,
    chain_groups: list[np.ndarray],
    lig_all_idx: np.ndarray,
    pocket_heavy_idx: np.ndarray,
    prot_heavy_idx: np.ndarray | None = None,
) -> np.ndarray:
    """Apply exact 27-image triclinic minimum-image unwrapping across chains and ligand."""
    out = pos_nm.copy()
    if not chain_groups:
        return out
    shifts_vec = _SHIFTS @ box_nm
    assembled_parts = [out[chain_groups[0]]]
    for grp in chain_groups[1:]:
        ref_com = np.concatenate(assembled_parts, axis=0).mean(axis=0)
        c = out[grp].mean(axis=0)
        dists = np.linalg.norm((c + shifts_vec) - ref_com, axis=1)
        out[grp] += shifts_vec[int(np.argmin(dists))]
        assembled_parts.append(out[grp])
    if len(lig_all_idx):
        anchor_idx = (
            pocket_heavy_idx
            if len(pocket_heavy_idx)
            else (prot_heavy_idx if prot_heavy_idx is not None and len(prot_heavy_idx) else chain_groups[0])
        )
        anchor_pos = out[anchor_idx]
        target_com = anchor_pos.mean(axis=0)
        lig_pos = out[lig_all_idx]
        lc = lig_pos.mean(axis=0)
        best_score = float("inf")
        best_shift = shifts_vec[0]
        for s in shifts_vec:
            cand = lig_pos + s
            min_d = float(np.linalg.norm(anchor_pos[:, None, :] - cand[None, :, :], axis=2).min())
            score = min_d + 0.001 * float(np.linalg.norm((lc + s) - target_com))
            if score < best_score:
                best_score = score
                best_shift = s
        out[lig_all_idx] += best_shift
    return out


def _split_nonbonded_and_group(system) -> tuple[object, dict[str, int]]:
    """Return a copy of ``system`` with force groups separating Elec (1), vdW (2), GBn2 (3), Bonded (0)."""
    from openmm import CustomGBForce, NonbondedForce

    sys_copy = copy.deepcopy(system)
    nb_orig = None
    for f in sys_copy.getForces():
        if isinstance(f, NonbondedForce):
            nb_orig = f
        elif isinstance(f, CustomGBForce):
            f.setForceGroup(3)
        else:
            f.setForceGroup(0)
    if nb_orig is None:
        raise RuntimeError("OpenMM System has no NonbondedForce")

    # Convert nb_orig into pure Electrostatics (Group 1) + clone pure vdW (Group 2)
    nb_vdw = copy.deepcopy(nb_orig)
    for i in range(nb_orig.getNumParticles()):
        q, sig, eps = nb_orig.getParticleParameters(i)
        nb_orig.setParticleParameters(i, q, sig, 0.0)
        nb_vdw.setParticleParameters(i, 0.0, sig, eps)
    for j in range(nb_orig.getNumExceptions()):
        p1, p2, qp, sig, eps = nb_orig.getExceptionParameters(j)
        nb_orig.setExceptionParameters(j, p1, p2, qp, sig, 0.0)
        nb_vdw.setExceptionParameters(j, p1, p2, 0.0, sig, eps)
    nb_orig.setForceGroup(1)
    nb_vdw.setForceGroup(2)
    sys_copy.addForce(nb_vdw)
    return sys_copy, {"elec": 1, "vdw": 2, "gb": 3, "bonded": 0}


def scale_coulomb_dielectric(d_elec_vacuum: float, solute_dielectric: float) -> float:
    """Scale vacuum Coulomb interaction energy consistently with GBn2 ``soluteDielectric``."""
    return float(d_elec_vacuum) / max(1.0, float(solute_dielectric))


def rebuild_nonstandard_prot_bonds(topology: object, positions: object) -> bool:
    """Restore peptide/disulfide connectivity for Amber CYM/CYX/HIE/HID/HIP residues loaded via PDBFile."""
    orig_names = []
    has_zn = False
    for res in topology.residues():
        nm = res.name.strip().upper()
        if nm in ("CYM", "CYX"):
            orig_names.append((res, res.name))
            res.name = "CYS"
        elif nm in ("HIE", "HID", "HIP"):
            orig_names.append((res, res.name))
            res.name = "HIS"
        elif nm == "ZN":
            has_zn = True
    if orig_names:
        topology._bonds.clear()
        topology.createStandardBonds()
        topology.createDisulfideBonds(positions)
        for res, nm in orig_names:
            res.name = nm
    return has_zn


def evaluate_mmgbsa_trajectory(
    protein_pdb: Path,
    ligand_sdf: Path,
    dcd_path: Path,
    pocket_res: set[tuple[str | None, int]],
    *,
    max_frames: int = 100,
    start_frac: float = 0.5,
    solute_dielectric: float = 1.0,
    solvent_dielectric: float = 78.5,
    salt_kappa_nm_inv: float = 1.272,
    sasa_gamma: float = 0.00542,
    sasa_beta: float = 0.92,
    ph74: bool = True,
) -> tuple[dict, list[dict]]:
    """Compute decomposed OpenMM GBn2 + Shrake-Rupley MM-GBSA across one trajectory."""
    from openff.toolkit import Molecule
    from openmm import Context, Platform, VerletIntegrator, unit
    from openmm.app import Modeller, NoCutoff as AppNoCutoff, PDBFile
    from openmmforcefields.generators import SystemGenerator
    from rdkit import Chem

    from .protonation import protonate_mol_ph74

    prot = PDBFile(str(protein_pdb))
    has_zn = rebuild_nonstandard_prot_bonds(prot.topology, prot.positions)
    n_prot = prot.topology.getNumAtoms()

    rdmol = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)[0]
    if rdmol is None:
        raise RuntimeError(f"Failed to load SDF: {ligand_sdf}")
    if ph74:
        rdmol, pres_info = protonate_mol_ph74(rdmol, preserve_coords=True)
    else:
        rdmol = Chem.AddHs(rdmol, addCoords=True)
        pres_info = None
    off_mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)

    # Assign partial charges identically to explicit MD worker
    charge_method = "mmff94"
    try:
        from openff.toolkit.utils.toolkits import AmberToolsToolkitWrapper
        if AmberToolsToolkitWrapper.is_available():
            off_mol.assign_partial_charges(partial_charge_method="am1bcc")
            charge_method = "am1bcc"
        else:
            raise RuntimeError("No AmberTools")
    except Exception:
        try:
            from openff.nagl_models import list_available_nagl_models
            models = sorted(str(p) for p in list_available_nagl_models())
            pref = [m for m in models if "am1bcc-1.0.0" in m] or models
            off_mol.assign_partial_charges(partial_charge_method=Path(pref[-1]).name)
            charge_method = f"nagl:{Path(pref[-1]).name}"
        except Exception:
            off_mol.assign_partial_charges(partial_charge_method="mmff94")

    lig_top = off_mol.to_topology().to_openmm()
    for res in lig_top.residues():
        res.name = "LIG"
    for ch in lig_top.chains():
        ch.id = "Z"
    n_lig = lig_top.getNumAtoms()
    n_solute = n_prot + n_lig

    prot.topology.setPeriodicBoxVectors(None)
    lig_top.setPeriodicBoxVectors(None)
    mod_com = Modeller(prot.topology, prot.positions)
    mod_com.add(lig_top, off_mol.conformers[0].to_openmm())
    mod_com.topology.setPeriodicBoxVectors(None)
    elements = [
        (a.element.symbol if a.element is not None else "C")
        for a in mod_com.topology.atoms()
    ]

    # Build receptor + complex + ligand topologies -> GBn2 Systems
    gb_kwargs = {
        "nonbondedMethod": AppNoCutoff,
        "soluteDielectric": float(solute_dielectric),
        "solventDielectric": float(solvent_dielectric),
        "implicitSolventKappa": float(salt_kappa_nm_inv) / unit.nanometer,
        "sasaMethod": None,
    }
    gb_ffs = ["amber/ff14SB.xml", "implicit/gbn2.xml"] + (["amber/tip3p_HFE_multivalent.xml"] if has_zn else [])
    sg_com = SystemGenerator(
        forcefields=gb_ffs,
        small_molecule_forcefield="openff-2.1.0",
        molecules=[off_mol],
        nonperiodic_forcefield_kwargs=gb_kwargs,
    )
    sys_com_raw = sg_com.create_system(mod_com.topology)
    sys_rec_raw = sg_com.create_system(prot.topology)
    sys_lig_raw = sg_com.create_system(lig_top)

    # Sanity check: force split preserves exact NonbondedForce energy on initial pose
    names = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
    plat_name = "CUDA" if "CUDA" in names else ("OpenCL" if "OpenCL" in names else "CPU")
    plat = Platform.getPlatformByName(plat_name)
    props = {"Precision": "mixed"} if plat_name in ("OpenCL", "CUDA") else {}

    sys_com, grp_map = _split_nonbonded_and_group(sys_com_raw)
    sys_rec, _ = _split_nonbonded_and_group(sys_rec_raw)
    sys_lig, _ = _split_nonbonded_and_group(sys_lig_raw)

    # Topology index groups for exact DCD unwrapping
    chain_groups = []
    prot_heavy_idx = []
    pocket_heavy_idx = []
    for ch in mod_com.topology.chains():
        is_lig = ch.id == "Z"
        if is_lig:
            continue
        ch_all = []
        for res in ch.residues():
            rname = res.name.upper()
            if rname in ("HOH", "WAT", "NA", "CL", "LIG"):
                continue
            rs = int(res.id)
            in_pk = ((ch.id, rs) in pocket_res) or ((None, rs) in pocket_res)
            for a in res.atoms():
                ch_all.append(a.index)
                if a.element is not None and a.element.symbol != "H":
                    prot_heavy_idx.append(a.index)
                    if in_pk:
                        pocket_heavy_idx.append(a.index)
        if ch_all:
            chain_groups.append(np.array(ch_all, dtype=int))
    lig_all_idx = np.arange(n_prot, n_solute, dtype=int)
    prot_heavy_arr = np.array(prot_heavy_idx, dtype=int)
    pocket_heavy_arr = np.array(pocket_heavy_idx, dtype=int)

    coords_nm, boxes_nm, frame_indices = read_dcd_solute_frames(
        dcd_path, n_solute_atoms=n_solute, start_frac=start_frac, max_frames=max_frames
    )

    ctx_com = Context(sys_com, VerletIntegrator(0.001), plat, props)
    ctx_rec = Context(sys_rec, VerletIntegrator(0.001), plat, props)
    ctx_lig = Context(sys_lig, VerletIntegrator(0.001), plat, props)

    def _eval_groups(ctx: Context, pos_nm: np.ndarray) -> dict[str, float]:
        ctx.setPositions(pos_nm)
        out = {}
        for k, gidx in grp_map.items():
            e_kj = ctx.getState(getEnergy=True, groups={gidx}).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
            out[k] = float(e_kj * _KJ_TO_KCAL)
        return out

    # Self-check energy conservation on initial frame vs unmodified NonbondedForce
    ctx_chk = Context(sys_com_raw, VerletIntegrator(0.001), plat, props)
    pos0 = unwrap_solute_frame(coords_nm[0], boxes_nm[0], chain_groups, lig_all_idx, pocket_heavy_arr, prot_heavy_arr)
    ctx_chk.setPositions(pos0)
    e_raw_tot = ctx_chk.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole) * _KJ_TO_KCAL
    del ctx_chk
    c0 = _eval_groups(ctx_com, pos0)
    r0 = _eval_groups(ctx_rec, pos0[:n_prot])
    l0 = _eval_groups(ctx_lig, pos0[n_prot:])
    split_err_kcal = abs(sum(c0.values()) - e_raw_tot)
    bonded_err_kcal = abs(c0["bonded"] - (r0["bonded"] + l0["bonded"]))
    if split_err_kcal > 0.05 or bonded_err_kcal > 0.05:
        raise RuntimeError(
            f"MM-GBSA energy decomposition check failed: split_err={split_err_kcal:.4f}, bonded_err={bonded_err_kcal:.4f}"
        )

    rows: list[dict] = []
    for i_f, (pos_raw, box_nm, fidx) in enumerate(zip(coords_nm, boxes_nm, frame_indices)):
        pos = unwrap_solute_frame(pos_raw, box_nm, chain_groups, lig_all_idx, pocket_heavy_arr, prot_heavy_arr)
        ec = _eval_groups(ctx_com, pos)
        er = _eval_groups(ctx_rec, pos[:n_prot])
        el = _eval_groups(ctx_lig, pos[n_prot:])

        d_vdw = ec["vdw"] - er["vdw"] - el["vdw"]
        # AMBER MMPBSA.py indi convention: scale BOTH vacuum Coulomb and GB reaction-field consistently by eps_in
        d_elec = scale_coulomb_dielectric(ec["elec"] - er["elec"] - el["elec"], solute_dielectric)
        d_gb = ec["gb"] - er["gb"] - el["gb"]

        _, _, _, d_sasa = compute_complex_delta_sasa(pos * 10.0, n_prot, elements, probe_radius=1.40, n_points=100)
        # Per-state G_SA(X) = gamma * SASA(X) + beta => Delta G_SA = gamma * Delta SASA - beta
        d_sa = float(sasa_gamma * d_sasa - sasa_beta)
        d_mmgbsa = d_vdw + d_elec + d_gb + d_sa
        rows.append({
            "frame_idx_0based": int(fidx),
            "sample_idx": int(i_f),
            "delta_e_vdw_kcal_mol": round(d_vdw, 4),
            "delta_e_elec_kcal_mol": round(d_elec, 4),
            "delta_g_gb_kcal_mol": round(d_gb, 4),
            "delta_g_sa_kcal_mol": round(d_sa, 4),
            "delta_sasa_A2": round(d_sasa, 3),
            "delta_g_mmgbsa_kcal_mol": round(d_mmgbsa, 4),
        })

    del ctx_com, ctx_rec, ctx_lig

    def _stats(col: str) -> tuple[float, float, float]:
        arr = np.array([r[col] for r in rows], dtype=float)
        return (
            round(float(np.mean(arr)), 3),
            round(float(np.std(arr, ddof=0)), 3),
            round(float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0, 3),
        )

    vdw_m, vdw_sd, vdw_sem = _stats("delta_e_vdw_kcal_mol")
    elec_m, elec_sd, elec_sem = _stats("delta_e_elec_kcal_mol")
    gb_m, gb_sd, gb_sem = _stats("delta_g_gb_kcal_mol")
    sa_m, sa_sd, sa_sem = _stats("delta_g_sa_kcal_mol")
    dsasa_m, _, _ = _stats("delta_sasa_A2")
    tot_m, tot_sd, tot_sem = _stats("delta_g_mmgbsa_kcal_mol")

    # Interaction Entropy (-T*dS_IE, Duan et al. JACS 2016) & pymbar statistical inefficiency
    rt_300 = 0.00198720425864083 * 300.0
    beta = 1.0 / rt_300
    eps_in = max(1.0, float(solute_dielectric))
    e_int_arr = np.array([r["delta_e_vdw_kcal_mol"] + r["delta_e_elec_kcal_mol"] for r in rows], dtype=float)
    extra_scr = max(1.0, 2.0 / eps_in)
    e_int_scr = np.array([r["delta_e_vdw_kcal_mol"] + r["delta_e_elec_kcal_mol"] / extra_scr for r in rows], dtype=float)
    d_gb_arr = np.array([r["delta_g_mmgbsa_kcal_mol"] for r in rows], dtype=float)

    if len(e_int_arr) >= 3:
        de = beta * (e_int_arr - float(np.mean(e_int_arr)))
        de_max = float(np.max(de))
        ie_tds = float(rt_300 * (de_max + math.log(float(np.mean(np.exp(de - de_max))))))
        ie_cum2 = float(np.var(e_int_arr, ddof=1) / (2.0 * rt_300))
        de_s = beta * (e_int_scr - float(np.mean(e_int_scr)))
        de_s_max = float(np.max(de_s))
        ie_scr_tds = float(rt_300 * (de_s_max + math.log(float(np.mean(np.exp(de_s - de_s_max))))))
        e_int_sd = float(np.std(e_int_arr, ddof=1))
    else:
        ie_tds = 0.0
        ie_cum2 = 0.0
        ie_scr_tds = 0.0
        e_int_sd = 0.0

    stat_g = 1.0
    n_eff = float(len(d_gb_arr))
    if len(d_gb_arr) >= 5 and float(np.std(d_gb_arr)) > 1e-8:
        try:
            import pymbar.timeseries as _pm_ts

            stat_g = max(1.0, float(_pm_ts.statistical_inefficiency(d_gb_arr)))
            n_eff = max(1.0, float(len(d_gb_arr)) / stat_g)
        except Exception:
            stat_g = 1.0
            n_eff = float(len(d_gb_arr))
    sem_neff = round(float(np.std(d_gb_arr, ddof=1) / math.sqrt(n_eff)) if len(d_gb_arr) > 1 else 0.0, 3)

    summary = {
        "formal_charge": int(pres_info.formal_charge) if pres_info is not None else int(Chem.GetFormalCharge(rdmol)),
        "charge_method": charge_method,
        "gb_model": "OpenMM implicit/gbn2.xml (GBn2, NoCutoff)",
        "solute_dielectric": solute_dielectric,
        "solvent_dielectric": solvent_dielectric,
        "salt_kappa_nm_inv": salt_kappa_nm_inv,
        "sasa_gamma": sasa_gamma,
        "sasa_beta": sasa_beta,
        "n_mmgbsa_frames": len(rows),
        "split_check_err_kcal_mol": round(split_err_kcal, 5),
        "bonded_check_err_kcal_mol": round(bonded_err_kcal, 5),
        "mmgbsa_vdw_mean": vdw_m,
        "mmgbsa_vdw_sd": vdw_sd,
        "mmgbsa_vdw_sem": vdw_sem,
        "mmgbsa_elec_mean": elec_m,
        "mmgbsa_elec_sd": elec_sd,
        "mmgbsa_elec_sem": elec_sem,
        "mmgbsa_gb_mean": gb_m,
        "mmgbsa_gb_sd": gb_sd,
        "mmgbsa_gb_sem": gb_sem,
        "mmgbsa_sa_mean": sa_m,
        "mmgbsa_sa_sd": sa_sd,
        "mmgbsa_sa_sem": sa_sem,
        "mmgbsa_delta_sasa_A2_mean": dsasa_m,
        "mmgbsa_dg_bind_mean": tot_m,
        "mmgbsa_dg_bind_sd": tot_sd,
        "mmgbsa_dg_bind_sem": tot_sem,
        "mmgbsa_eint_sd_kcal_mol": round(e_int_sd, 3),
        "mmgbsa_ie_minus_tds_kcal_mol": round(ie_tds, 3),
        "mmgbsa_ie_cum2_kcal_mol": round(ie_cum2, 3),
        "mmgbsa_ie_screened_minus_tds_kcal_mol": round(ie_scr_tds, 3),
        "mmgbsa_dg_bind_ie_mean": round(tot_m + ie_tds, 3),
        "mmgbsa_dg_bind_ie_screened_mean": round(tot_m + ie_scr_tds, 3),
        "mmgbsa_stat_ineff_g": round(stat_g, 3),
        "mmgbsa_n_eff": round(n_eff, 2),
        "mmgbsa_dg_bind_sem_neff": sem_neff,
    }
    return summary, rows


def evaluate_mmgbsa_dielectric_sensitivity(
    protein_pdb: Path,
    ligand_sdf: Path,
    dcd_path: Path,
    pocket_res: set[tuple[str | None, int]],
    *,
    dielectrics: tuple[float, ...] = (1.0, 2.0, 4.0),
    max_frames: int = 100,
    start_frac: float = 0.5,
    ph74: bool = True,
) -> list[dict]:
    """Evaluate MM-GBSA across internal solute dielectrics (e.g. eps_in = 1, 2, 4)."""
    results = []
    for eps in dielectrics:
        summ, _ = evaluate_mmgbsa_trajectory(
            protein_pdb,
            ligand_sdf,
            dcd_path,
            pocket_res,
            max_frames=max_frames,
            start_frac=start_frac,
            solute_dielectric=float(eps),
            ph74=ph74,
        )
        results.append(summ)
    return results
