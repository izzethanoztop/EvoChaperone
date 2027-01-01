"""Per-residue contact/energy decomposition, 2D Boltzmann FEL, and block-averaged MD statistics."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .mmgbsa import _KJ_TO_KCAL, read_dcd_solute_frames, unwrap_solute_frame

_K_COUL_KCAL_A = 138.935456 * _KJ_TO_KCAL * 10.0  # e^2 / (4 pi eps0) in kcal*A/(mol*e^2)
_KB_T_300K = 0.00198720425864083 * 300.0  # kcal/mol (~0.59616)


def compute_cliffs_delta(x: Iterable[float], y: Iterable[float]) -> float:
    """Compute Cliff's delta effect size in [-1, 1] for ``x`` vs ``y``."""
    xa = np.asarray(list(x), dtype=float)
    ya = np.asarray(list(y), dtype=float)
    xa = xa[np.isfinite(xa)]
    ya = ya[np.isfinite(ya)]
    if len(xa) == 0 or len(ya) == 0:
        return 0.0
    diff = xa[:, None] - ya[None, :]
    n_gt = float(np.count_nonzero(diff > 0.0))
    n_lt = float(np.count_nonzero(diff < 0.0))
    return (n_gt - n_lt) / float(len(xa) * len(ya))


def block_means(values: np.ndarray, n_blocks: int = 5) -> np.ndarray:
    """Split a time-ordered 1D series into ``n_blocks`` contiguous blocks and return block means."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0 or n_blocks <= 0:
        return np.array([], dtype=float)
    chunks = np.array_split(arr, min(n_blocks, len(arr)))
    return np.array([float(np.mean(c)) for c in chunks if len(c) > 0], dtype=float)


def compare_block_distributions(
    x_blocks: Iterable[float],
    y_blocks: Iterable[float],
) -> dict[str, float | int]:
    """Run two-sided Mann-Whitney U test and Cliff's delta on independent block averages."""
    xa = np.asarray(list(x_blocks), dtype=float)
    ya = np.asarray(list(y_blocks), dtype=float)
    xa = xa[np.isfinite(xa)]
    ya = ya[np.isfinite(ya)]
    if len(xa) < 2 or len(ya) < 2:
        return {
            "n_x": int(len(xa)),
            "n_y": int(len(ya)),
            "mean_x": float(np.mean(xa)) if len(xa) else float("nan"),
            "sd_x": float(np.std(xa, ddof=1)) if len(xa) > 1 else 0.0,
            "mean_y": float(np.mean(ya)) if len(ya) else float("nan"),
            "sd_y": float(np.std(ya, ddof=1)) if len(ya) > 1 else 0.0,
            "diff_mean": float("nan"),
            "u_stat": float("nan"),
            "p_value": 1.0,
            "cliffs_delta": 0.0,
        }
    try:
        from scipy.stats import mannwhitneyu
        stat = mannwhitneyu(xa, ya, alternative="two-sided")
        u_stat = float(stat.statistic)
        p_value = float(stat.pvalue)
    except ImportError:
        # Tie-corrected normal-approximation two-sided Mann-Whitney U fallback
        combined = np.concatenate([xa, ya])
        order = np.argsort(combined, kind="mergesort")
        ranks = np.empty_like(combined, dtype=float)
        sorted_vals = combined[order]
        i = 0
        n_tot = len(combined)
        tie_sum = 0.0
        while i < n_tot:
            j = i + 1
            while j < n_tot and sorted_vals[j] == sorted_vals[i]:
                j += 1
            t = float(j - i)
            tie_sum += t * t * t - t
            ranks[order[i:j]] = 0.5 * (i + j + 1.0)
            i = j
        nx, ny = float(len(xa)), float(len(ya))
        u1 = float(np.sum(ranks[: len(xa)]) - nx * (nx + 1.0) / 2.0)
        u_stat = u1
        mu = 0.5 * nx * ny
        denom = n_tot * (n_tot - 1.0)
        sigma2 = (nx * ny / 12.0) * max(0.0, (n_tot + 1.0) - (tie_sum / denom if denom > 0 else 0.0))
        if sigma2 <= 0.0:
            p_value = 1.0
        else:
            z = max(0.0, abs(u1 - mu) - 0.5) / math.sqrt(sigma2)
            p_value = float(math.erfc(z / math.sqrt(2.0)))
    return {
        "n_x": int(len(xa)),
        "n_y": int(len(ya)),
        "mean_x": float(np.mean(xa)),
        "sd_x": float(np.std(xa, ddof=1)),
        "mean_y": float(np.mean(ya)),
        "sd_y": float(np.std(ya, ddof=1)),
        "diff_mean": float(np.mean(xa) - np.mean(ya)),
        "u_stat": u_stat,
        "p_value": p_value,
        "cliffs_delta": float(compute_cliffs_delta(xa, ya)),
    }


def compute_2d_fel(
    x: np.ndarray,
    y: np.ndarray,
    *,
    bins: int = 30,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    temperature_k: float = 300.0,
) -> dict[str, Any]:
    """Compute 2D Boltzmann free-energy landscape F(x, y) = -k_B T ln(P / P_max) in kcal/mol."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa, ya = xa[mask], ya[mask]
    if len(xa) == 0:
        return {"x_edges": [], "y_edges": [], "free_energy_kcal_mol": [], "min_xy": [0.0, 0.0], "n_samples": 0}

    xr = x_range if x_range is not None else (float(xa.min()), float(xa.max()) + 1e-6)
    yr = y_range if y_range is not None else (float(ya.min()), float(ya.max()) + 1e-6)
    hist, xe, ye = np.histogram2d(xa, ya, bins=bins, range=[xr, yr])
    pmax = float(hist.max()) if hist.max() > 0 else 1.0
    kbt = 0.00198720425864083 * float(temperature_k)
    with np.errstate(divide="ignore", invalid="ignore"):
        fe = np.where(hist > 0.0, -kbt * np.log(hist / pmax), np.nan)
    ix, iy = np.unravel_index(int(np.argmax(hist)), hist.shape)
    min_x = 0.5 * float(xe[ix] + xe[ix + 1])
    min_y = 0.5 * float(ye[iy] + ye[iy + 1])
    fe_list = [[None if not np.isfinite(v) else round(float(v), 4) for v in row] for row in fe.T]
    return {
        "n_samples": int(len(xa)),
        "x_edges": [round(float(v), 4) for v in xe],
        "y_edges": [round(float(v), 4) for v in ye],
        "min_xy": [round(min_x, 4), round(min_y, 4)],
        "max_occupied_fe_kcal_mol": round(float(np.nanmax(fe)), 4) if np.any(np.isfinite(fe)) else 0.0,
        "free_energy_kcal_mol": fe_list,
    }


def compute_pair_lj_coulomb_kcal(
    prot_xyz_A: np.ndarray,
    prot_q: np.ndarray,
    prot_sig_A: np.ndarray,
    prot_eps_kcal: np.ndarray,
    lig_xyz_A: np.ndarray,
    lig_q: np.ndarray,
    lig_sig_A: np.ndarray,
    lig_eps_kcal: np.ndarray,
) -> tuple[float, float]:
    """Exact pairwise Lorentz-Berthelot LJ + unscreened Coulomb energy in kcal/mol."""
    diff = prot_xyz_A[:, None, :] - lig_xyz_A[None, :, :]
    r2 = np.einsum("ijk,ijk->ij", diff, diff)
    r2 = np.maximum(r2, 0.25)  # floor at 0.5 A against division by zero
    r = np.sqrt(r2)

    q_prod = prot_q[:, None] * lig_q[None, :]
    e_elec = float(_K_COUL_KCAL_A * np.sum(q_prod / r))

    eps_ij = np.sqrt(np.maximum(0.0, prot_eps_kcal[:, None] * lig_eps_kcal[None, :]))
    sig_ij = 0.5 * (prot_sig_A[:, None] + lig_sig_A[None, :])
    sr2 = np.where(eps_ij > 0.0, (sig_ij * sig_ij) / r2, 0.0)
    sr6 = sr2 * sr2 * sr2
    e_vdw = float(np.sum(4.0 * eps_ij * (sr6 * sr6 - sr6)))
    return e_vdw, e_elec


def kabsch_align(P: np.ndarray, Q: np.ndarray, align_idx: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """Kabsch superimpose ``P`` onto ``Q`` using ``align_idx`` and return RMSD(align_idx) + rotated ``P``."""
    Pa = P[align_idx] if align_idx is not None else P
    Qa = Q[align_idx] if align_idx is not None else Q
    cP = Pa.mean(axis=0)
    cQ = Qa.mean(axis=0)
    H = (Pa - cP).T @ (Qa - cQ)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_rot = (P - cP) @ R.T + cQ
    diff = (P_rot[align_idx] - Qa) if align_idx is not None else (P_rot - Q)
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))), P_rot


def evaluate_trajectory_footprint(
    protein_pdb: Path,
    ligand_sdf: Path | None,
    dcd_path: Path,
    pocket_res: set[tuple[str | None, int]],
    *,
    max_frames: int = 100,
    start_frac: float = 0.5,
    contact_cutoff_A: float = 4.5,
    ph74: bool = True,
) -> dict[str, Any]:
    """Extract per-residue energetic/contact footprint and CA/pocket collective variables from DCD."""
    from openmm import NonbondedForce, unit
    from openmm.app import Modeller, NoCutoff as AppNoCutoff, PDBFile
    from openmmforcefields.generators import SystemGenerator
    from .mmgbsa import rebuild_nonstandard_prot_bonds

    prot = PDBFile(str(protein_pdb))
    has_zn = rebuild_nonstandard_prot_bonds(prot.topology, prot.positions)
    n_prot = prot.topology.getNumAtoms()

    residues_meta: list[dict[str, Any]] = []
    chain_groups_all: list[np.ndarray] = []
    ca_indices: list[int] = []
    ca_pocket_pos: list[int] = []
    prot_heavy_idx: list[int] = []
    pocket_heavy_idx: list[int] = []

    res_heavy_local: list[np.ndarray] = []
    res_all_idx: list[np.ndarray] = []
    res_donors: list[list[tuple[int, int]]] = []
    res_acceptors: list[np.ndarray] = []

    bonded_nbrs: dict[int, list[int]] = {}
    for b in prot.topology.bonds():
        i0, i1 = b[0].index, b[1].index
        bonded_nbrs.setdefault(i0, []).append(i1)
        bonded_nbrs.setdefault(i1, []).append(i0)

    for ch in prot.topology.chains():
        ch_atoms: list[int] = []
        for res in ch.residues():
            r_num = int(res.id)
            in_pocket = (ch.id, r_num) in pocket_res or (None, r_num) in pocket_res
            a_all = [a.index for a in res.atoms()]
            a_heavy = [
                a.index for a in res.atoms()
                if a.element is not None and a.element.symbol != "H"
            ]
            ch_atoms.extend(a_all)
            prot_heavy_idx.extend(a_heavy)
            if in_pocket:
                pocket_heavy_idx.extend(a_heavy)
            for a in res.atoms():
                if a.name == "CA":
                    if in_pocket:
                        ca_pocket_pos.append(len(ca_indices))
                    ca_indices.append(a.index)
            donors_r: list[tuple[int, int]] = []
            acceptors_r: list[int] = []
            for a in res.atoms():
                if a.element is None:
                    continue
                sym = a.element.symbol
                if sym in ("N", "O", "S"):
                    acceptors_r.append(a.index)
                    for nb in bonded_nbrs.get(a.index, []):
                        nb_atom = list(prot.topology.atoms())[nb]
                        if nb_atom.element is not None and nb_atom.element.symbol == "H":
                            donors_r.append((a.index, nb))
            residues_meta.append({
                "chain": ch.id,
                "resseq": r_num,
                "resname": res.name.upper(),
                "in_canonical_pocket": bool(in_pocket),
            })
            res_all_idx.append(np.array(a_all, dtype=int))
            res_heavy_local.append(np.array(a_heavy, dtype=int))
            res_donors.append(donors_r)
            res_acceptors.append(np.array(acceptors_r, dtype=int))
        if ch_atoms:
            chain_groups_all.append(np.array(ch_atoms, dtype=int))

    ca_idx_arr = np.array(ca_indices, dtype=int)
    ca_pocket_mask = np.zeros(len(ca_idx_arr), dtype=bool)
    if ca_pocket_pos:
        ca_pocket_mask[ca_pocket_pos] = True
    else:
        ca_pocket_mask[:] = True

    lig_donors: list[tuple[int, int]] = []
    lig_acceptors = np.array([], dtype=int)
    lig_heavy_idx = np.array([], dtype=int)
    lig_all_idx = np.array([], dtype=int)
    off_mol = None

    if ligand_sdf is not None:
        from openff.toolkit import Molecule
        from rdkit import Chem
        from .protonation import protonate_mol_ph74

        rdmol = Chem.SDMolSupplier(str(ligand_sdf), removeHs=False)[0]
        if rdmol is None:
            raise RuntimeError(f"Failed to load SDF: {ligand_sdf}")
        if ph74:
            rdmol, _ = protonate_mol_ph74(rdmol, preserve_coords=True)
        else:
            rdmol = Chem.AddHs(rdmol, addCoords=True)
        off_mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)
        try:
            from openff.toolkit.utils.toolkits import AmberToolsToolkitWrapper
            if AmberToolsToolkitWrapper.is_available():
                off_mol.assign_partial_charges(partial_charge_method="am1bcc")
            else:
                raise RuntimeError("No AmberTools")
        except Exception:
            try:
                from openff.nagl_models import list_available_nagl_models
                models = sorted(str(p) for p in list_available_nagl_models())
                pref = [m for m in models if "am1bcc-1.0.0" in m] or models
                off_mol.assign_partial_charges(partial_charge_method=Path(pref[-1]).name)
            except Exception:
                off_mol.assign_partial_charges(partial_charge_method="mmff94")

        lig_top = off_mol.to_topology().to_openmm()
        for res in lig_top.residues():
            res.name = "LIG"
        for ch in lig_top.chains():
            ch.id = "Z"
        prot.topology.setPeriodicBoxVectors(None)
        lig_top.setPeriodicBoxVectors(None)
        mod = Modeller(prot.topology, prot.positions)
        mod.add(lig_top, off_mol.conformers[0].to_openmm())
        mod.topology.setPeriodicBoxVectors(None)
        n_lig = lig_top.getNumAtoms()
        n_solute = n_prot + n_lig
        lig_all_idx = np.arange(n_prot, n_solute, dtype=int)

        sg = SystemGenerator(
            forcefields=["amber/ff14SB.xml"] + (["amber/tip3p_HFE_multivalent.xml"] if has_zn else []),
            small_molecule_forcefield="openff-2.1.0",
            molecules=[off_mol],
            nonperiodic_forcefield_kwargs={"nonbondedMethod": AppNoCutoff},
        )
        system = sg.create_system(mod.topology)
        nb = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
        atom_q = np.zeros(n_solute, dtype=float)
        atom_sig_A = np.zeros(n_solute, dtype=float)
        atom_eps_kcal = np.zeros(n_solute, dtype=float)
        for ia in range(n_solute):
            q, s, e = nb.getParticleParameters(ia)
            atom_q[ia] = float(q.value_in_unit(unit.elementary_charge))
            atom_sig_A[ia] = float(s.value_in_unit(unit.nanometer) * 10.0)
            atom_eps_kcal[ia] = float(e.value_in_unit(unit.kilojoules_per_mole) * _KJ_TO_KCAL)

        lig_heavy_list = [
            n_prot + a.index for a in lig_top.atoms()
            if a.element is not None and a.element.symbol != "H"
        ]
        lig_heavy_idx = np.array(lig_heavy_list, dtype=int)
        lig_acc_list: list[int] = []
        lig_nbrs: dict[int, list[int]] = {}
        for b in lig_top.bonds():
            i0, i1 = n_prot + b[0].index, n_prot + b[1].index
            lig_nbrs.setdefault(i0, []).append(i1)
            lig_nbrs.setdefault(i1, []).append(i0)
        lig_atoms = list(lig_top.atoms())
        for a in lig_atoms:
            gidx = n_prot + a.index
            if a.element is not None and a.element.symbol in ("N", "O", "F", "S"):
                lig_acc_list.append(gidx)
                for nb_i in lig_nbrs.get(gidx, []):
                    nb_a = lig_atoms[nb_i - n_prot]
                    if nb_a.element is not None and nb_a.element.symbol == "H":
                        lig_donors.append((gidx, nb_i))
        lig_acceptors = np.array(lig_acc_list, dtype=int)
    else:
        n_solute = n_prot
        atom_q = np.zeros(n_solute, dtype=float)
        atom_sig_A = np.zeros(n_solute, dtype=float)
        atom_eps_kcal = np.zeros(n_solute, dtype=float)

    # Read equilibrated trajectory frames and initial minimized protein reference
    coords_nm, boxes_nm, frame_indices = read_dcd_solute_frames(
        dcd_path, n_solute, start_frac=start_frac, max_frames=max_frames
    )
    ref_ca_A = np.array(
        [prot.positions[i].value_in_unit(unit.nanometer) * 10.0 for i in ca_idx_arr],
        dtype=float,
    )

    pocket_heavy_arr = np.array(pocket_heavy_idx, dtype=int)
    prot_heavy_arr = np.array(prot_heavy_idx, dtype=int)

    n_f = len(frame_indices)
    n_res = len(residues_meta)
    vdw_mat = np.zeros((n_f, n_res), dtype=float)
    elec_mat = np.zeros((n_f, n_res), dtype=float)
    contact_mat = np.zeros((n_f, n_res), dtype=bool)
    hbond_mat = np.zeros((n_f, n_res), dtype=bool)

    ca_aligned_frames = np.zeros((n_f, len(ca_idx_arr), 3), dtype=float)
    pocket_rmsd_A = np.zeros(n_f, dtype=float)
    pocket_rg_A = np.zeros(n_f, dtype=float)

    def _has_hbond_between(
        pos_A: np.ndarray,
        d_pairs: list[tuple[int, int]],
        acc_idx: np.ndarray,
    ) -> bool:
        if not d_pairs or not len(acc_idx):
            return False
        acc_xyz = pos_A[acc_idx]
        for di, hi in d_pairs:
            dp = pos_A[di]
            hp = pos_A[hi]
            da = acc_xyz - dp
            dist = np.linalg.norm(da, axis=1)
            cand = np.where((dist <= 3.5) & (dist > 0.5))[0]
            if not len(cand):
                continue
            hd = dp - hp
            hdn = float(np.linalg.norm(hd))
            if hdn < 1e-6:
                continue
            for c_i in cand:
                ha = acc_xyz[c_i] - hp
                han = float(np.linalg.norm(ha))
                if han < 1e-6:
                    continue
                if float(np.dot(hd, ha) / (hdn * han)) <= -0.5:
                    return True
        return False

    for fi in range(n_f):
        unwrapped_nm = unwrap_solute_frame(
            coords_nm[fi],
            boxes_nm[fi],
            chain_groups_all,
            lig_all_idx,
            pocket_heavy_arr,
            prot_heavy_arr,
        )
        pos_A = unwrapped_nm * 10.0
        ca_A = pos_A[ca_idx_arr]
        _, ca_rot = kabsch_align(ca_A, ref_ca_A)
        ca_aligned_frames[fi] = ca_rot
        pk_ca = ca_rot[ca_pocket_mask]
        pk_ref = ref_ca_A[ca_pocket_mask]
        pocket_rmsd_A[fi] = float(np.sqrt(np.mean(np.sum((pk_ca - pk_ref) ** 2, axis=1))))
        pk_com = pk_ca.mean(axis=0)
        pocket_rg_A[fi] = float(np.sqrt(np.mean(np.sum((pk_ca - pk_com) ** 2, axis=1))))

        if ligand_sdf is not None and len(lig_all_idx):
            lig_xyz = pos_A[lig_all_idx]
            lig_h_xyz = pos_A[lig_heavy_idx]
            lq = atom_q[lig_all_idx]
            lsig = atom_sig_A[lig_all_idx]
            leps = atom_eps_kcal[lig_all_idx]

            # Vectorized all-atom protein-ligand LJ & Coulomb once per frame, then aggregate by residue
            prot_all_xyz = pos_A[:n_prot]
            diff = prot_all_xyz[:, None, :] - lig_xyz[None, :, :]
            r2 = np.maximum(np.einsum("ijk,ijk->ij", diff, diff), 0.25)
            r = np.sqrt(r2)
            elec_atom = np.sum((_K_COUL_KCAL_A * (atom_q[:n_prot, None] * lq[None, :])) / r, axis=1)
            eps_ij = np.sqrt(np.maximum(0.0, atom_eps_kcal[:n_prot, None] * leps[None, :]))
            sig_ij = 0.5 * (atom_sig_A[:n_prot, None] + lsig[None, :])
            sr2 = np.where(eps_ij > 0.0, (sig_ij * sig_ij) / r2, 0.0)
            sr6 = sr2 * sr2 * sr2
            vdw_atom = np.sum(4.0 * eps_ij * (sr6 * sr6 - sr6), axis=1)

            for ri in range(n_res):
                ra = res_all_idx[ri]
                rh = res_heavy_local[ri]
                vdw_mat[fi, ri] = float(np.sum(vdw_atom[ra]))
                elec_mat[fi, ri] = float(np.sum(elec_atom[ra]))
                if len(rh) and len(lig_h_xyz):
                    dmin = float(
                        np.sqrt(
                            np.sum((pos_A[rh][:, None, :] - lig_h_xyz[None, :, :]) ** 2, axis=2)
                        ).min()
                    )
                    contact_mat[fi, ri] = dmin <= contact_cutoff_A
                if contact_mat[fi, ri]:
                    hb1 = _has_hbond_between(pos_A, res_donors[ri], lig_acceptors)
                    hb2 = False if hb1 else _has_hbond_between(pos_A, lig_donors, res_acceptors[ri])
                    hbond_mat[fi, ri] = hb1 or hb2

    residue_rows: list[dict[str, Any]] = []
    if ligand_sdf is not None:
        for ri, meta in enumerate(residues_meta):
            c_pct = 100.0 * float(np.mean(contact_mat[:, ri]))
            if not meta["in_canonical_pocket"] and c_pct < 2.0 and abs(float(np.mean(vdw_mat[:, ri] + elec_mat[:, ri]))) < 0.25:
                continue
            vdw_m = float(np.mean(vdw_mat[:, ri]))
            elec_m = float(np.mean(elec_mat[:, ri]))
            tot = vdw_mat[:, ri] + elec_mat[:, ri]
            residue_rows.append({
                **meta,
                "contact_pct": round(c_pct, 2),
                "hbond_pct": round(100.0 * float(np.mean(hbond_mat[:, ri])), 2),
                "vdw_mean_kcal_mol": round(vdw_m, 4),
                "vdw_sd_kcal_mol": round(float(np.std(vdw_mat[:, ri], ddof=1)) if n_f > 1 else 0.0, 4),
                "elec_mean_kcal_mol": round(elec_m, 4),
                "elec_sd_kcal_mol": round(float(np.std(elec_mat[:, ri], ddof=1)) if n_f > 1 else 0.0, 4),
                "total_int_kcal_mol": round(float(np.mean(tot)), 4),
                "total_int_sd_kcal_mol": round(float(np.std(tot, ddof=1)) if n_f > 1 else 0.0, 4),
            })

    total_sum_e = float(np.mean(np.sum(vdw_mat + elec_mat, axis=1))) if ligand_sdf is not None else 0.0
    return {
        "n_frames": int(n_f),
        "total_prot_lig_eint_kcal_mol": round(total_sum_e, 4),
        "ca_aligned_frames_A": ca_aligned_frames,
        "pocket_rmsd_A": pocket_rmsd_A,
        "pocket_rg_A": pocket_rg_A,
        "residue_rows": residue_rows,
    }
