"""WP5 structural MD extensions: bonded tetrahedral Zn2+ placement, DCCM allosteric
communication paths, and pymbar 4.0 MBAR/FES umbrella-sampling PMF analysis.
"""
from __future__ import annotations

import heapq
import math
from pathlib import Path
from typing import Any

import numpy as np

from .mmgbsa import read_dcd_solute_frames

_R_KJ_MOL_K = 8.314462618e-3
_KJ_TO_KCAL = 1.0 / 4.184


def place_tp53_tetrahedral_zn(
    protein_pdb: Path,
    out_pdb: Path,
    *,
    coord_residues: tuple[tuple[int, str], ...] = ((176, "SG"), (179, "ND1"), (238, "SG"), (242, "SG")),
) -> dict[str, Any]:
    """Build TP53 DBD input PDB with protonation states CYM (176/238/242) + HIE (179)
    and a crystallographic-tetrahedral ZN2+ placed at the metal site centroid.
    """
    raw_lines = protein_pdb.read_text(encoding="utf-8", errors="ignore").splitlines()
    target_set = {(int(r), str(a).upper()): (float(i),) for i, (r, a) in enumerate(coord_residues)}
    found_map: dict[tuple[int, str], np.ndarray] = {}
    first_chain: str | None = None
    for line in raw_lines:
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            ch_id = line[21]
            if first_chain is None:
                first_chain = ch_id
            if ch_id not in ("A", first_chain):
                continue
            try:
                rnum = int(line[22:26].strip())
            except ValueError:
                continue
            aname = line[12:16].strip().upper()
            if (rnum, aname) in target_set and (rnum, aname) not in found_map:
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
                found_map[(rnum, aname)] = xyz

    donor_coords = [found_map[(int(r), str(a).upper())] for r, a in coord_residues if (int(r), str(a).upper()) in found_map]
    found_labels = [(int(r), a) for r, a in coord_residues if (int(r), str(a).upper()) in found_map]
    if len(donor_coords) != 4:
        raise ValueError(f"Expected 4 Zn2+ donors in {protein_pdb}, found {found_labels}")

    # Optimal tetrahedral Zn center weighted slightly toward shorter His179-ND1 (~2.02 A vs Cys-SG ~2.32 A)
    pts = np.stack(donor_coords, axis=0)
    zn_xyz = pts.mean(axis=0)
    # 20 Gauss-Newton steps targeting ideal Zn-S=2.32 A, Zn-N=2.02 A
    target_d = np.array([2.32 if aname == "SG" else 2.02 for _, aname in coord_residues], dtype=float)
    for _ in range(30):
        diffs = zn_xyz[None, :] - pts
        dists = np.linalg.norm(diffs, axis=1) + 1e-9
        grad = np.sum(((dists - target_d) / dists)[:, None] * diffs, axis=0)
        zn_xyz -= 0.25 * grad

    lines = []
    cys_set = {176, 238, 242}
    hie_coords: dict[str, np.ndarray] = {}
    has_hie_he2 = False
    for line in raw_lines:
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            try:
                rn_i = int(line[22:26].strip())
            except ValueError:
                rn_i = -1
            if rn_i == 179:
                an_i = line[12:16].strip().upper()
                if an_i in ("CD2", "CE1", "NE2"):
                    hie_coords[an_i] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
                elif an_i == "HE2":
                    has_hie_he2 = True

    atom_serial = 0
    he2_inserted = False
    for line in raw_lines:
        if line.startswith(("ATOM  ", "HETATM")):
            rnum = int(line[22:26].strip())
            rname = line[17:20].strip()
            if rnum in cys_set and rname in ("CYS", "CYX", "CYM"):
                line = line[:17] + "CYM" + line[20:]
            elif rnum == 179 and rname in ("HIS", "HID", "HIE", "HIP"):
                line = line[:17] + "HIE" + line[20:]
            # Strip any pre-existing H on Cys SG or His ND1 if present
            aname = line[12:16].strip()
            if rnum in cys_set and aname in ("HG", "HG1"):
                continue
            if rnum == 179 and aname in ("HD1",):
                continue
            atom_serial += 1
            lines.append(line)
            if rnum == 179 and aname == "NE2" and not has_hie_he2 and not he2_inserted and len(hie_coords) == 3:
                v1 = hie_coords["NE2"] - hie_coords["CD2"]
                v2 = hie_coords["NE2"] - hie_coords["CE1"]
                bis = v1 / (np.linalg.norm(v1) + 1e-9) + v2 / (np.linalg.norm(v2) + 1e-9)
                bis = bis / (np.linalg.norm(bis) + 1e-9)
                he2_xyz = hie_coords["NE2"] + 1.01 * bis
                atom_serial += 1
                lines.append(
                    f"ATOM  {atom_serial:5d}  HE2 HIE A 179    "
                    f"{he2_xyz[0]:8.3f}{he2_xyz[1]:8.3f}{he2_xyz[2]:8.3f}  1.00  0.00           H  "
                )
                he2_inserted = True
        elif line.startswith(("TER",)):
            lines.append(line)

    zn_num = atom_serial + 1
    # Chain M for bound structural metal ion cleanly separated from protein chain A & ligand chain Z
    zn_line = (
        f"HETATM{zn_num:5d} ZN    ZN M 999    "
        f"{zn_xyz[0]:8.3f}{zn_xyz[1]:8.3f}{zn_xyz[2]:8.3f}  1.00  0.00          ZN  "
    )
    lines.append("TER")
    lines.append(zn_line)
    lines.append("END")
    out_pdb.parent.mkdir(parents=True, exist_ok=True)
    out_pdb.write_text("\n".join(lines) + "\n", encoding="utf-8")
    final_d = {f"{r}:{a}": round(float(np.linalg.norm(zn_xyz - p)), 3) for (r, a), p in zip(coord_residues, pts)}
    return {"out_pdb": str(out_pdb), "zn_xyz": [round(float(v), 3) for v in zn_xyz], "donor_distances_A": final_d}


def add_tp53_zn_coordination_restraints(
    system: Any,
    topology: Any,
    *,
    k_bond_kj_nm2: float = 125000.0,
    k_tetra_kj_nm2: float = 20000.0,
) -> dict[str, Any]:
    """Attach bonded tetrahedral Zn2+ coordination constraints (Li/Merz bonded-dummy style)."""
    from openmm import HarmonicBondForce

    zn_idx = None
    donors: dict[tuple[int, str], int] = {}
    target_set = {(176, "SG"), (179, "ND1"), (238, "SG"), (242, "SG")}
    for atom in topology.atoms():
        rname = atom.residue.name.strip().upper()
        if rname == "ZN" and atom.name.strip().upper() == "ZN":
            zn_idx = atom.index
        try:
            rnum = int(atom.residue.id)
        except Exception:
            continue
        aname = atom.name.strip().upper()
        if (rnum, aname) in target_set:
            donors[(rnum, aname)] = atom.index

    if zn_idx is None or len(donors) != 4:
        return {"applied": False, "zn_idx": zn_idx, "n_donors": len(donors)}

    hbf = HarmonicBondForce()
    r0_map = {(176, "SG"): 0.232, (179, "ND1"): 0.203, (238, "SG"): 0.232, (242, "SG"): 0.232}
    for key, idx in donors.items():
        hbf.addBond(zn_idx, idx, r0_map[key], k_bond_kj_nm2)

    # Preserve tetrahedral donor-donor span (around ~0.36-0.38 nm) without locking protein
    donor_list = list(donors.items())
    for i in range(len(donor_list)):
        for j in range(i + 1, len(donor_list)):
            k1, idx1 = donor_list[i]
            k2, idx2 = donor_list[j]
            r1 = r0_map[k1]
            r2 = r0_map[k2]
            # Law of cosines at tetrahedral angle cos(109.47 deg) = -1/3
            r_dd = math.sqrt(r1 * r1 + r2 * r2 + (2.0 / 3.0) * r1 * r2)
            hbf.addBond(idx1, idx2, r_dd, k_tetra_kj_nm2)

    system.addForce(hbf)
    return {"applied": True, "zn_idx": zn_idx, "donors": {f"{k[0]}:{k[1]}": v for k, v in donors.items()}}


def _kabsch_align_traj(ca_frames: np.ndarray) -> np.ndarray:
    """Align `(F, N_ca, 3)` frames iteratively onto mean conformation."""
    ref = ca_frames[0].copy()
    aligned = np.empty_like(ca_frames)
    for _ in range(2):
        r_c = ref.mean(axis=0)
        rc0 = ref - r_c
        for f in range(len(ca_frames)):
            p = ca_frames[f]
            pc = p.mean(axis=0)
            p0 = p - pc
            H = p0.T @ rc0
            U, _, Vt = np.linalg.svd(H)
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
            aligned[f] = p0 @ R.T + r_c
        ref = aligned.mean(axis=0)
    return aligned


def compute_dccm_and_allosteric_paths(
    dcd_path: Path,
    prot_pdb: Path,
    pocket_res: list[int],
    functional_res: list[int],
    *,
    n_lig_atoms: int = 0,
    start_frac: float = 0.25,
    max_frames: int = 250,
    contact_cutoff_A: float = 8.0,
) -> dict[str, Any]:
    """Compute C-alpha DCCM and shortest weighted allosteric communication pathways."""
    from openmm.app import PDBFile

    pf = PDBFile(str(prot_pdb))
    n_prot = pf.topology.getNumAtoms()
    ca_idx = []
    ca_res = []
    for atom in pf.topology.atoms():
        if atom.name == "CA":
            ca_idx.append(atom.index)
            ca_res.append(int(atom.residue.id))
    ca_idx_arr = np.array(ca_idx, dtype=int)
    ca_res_arr = np.array(ca_res, dtype=int)

    coords_nm, _, _ = read_dcd_solute_frames(dcd_path, n_prot + n_lig_atoms, start_frac=start_frac, max_frames=max_frames)
    ca_frames = coords_nm[:, ca_idx_arr, :] * 10.0  # A
    aligned = _kabsch_align_traj(ca_frames)
    mean_pos = aligned.mean(axis=0)
    disp = aligned - mean_pos[None, :, :]  # (F, N, 3)

    # Numerator: sum_xyz <dr_i . dr_j>
    cov = np.einsum("fia,fja->ij", disp, disp) / max(1, len(aligned))
    diag = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    dccm = np.clip(cov / np.outer(diag, diag), -1.0, 1.0)

    # Mean pairwise C-alpha distance for structural contact graph
    mean_dmat = np.linalg.norm(mean_pos[:, None, :] - mean_pos[None, :, :], axis=2)

    res_to_i = {int(r): i for i, r in enumerate(ca_res_arr)}
    pk_idx = [res_to_i[r] for r in pocket_res if r in res_to_i]
    fn_idx = [res_to_i[r] for r in functional_res if r in res_to_i]

    sub_dccm = dccm[np.ix_(pk_idx, fn_idx)] if (pk_idx and fn_idx) else np.zeros((1, 1))
    adj: dict[int, list[tuple[int, float]]] = {int(ca_res_arr[i]): [] for i in range(len(ca_res_arr))}
    n_ca = len(ca_res_arr)
    for i in range(n_ca):
        ri = int(ca_res_arr[i])
        for j in range(i + 1, n_ca):
            rj = int(ca_res_arr[j])
            if abs(ri - rj) <= 1 or mean_dmat[i, j] <= contact_cutoff_A:
                c_abs = max(0.02, float(abs(dccm[i, j])))
                w = float(-math.log(c_abs))
                adj[ri].append((rj, w))
                adj[rj].append((ri, w))

    best_len = float("inf")
    best_path: list[int] = []
    all_costs = []
    fn_targets = [r for r in functional_res if r in res_to_i]
    for rp in [r for r in pocket_res if r in res_to_i]:
        dist: dict[int, float] = {rp: 0.0}
        prev: dict[int, int] = {}
        pq: list[tuple[float, int]] = [(0.0, rp)]
        while pq:
            d_u, u = heapq.heappop(pq)
            if d_u > dist.get(u, float("inf")) + 1e-12:
                continue
            for v, w in adj.get(u, ()):
                nd = d_u + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        for rf in fn_targets:
            if rf in dist:
                cost = float(dist[rf])
                all_costs.append(cost)
                if cost < best_len:
                    best_len = cost
                    path = [rf]
                    cur = rf
                    while cur in prev:
                        cur = prev[cur]
                        path.append(cur)
                    best_path = [int(x) for x in reversed(path)]

    return {
        "n_frames_dccm": int(len(aligned)),
        "mean_pocket_func_dccm": round(float(np.mean(sub_dccm)), 4),
        "mean_abs_pocket_func_dccm": round(float(np.mean(np.abs(sub_dccm))), 4),
        "max_abs_pocket_func_dccm": round(float(np.max(np.abs(sub_dccm))), 4),
        "mean_shortest_allosteric_cost": round(float(np.mean(all_costs)), 4) if all_costs else None,
        "min_shortest_allosteric_cost": round(float(best_len), 4) if math.isfinite(best_len) else None,
        "best_allosteric_path": best_path,
        "global_mean_abs_dccm": round(float(np.mean(np.abs(dccm))), 4),
    }


def compute_mbar_pmf(
    window_centers_nm: np.ndarray,
    force_constants_kj_mol_nm2: np.ndarray,
    window_trajs_nm: list[np.ndarray],
    *,
    temperature_k: float = 300.0,
    n_bins: int = 36,
    radial_jacobian: bool = False,
    subsample: bool = True,
) -> dict[str, Any]:
    """Compute exact 1D Umbrella Sampling PMF via pymbar.FES (MBAR estimator)."""
    import pymbar
    import pymbar.timeseries as pm_ts

    beta = 1.0 / (_R_KJ_MOL_K * float(temperature_k))
    subsampled_x = []
    g_list = []
    n_k_list = []
    for arr in window_trajs_nm:
        a = np.asarray(arr, dtype=float)
        g = 1.0
        if subsample and len(a) >= 15 and float(np.std(a)) > 1e-8:
            try:
                # Chodera (JCTC 2016) automated equilibration detection removes non-stationary burn-in
                # before estimating statistical inefficiency g on the stationary production tail.
                t0_eq, g_eq, _ = pm_ts.detect_equilibration(a)
                t0_eq = min(int(t0_eq), int(len(a) * 0.65))
                a_eq = a[t0_eq:] if (len(a) - t0_eq) >= 12 else a
                g = max(1.0, float(g_eq if (len(a) - t0_eq) >= 12 else pm_ts.statistical_inefficiency(a_eq)))
                idx = pm_ts.subsample_correlated_data(a_eq, g=g)
                a_sub = a_eq[idx] if len(idx) >= 8 else a_eq
            except Exception:
                a_sub = a
        else:
            a_sub = a
        subsampled_x.append(a_sub)
        g_list.append(round(float(g), 2))
        n_k_list.append(int(len(a_sub)))

    N_k = np.array(n_k_list, dtype=int)
    x_all = np.concatenate(subsampled_x)
    K = len(window_centers_nm)
    N_tot = len(x_all)

    # Reduced potential u_kn[k, n] = beta * 0.5 * k_k * (x_n - x0_k)^2
    dx = x_all[None, :] - np.asarray(window_centers_nm, dtype=float)[:, None]
    u_kn = beta * 0.5 * np.asarray(force_constants_kj_mol_nm2, dtype=float)[:, None] * (dx * dx)

    xi0_arr = np.asarray(window_centers_nm, dtype=float)
    lo_dom = float(np.min(xi0_arr)) - 0.015
    hi_dom = float(np.max(xi0_arr)) + 0.015
    x_min = max(float(np.min(x_all)), lo_dom)
    x_max = min(float(np.max(x_all)), hi_dom)
    if x_max <= x_min + 1e-4:
        x_min, x_max = float(np.min(x_all)), float(np.max(x_all))
    n_bins_eff = min(max(int(n_bins), 24), max(12, int(round((x_max - x_min) / 0.015))))
    # Linear uniform bin edges clamped to window-center span prevent sparse tail-outlier bias
    bin_edges = np.linspace(x_min - 1e-6, x_max + 1e-6, n_bins_eff + 1)
    counts, _ = np.histogram(x_all, bins=bin_edges)
    bin_centers_all = bin_edges[:-1] + 0.5 * np.diff(bin_edges)
    med_cnt = float(np.median(counts[counts > 0])) if np.any(counts > 0) else 1.0
    min_req = max(6, int(round(0.12 * med_cnt)))
    pop_mask = counts >= min_req
    if int(np.sum(pop_mask)) < 4:
        pop_mask = counts >= 2
    if int(np.sum(pop_mask)) < 4:
        pop_mask = counts >= 1
    eval_centers_nm = bin_centers_all[pop_mask]
    bin_centers_A = eval_centers_nm * 10.0  # nm -> A center

    fes = pymbar.FES(u_kn, N_k, verbose=False)
    try:
        fes.generate_fes(
            u_n=np.zeros(N_tot, dtype=float),
            x_n=x_all,
            fes_type="histogram",
            histogram_parameters={"bin_edges": bin_edges},
        )
        try:
            res_fes = fes.get_fes(eval_centers_nm, reference_point="from-lowest", uncertainty_method="analytical")
            df_kt = np.asarray(res_fes["df_i"], dtype=float)
        except Exception:
            res_fes = fes.get_fes(eval_centers_nm, reference_point="from-lowest", uncertainty_method=None)
            df_kt = np.full(len(eval_centers_nm), float("nan"), dtype=float)
        f_kt = np.asarray(res_fes["f_i"], dtype=float)
    except Exception:
        bw = max(0.005, float(np.std(x_all)) * 0.15)
        fes.generate_fes(u_n=np.zeros(N_tot, dtype=float), x_n=x_all, fes_type="kde", kde_parameters={"bandwidth": bw})
        res_fes = fes.get_fes(eval_centers_nm, reference_point="from-lowest")
        f_kt = np.asarray(res_fes["f_i"], dtype=float)
        df_kt = np.full(len(eval_centers_nm), float("nan"), dtype=float)

    # IMPORTANT: pymbar.FES returns dimensionless free energies (F / k_B T); convert to kcal/mol via k_B * T
    kbt_kcal = _R_KJ_MOL_K * float(temperature_k) * _KJ_TO_KCAL
    f_kcal = f_kt * kbt_kcal
    df_kcal = df_kt * kbt_kcal
    if radial_jacobian and len(eval_centers_nm):
        r_ref = max(0.1, float(eval_centers_nm[0]))
        jac_kt = 2.0 * np.log(np.maximum(eval_centers_nm, 0.05) / r_ref)
        f_kcal = f_kcal + jac_kt * kbt_kcal
    if np.any(np.isfinite(f_kcal)):
        f_kcal = f_kcal - float(np.nanmin(f_kcal))

    min_adj_ov = None
    try:
        ov = np.asarray(fes.mbar.compute_overlap()["matrix"], dtype=float)
        if K >= 2 and ov.shape == (K, K):
            min_adj_ov = round(float(np.min(np.diag(ov, k=1))), 4)
    except Exception:
        min_adj_ov = None

    # Independent Thermodynamic Integration (Umbrella Integration) cross-check:
    # dF/dxi = -k_i * (<x>_i - xi0_i); integrate along sampled <x>_i to match MBAR bin endpoints cleanly
    xi0_arr = np.asarray(window_centers_nm, dtype=float)
    k_arr = np.asarray(force_constants_kj_mol_nm2, dtype=float)
    means_nm = np.array([float(np.mean(a)) for a in subsampled_x], dtype=float)
    sems_nm = np.array([float(np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0 for a in subsampled_x], dtype=float)
    grad_kj_nm = -k_arr * (means_nm - xi0_arr)
    grad_se_kj_nm = k_arr * sems_nm
    ti_f_kj = np.zeros(K, dtype=float)
    ti_var_kj = np.zeros(K, dtype=float)
    for k_i in range(1, K):
        dx_m = float(means_nm[k_i] - means_nm[k_i - 1])
        ti_f_kj[k_i] = ti_f_kj[k_i - 1] + 0.5 * (grad_kj_nm[k_i - 1] + grad_kj_nm[k_i]) * dx_m
        ti_var_kj[k_i] = ti_var_kj[k_i - 1] + (0.5 * dx_m) ** 2 * (grad_se_kj_nm[k_i - 1] ** 2 + grad_se_kj_nm[k_i] ** 2)
    ti_f_kcal = ti_f_kj * _KJ_TO_KCAL
    ti_se_kcal = np.sqrt(ti_var_kj) * _KJ_TO_KCAL
    if radial_jacobian and len(means_nm):
        r_ref_ti = max(0.1, float(means_nm[0]))
        jac_ti_kt = 2.0 * np.log(np.maximum(means_nm, 0.05) / r_ref_ti)
        ti_f_kcal = ti_f_kcal + jac_ti_kt * kbt_kcal
        ti_f_kcal = ti_f_kcal - float(np.min(ti_f_kcal))

    # Bound minimum across first 40% of coordinate span; dissociated plateau across upper 25%
    span_nm = max(1e-6, float(eval_centers_nm[-1] - eval_centers_nm[0]))
    bound_mask = (eval_centers_nm <= float(eval_centers_nm[0]) + 0.40 * span_nm) & np.isfinite(f_kcal)
    diss_mask = (eval_centers_nm >= float(eval_centers_nm[0]) + 0.75 * span_nm) & np.isfinite(f_kcal)
    if not np.any(bound_mask):
        bound_mask[:max(1, len(f_kcal) // 3)] = True
    if not np.any(diss_mask):
        diss_mask[-max(1, len(f_kcal) // 4):] = True
    bound_valid = f_kcal[bound_mask]
    diss_valid = f_kcal[diss_mask]
    dg_dissoc = float(np.mean(diss_valid) - np.min(bound_valid)) if len(bound_valid) and len(diss_valid) else float("nan")
    diss_errs = df_kcal[diss_mask & np.isfinite(df_kcal)]
    dg_err = float(np.sqrt(np.mean(diss_errs ** 2))) if len(diss_errs) else (
        float(ti_se_kcal[-1]) if np.isfinite(ti_se_kcal[-1]) else float("nan")
    )

    ti_b_mask = means_nm <= float(eval_centers_nm[0]) + 0.40 * span_nm
    ti_d_mask = means_nm >= float(eval_centers_nm[0]) + 0.75 * span_nm
    if not np.any(ti_b_mask):
        ti_b_mask[:max(1, K // 3)] = True
    if not np.any(ti_d_mask):
        ti_d_mask[-max(1, K // 4):] = True
    ti_dg_val = (
        round(float(np.mean(ti_f_kcal[ti_d_mask]) - np.min(ti_f_kcal[ti_b_mask])), 3)
        if K >= 2
        else None
    )
    return {
        "n_windows": int(K),
        "n_samples_uncorrelated": N_k.tolist(),
        "stat_ineff_per_window": g_list,
        "min_adjacent_mbar_overlap": min_adj_ov,
        "bin_centers_A": [round(float(v), 3) for v in bin_centers_A],
        "pmf_kcal_mol": [round(float(v), 4) if np.isfinite(v) else None for v in f_kcal],
        "pmf_sem_kcal_mol": [round(float(v), 4) if np.isfinite(v) else None for v in df_kcal],
        "ti_dg_dissoc_kcal_mol": ti_dg_val,
        "ti_dg_dissoc_sem_kcal_mol": round(float(ti_se_kcal[-1]), 3) if K >= 2 else None,
        "delta_g_dissoc_kcal_mol": round(dg_dissoc, 3) if np.isfinite(dg_dissoc) else None,
        "delta_g_dissoc_sem_kcal_mol": round(dg_err, 3) if np.isfinite(dg_err) else None,
    }
