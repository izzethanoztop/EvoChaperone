"""WP3.2 (v3.6): Native CUDA Mixed-Precision Extension of Unified 1D Cylindrical-Funnel TTR PMFs.

Continues slow inner-channel umbrella windows (xi <= 14.5 A or n_uncorr < 35) directly from their
persisted v3.5 end coordinates (`last_pos_nm`, `last_box_nm`) under the EXACT SAME 1D axial +Z
flat-bottom cylindrical funnel (r_cyl <= 4.0 A, k_cyl = 2500 kJ mol^-1 nm^-2, A/C Ser117+Leu110 CA COM)
using OpenMM native CUDA mixed precision (~16 ns/hr on RTX 4050).

Target convergence gates (all 4 verified programmatically per arm):
  1. O_full >= 0.08 and O_sub >= 0.05
  2. |MBAR - TI| < 8%
  3. |1st-half - 2nd-half block dG| < 1.2 kcal/mol
  4. |Delta PMF_tail (last 3 A bulk plateau)| < 0.8 kcal/mol

Outputs:
  - $EVOCHAP_ROOT/work/v3_6/pmf_unified_1d/<arm>_ext_ckpt/
  - results/pmf_ttr_unbind_v3_6.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

if os.name == "nt":
    _nv_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if _nv_root.exists():
        _nv_bins = [str(d) for pat in ("*/bin", "*/lib") for d in sorted(_nv_root.glob(pat))]
        for _d in _nv_bins:
            try:
                os.add_dll_directory(_d)
            except OSError:
                pass
        if _nv_bins:
            os.environ["PATH"] = os.pathsep.join(_nv_bins) + os.pathsep + os.environ.get("PATH", "")

import numpy as np  # noqa: E402
import pymbar  # noqa: E402
from openff.toolkit import Molecule  # noqa: E402
from openmm import (  # noqa: E402
    Context,
    CustomCentroidBondForce,
    CustomExternalForce,
    LangevinMiddleIntegrator,
    MonteCarloBarostat,
    NonbondedForce,
    Platform,
    Vec3,
    unit,
)
from openmm.app import Modeller, PDBFile  # noqa: E402
from openmmforcefields.generators import SystemGenerator  # noqa: E402
from pymbar import timeseries as pm_ts  # noqa: E402
from rdkit import Chem  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT), str(_REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evochaperone.config import RESULTS_DIR, WORK_DIR  # noqa: E402
from evochaperone.md.pmf import compute_mbar_pmf  # noqa: E402
from evochaperone.md.protonation import protonate_mol_ph74  # noqa: E402
from md_v2_worker import _build_v2_system  # noqa: E402
from md_worker_ligprep import _assign_charges  # noqa: E402
from scripts.run_pmf_unified_1d_v3_5 import (  # noqa: E402
    V3_5_PMF_DIR,
    _compute_block_and_tail_convergence,
    _compute_real_timeseries_diagnostics,
    wait_for_gpu_idle,
)
from scripts.run_tafamidis_pmf_v3_3 import (  # noqa: E402
    add_cl_sigma_hole_virtual_sites,
    prep_ttr_v30m_3tct,
)

V3_6_PMF_DIR = WORK_DIR / "v3_6" / "pmf_unified_1d"
V3_6_PMF_DIR.mkdir(parents=True, exist_ok=True)


def _select_cuda_or_opencl() -> tuple[Platform, dict[str, str], str]:
    try:
        plat = Platform.getPlatformByName("CUDA")
        return plat, {"Precision": "mixed", "DeviceIndex": "0"}, "CUDA mixed"
    except Exception:
        plat = Platform.getPlatformByName("OpenCL")
        return plat, {"Precision": "single", "OpenCLPlatformIndex": "0", "OpenCLDeviceIndex": "0"}, "OpenCL single"


def extend_arm_1d_v36(
    arm_name: str,
    protein_pdb: Path,
    lig_sdf: Path,
    *,
    sigma_hole: bool = False,
    inner_z_cutoff_A: float = 14.5,
    extra_prod_ns: float = 2.60,
    drop_initial_ns: float = 0.45,
    sample_ps: float = 0.50,
    r_cyl_nm: float = 0.40,
    k_cyl_kj_mol_nm2: float = 2500.0,
    seed: int = 20263600,
) -> dict[str, Any]:
    v35_ckpt = V3_5_PMF_DIR / f"{arm_name}_ckpt"
    v35_json = V3_5_PMF_DIR / f"{arm_name}_pmf.json"
    v36_ckpt = V3_6_PMF_DIR / f"{arm_name}_ext_ckpt"
    v36_ckpt.mkdir(parents=True, exist_ok=True)
    v36_json = V3_6_PMF_DIR / f"{arm_name}_pmf_v36.json"

    if v36_json.exists():
        prev = json.loads(v36_json.read_text(encoding="utf-8"))
        if prev.get("all_four_gates_passed"):
            print(f"[PMF-v3.6 SKIP PASS] {arm_name}: dG={prev['dg_mbar_subsampled_kcal_mol']:+.2f} kcal/mol", flush=True)
            return prev

    # Load all existing v3.5 window files (win_XX.npz + bridge_XX.npz + tail_XX.npz)
    v35_wfiles = sorted(
        p for p in v35_ckpt.glob("*.npz")
        if p.name != "smd_seeds.npz"
    )
    if not v35_wfiles:
        raise FileNotFoundError(f"No v3.5 checkpoint windows found in {v35_ckpt}")

    v35_meta = json.loads(v35_json.read_text(encoding="utf-8")) if v35_json.exists() else {}

    # Build exact identical rotated + solvated system so last_pos_nm & last_box_nm continue seamlessly
    prot = PDBFile(str(protein_pdb))
    pos_nm0 = np.array([p.value_in_unit(unit.nanometer) for p in prot.positions], dtype=float)
    p_in_pts, p_out_pts = [], []
    for ch in prot.topology.chains():
        if ch.id not in ("A", "C"):
            continue
        for r in ch.residues():
            rn = int(r.id)
            for a in r.atoms():
                if a.name == "CA":
                    if rn in (110, 117):
                        p_in_pts.append(pos_nm0[a.index])
                    elif rn in (15, 17):
                        p_out_pts.append(pos_nm0[a.index])
    u = np.mean(p_out_pts, axis=0) - np.mean(p_in_pts, axis=0)
    u_hat = u / float(np.linalg.norm(u))
    z_hat = np.array([0.0, 0.0, 1.0])
    v = np.cross(u_hat, z_hat)
    s = float(np.linalg.norm(v))
    c_dot = float(np.dot(u_hat, z_hat))
    if s > 1e-8:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_z = np.eye(3) + vx + (vx @ vx) * ((1.0 - c_dot) / (s * s))
    else:
        R_z = np.eye(3) if c_dot > 0 else np.diag([1.0, -1.0, -1.0])

    center_p = np.mean(pos_nm0, axis=0)
    modeller = Modeller(
        prot.topology,
        [Vec3(*((p - center_p) @ R_z.T)) for p in pos_nm0] * unit.nanometer,
    )
    rdmol = Chem.SDMolSupplier(str(lig_sdf), removeHs=False)[0]
    rdmol, _ = protonate_mol_ph74(rdmol, preserve_coords=True)
    mol = Molecule.from_rdkit(rdmol, allow_undefined_stereo=True)
    charge_method = _assign_charges(mol)
    off_mols = [mol]
    lpos_nm = mol.conformers[0].to_openmm().value_in_unit(unit.nanometer)
    lpos_rot = [Vec3(*((np.asarray(p) - center_p) @ R_z.T)) for p in lpos_nm] * unit.nanometer
    ltop = mol.to_topology().to_openmm()
    for res in ltop.residues():
        res.name = "LIG"
    for ch in ltop.chains():
        ch.id = "Z"
    modeller.add(ltop, lpos_rot)

    all_p = np.array([p.value_in_unit(unit.nanometer) for p in modeller.positions])
    span = all_p.max(axis=0) - all_p.min(axis=0)
    sg = SystemGenerator(
        forcefields=["amber/ff14SB.xml", "amber/tip3p_standard.xml"],
        small_molecule_forcefield="openff-2.1.0",
        molecules=off_mols,
    )
    modeller.addSolvent(
        sg.forcefield,
        model="tip3p",
        boxSize=Vec3(span[0] + 1.15, span[1] + 1.15, span[2] + 3.45) * unit.nanometer,
        ionicStrength=0.15 * unit.molar,
    )

    anchor_ca = [
        a.index for ch in modeller.topology.chains() if ch.id in ("A", "C")
        for r in ch.residues() if int(r.id) in (110, 117)
        for a in r.atoms() if a.name == "CA"
    ]
    lig_heavy = [
        a.index for r in modeller.topology.residues() if r.name == "LIG"
        for a in r.atoms() if a.element is not None and a.element.symbol != "H"
    ]
    distal_ca = [
        a.index for ch in modeller.topology.chains() if ch.id in ("A", "B", "C", "D")
        for r in ch.residues() if int(r.id) in (35, 70, 88)
        for a in r.atoms() if a.name == "CA"
    ]

    sys_p, _ = _build_v2_system(modeller, off_mols, 3.0, False)
    anc_m = np.array([sys_p.getParticleMass(i).value_in_unit(unit.amu) for i in anchor_ca], dtype=float)
    anc_w = anc_m / anc_m.sum()
    lig_m = np.array([sys_p.getParticleMass(i).value_in_unit(unit.amu) for i in lig_heavy], dtype=float)
    lig_w = lig_m / lig_m.sum()
    pos_init_arr = np.array([p.value_in_unit(unit.nanometer) for p in modeller.positions])

    for f in sys_p.getForces():
        if isinstance(f, NonbondedForce):
            f.setCutoffDistance(0.90 * unit.nanometer)

    ep_info = {"n_cl_sigma_holes": 0}
    if sigma_hole:
        _, ep_info = add_cl_sigma_hole_virtual_sites(
            sys_p, modeller.topology, modeller.positions, r_cl_ep_A=1.55, q_ep_e=0.065
        )

    sys_p.addForce(MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin, 25))
    ext_anchor = CustomExternalForce("0.5*50.0*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for pnm in ("x0", "y0", "z0"):
        ext_anchor.addPerParticleParameter(pnm)
    for ai in distal_ca:
        ext_anchor.addParticle(ai, pos_init_arr[ai].tolist())
    sys_p.addForce(ext_anchor)

    cf_cyl = CustomCentroidBondForce(
        2,
        "0.5*k_cyl*step(rxy - r_cyl)*(rxy - r_cyl)^2; rxy=sqrt((x2-x1)^2 + (y2-y1)^2 + 1e-12)",
    )
    cf_cyl.addGlobalParameter("k_cyl", k_cyl_kj_mol_nm2)
    cf_cyl.addGlobalParameter("r_cyl", r_cyl_nm)
    cf_cyl.addGroup(anchor_ca)
    cf_cyl.addGroup(lig_heavy)
    cf_cyl.addBond([0, 1])
    cf_cyl.setUsesPeriodicBoundaryConditions(False)
    sys_p.addForce(cf_cyl)

    cf_z = CustomCentroidBondForce(2, "0.5*k_z*((z2 - z1) - z0_t)^2")
    cf_z.addGlobalParameter("k_z", 1800.0)
    cf_z.addGlobalParameter("z0_t", 1.0)
    cf_z.addGroup(anchor_ca)
    cf_z.addGroup(lig_heavy)
    cf_z.addBond([0, 1])
    cf_z.setUsesPeriodicBoundaryConditions(False)
    sys_p.addForce(cf_z)

    plat, props, plat_label = _select_cuda_or_opencl()
    integ = LangevinMiddleIntegrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 0.004 * unit.picoseconds)
    integ.setRandomNumberSeed(seed)
    ctx = Context(sys_p, integ, plat, props)

    def _measure_z_rxy(st_cur) -> tuple[float, float]:
        cw = st_cur.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        anc = (cw[anchor_ca] * anc_w[:, None]).sum(0)
        lig_c = (cw[lig_heavy] * lig_w[:, None]).sum(0)
        dv = lig_c - anc
        return float(dv[2]), float(math.hypot(float(dv[0]), float(dv[1])))

    samp_stride = max(25, int(round((sample_ps * 1000.0) / 4.0)))
    extra_steps = int(round((extra_prod_ns * 1000.0) / 0.004))
    n_ext_blocks = max(1, extra_steps // samp_stride)
    drop_n = int(round(drop_initial_ns * 1000.0 / sample_ps))

    t0 = time.time()
    win_centers, win_ks, trajs_nm, rxy_means, win_prod_ns = [], [], [], [], []
    n_extended = 0
    total_extra_ns = 0.0

    print(f"\n[PMF-v3.6 {arm_name}] Platform={plat_label} | {len(v35_wfiles)} windows | extending xi<={inner_z_cutoff_A:.1f} A (+{extra_prod_ns:.2f} ns)", flush=True)

    for wi, wf in enumerate(v35_wfiles):
        wd = np.load(wf)
        z_t = float(wd["z_t_nm"])
        k_u = float(wd["k_umb"])
        arr_prev = np.asarray(wd["z_nm"], dtype=float)
        rmean_prev = float(wd["rxy_mean_A"])

        # Decide whether this window needs slow-channel extension (matching exact detect_equilibration diagnostic!)
        try:
            if len(arr_prev) >= 20:
                _t0_p, _g_p, _neff_p = pm_ts.detect_equilibration(arr_prev)
                n_uncorr_prev = len(pm_ts.subsample_correlated_data(arr_prev[_t0_p:], g=_g_p))
            else:
                n_uncorr_prev = 0
        except Exception:
            n_uncorr_prev = 0
        need_ext = (z_t * 10.0 <= inner_z_cutoff_A) or (n_uncorr_prev < 45)

        ext_file = v36_ckpt / f"{wf.stem}_ext.npz"
        if need_ext:
            n_extended += 1
            if ext_file.exists():
                ed = np.load(ext_file)
                arr_ext = np.asarray(ed["z_nm_ext"], dtype=float)
                rmean_ext = float(ed["rxy_mean_A_ext"])
            else:
                tw = time.time()
                lp = np.asarray(wd["last_pos_nm"], dtype=np.float64)
                lb = np.asarray(wd["last_box_nm"], dtype=np.float64)
                if lp.shape[0] != sys_p.getNumParticles():
                    raise RuntimeError(f"Atom count mismatch in {wf.name}: ckpt={lp.shape[0]} vs sys={sys_p.getNumParticles()}")
                ctx.setPeriodicBoxVectors(lb[0] * unit.nanometer, lb[1] * unit.nanometer, lb[2] * unit.nanometer)
                ctx.setPositions(lp * unit.nanometer)
                if sigma_hole:
                    ctx.computeVirtualSites()
                ctx.setVelocitiesToTemperature(300.0 * unit.kelvin, seed + wi * 17 + 101)
                ctx.setParameter("k_z", k_u)
                ctx.setParameter("z0_t", z_t)
                zs, rs = [], []
                for _ in range(n_ext_blocks):
                    integ.step(samp_stride)
                    zv, rv = _measure_z_rxy(ctx.getState(getPositions=True, enforcePeriodicBox=False))
                    zs.append(zv)
                    rs.append(rv)
                st_end = ctx.getState(getPositions=True, enforcePeriodicBox=False)
                arr_ext = np.array(zs, dtype=float)
                rmean_ext = float(np.mean(rs)) * 10.0
                np.savez(
                    ext_file,
                    z_nm_ext=arr_ext,
                    rxy_mean_A_ext=np.array(rmean_ext),
                    last_pos_nm=st_end.getPositions(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float32),
                    last_box_nm=st_end.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer),
                )
                g_comb = float(pm_ts.statistical_inefficiency(np.concatenate([arr_prev[drop_n:], arr_ext])))
                print(
                    f"  [EXT {wf.stem}] z_t={z_t*10:5.2f} A (+{extra_prod_ns:.2f} ns in {time.time()-tw:.0f}s -> "
                    f"{extra_prod_ns/((time.time()-tw)/3600):.1f} ns/hr) g={g_comb:.1f}",
                    flush=True,
                )
            # Combine post-transient v3.5 production + v3.6 extension
            arr_comb = np.concatenate([arr_prev[min(drop_n, len(arr_prev) // 2):], arr_ext])
            rmean_comb = 0.25 * rmean_prev + 0.75 * rmean_ext
            win_centers.append(z_t)
            win_ks.append(k_u)
            trajs_nm.append(arr_comb)
            rxy_means.append(rmean_comb)
            win_prod_ns.append(0.90 + extra_prod_ns)
            total_extra_ns += extra_prod_ns
        else:
            win_centers.append(z_t)
            win_ks.append(k_u)
            trajs_nm.append(arr_prev)
            rxy_means.append(rmean_prev)
            win_prod_ns.append(0.90)

    order = np.argsort(win_centers)
    z_final = np.array([win_centers[i] for i in order], dtype=float)
    k_final = np.array([win_ks[i] for i in order], dtype=float)
    trajs_final = [trajs_nm[i] for i in order]
    rxy_final = [rxy_means[i] for i in order]

    pmf_full = compute_mbar_pmf(z_final, k_final, trajs_final, temperature_k=300.0, n_bins=30, subsample=False, radial_jacobian=False)
    ts_diag = _compute_real_timeseries_diagnostics(trajs_final)
    conv_bt = _compute_block_and_tail_convergence(z_final, k_final, trajs_final)
    pmf_sub = conv_bt.pop("pmf_subsampled")

    dg_sub = float(pmf_sub["delta_g_dissoc_kcal_mol"])
    ti_sub = float(pmf_sub["ti_dg_dissoc_kcal_mol"])
    rel_diff_pct = abs(dg_sub - ti_sub) / max(abs(dg_sub), 1.0) * 100.0
    o_full = float(pmf_full["min_adjacent_mbar_overlap"])
    o_sub = float(pmf_sub["min_adjacent_mbar_overlap"])

    kT_kcal = 0.001987204259 * 300.0
    v_cyl_A3 = math.pi * (r_cyl_nm * 10.0) ** 2 * 1.0
    # Cylindrical restraint standard-state entropy correction (2D cross-section pi*R_cyl^2 vs 1661 A^3)
    dg_std_corr = float(-kT_kcal * math.log((math.pi * (r_cyl_nm * 10.0) ** 2 * (1661.0 ** (1.0 / 3.0))) / 1661.0))

    four_gates_pass = bool(
        (o_full >= 0.08)
        and (o_sub >= 0.05)
        and (rel_diff_pct < 8.0)
        and bool(conv_bt["block_drift_pass_lt_1_2"])
        and bool(conv_bt["bulk_plateau_pass_lt_0_8"])
    )

    n_win = len(z_final)
    arm_equil_ns = round(n_win * 0.30, 2)
    arm_prod_ns = round(float(sum(win_prod_ns)), 2)
    arm_smd_ns = float(v35_meta.get("arm_smd_pre_ns", 0.26))
    arm_total_ns = round(arm_equil_ns + arm_prod_ns + arm_smd_ns, 2)

    rec: dict[str, Any] = {
        "arm": arm_name,
        "protein_pdb": protein_pdb.name,
        "ligand": lig_sdf.name,
        "platform": plat_label,
        "charge_method": charge_method,
        "sigma_hole_ep": bool(sigma_hole),
        "sigma_hole_info": ep_info,
        "reaction_coordinate": "1D axial z_rel = z(LIG_COM) - z(A/C Ser117+Leu110 CA COM) inside flat-bottom cylinder (r_cyl <= 4.0 A)",
        "r_cyl_A": round(r_cyl_nm * 10.0, 2),
        "k_cyl_kj_mol_nm2": float(k_cyl_kj_mol_nm2),
        "d0_eq_A": round(float(z_final[0] * 10.0), 3),
        "z_max_A": round(float(z_final[-1] * 10.0), 3),
        "n_windows": int(n_win),
        "n_windows_extended_v36": int(n_extended),
        "extra_prod_ns_per_slow_window": float(extra_prod_ns),
        "arm_equil_ns": arm_equil_ns,
        "arm_prod_ns": arm_prod_ns,
        "arm_smd_pre_ns": arm_smd_ns,
        "arm_total_ns": arm_total_ns,
        "sample_interval_ps": float(sample_ps),
        "wall_s": round(time.time() - t0, 2),
        "uniform_full_min_adjacent_mbar_overlap": round(o_full, 4),
        "subsampled_min_adjacent_mbar_overlap": round(o_sub, 4),
        "dg_mbar_kcal_mol": round(dg_sub, 3),
        "dg_mbar_subsampled_kcal_mol": round(dg_sub, 3),
        "dg_mbar_full_kcal_mol": round(float(pmf_full["delta_g_dissoc_kcal_mol"]), 3),
        "dg_ti_kcal_mol": round(ti_sub, 3),
        "mbar_ti_rel_diff_pct": round(rel_diff_pct, 2),
        "cylindrical_std_state_correction_kcal_mol": round(dg_std_corr, 3),
        "delta_g_unbind_std_corrected_kcal_mol": round(dg_sub + dg_std_corr, 3),
        "all_four_gates_passed": four_gates_pass,
        **ts_diag,
        **conv_bt,
        "mean_rxy_A": round(float(np.mean(rxy_final)), 3),
        "max_window_mean_rxy_A": round(float(np.max(rxy_final)), 3),
        "bin_centers_A": pmf_sub["bin_centers_A"],
        "pmf_kcal_mol": pmf_sub["pmf_kcal_mol"],
        "pmf_err_kcal_mol": pmf_sub["pmf_err_kcal_mol"],
        "window_centers_A": [round(float(x * 10.0), 3) for x in z_final],
    }
    v36_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[PMF-v3.6 DONE] {arm_name}: dG_MBAR={dg_sub:+.2f} kcal/mol | O_full={o_full:.4f} | O_sub={o_sub:.4f} | "
        f"|MBAR-TI|={rel_diff_pct:.2f}% | drift={conv_bt['block_drift_kcal_mol']:.2f} | "
        f"tail3A={conv_bt['bulk_tail_last3A_delta_kcal_mol']} | 4-GATES={four_gates_pass} ({arm_total_ns:.1f} ns)",
        flush=True,
    )
    return rec


def _write_suite_summary(arms_done: list[dict[str, Any]]) -> None:
    tot_w = sum(int(p["n_windows"]) for p in arms_done)
    tot_prod = round(sum(float(p["arm_prod_ns"]) for p in arms_done), 2)
    tot_eq = round(sum(float(p["arm_equil_ns"]) for p in arms_done), 2)
    tot_ns = round(sum(float(p["arm_total_ns"]) for p in arms_done), 2)
    all_pass = all(bool(p.get("all_four_gates_passed")) for p in arms_done)
    out = {
        "version": "3.6.0",
        "protocol": "Unified 1D axial +Z flat-bottom cylindrical funnel (r_cyl <= 4.0 A, k_cyl = 2500 kJ mol^-1 nm^-2, A/C Ser117+Leu110 CA COM anchor, 0.5 ps sampling, CUDA mixed slow-window extension)",
        "n_arms": len(arms_done),
        "total_windows": tot_w,
        "total_prod_ns": tot_prod,
        "total_equil_ns": tot_eq,
        "total_pmf_ns": tot_ns,
        "all_arms_four_gates_passed": all_pass,
        "n_arms_four_gates_passed": sum(1 for p in arms_done if p.get("all_four_gates_passed")),
        "convergence_gates": {
            "O_full_min": 0.08,
            "O_sub_min": 0.05,
            "mbar_ti_rel_diff_max_pct": 8.0,
            "half_block_drift_max_kcal_mol": 1.2,
            "bulk_tail_3A_max_kcal_mol": 0.8,
        },
        "arms": {p["arm"]: p for p in arms_done},
        "pmfs": arms_done,
    }
    (RESULTS_DIR / "pmf_ttr_unbind_v3_6.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-gpu-idle", action="store_true")
    ap.add_argument("--extra-prod-ns", type=float, default=2.60)
    ap.add_argument("--inner-z-A", type=float, default=14.5)
    ap.add_argument("--only-arm", type=str, default="")
    args = ap.parse_args()

    if args.wait_gpu_idle:
        wait_for_gpu_idle()

    ttr_apo = WORK_DIR / "v2_q1plus" / "md_v2" / "TTR_V30M_tetramer_apo.pdb"
    ttr_3tct, taf_sdf = prep_ttr_v30m_3tct()
    prep_v31 = WORK_DIR / "v3_1_natcompsci" / "prep_ligs"
    md_v32 = WORK_DIR / "v3_2_jcim" / "md_v32"

    arm_specs = [
        ("TTR_V30M_Tafamidis_3TCT_sigmahole_1D_unbind", ttr_3tct, taf_sdf, True, 20263601),
        ("TTR_V30M_Tafamidis_3TCT_fixedq_1D_unbind", ttr_3tct, taf_sdf, False, 20263602),
        ("TTR_V30M_Acoramidis_1D_unbind", ttr_apo, md_v32 / "TTR_Acoramidis_AC.sdf", False, 20263603),
        ("TTR_V30M_Probenecid_decoy_1D_unbind", ttr_apo, prep_v31 / "TTR_Probenecid_AC.sdf", False, 20263604),
        ("TTR_V30M_NIM_MolMIM_CF3Pyr_159_1D_unbind", ttr_apo, md_v32 / "TTR_NIM_MolMIM_CF3Pyr_159_AC.sdf", False, 20263605),
    ]

    # Merge any existing v3.5 records for arms not yet extended so results/pmf_ttr_unbind_v3_6.json is always complete
    v35_all = json.loads((RESULTS_DIR / "pmf_ttr_unbind_v3_5.json").read_text(encoding="utf-8"))
    by_arm = {p["arm"]: p for p in v35_all.get("pmfs", [])}

    for arm_name, prot_p, lig_p, sig_h, sd in arm_specs:
        if args.only_arm and args.only_arm not in arm_name:
            v36_j = V3_6_PMF_DIR / f"{arm_name}_pmf_v36.json"
            if v36_j.exists():
                by_arm[arm_name] = json.loads(v36_j.read_text(encoding="utf-8"))
            continue
        rec = extend_arm_1d_v36(
            arm_name, prot_p, lig_p,
            sigma_hole=sig_h,
            inner_z_cutoff_A=args.inner_z_A,
            extra_prod_ns=args.extra_prod_ns,
            seed=sd,
        )
        by_arm[arm_name] = rec
        _write_suite_summary([by_arm[sp[0]] for sp in arm_specs if sp[0] in by_arm])

    _write_suite_summary([by_arm[sp[0]] for sp in arm_specs if sp[0] in by_arm])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
