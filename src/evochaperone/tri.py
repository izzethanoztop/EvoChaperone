"""Live calibrated Therapeutic Rescueability Index (TRI v3.6) variant scorer.

Computes 12 AM-independent 3D biophysical + optional inverse-folding (ProteinMPNN) features
from any local PDB/mmCIF (or fetched RCSB/AFDB entry) for a user-specified missense mutation
and evaluates both the AlphaMissense-free structural model (`TRI_BiophysOnly`) and the full
within-gene pairwise-ranking monotonic residual `TRI v3.6` model.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from Bio.PDB import PDBParser
from scipy.spatial import cKDTree

from .analyzer import (
    _clean_structure_to_pdb,
    _compute_interface_bsa_from_model,
    _compute_model_wcn_by_res,
    _compute_structure_rsa_from_model,
    _detect_cavities_pykvfinder,
    _detect_pockets_p2rank,
    _p2rank_available,
    parse_mutation,
    resolve_structure_path,
)
from .config import PROJECT_ROOT, ensure_dir
from .epistasis.physchem import delta as physchem_delta
from .structures.rsa import THREE_TO_ONE

_V36_TRI_JSON = PROJECT_ROOT / "data" / "models" / "tri_v3_6_params.json"
_V35_TRI_JSON = PROJECT_ROOT / "data" / "models" / "tri_v3_5_params.json"
_V34_TRI_JSON = PROJECT_ROOT / "data" / "models" / "tri_v3_4_params.json"
_V32_TRI_JSON = PROJECT_ROOT / "data" / "models" / "tri_v3_2_params.json"
DEFAULT_TRI_PARAMS_JSON = (
    _V36_TRI_JSON if _V36_TRI_JSON.exists()
    else (_V35_TRI_JSON if _V35_TRI_JSON.exists() else (_V34_TRI_JSON if _V34_TRI_JSON.exists() else _V32_TRI_JSON))
)
HBOND_SIDECHAIN = set("DEHKNQRSTWY")


AM_CLIP_EPS = 0.01  # Unified across training, evaluation, CLI, API, and manuscript Eq. 1


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(x))))))


def compute_am_logit(alphamissense: float, clip_eps: float = AM_CLIP_EPS) -> tuple[float, float]:
    """Clip AlphaMissense pathogenicity to [clip_eps, 1 - clip_eps] and return (am_clipped, logit(1 - am_clipped))."""
    am_c = max(float(clip_eps), min(1.0 - float(clip_eps), float(alphamissense)))
    return am_c, math.log((1.0 - am_c) / am_c)


def apply_tri_post_rules(
    p_cal: float,
    *,
    is_catalytic_core: bool = False,
    is_disulfide: bool = False,
    delta_v_repack: float = 0.0,
    n_bio_interfaces: int = 0,
    dist_pocket: float = 12.0,
    n_pockets: int = 0,
) -> tuple[float, float]:
    """Apply deterministic production mechanistic veto and structural rescue-handle blending.

    Returns ``(tri_post_rule_score, s_handle)``. Kept strictly separate from raw OOF model
    probability ``p_cal`` so pre-rule and post-rule discrimination can be audited independently.
    """
    if float(delta_v_repack) >= 10.0 or int(n_bio_interfaces) >= 1:
        s_handle = 0.90
    elif float(dist_pocket) <= 8.0:
        s_handle = 0.70
    elif int(n_pockets) >= 1:
        s_handle = 0.50
    else:
        s_handle = 0.30

    if is_catalytic_core or is_disulfide:
        tri_score = 0.18 * float(p_cal)
    elif float(delta_v_repack) >= 10.0:
        tri_score = 0.48 * max(float(p_cal), 0.62) + 0.52 * s_handle
    else:
        tri_score = 0.55 * float(p_cal) + 0.45 * s_handle
    return max(0.0, min(1.0, float(tri_score))), float(s_handle)


def load_tri_params(params_path: str | Path | None = None) -> dict[str, Any]:
    """Load persisted 5-gene nested-LOGO TRI v3.4 (or v3.2 fallback) model parameters."""
    p = Path(params_path) if params_path else DEFAULT_TRI_PARAMS_JSON
    if not p.exists():
        raise FileNotFoundError(f"TRI parameter file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_tri_v32_params(params_path: str | Path | None = None) -> dict[str, Any]:
    """Backward-compatible alias for :func:`load_tri_params`."""
    return load_tri_params(params_path)


def _as_ordered_vec(val: Any, feat_order: list[str]) -> np.ndarray:
    if isinstance(val, dict):
        return np.array([float(val[k]) for k in feat_order], dtype=np.float64)
    return np.asarray(val, dtype=np.float64)


def assign_tri_tier(score: float) -> str:
    """Map calibrated [0, 1] TRI probability to canonical clinical triage tier."""
    s = float(score)
    if s >= 0.70:
        return "TRI_High_Actionable"
    if s >= 0.50:
        return "TRI_Moderate_Candidate"
    if s >= 0.30:
        return "TRI_Low_Challenging"
    return "TRI_Minimal_Refractory"


def parse_active_site_spec(active_site: str | Iterable[int] | None) -> set[int]:
    """Parse comma/space-separated residue numbers (e.g. '248,273,280') into a set of ints."""
    if active_site is None:
        return set()
    if isinstance(active_site, str):
        tokens = [t.strip() for t in active_site.replace(";", ",").replace(" ", ",").split(",") if t.strip()]
        out: set[int] = set()
        for tok in tokens:
            if ":" in tok:
                tok = tok.split(":")[-1].strip()
            out.add(int(tok))
        return out
    return {int(x) for x in active_site}


def _heavy_atom_coords_by_residue(model: Any) -> dict[tuple[str, int], np.ndarray]:
    coords: dict[tuple[str, int], np.ndarray] = {}
    for ch in model:
        for res in ch:
            if res.id[0] != " ":
                continue
            pts = [
                np.asarray(a.get_coord(), dtype=np.float64)
                for a in res.get_atoms()
                if not str(a.get_name()).strip().startswith("H")
            ]
            if pts:
                coords[(ch.id, int(res.id[1]))] = np.vstack(pts)
    return coords


def _min_heavy_dist(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    if len(pts_a) == 0 or len(pts_b) == 0:
        return float("nan")
    tree = cKDTree(pts_b)
    dists, _ = tree.query(pts_a, k=1)
    return float(np.min(dists))


def _compute_interface_heavy_atoms(
    model: Any,
    bio_pairs: set[tuple[str, str]],
    coords_by_res: dict[tuple[str, int], np.ndarray],
) -> np.ndarray:
    """Collect heavy-atom coordinates of biological-interface lining residues (<= 5 A across chains)."""
    if not bio_pairs:
        return np.zeros((0, 3), dtype=np.float64)
    by_chain: dict[str, list[tuple[int, np.ndarray]]] = {}
    for (ch, pos), pts in coords_by_res.items():
        by_chain.setdefault(ch, []).append((pos, pts))

    iface_pts: list[np.ndarray] = []
    for ch_a, ch_b in sorted(bio_pairs):
        if ch_a not in by_chain or ch_b not in by_chain:
            continue
        all_b = np.vstack([p for _, p in by_chain[ch_b]])
        all_a = np.vstack([p for _, p in by_chain[ch_a]])
        tb = cKDTree(all_b)
        ta = cKDTree(all_a)
        for _, pts in by_chain[ch_a]:
            if float(np.min(tb.query(pts, k=1)[0])) <= 5.0:
                iface_pts.append(pts)
        for _, pts in by_chain[ch_b]:
            if float(np.min(ta.query(pts, k=1)[0])) <= 5.0:
                iface_pts.append(pts)
    return np.vstack(iface_pts) if iface_pts else np.zeros((0, 3), dtype=np.float64)


def score_variant_tri(
    pdb_path: str | Path | None = None,
    mutation: str = "",
    *,
    pdb_id: str | None = None,
    uniprot: str | None = None,
    chain: str | None = None,
    alphamissense: float | None = None,
    ddg_fold: float | None = None,
    mpnn_delta_logp: float | None = None,
    active_site_residues: str | Iterable[int] | None = None,
    is_catalytic_core: bool = False,
    is_disulfide: bool = False,
    delta_v_repack: float = 0.0,
    auto_repack: bool = False,
    use_p2rank: bool = False,
    apply_post_rules: bool = True,
    params_path: str | Path | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Score any missense variant on a PDB/mmCIF structure with trained TRI v3.6 & TRI_BiophysOnly."""
    if not mutation or not str(mutation).strip():
        raise ValueError("Provide a missense mutation string (e.g., 'Y220C')")
    src = resolve_structure_path(pdb_path, pdb_id=pdb_id, uniprot=uniprot)
    wt_req, pos, mut_aa = parse_mutation(mutation)
    active_set = parse_active_site_spec(active_site_residues)
    params = load_tri_params(params_path)

    repack_scan: dict[str, Any] | None = None
    eff_delta_v = float(delta_v_repack)
    if auto_repack and eff_delta_v == 0.0:
        from .analyzer import scan_class3_mutation

        repack_scan = scan_class3_mutation(src, mutation, chain=chain, repack=True)
        eff_delta_v = max(0.0, float(repack_scan.get("delta_cavity_vol_A3", 0.0) or 0.0))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clean_pdb, cmap = _clean_structure_to_pdb(src, tmp / "clean.pdb")
        st = PDBParser(QUIET=True).get_structure("s", str(clean_pdb))[0]
        target_chain = cmap.get(chain, chain) if chain else next(iter(cmap.values()))
        if target_chain not in st:
            raise ValueError(f"Chain '{chain}' not found in {src.name}; available={list(cmap.keys())}")
        if (" ", pos, " ") not in st[target_chain]:
            raise ValueError(f"Residue {pos} not found in chain {target_chain} of {src.name}")

        res_obj = st[target_chain][(" ", pos, " ")]
        actual_wt = THREE_TO_ONE.get(res_obj.get_resname().upper(), "X")
        wt_aa = wt_req or actual_wt
        wt_warning = (
            f"Structure residue {target_chain}:{pos} is {actual_wt} (expected {wt_req})"
            if (wt_req and actual_wt != wt_req)
            else None
        )

        # Structural geometry: RSA, WCN, biological interfaces, cavities/pockets
        rsa_df = _compute_structure_rsa_from_model(st)
        rsa_sub = rsa_df[(rsa_df["chain"] == target_chain) & (rsa_df["resseq"] == pos)]
        rsa_val = float(rsa_sub["rsa"].iloc[0]) if not rsa_sub.empty else 0.35

        wcn_map = _compute_model_wcn_by_res(st)
        wcn_val = float(wcn_map.get(pos, 1.26))

        interfaces = _compute_interface_bsa_from_model(st, tmp=tmp)
        bio_pairs = {
            tuple(sorted((i["chain_a"], i["chain_b"])))
            for i in interfaces
            if i["biological_interface"]
        }

        pockets: list[dict[str, Any]] = []
        if use_p2rank and _p2rank_available():
            try:
                pockets.extend(_detect_pockets_p2rank(clean_pdb, tmp / "p2rank_out"))
            except Exception:
                pass
        pockets.extend(_detect_cavities_pykvfinder(clean_pdb, rsa_df, step=0.8))

        coords_by_res = _heavy_atom_coords_by_residue(st)
        mut_pts = coords_by_res.get((target_chain, pos), np.zeros((0, 3), dtype=np.float64))

        # 1. Exact 3D heavy-atom distance to active-site/catalytic residues
        if active_set:
            act_blocks = [
                coords_by_res[(target_chain, r)]
                for r in sorted(active_set)
                if (target_chain, r) in coords_by_res
            ]
            if act_blocks and len(mut_pts):
                dist_active = _min_heavy_dist(mut_pts, np.vstack(act_blocks))
            else:
                dist_active = 20.0
        else:
            dist_active = 20.0
        is_cat_eff = bool(is_catalytic_core or (pos in active_set) or (dist_active < 0.5))

        # 2. Exact 3D heavy-atom distance to nearest detected pocket
        dist_pocket = 12.0
        if pockets and len(mut_pts):
            pk_dists: list[float] = []
            for pk in pockets:
                tok_blocks = []
                for tok in pk.get("residue_tokens") or []:
                    if ":" in tok:
                        ch_t, rn_s = tok.split(":", 1)
                        if rn_s.lstrip("-").isdigit() and (ch_t, int(rn_s)) in coords_by_res:
                            tok_blocks.append(coords_by_res[(ch_t, int(rn_s))])
                if tok_blocks:
                    pk_dists.append(_min_heavy_dist(mut_pts, np.vstack(tok_blocks)))
            if pk_dists:
                dist_pocket = float(min(pk_dists))

        # 3. Exact 3D heavy-atom distance to biological oligomer interface (BSA >= 400 A^2)
        iface_atoms = _compute_interface_heavy_atoms(st, bio_pairs, coords_by_res)
        if len(iface_atoms) and len(mut_pts):
            oligo_dist = _min_heavy_dist(mut_pts, iface_atoms)
        else:
            oligo_dist = 25.0

    # Physicochemical substitution terms
    pcd = physchem_delta(wt_aa, mut_aa) if (wt_aa in THREE_TO_ONE.values() and mut_aa in THREE_TO_ONE.values()) else {
        "d_hydrophobicity": 0.0,
        "d_volume": 0.0,
    }
    kd_d_hyd = float(pcd["d_hydrophobicity"])
    abs_dh = abs(kd_d_hyd)
    pro_flag = int(wt_aa == "P" or mut_aa == "P")
    buried_hb_loss = int((rsa_val < 0.25) and (wt_aa in HBOND_SIDECHAIN) and (mut_aa not in HBOND_SIDECHAIN))
    ddg_val = float(ddg_fold) if ddg_fold is not None else 1.5
    core_veto_num = float(min(1.0, float(is_cat_eff) + float(is_disulfide)))

    # Construct directional 12-feature biophysical + inverse-folding vector matching tri_atlas_v3_6.py
    mpnn_val = float(mpnn_delta_logp) if mpnn_delta_logp is not None else -2.0
    feat_map: dict[str, float] = {
        "s_dist_active": 1.0 - math.exp(-max(0.0, min(60.0, dist_active)) / 10.0),
        "s_not_core_veto": 1.0 - core_veto_num,
        "s_thermo_soft": math.exp(-max(0.0, ddg_val - 0.5) / 1.8),
        "s_ddg_sweetspot": math.exp(-((ddg_val - 2.0) / 2.2) ** 2) * (1.0 - core_veto_num),
        "s_wcn_open": math.exp(-max(0.0, min(5.0, wcn_val) - 0.5) / 0.5),
        "s_rsa_exp": math.sqrt(max(0.0, min(1.0, rsa_val))),
        "s_non_buried_hbloss": 1.0 - float(buried_hb_loss),
        "s_non_pro": 1.0 - float(pro_flag),
        "s_hyd_cons": math.exp(-abs_dh / 4.0),
        "s_pocket_prox": math.exp(-max(0.0, min(40.0, dist_pocket)) / 12.0),
        "s_oligo_prox": math.exp(-max(0.0, min(40.0, oligo_dist)) / 12.0),
        "s_mpnn_compat": _sigmoid((max(-12.0, min(6.0, mpnn_val)) + 2.0) / 2.5),
    }

    feat_order: list[str] = list(params.get("bio_features") or params["feature_order"])
    x_raw = np.array([feat_map[k] for k in feat_order], dtype=np.float64)
    sc_mean = _as_ordered_vec(params["scaler_mean"], feat_order)
    sc_scale = _as_ordered_vec(params["scaler_scale"], feat_order)
    x_std = (x_raw - sc_mean) / np.where(sc_scale > 1e-12, sc_scale, 1.0)

    # 1. AlphaMissense-free biophysical-only probability (TRI_BiophysOnly)
    bm = params["biophys_only_model"]
    z_bio = float(bm["b0"]) + float(np.dot(x_std, _as_ordered_vec(bm["c_glob"], feat_order)))
    p_bio_raw = _sigmoid(float(bm["platt_a"]) * z_bio + float(bm["platt_b"]))
    tri_biophys_only = 0.18 * p_bio_raw if (is_cat_eff or is_disulfide) else p_bio_raw

    # 2. Full calibrated model probability (raw OOF-equivalent `p_cal`) + deterministic post-rules (`tri_score`)
    am_provided = alphamissense is not None
    clip_eps = float(params.get("am_clip_eps", AM_CLIP_EPS))
    is_v36_pw = str(params.get("architecture", "")) == "within_gene_pairwise_monotonic_residual"
    if am_provided:
        am_c, am_logit = compute_am_logit(float(alphamissense), clip_eps=clip_eps)
        fm = params["full_model"]
        if is_v36_pw:
            z_full = float(fm["b0"]) + float(fm["w_am"]) * am_logit + float(np.dot(x_std, _as_ordered_vec(fm["c_glob"], feat_order)))
        else:
            gate_hi = _sigmoid((am_c - 0.80) / 0.08)
            z_full = (
                float(fm["b0"])
                + float(fm["w_am"]) * am_logit
                + 0.35 * float(np.dot(x_std, _as_ordered_vec(fm["c_glob"], feat_order)))
                + gate_hi * float(np.dot(x_std, _as_ordered_vec(fm["c_gate"], feat_order)))
            )
        p_cal = _sigmoid(float(fm["platt_a"]) * z_full + float(fm["platt_b"]))
    else:
        am_c = None
        p_cal = p_bio_raw

    post_rule_score, s_handle = apply_tri_post_rules(
        p_cal,
        is_catalytic_core=is_cat_eff,
        is_disulfide=bool(is_disulfide),
        delta_v_repack=eff_delta_v,
        n_bio_interfaces=len(bio_pairs),
        dist_pocket=dist_pocket,
        n_pockets=len(pockets),
    )
    tri_score = post_rule_score if apply_post_rules else float(max(0.0, min(1.0, p_cal)))

    tri_biophys_only = max(0.0, min(1.0, float(tri_biophys_only)))
    tier = assign_tri_tier(tri_score)
    tier_biophys = assign_tri_tier(tri_biophys_only)

    missing_features: list[str] = []
    if not am_provided:
        missing_features.append("alphamissense")
    if ddg_fold is None:
        missing_features.append("ddg_fold_thermompnn")
    if mpnn_delta_logp is None:
        missing_features.append("mpnn_delta_logp")
    if not active_set:
        missing_features.append("active_site_residues")

    result: dict[str, Any] = {
        "structure": src.name,
        "chain": target_chain,
        "mutation": f"{wt_aa}{pos}{mut_aa}",
        "pos": int(pos),
        "wt_aa": wt_aa,
        "mut_aa": mut_aa,
        "tri_version": f"v{params['version']}",
        "tri_raw_prob": round(float(p_cal), 5),
        "tri_score": round(tri_score, 4),
        "tri_post_rule_score": round(float(post_rule_score), 4),
        "post_rules_applied": bool(apply_post_rules),
        "score_calibration_note": (
            "tri_raw_prob is the Platt-calibrated model probability; post-rule tri_score is a heuristic "
            "soluble-enzyme triage index (NOT a calibrated clinical probability). Disable post-rules via "
            "apply_post_rules=False / --no-post-rules for transmembrane channels such as CFTR."
        ),
        "tri_tier": tier,
        "tri_biophys_only": round(tri_biophys_only, 4),
        "tri_biophys_tier": tier_biophys,
        "p_calibrated_v32": round(float(0.18 * p_cal if (is_cat_eff or is_disulfide) else p_cal), 4),
        "s_handle": round(s_handle, 2),
        "am_clip_eps": clip_eps,
        "alphamissense_provided": am_provided,
        "alphamissense_score": round(float(am_c), 4) if am_c is not None else None,
        "ddg_fold_kcal_mol": round(ddg_val, 3),
        "ddg_provided": ddg_fold is not None,
        "mpnn_delta_logp": round(mpnn_val, 4),
        "mpnn_provided": mpnn_delta_logp is not None,
        "mpnn_observed": mpnn_delta_logp is not None,
        "missing_features": missing_features,
        "delta_v_repack_A3": round(eff_delta_v, 2),
        "auto_repack_used": bool(repack_scan is not None),
        "is_catalytic_core": is_cat_eff,
        "is_disulfide": bool(is_disulfide),
        "features": {
            "wcn_packing": round(wcn_val, 3),
            "rsa": round(rsa_val, 4),
            "dist_to_active_site_A": round(dist_active, 2),
            "dist_to_pocket_A": round(dist_pocket, 2),
            "oligomer_interface_dist_A": round(oligo_dist, 2),
            "buried_hbond_loss": buried_hb_loss,
            "proline_gain_or_loss": pro_flag,
            "kd_d_hydrophobicity": round(kd_d_hyd, 3),
            "abs_d_hydropathy": round(abs_dh, 3),
            "n_biological_interfaces": len(bio_pairs),
            "n_pockets_detected": len(pockets),
        },
        "warning": wt_warning,
    }
    if out_path is not None:
        op = Path(out_path)
        if op.suffix.lower() in (".json", ".csv"):
            ensure_dir(op.parent)
            if op.suffix.lower() == ".csv":
                import pandas as pd

                flat_row = {k: v for k, v in result.items() if k != "features"}
                flat_row.update(result["features"])
                pd.DataFrame([flat_row]).to_csv(op, index=False)
            else:
                op.write_text(json.dumps(result, indent=2), encoding="utf-8")
        else:
            od = ensure_dir(op)
            (od / "tri_score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
