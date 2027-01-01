"""Track B/C (v3.6.1): Complete Uniform Eligibility Audit, Protocol-Complete Comparator Expansion
(P2Rank_AFDB + EvoPocketRanker_v3.5_Base), Full-Precision P-Values, Holm-Bonferroni Adjustment,
20,000-Resample Bootstrap CIs, and Post-Hoc Sensitivity Slices for External 2026 Panel (N=45).

IMPORTANT SCIENTIFIC FRAMING:
  - Because `results/pocket_eval_protocol_v3_6.md` entered Git in the same commit (`9458095`) as the
    panel outputs without an external pre-evaluation timestamp/hash, this panel is reported as a
    "dated internal-protocol retrospective external 2026 panel", NOT "pre-registered prospective validation".
  - Primary analysis remains strictly on the full locked N=45 panel (NO post-hoc target removal).
  - Post-hoc sensitivity slices (N=43, N=41, N=40, strict-empty-apo) quantify sensitivity to
    crystallographic buffers (9PL7/BTB, 40VE/MPO), directly competitive cofactor-occupied apo entries
    (36YY/ATP 0.54 A, 6RHF/FMN 0.11 A), glycan-occupied apo (6TID/FUC 0.02 A), and co-bound cofactors.

Outputs:
  - results/blind_2024_2026_eligibility_audit_v3_6.csv
  - results/blind_2024_2026_per_target_v3_6.csv
  - results/blind_2024_2026_benchmark_v3_6.json
"""
from __future__ import annotations

import json
import pickle
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from scipy.stats import binomtest, wilcoxon

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from evochaperone.analyzer import _compute_structure_rsa_from_model, _detect_cavities_pykvfinder, _detect_pockets_p2rank  # noqa: E402
from evochaperone.config import DATA_DIR, PROJECT_ROOT, RESULTS_DIR, WORK_DIR, ensure_dir  # noqa: E402
from evochaperone.structures.pocket_ranker import (  # noqa: E402
    DEFAULT_ESM2_HEAD_NPZ,
    ESM2CrypticHead,
    EvoPocketRanker,
    get_cached_esm2_embeddings_with_status,
)
from evochaperone.structures.rsa import THREE_TO_ONE  # noqa: E402
from scripts import benchmark_external_v2 as b2  # noqa: E402
from scripts import benchmark_sota_v3_2 as s32  # noqa: E402
from scripts import benchmark_sota_v3_3 as s33  # noqa: E402
from scripts import benchmark_sota_v3_6 as s36  # noqa: E402
from scripts import eval_blind_2024_2026_v3_6 as eb  # noqa: E402

BLIND_DIR = WORK_DIR / "v3_6" / "blind_2024_2026"
CIF_DIR = BLIND_DIR / "cifs"
AFDB_OUT_DIR = ensure_dir(BLIND_DIR / "afdb")
AFDB_P2R_DIR = ensure_dir(BLIND_DIR / "afdb_p2rank")
KV_CACHE_DIR = ensure_dir(BLIND_DIR / "kv_cache")
CFG_V36 = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_6.json"
CFG_V35 = PROJECT_ROOT / "data" / "models" / "evopocket_ranker_v3_5.json"


def _kv_worker(args: tuple[str, str]) -> tuple[str, list[dict[str, Any]]]:
    nm, apo_pdb_s = args
    cf = KV_CACHE_DIR / f"{nm}.json"
    if cf.exists():
        raw = json.loads(cf.read_text(encoding="utf-8"))
        return nm, [{"center": np.asarray(p["center"], dtype=float), "score": float(p["score"]), "interchain_frac": 0.0} for p in raw]
    apo_p = Path(apo_pdb_s)
    st_m = PDBParser(QUIET=True).get_structure("a", str(apo_p))[0]
    rsa_df = _compute_structure_rsa_from_model(st_m)
    kv_raw = _detect_cavities_pykvfinder(apo_p, rsa_df, step=0.8)
    out = [{"center": eb._pk_center(p).tolist(), "score": float(p.get("volume", p.get("score", 0.0)) or 0.0)} for p in kv_raw]
    cf.write_text(json.dumps(out), encoding="utf-8")
    return nm, [{"center": np.asarray(p["center"], dtype=float), "score": float(p["score"]), "interchain_frac": 0.0} for p in out]

WATER_CCDS = {"HOH", "DOD", "WAT"}
ION_CCDS = {
    "MG", "ZN", "CA", "FE", "FE2", "MN", "CU", "CU1", "NA", "K", "CL", "BR", "IOD",
    "NI", "CO", "CD", "HG", "PT", "AU", "AG", "PB", "BA", "SR", "CS", "RB", "LI", "AL", "F",
    "NH4", "NO3", "CO3", "SCN", "SO4", "PO4", "SUL", "ACT", "FMT", "AZI", "CN", "I",
}
COFACTOR_CCDS = {
    "ATP", "ADP", "AMP", "ANP", "ACP", "GTP", "GDP", "GMP", "GNP", "GCP", "CTP", "CDP", "UTP", "UDP",
    "NAD", "NAI", "NAP", "NDP", "FAD", "FMN", "HEM", "HEC", "HEA", "SAM", "SAH", "COA", "ACO",
    "PLP", "LLP", "TPP", "TDP", "BTN", "THF", "FOL", "PQQ", "MGD", "F42", "SF4", "FES", "F3S",
}
COFACTOR_EQUIV_GROUPS = [
    {"PLP", "LLP"},
    {"NAP", "NDP"},
    {"NAD", "NAI", "NAH"},
    {"FAD", "FDA"},
    {"FMN"},
    {"HEM", "HEC", "HEA"},
    {"COA", "ACO"},
    {"SAM", "SAH"},
    {"SF4", "FES", "F3S"},
]
GLYCAN_CCDS = {"NAG", "NDG", "MAN", "BMA", "FUC", "GAL", "GLC", "SIA", "BGC", "XYP", "NGA"}
BUFFER_CRYO_CCDS = {
    "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "P6G", "DMS", "DMSO", "MES", "TRS", "EPE", "HEP",
    "BTB", "MPO", "BES", "TES", "ADA", "CIT", "ACE", "MPD", "BME", "DTT", "BU3", "IMD", "MLA", "MOH",
}
# Known crystallographic buffer ligands missed by build_blind_2024_2026_panel.EXCLUDED_CCDS
BUFFER_LIGAND_CCDS = {"BTB", "MPO", "MES", "TRS", "EPE", "HEP", "BES", "TES", "ADA"}


def _cofactor_equiv(ccd_a: str, holo_ccds: set[str]) -> bool:
    if ccd_a in holo_ccds:
        return True
    for grp in COFACTOR_EQUIV_GROUPS:
        if ccd_a in grp and (grp & holo_ccds):
            return True
    return False


def _extract_ccd_info_from_cif(cif_path: Path, ccd: str) -> tuple[str, str]:
    try:
        d = MMCIF2Dict(str(cif_path))
        ids = d.get("_chem_comp.id", [])
        names = d.get("_chem_comp.name", [])
        forms = d.get("_chem_comp.formula", [])
        if isinstance(ids, str):
            ids, names, forms = [ids], [names], [forms]
        for cid, nm, fm in zip(ids, names, forms):
            if str(cid).strip().upper() == ccd.upper():
                return str(nm).strip(), str(fm).strip()
    except Exception:
        pass
    return "", ""


def _classify_het(ccd: str) -> str:
    c = ccd.upper()
    if c in WATER_CCDS:
        return "water"
    if c in ION_CCDS:
        return "ion"
    if c in COFACTOR_CCDS:
        return "cofactor"
    if c in GLYCAN_CCDS:
        return "glycan"
    if c in BUFFER_CRYO_CCDS:
        return "buffer_cryo"
    return "other_organic"


def _audit_pair_eligibility(it: dict[str, Any]) -> dict[str, Any]:
    apo_cif = CIF_DIR / f"{it['apo_id'].upper()}.cif"
    holo_cif = CIF_DIR / f"{it['holo_id'].upper()}.cif"
    lig_on_apo = np.asarray(it["lig_atoms"], dtype=float)
    lig_ccd = str(it["lig_ccd"]).upper()
    lig_name, lig_formula = _extract_ccd_info_from_cif(holo_cif, lig_ccd)

    m_apo = MMCIFParser(QUIET=True).get_structure("a", str(apo_cif))[0]
    m_holo = MMCIFParser(QUIET=True).get_structure("h", str(holo_cif))[0]

    holo_hets: set[str] = set()
    for ch in m_holo:
        for res in ch:
            rn = res.get_resname().strip().upper()
            if res.id[0] != " " and rn not in WATER_CCDS:
                holo_hets.add(rn)
            elif res.id[0] == " " and rn in COFACTOR_CCDS:
                # Modified residues like LLP (lysine-PLP) sit in polymer records!
                holo_hets.add(rn)

    near_all: list[tuple[float, str, str, int]] = []
    near_cofactors: list[tuple[float, str, bool]] = []
    near_glycans: list[tuple[float, str]] = []
    near_buffers: list[tuple[float, str]] = []
    near_other: list[tuple[float, str, int]] = []

    for ch in m_apo:
        for res in ch:
            rn = res.get_resname().strip().upper()
            if rn in WATER_CCDS:
                continue
            # Check both HETATM and modified covalent cofactor residues (e.g. LLP)
            is_het = (res.id[0] != " ") or (rn in COFACTOR_CCDS)
            if not is_het:
                continue
            pts = [a.get_coord() for a in res.get_atoms() if not str(a.element or a.get_name()[0]).upper().startswith("H")]
            if not pts:
                continue
            dmin = float(np.min(np.linalg.norm(np.asarray(pts, dtype=float)[:, None, :] - lig_on_apo[None, :, :], axis=-1)))
            if dmin <= 6.0:
                cat = _classify_het(rn)
                near_all.append((dmin, rn, cat, len(pts)))
                if cat == "cofactor":
                    near_cofactors.append((dmin, rn, _cofactor_equiv(rn, holo_hets)))
                elif cat == "glycan":
                    near_glycans.append((dmin, rn))
                elif cat == "buffer_cryo":
                    near_buffers.append((dmin, rn))
                elif cat == "other_organic" and len(pts) >= 4:
                    near_other.append((dmin, rn, len(pts)))

    near_all.sort(key=lambda t: t[0])
    near_cofactors.sort(key=lambda t: t[0])
    near_glycans.sort(key=lambda t: t[0])
    near_buffers.sort(key=lambda t: t[0])

    # Check P2Rank output pocket count
    p2_csv = BLIND_DIR / "p2rank_out" / it["name"] / f"{Path(it['apo_pdb']).name}_predictions.csv"
    n_p2r_pks = 0
    if p2_csv.exists():
        try:
            n_p2r_pks = len(pd.read_csv(p2_csv))
        except Exception:
            n_p2r_pks = 0

    is_buffer_lig = lig_ccd in BUFFER_LIGAND_CCDS
    comp_cofactors = [(d, rn) for d, rn, in_holo in near_cofactors if not in_holo]
    shared_cofactors = [(d, rn) for d, rn, in_holo in near_cofactors if in_holo]
    is_comp_cofactor_apo = len(comp_cofactors) > 0
    is_shared_cofactor_apo = len(shared_cofactors) > 0
    is_glycan_apo = len(near_glycans) > 0
    is_buffer_occupied_apo = any(d <= 3.0 for d, _ in near_buffers)
    is_organometallic_lig = ("Fe" in lig_formula or "Ru" in lig_formula or "Pt" in lig_formula or lig_ccd == "402")

    flags = []
    if is_buffer_lig:
        flags.append(f"holo_buffer_ligand:{lig_ccd}")
    if is_comp_cofactor_apo:
        flags.append("apo_competitive_cofactor:" + ";".join(f"{rn}@{d:.2f}A" for d, rn in comp_cofactors))
    if is_glycan_apo:
        flags.append("apo_glycan_occupied:" + ";".join(f"{rn}@{d:.2f}A" for d, rn in near_glycans))
    if is_shared_cofactor_apo:
        flags.append("apo_shared_cofactor:" + ";".join(f"{rn}@{d:.2f}A" for d, rn in shared_cofactors))
    if is_buffer_occupied_apo:
        flags.append("apo_buffer_cryo_lt3A:" + ";".join(f"{rn}@{d:.2f}A" for d, rn in near_buffers if d <= 3.0))
    if is_organometallic_lig:
        flags.append(f"holo_organometallic:{lig_ccd}")
    if n_p2r_pks == 0:
        flags.append("p2rank_zero_pockets_missing_auroc")

    # Strict tiering
    if is_buffer_lig:
        tier = "flagged_holo_buffer"
    elif is_comp_cofactor_apo:
        tier = "flagged_apo_competitive_cofactor"
    elif is_glycan_apo:
        tier = "flagged_apo_glycan"
    elif is_shared_cofactor_apo:
        tier = "cobound_shared_cofactor_holo_and_apo"
    elif is_buffer_occupied_apo or is_organometallic_lig:
        tier = "minor_crystallographic_note"
    else:
        tier = "strict_clean"

    nearest_non_ion = [t for t in near_all if t[2] != "ion"]
    return {
        "name": it["name"],
        "uniprot": it["uniprot"],
        "apo_id": it["apo_id"],
        "apo_chain": it["apo_chain"],
        "holo_id": it["holo_id"],
        "holo_chain": it["holo_chain"],
        "holo_release": it.get("holo_release", ""),
        "apo_res_A": it.get("apo_res_A", np.nan),
        "holo_res_A": it.get("holo_res_A", np.nan),
        "align_rmsd_A": it.get("align_rmsd_A", np.nan),
        "max_pident_to_prior": it.get("max_pident_to_prior", np.nan),
        "lig_ccd": lig_ccd,
        "lig_name": lig_name,
        "lig_formula": lig_formula,
        "lig_mw": it.get("lig_mw", np.nan),
        "n_lig_heavy": it.get("n_lig_heavy", np.nan),
        "n_p2rank_apo_pockets": n_p2r_pks,
        "nearest_apo_nonion_het": nearest_non_ion[0][1] if nearest_non_ion else "",
        "nearest_apo_nonion_cat": nearest_non_ion[0][2] if nearest_non_ion else "",
        "nearest_apo_nonion_dist_A": round(nearest_non_ion[0][0], 3) if nearest_non_ion else np.nan,
        "all_apo_hets_within_6A": ";".join(f"{rn}({cat},{d:.2f}A)" for d, rn, cat, _ in near_all),
        "is_buffer_ligand": is_buffer_lig,
        "is_competitive_cofactor_occupied_apo": is_comp_cofactor_apo,
        "is_shared_cofactor_present_in_both": is_shared_cofactor_apo,
        "is_glycan_occupied_apo": is_glycan_apo,
        "is_buffer_cryo_lt3A_in_apo": is_buffer_occupied_apo,
        "is_organometallic_ligand": is_organometallic_lig,
        "eligibility_tier": tier,
        "protocol_deviation_flags": " | ".join(flags),
    }


def _fetch_afdb_for_uniprots(ups: list[str]) -> dict[str, Path | None]:
    local_dirs = (
        AFDB_OUT_DIR,
        DATA_DIR / "raw" / "alphafold",
        DATA_DIR / "raw" / "benchmarks" / "afdb_ext",
    )

    def _find_local(up: str) -> Path | None:
        for d in local_dirs:
            for v in ("v6", "v4", "v3"):
                p = d / f"AF-{up}-F1-model_{v}.pdb"
                if p.exists() and p.stat().st_size > 200:
                    return p
        return None

    res_map: dict[str, Path | None] = {}
    todo: list[str] = []
    for up in sorted(set(ups)):
        loc = _find_local(up)
        if loc is not None:
            res_map[up] = loc
        else:
            todo.append(up)

    def _fetch_one(up: str) -> tuple[str, Path | None]:
        marker = AFDB_OUT_DIR / f"AF-{up}.missing"
        if marker.exists():
            return up, None
        try:
            r = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{up}", timeout=15)
            if r.status_code == 200:
                arr = r.json()
                if isinstance(arr, list) and arr:
                    pdb_url = arr[0].get("pdbUrl")
                    if pdb_url:
                        fname = pdb_url.rsplit("/", 1)[-1]
                        out_p = AFDB_OUT_DIR / fname
                        r2 = requests.get(pdb_url, timeout=30)
                        if r2.status_code == 200 and "ATOM  " in r2.text:
                            out_p.write_text(r2.text, encoding="utf-8")
                            return up, out_p
            if r.status_code == 404:
                marker.write_text("404", encoding="utf-8")
        except Exception:
            pass
        return up, None

    if todo:
        print(f"[Blind-Audit] Fetching AFDB PDBs for {len(todo)} UniProts...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as ex:
            for up, p in ex.map(_fetch_one, todo):
                res_map[up] = p
    return res_map


def _parse_ca_seq(pdb_path: Path, chain_id: str | None = None) -> tuple[list[dict[str, Any]], str]:
    st = PDBParser(QUIET=True).get_structure("s", str(pdb_path))[0]
    out: list[dict[str, Any]] = []
    for ch in st:
        if chain_id is not None and ch.id != chain_id:
            continue
        for r in ch:
            if r.id[0] != " " or "CA" not in r:
                continue
            rn = r.get_resname().strip().upper()
            if rn not in THREE_TO_ONE:
                continue
            out.append({
                "chain": str(ch.id),
                "resseq": int(r.id[1]),
                "aa": THREE_TO_ONE[rn],
                "ca": np.asarray(r["CA"].get_coord(), dtype=np.float64),
                "plddt": float(r["CA"].get_bfactor() or 0.0),
            })
        if chain_id is None and out:
            break
    seq = "".join(r["aa"] for r in out)
    return out, seq


def _align_afdb_to_apo(af_pdb: Path, apo_pdb: Path, apo_chain: str) -> tuple[np.ndarray, np.ndarray, dict[tuple[str, int], int]] | None:
    """Align AFDB monomer strictly onto APO target chain (ZERO holo contact!)."""
    af_res, af_seq = _parse_ca_seq(af_pdb, chain_id=None)
    apo_res, apo_seq = _parse_ca_seq(apo_pdb, chain_id=apo_chain)
    if len(af_res) < 20 or len(apo_res) < 20:
        return None
    # Align apo_res onto af_seq (AFDB is canonical full-length UniProt sequence!)
    mapped, ident = b2._align_to_uniprot(apo_res, af_seq)
    if ident < 0.70 or len(mapped) < 20:
        return None
    # Map af_resseq (1-based index in af_seq) -> apo_resseq
    af_by_pos = {idx + 1: r for idx, r in enumerate(af_res)}
    pts_af, pts_apo = [], []
    af_to_apo_resseq: dict[tuple[str, int], int] = {}
    for m in mapped:
        af_pos = int(m["upos"])
        if af_pos in af_by_pos:
            ar = af_by_pos[af_pos]
            pts_af.append(ar["ca"])
            pts_apo.append(m["ca"])
            af_to_apo_resseq[(ar["chain"], ar["resseq"])] = int(m["resseq"])
    if len(pts_af) < 20:
        return None
    R, t, _ = b2._kabsch_align(np.vstack(pts_af), np.vstack(pts_apo))
    return R, t, af_to_apo_resseq


def _mcnemar_exact_full(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    n11 = int(((a == 1) & (b == 1)).sum())
    n00 = int(((a == 0) & (b == 0)).sum())
    n_disc = n10 + n01
    p = float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
    return {"wins": n10, "losses": n01, "both_hit": n11, "both_miss": n00, "n_discordant": n_disc, "p": p}


def _holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.ones(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(pvals[idx]) * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return [float(x) for x in adj]


def _boot_mean_ci(vals: np.ndarray, n_boot: int = 20000, seed: int = 1729) -> list[float] | None:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    ms = arr[idx].mean(axis=1)
    return [round(float(np.quantile(ms, 0.025)), 4), round(float(np.quantile(ms, 0.975)), 4)]


def _boot_diff_full(a: np.ndarray, b: np.ndarray, n_boot: int = 20000, seed: int = 1729) -> list[float]:
    m = np.isfinite(a) & np.isfinite(b)
    d = np.asarray(a[m] - b[m], dtype=float)
    if len(d) < 3:
        return [float("nan"), float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    ms = d[idx].mean(axis=1)
    return [round(float(d.mean()), 4), round(float(np.quantile(ms, 0.025)), 4), round(float(np.quantile(ms, 0.975)), 4)]


def _wilcoxon_full(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    m = np.isfinite(a) & np.isfinite(b)
    d = np.asarray(a[m] - b[m], dtype=float)
    n = int(len(d))
    if n < 5 or np.all(np.abs(d) <= 1e-12):
        return n, 1.0
    return n, float(wilcoxon(d, alternative="two-sided").pvalue)


def _summarize_slice(df_sub: pd.DataFrame, label: str, description: str) -> dict[str, Any]:
    n = len(df_sub)
    out: dict[str, Any] = {"label": label, "description": description, "n_targets": n}
    methods = [
        "P2Rank_Apo", "P2Rank_AFDB", "pyKVFinder_Apo", "PeSTo_Apo", "GrASP_Apo",
        "EvoPocketRanker_v3_5_Base", "EvoPocketRanker_Offline_NoGate", "EvoPocketRanker_Offline",
    ]
    out["methods"] = {}
    for m in methods:
        t3_col = f"{m}_t3_4"
        auc_col = f"{m}_auroc"
        ap_col = f"{m}_auprc"
        cov_col = f"{m}_covered"
        if t3_col not in df_sub.columns:
            continue
        if m == "P2Rank_AFDB":
            sub_m = df_sub[df_sub[cov_col] == True]  # noqa: E712
            nm = len(sub_m)
            hits = int(sub_m[t3_col].sum()) if nm else 0
            out["methods"][m] = {
                "n_evaluated": nm,
                "top3_dca4_hits": hits,
                "top3_dca4_pct": round(100.0 * hits / nm, 2) if nm else None,
                "per_protein_auroc_mean": round(float(sub_m[auc_col].mean()), 4) if sub_m[auc_col].notna().any() else None,
                "per_protein_auprc_mean": round(float(sub_m[ap_col].mean()), 4) if sub_m[ap_col].notna().any() else None,
            }
        else:
            hits = int(df_sub[t3_col].sum())
            out["methods"][m] = {
                "n_evaluated": n,
                "top3_dca4_hits": hits,
                "top3_dca4_pct": round(100.0 * hits / n, 2) if n else None,
                "per_protein_auroc_mean": round(float(df_sub[auc_col].mean()), 4) if df_sub[auc_col].notna().any() else None,
                "per_protein_auprc_mean": round(float(df_sub[ap_col].mean()), 4) if df_sub[ap_col].notna().any() else None,
            }
    mc = _mcnemar_exact_full(df_sub["EvoPocketRanker_Offline_t3_4"].to_numpy(int), df_sub["P2Rank_Apo_t3_4"].to_numpy(int))
    n_p, p_w = _wilcoxon_full(df_sub["EvoPocketRanker_Offline_auroc"].to_numpy(float), df_sub["P2Rank_Apo_auroc"].to_numpy(float))
    out["Offline_vs_P2Rank_Apo"] = {
        "mcnemar_top3_4A": mc,
        "delta_top3_4A_pp_boot95": _boot_diff_full(
            df_sub["EvoPocketRanker_Offline_t3_4"].to_numpy(float) * 100.0,
            df_sub["P2Rank_Apo_t3_4"].to_numpy(float) * 100.0,
        ),
        "n_paired_auroc": n_p,
        "delta_auroc_boot95": _boot_diff_full(
            df_sub["EvoPocketRanker_Offline_auroc"].to_numpy(float),
            df_sub["P2Rank_Apo_auroc"].to_numpy(float),
        ),
        "wilcoxon_auroc_p": p_w,
    }
    return out


def main() -> int:
    t0 = time.time()
    items = pickle.load((BLIND_DIR / "blind_panel_items.pkl").open("rb"))
    print(f"[Blind-Audit v3.6.1] Auditing N={len(items)} targets uniformly...", flush=True)

    # 1. Uniform eligibility audit on ALL 45 apo/holo pairs
    elig_rows = [_audit_pair_eligibility(it) for it in items]
    elig_df = pd.DataFrame(elig_rows)
    elig_df.to_csv(RESULTS_DIR / "blind_2024_2026_eligibility_audit_v3_6.csv", index=False)
    print("[Blind-Audit] Eligibility tier counts:", elig_df["eligibility_tier"].value_counts().to_dict(), flush=True)

    # 2. Fetch AFDB PDBs and run P2Rank 2.5.1 in one batch
    afdb_map = _fetch_afdb_for_uniprots([it["uniprot"] for it in items])
    afdb_pdbs = sorted({p.resolve() for p in afdb_map.values() if p is not None})
    print(f"[Blind-Audit] AFDB models available: {len(afdb_pdbs)}/{len(items)}", flush=True)
    if afdb_pdbs:
        b2._batch_run_p2rank(afdb_pdbs, AFDB_P2R_DIR)

    # 2b. Parallel cached pyKVFinder_Apo on all 45 apo PDBs
    kv_map: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=6) as pool:
        for nm_k, kv_l in pool.map(_kv_worker, [(it["name"], str(it["apo_pdb"])) for it in items]):
            kv_map[nm_k] = kv_l

    # 3. Load frozen models (v3.6.1 selected & v3.5 prior version) and ESM-2 head
    prod_ranker = EvoPocketRanker(config_path=CFG_V36)
    v35_ranker = EvoPocketRanker(config_path=CFG_V35)
    esm_head = ESM2CrypticHead(DEFAULT_ESM2_HEAD_NPZ)
    assert esm_head.loaded

    p2r_dir = BLIND_DIR / "p2rank_out"
    cache_dir = BLIND_DIR / "eval_cache"

    methods = [
        "P2Rank_Apo", "P2Rank_AFDB", "pyKVFinder_Apo", "PeSTo_Apo", "GrASP_Apo",
        "ESM2_pLM_NN", "EvoPocketRanker_v3_5_Base", "EvoPocketRanker_Offline_NoGate", "EvoPocketRanker_Offline",
    ]
    timings = {m: 0.0 for m in methods}
    coverage = {m: 0 for m in methods}
    per_target_rows: list[dict[str, Any]] = []
    # Keep full float arrays for exact unrounded Wilcoxon & bootstrap
    full_metrics: dict[str, dict[str, list[float]]] = {
        m: {"t1_4": [], "t3_4": [], "t1_5": [], "t3_5": [], "auroc": [], "auprc": []} for m in methods
    }

    for it in items:
        nm = it["name"]
        up = it["uniprot"]
        apo_pdb = Path(it["apo_pdb"])
        lig = np.asarray(it["lig_atoms"], dtype=float)
        gt_set = {int(u) for u in it["gt_upos"]}
        all_upos = [int(u) for u in it["all_upos"]]
        geom = eb._build_geom_from_apo_pdb(apo_pdb, it["apo_chain"])

        cached = json.loads((cache_dir / f"{nm}.json").read_text(encoding="utf-8"))
        crow = cached["row"]
        for m_old, dt in cached.get("timings", {}).items():
            if m_old in timings:
                timings[m_old] += float(dt)

        # Re-read cached P2Rank_Apo pockets AND native _residues.csv per-residue probabilities (45/45 coverage,
        # matching CryptoBench, ASBench, and P2Rank_AFDB — fixes v3.6.0 _pockets_to_rprob truncation bug!)
        p2_pks = _detect_pockets_p2rank(apo_pdb, p2r_dir / nm)
        apo_pks_h = [
            {
                "center": eb._pk_center(p),
                "score": float(p.get("score", 0.0) or 0.0),
                "probability": float(p.get("probability", 0.0) or 0.0),
                "interchain_frac": float(p.get("interchain_frac", 0.0) or 0.0),
            }
            for p in p2_pks
        ]
        rmap_apo = {(it["apo_chain"], int(u)): int(u) for u in all_upos}
        _, apo_rprob = b2._read_p2rank_outputs(apo_pdb, p2r_dir / nm, rmap_apo)
        if not apo_rprob:
            apo_rprob = eb._pockets_to_rprob(apo_pks_h, geom)
        if apo_pks_h:
            coverage["P2Rank_Apo"] += 1

        # Cached pyKVFinder_Apo on apo_pdb (matches exact eval_blind_2024_2026_v3_6.py settings!)
        kv_pks_h = kv_map.get(nm, [])
        kv_rprob = eb._pockets_to_rprob(kv_pks_h, geom)
        if kv_pks_h:
            coverage["pyKVFinder_Apo"] += 1

        # P2Rank_AFDB (strictly aligned to APO!)
        ts_af = time.time()
        af_pks_apo: list[dict[str, Any]] = []
        af_rprob: dict[int, float] = {}
        af_covered = False
        af_pdb = afdb_map.get(up)
        if af_pdb is not None and (AFDB_P2R_DIR / f"{af_pdb.name}_predictions.csv").exists():
            al = _align_afdb_to_apo(af_pdb, apo_pdb, it["apo_chain"])
            if al is not None:
                R_af, t_af, af_to_apo = al
                af_res, _ = _parse_ca_seq(af_pdb, chain_id=None)
                af_plddt = {(r["chain"], r["resseq"]): r["plddt"] for r in af_res}
                af_raw, af_rp_raw = b2._read_p2rank_outputs(af_pdb, AFDB_P2R_DIR, af_to_apo, min_plddt=70.0, plddt_map=af_plddt)
                af_pks_apo = [
                    {"center": np.asarray(p["center"], dtype=float) @ R_af + t_af, "score": float(p["score"]), "interchain_frac": 0.0}
                    for p in af_raw
                ]
                af_rprob = af_rp_raw if af_rp_raw else eb._pockets_to_rprob(af_pks_apo, geom)
                af_covered = True
                coverage["P2Rank_AFDB"] += 1
        timings["P2Rank_AFDB"] += time.time() - ts_af

        # ESM2_pLM_NN (from local disk cache, zero network!)
        emb, _ = get_cached_esm2_embeddings_with_status(it["seq"], allow_compute=True, use_fp16_gpu=False)
        esm_rprob: dict[int, float] = {}
        if emb is not None and len(emb) == len(all_upos):
            pr = esm_head.predict_proba(emb)
            esm_rprob = {int(u): float(p) for u, p in zip(all_upos, pr)}
            coverage["ESM2_pLM_NN"] += 1

        # EvoPocketRanker_Offline (v3.6.1 frozen) & NoGate
        it_eval = {
            "name": nm, "apo_pks_h": apo_pks_h, "af_pks_h": [], "kv_pks_h": kv_pks_h,
            "rep_pks_h": [], "pred_pks_h": [], "apo_rprob": apo_rprob, "af_rprob": {},
            "kv_rprob": kv_rprob, "rep_rprob": {}, "pred_rprob": {}, "all_upos": all_upos,
        }
        cls = s36._extract_v36_clusters(it_eval, esm_rprob, None, geom, use_diffdock=False)
        pk_on = prod_ranker.rank_multistate_clusters(cls, use_diffdock=False)
        if cls:
            X = np.vstack([np.asarray(c["feat"], dtype=np.float64) for c in cls])
            p_cb = prod_ranker.predict_monomer_cryptic_prob(X, use_diffdock=False)
            pk_off = sorted([{"center": c["center"], "score": float(pr)} for c, pr in zip(cls, p_cb)], key=lambda d: -d["score"])
            coverage["EvoPocketRanker_Offline"] += 1
            coverage["EvoPocketRanker_Offline_NoGate"] += 1
        else:
            pk_off = []
        max_apo = max([float(p["score"]) for p in apo_pks_h] + [0.0])
        n_c2 = sum(1 for p in apo_pks_h[:3] if float(p.get("interchain_frac", 0.0)) >= 0.5)
        is_c2 = (n_c2 >= 1 and max_apo >= 3.0) or (len(apo_pks_h) >= 14 and max_apo >= 12.0)
        rp_ev = prod_ranker.score_residues(
            all_upos, p2rank_apo=apo_rprob, p2rank_afdb={}, esm2_cryptic=esm_rprob,
            kv_apo=kv_rprob, repack_apo={}, pred_apo={}, diffdock_apo=None,
            is_oligomer=is_c2, has_repack=False, use_diffdock=False,
        )

        # Prior version: EvoPocketRanker_v3_5_Base (evopocket_ranker_v3_5.json + v3.3/v3.5 cluster extractor, zero offset)
        ts_35 = time.time()
        cls_35 = s33._extract_v33_clusters(it_eval, esm_rprob, None, geom, use_diffdock=False)
        pk_35 = v35_ranker.rank_multistate_clusters(cls_35, use_diffdock=False)
        rp_35 = v35_ranker.score_residues(
            all_upos, p2rank_apo=apo_rprob, p2rank_afdb={}, esm2_cryptic=esm_rprob,
            kv_apo=kv_rprob, repack_apo={}, pred_apo={}, diffdock_apo=None,
            is_oligomer=is_c2, has_repack=False, use_diffdock=False,
        )
        timings["EvoPocketRanker_v3_5_Base"] += time.time() - ts_35
        if pk_35:
            coverage["EvoPocketRanker_v3_5_Base"] += 1

        # Cached PeSTo & GrASP (exact CPU runs from eval_cache)
        coverage["PeSTo_Apo"] += int(cached.get("coverage", {}).get("PeSTo_Apo", 1))
        coverage["GrASP_Apo"] += int(cached.get("coverage", {}).get("GrASP_Apo", 1))

        # Assemble per-target row (exact raw precision for computed methods + cached PeSTo/GrASP)
        row: dict[str, Any] = {
            "name": nm,
            "uniprot": up,
            "apo_id": it["apo_id"],
            "holo_id": it["holo_id"],
            "lig_ccd": it["lig_ccd"],
            "max_pident_to_prior": it["max_pident_to_prior"],
            "P2Rank_AFDB_covered": af_covered,
        }
        computed_map = {
            "P2Rank_Apo": (apo_pks_h, apo_rprob),
            "P2Rank_AFDB": (af_pks_apo, af_rprob),
            "pyKVFinder_Apo": (kv_pks_h, kv_rprob),
            "ESM2_pLM_NN": ([], esm_rprob),
            "EvoPocketRanker_v3_5_Base": (pk_35, rp_35),
            "EvoPocketRanker_Offline_NoGate": (pk_off, rp_ev),
            "EvoPocketRanker_Offline": (pk_on, rp_ev),
        }
        for m in methods:
            if m in ("PeSTo_Apo", "GrASP_Apo"):
                for k in ("t1_4", "t3_4", "t1_5", "t3_5", "auroc", "auprc"):
                    v = crow[f"{m}_{k}"]
                    full_metrics[m][k].append(float(v) if v is not None else float("nan"))
                    row[f"{m}_{k}"] = v
            else:
                pks_m, rp_m = computed_map[m]
                ev = eb._eval_one_method(pks_m, rp_m, lig, gt_set, all_upos)
                for k in ("t1_4", "t3_4", "t1_5", "t3_5", "auroc", "auprc"):
                    val = ev[k]
                    full_metrics[m][k].append(float(val) if val is not None else float("nan"))
                    row[f"{m}_{k}"] = round(val, 6) if isinstance(val, float) and np.isfinite(val) else val

        # Sanity assert exact match against original eval_cache binary hits for EvoPocketRanker_Offline and P2Rank_Apo
        assert int(row["P2Rank_Apo_t3_4"]) == int(crow["P2Rank_Apo_t3_4"]), f"P2Rank mismatch on {nm}"
        assert int(row["EvoPocketRanker_Offline_t3_4"]) == int(crow["EvoPocketRanker_Offline_t3_4"]), f"Evo mismatch on {nm}"
        per_target_rows.append(row)

    df = pd.DataFrame(per_target_rows)
    df.to_csv(RESULTS_DIR / "blind_2024_2026_per_target_v3_6.csv", index=False)

    # 4. Summary methods (full-panel + covered-only for P2Rank_AFDB)
    summary_methods: dict[str, Any] = {}
    for m in methods:
        t1_4 = np.asarray(full_metrics[m]["t1_4"], dtype=float)
        t3_4 = np.asarray(full_metrics[m]["t3_4"], dtype=float)
        t3_5 = np.asarray(full_metrics[m]["t3_5"], dtype=float)
        aucs = np.asarray(full_metrics[m]["auroc"], dtype=float)
        aps = np.asarray(full_metrics[m]["auprc"], dtype=float)
        if m == "P2Rank_AFDB":
            cov_mask = df["P2Rank_AFDB_covered"].to_numpy(bool)
            n_cov = int(cov_mask.sum())
            summary_methods[m] = {
                "n_targets": len(df),
                "coverage_n": n_cov,
                "wall_s_total": round(timings[m], 2),
                "top1_dca4_hits_covered": int(t1_4[cov_mask].sum()) if n_cov else 0,
                "top3_dca4_hits_covered": int(t3_4[cov_mask].sum()) if n_cov else 0,
                "top3_dca5_hits_covered": int(t3_5[cov_mask].sum()) if n_cov else 0,
                "top1_dca4_pct_covered": round(100.0 * float(t1_4[cov_mask].mean()), 2) if n_cov else None,
                "top3_dca4_pct_covered": round(100.0 * float(t3_4[cov_mask].mean()), 2) if n_cov else None,
                "top3_dca5_pct_covered": round(100.0 * float(t3_5[cov_mask].mean()), 2) if n_cov else None,
                "top3_dca4_pct_all45_missing_as_miss": round(100.0 * float(t3_4.mean()), 2),
                "per_protein_auroc_mean": round(float(np.nanmean(aucs)), 4) if np.isfinite(aucs).any() else None,
                "per_protein_auroc_ci95": _boot_mean_ci(aucs),
                "per_protein_auprc_mean": round(float(np.nanmean(aps)), 4) if np.isfinite(aps).any() else None,
                "per_protein_auprc_ci95": _boot_mean_ci(aps),
            }
        else:
            n_r = int(np.isfinite(aucs).sum())
            summary_methods[m] = {
                "n_targets": len(df),
                "coverage_n": coverage[m],
                "n_with_residue_scores": n_r,
                "wall_s_total": round(timings[m], 2),
                "top1_dca4_hits": int(t1_4.sum()) if m != "ESM2_pLM_NN" else None,
                "top3_dca4_hits": int(t3_4.sum()) if m != "ESM2_pLM_NN" else None,
                "top3_dca5_hits": int(t3_5.sum()) if m != "ESM2_pLM_NN" else None,
                "top1_dca4_pct": round(100.0 * float(t1_4.mean()), 2) if m != "ESM2_pLM_NN" else None,
                "top3_dca4_pct": round(100.0 * float(t3_4.mean()), 2) if m != "ESM2_pLM_NN" else None,
                "top3_dca5_pct": round(100.0 * float(t3_5.mean()), 2) if m != "ESM2_pLM_NN" else None,
                "per_protein_auroc_mean": round(float(np.nanmean(aucs)), 4) if n_r else None,
                "per_protein_auroc_ci95": _boot_mean_ci(aucs),
                "per_protein_auprc_mean": round(float(np.nanmean(aps)), 4) if n_r else None,
                "per_protein_auprc_ci95": _boot_mean_ci(aps),
            }

    # 5. Full-precision paired tests + Holm-Bonferroni across secondary endpoints & comparators
    paired: dict[str, Any] = {}
    comparators = ["P2Rank_Apo", "GrASP_Apo", "PeSTo_Apo", "pyKVFinder_Apo", "P2Rank_AFDB", "EvoPocketRanker_v3_5_Base"]
    off_t1 = np.asarray(full_metrics["EvoPocketRanker_Offline"]["t1_4"], dtype=int)
    off_t3_4 = np.asarray(full_metrics["EvoPocketRanker_Offline"]["t3_4"], dtype=int)
    off_t3_5 = np.asarray(full_metrics["EvoPocketRanker_Offline"]["t3_5"], dtype=int)
    off_auc = np.asarray(full_metrics["EvoPocketRanker_Offline"]["auroc"], dtype=float)
    off_ap = np.asarray(full_metrics["EvoPocketRanker_Offline"]["auprc"], dtype=float)

    for base in comparators:
        if base == "P2Rank_AFDB":
            mask = df["P2Rank_AFDB_covered"].to_numpy(bool)
        else:
            mask = np.ones(len(df), dtype=bool)
        b_t1 = np.asarray(full_metrics[base]["t1_4"], dtype=int)[mask]
        b_t3_4 = np.asarray(full_metrics[base]["t3_4"], dtype=int)[mask]
        b_t3_5 = np.asarray(full_metrics[base]["t3_5"], dtype=int)[mask]
        b_auc = np.asarray(full_metrics[base]["auroc"], dtype=float)[mask]
        b_ap = np.asarray(full_metrics[base]["auprc"], dtype=float)[mask]

        mc1 = _mcnemar_exact_full(off_t1[mask], b_t1)
        mc4 = _mcnemar_exact_full(off_t3_4[mask], b_t3_4)
        mc5 = _mcnemar_exact_full(off_t3_5[mask], b_t3_5)
        n_auc, p_auc = _wilcoxon_full(off_auc[mask], b_auc)
        n_ap, p_ap = _wilcoxon_full(off_ap[mask], b_ap)

        paired[f"Offline_vs_{base}"] = {
            "n_paired_localization": int(mask.sum()),
            "mcnemar_top1_4A": mc1,
            "mcnemar_top3_4A": mc4,
            "mcnemar_top3_5A": mc5,
            "delta_top3_4A_pp_boot95": _boot_diff_full(off_t3_4[mask].astype(float) * 100.0, b_t3_4.astype(float) * 100.0),
            "delta_top1_4A_pp_boot95": _boot_diff_full(off_t1[mask].astype(float) * 100.0, b_t1.astype(float) * 100.0),
            "n_paired_auroc": n_auc,
            "delta_auroc_boot95": _boot_diff_full(off_auc[mask], b_auc),
            "wilcoxon_auroc_p": p_auc,
            "n_paired_auprc": n_ap,
            "delta_auprc_boot95": _boot_diff_full(off_ap[mask], b_ap),
            "wilcoxon_auprc_p": p_ap,
        }

    # Holm-Bonferroni families:
    # (a) Secondary Top-3<=4A comparators (excluding primary P2Rank_Apo): GrASP, PeSTo, pyKVFinder, P2Rank_AFDB, v3.5_Base
    sec_comp_keys = [f"Offline_vs_{b}" for b in ("GrASP_Apo", "PeSTo_Apo", "pyKVFinder_Apo", "P2Rank_AFDB", "EvoPocketRanker_v3_5_Base")]
    sec_t3_p = [paired[k]["mcnemar_top3_4A"]["p"] for k in sec_comp_keys]
    sec_t3_holm = _holm_bonferroni(sec_t3_p)
    for k, hp in zip(sec_comp_keys, sec_t3_holm):
        paired[k]["mcnemar_top3_4A_holm_secondary_comparators"] = hp

    # (b) Secondary endpoints vs primary comparator P2Rank_Apo: Top-3<=5A, Top-1<=4A, AUROC, AUPRC
    p2r_sec_raw = [
        paired["Offline_vs_P2Rank_Apo"]["mcnemar_top3_5A"]["p"],
        paired["Offline_vs_P2Rank_Apo"]["mcnemar_top1_4A"]["p"],
        paired["Offline_vs_P2Rank_Apo"]["wilcoxon_auroc_p"],
        paired["Offline_vs_P2Rank_Apo"]["wilcoxon_auprc_p"],
    ]
    p2r_sec_holm = _holm_bonferroni(p2r_sec_raw)
    paired["Offline_vs_P2Rank_Apo"]["holm_secondary_endpoints_vs_P2Rank_Apo"] = {
        "mcnemar_top3_5A_holm": p2r_sec_holm[0],
        "mcnemar_top1_4A_holm": p2r_sec_holm[1],
        "wilcoxon_auroc_holm": p2r_sec_holm[2],
        "wilcoxon_auprc_holm": p2r_sec_holm[3],
    }

    # (c) Residue AUROC Holm across all 6 comparators
    all_keys = [f"Offline_vs_{b}" for b in comparators]
    auc_holm = _holm_bonferroni([paired[k]["wilcoxon_auroc_p"] for k in all_keys])
    ap_holm = _holm_bonferroni([paired[k]["wilcoxon_auprc_p"] for k in all_keys])
    for k, ha, hp in zip(all_keys, auc_holm, ap_holm):
        paired[k]["wilcoxon_auroc_p_holm6"] = ha
        paired[k]["wilcoxon_auprc_p_holm6"] = hp

    # 6. Post-hoc sensitivity slices (clearly labeled post-hoc!)
    m_df = df.merge(elig_df, on=["name", "uniprot", "apo_id", "holo_id", "lig_ccd"], how="left")
    sens = {
        "warning_post_hoc_only": (
            "Post-hoc sensitivity checks only. Primary inference remains the full N=45 panel; "
            "subset slices do NOT constitute a new independent confirmatory test."
        ),
        "full_N45": _summarize_slice(m_df, "Full_N45", "All 45 independent 2026 targets (primary)"),
        "excl_2_buffers_N43": _summarize_slice(
            m_df[~m_df["is_buffer_ligand"]],
            "Excl_2_Buffers_N43",
            "Excludes 2 crystallographic buffer ligands in holo (9PL7/BTB, 40VE/MPO)",
        ),
        "excl_2_buffers_and_2_comp_cofactors_N41": _summarize_slice(
            m_df[(~m_df["is_buffer_ligand"]) & (~m_df["is_competitive_cofactor_occupied_apo"])],
            "Excl_2_Buffers_2_CompCofactors_N41",
            "Also excludes 2 apo entries occupied at the binding site by a cofactor absent in holo (36YY/ATP 0.54 A, 6RHF/FMN 0.11 A)",
        ),
        "excl_buffers_comp_cofactors_and_glycan_N40": _summarize_slice(
            m_df[(~m_df["is_buffer_ligand"]) & (~m_df["is_competitive_cofactor_occupied_apo"]) & (~m_df["is_glycan_occupied_apo"])],
            "Excl_Buffers_CompCof_Glycan_N40",
            "Also excludes glycan-occupied apo pocket (6TID/FUC 0.02 A, where P2Rank_Apo produced 0 pockets)",
        ),
        "strict_clean_only": _summarize_slice(
            m_df[m_df["eligibility_tier"] == "strict_clean"],
            "Strict_Clean_Only",
            "Excludes buffers, competitive/shared cofactors within 6 A, glycans, apo buffers <3 A, and organometallic cluster",
        ),
    }

    # Check exact CSV-rounded vs full-precision Wilcoxon on P2Rank_Apo for audit clarity
    p2r_csv_rounded = np.round(np.asarray(full_metrics["P2Rank_Apo"]["auroc"], dtype=float), 4)
    evo_csv_rounded = np.round(np.asarray(full_metrics["EvoPocketRanker_Offline"]["auroc"], dtype=float), 4)
    _, p_auc_4dec = _wilcoxon_full(evo_csv_rounded, p2r_csv_rounded)

    out_doc = {
        "version": "3.6.1",
        "evaluation_designation": "dated_internal_protocol_retrospective_external_2026_panel",
        "governance_note": (
            "Although local file timestamps indicate results/pocket_eval_protocol_v3_6.md preceded inference, "
            "the protocol first entered Git in the same commit (9458095) as the evaluation outputs without an "
            "independent pre-evaluation external timestamp/hash. Accordingly, this benchmark is labeled a dated "
            "internal-protocol retrospective external 2026 evaluation rather than pre-registered prospective validation."
        ),
        "protocol": "results/pocket_eval_protocol_v3_6.md",
        "eligibility_audit_csv": "results/blind_2024_2026_eligibility_audit_v3_6.csv",
        "model_config": "data/models/evopocket_ranker_v3_6.json",
        "prior_version_config": "data/models/evopocket_ranker_v3_5.json",
        "n_independent_families": len(df),
        "holo_release_year_range": sorted({str(it.get("holo_release", ""))[:4] for it in items}),
        "max_pident_to_prior_max": float(df["max_pident_to_prior"].max()),
        "p2rank_zero_pocket_targets": elig_df[elig_df["n_p2rank_apo_pockets"] == 0]["name"].tolist(),
        "p2rank_native_residue_scoring_fix_note": (
            "In v3.6.0, eval_blind_2024_2026_v3_6.py approximated P2Rank_Apo residue scores via an 8 A Gaussian kernel "
            "around detected pocket centers (_pockets_to_rprob), leaving B4EH86_6TID_9TH9_A1JWB (0 pockets) missing (44/45) "
            "and depressing P2Rank_Apo AUROC to 0.6564 (vs Evo 0.9097, exact Wilcoxon p = 2.16e-12; 4-decimal CSV approx "
            "p = 1.23e-8; mistakenly rounded to 0.0 and cited as p < 1e-12 in v3.6.0). In v3.6.1, P2Rank_Apo reads P2Rank's "
            "native _residues.csv probabilities across all 45/45 targets (matching CryptoBench, ASBench, and P2Rank_AFDB)."
        ),
        "methods": summary_methods,
        "paired_tests": paired,
        "wilcoxon_p2rank_auroc_4dec_check": p_auc_4dec,
        "post_hoc_sensitivity": sens,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_DIR / "blind_2024_2026_benchmark_v3_6.json").write_text(json.dumps(out_doc, indent=2), encoding="utf-8")

    print("\n=== EXTERNAL 2026 PANEL (N=45, FULL-PRECISION STATS + AFDB + v3.5) ===")
    for m, v in summary_methods.items():
        if m == "P2Rank_AFDB":
            print(f"  {m:32s} cov={v['coverage_n']}/45  T1_4={v['top1_dca4_pct_covered']}%  T3_4={v['top3_dca4_pct_covered']}% ({v['top3_dca4_hits_covered']}/{v['coverage_n']})  AUROC={v['per_protein_auroc_mean']} {v['per_protein_auroc_ci95']}  AUPRC={v['per_protein_auprc_mean']}")
        else:
            print(f"  {m:32s} cov={v['coverage_n']}/45  T1_4={v['top1_dca4_pct']}%  T3_4={v['top3_dca4_pct']}% ({v['top3_dca4_hits']}/45)  AUROC={v['per_protein_auroc_mean']} {v['per_protein_auroc_ci95']}  AUPRC={v['per_protein_auprc_mean']}")
    print("\n=== PAIRED TESTS (EXACT RAW + HOLM) ===")
    for k, v in paired.items():
        print(f"  {k:34s}: n={v['n_paired_localization']} T3_4={v['mcnemar_top3_4A']} holm_sec={v.get('mcnemar_top3_4A_holm_secondary_comparators')} | n_auc={v['n_paired_auroc']} dAUC={v['delta_auroc_boot95']} p_w={v['wilcoxon_auroc_p']:.4e} holm6={v['wilcoxon_auroc_p_holm6']:.4e}")
    print("\n=== POST-HOC SENSITIVITY ===")
    for sk, sv in sens.items():
        if isinstance(sv, dict) and "n_targets" in sv:
            o_m = sv["methods"]["EvoPocketRanker_Offline"]
            p_m = sv["methods"]["P2Rank_Apo"]
            mc = sv["Offline_vs_P2Rank_Apo"]["mcnemar_top3_4A"]
            print(f"  {sk:42s}: n={sv['n_targets']:2d} | Evo={o_m['top3_dca4_hits']}/{sv['n_targets']} ({o_m['top3_dca4_pct']}%) vs P2R={p_m['top3_dca4_hits']}/{sv['n_targets']} ({p_m['top3_dca4_pct']}%) | {mc['wins']}/{mc['losses']} p={mc['p']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
