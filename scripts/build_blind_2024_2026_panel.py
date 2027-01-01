"""Track C.5 (v3.6.0): Construct Pre-Registered Independent Blind 2024-2026 Apo-Holo Panel.

Strictly follows `results/pocket_eval_protocol_v3_6.md` (locked prior to running any predictor):
  - Released 2024-01-01 to 2026-12-17, resolution <= 2.5 A
  - Paired unbound apo + drug-like bound holo (MW 180-650 Da, >=12 heavy atoms, >=5 carbons;
    buffers/ions/cryoprotectants/ubiquitous cofactors strictly excluded)
  - Strictly < 30% BLASTP identity against ALL 751 CryptoBench train + 160 CryptoBench test +
    67 ASBench+Chaperones proteins (verified with NCBI blastp 2.17.0+)
  - Strictly 1 representative per 30% BLASTP protein family cluster (target N = 40-50 families)

Outputs:
  - results/blind_2024_2026_panel_manifest.csv
  - $EVOCHAP_ROOT/work/v3_6/blind_2024_2026/blind_panel_items.pkl
"""
from __future__ import annotations

import json
import pickle
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Superimposer

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evochaperone.config import RESULTS_DIR, WORK_DIR, ensure_dir  # noqa: E402
from evochaperone.structures.rsa import THREE_TO_ONE  # noqa: E402

BLIND_DIR = ensure_dir(WORK_DIR / "v3_6" / "blind_2024_2026")
BLAST_DB = WORK_DIR / "v3_6" / "blast_audit" / "all_up_db"

EXCLUDED_CCDS = {
    "HOH", "DOD", "WAT", "SO4", "PO4", "SUL", "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "P6G",
    "DMS", "DMSO", "MES", "TRS", "EPE", "HEP", "CIT", "ACT", "ACE", "FMT", "MPD", "BME", "DTT",
    "NAG", "NDG", "MAN", "BMA", "FUC", "GAL", "GLC", "SIA", "BGC", "XYP", "FUC", "NGA",
    "ATP", "ADP", "AMP", "ANP", "ACP", "GTP", "GDP", "GMP", "GNP", "GCP", "CTP", "CDP", "UTP", "UDP",
    "NAD", "NAI", "NAP", "NDP", "FAD", "FMN", "HEM", "HEC", "HEA", "SAM", "SAH", "COA", "ACO",
    "PLP", "TPP", "TDP", "BTN", "THF", "FOL", "PQQ", "MGD", "F42", "SF4", "FES", "F3S",
    "MG", "ZN", "CA", "FE", "FE2", "MN", "CU", "CU1", "NA", "K", "CL", "BR", "IOD", "NI", "CO", "CD",
    "HG", "PT", "AU", "AG", "PB", "BA", "SR", "CS", "RB", "LI", "AL", "F", "NH4", "NO3", "CO3", "SCN",
    "UNX", "UNL", "UNK", "MSE", "SEP", "TPO", "PTR", "CSO", "CSD", "MLY", "KCX", "LLP",
    "OLA", "PLM", "STE", "MYR", "CLR", "CHD", "PGV", "PC1", "PEK", "LMT", "BOG", "LDA", "C8E", "DMU",
}


def _rcsb_search_recent_holo(n_rows: int = 2500) -> list[str]:
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2024-01-01T00:00:00Z"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.5}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "chem_comp.formula_weight", "operator": "range", "value": {"from": 180.0, "to": 650.0, "include_lower": True, "include_upper": True}}},
            ],
        },
        "request_options": {"paginate": {"start": 0, "rows": n_rows}, "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "desc"}]},
        "return_type": "entry",
    }
    r = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=q, timeout=30)
    r.raise_for_status()
    return [x["identifier"] for x in r.json().get("result_set", [])]


def _graphql_entry_meta(pdb_ids: list[str]) -> list[dict[str, Any]]:
    query = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        rcsb_accession_info { initial_release_date }
        rcsb_entry_info { resolution_combined }
        polymer_entities {
          entity_poly { pdbx_seq_one_letter_code_can pdbx_strand_id }
          rcsb_polymer_entity_container_identifiers { uniprot_ids }
        }
        nonpolymer_entities {
          nonpolymer_comp {
            chem_comp { id formula_weight name }
            rcsb_chem_comp_info { atom_count_heavy }
          }
        }
      }
    }
    """
    out = []
    for i in range(0, len(pdb_ids), 150):
        batch = pdb_ids[i : i + 150]
        r = requests.post("https://data.rcsb.org/graphql", json={"query": query, "variables": {"ids": batch}}, timeout=30)
        if r.status_code == 200:
            out.extend(r.json().get("data", {}).get("entries") or [])
    return out


def _find_apo_entries_for_uniprot(up: str) -> list[str]:
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "exact_match", "value": up}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.5}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 1}},
            ],
        },
        "request_options": {"paginate": {"start": 0, "rows": 15}, "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}]},
        "return_type": "entry",
    }
    try:
        r = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=q, timeout=15)
        if r.status_code == 200 and r.text.strip():
            return [x["identifier"] for x in r.json().get("result_set", [])]
    except Exception:
        pass
    return []


def _download_cif(pdb_id: str, dst: Path) -> Path | None:
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    try:
        r = requests.get(f"https://files.rcsb.org/download/{pdb_id.upper()}.cif", timeout=25)
        if r.status_code == 200 and len(r.content) > 1000:
            dst.write_bytes(r.content)
            return dst
    except Exception:
        pass
    return None


def _extract_chain_ca_and_seq(model, chain_id: str | None = None):
    best_ch = None
    best_len = -1
    for ch in model:
        if chain_id and ch.id != chain_id:
            continue
        res_ca = {}
        for res in ch:
            if res.id[0] == " " and "CA" in res and res.get_resname().upper() in THREE_TO_ONE:
                res_ca[int(res.id[1])] = (THREE_TO_ONE[res.get_resname().upper()], res["CA"])
        if len(res_ca) > best_len:
            best_len = len(res_ca)
            best_ch = (ch.id, res_ca)
    return best_ch


def _prepare_pair_geometry(up: str, apo_id: str, holo_id: str, lig_ccd: str) -> dict[str, Any] | None:
    cif_dir = ensure_dir(BLIND_DIR / "cifs")
    pdb_dir = ensure_dir(BLIND_DIR / "apo_pdbs")
    apo_cif = _download_cif(apo_id, cif_dir / f"{apo_id}.cif")
    holo_cif = _download_cif(holo_id, cif_dir / f"{holo_id}.cif")
    if not apo_cif or not holo_cif:
        return None
    if apo_cif.stat().st_size > 6_000_000 or holo_cif.stat().st_size > 6_000_000:
        return None
    parser = MMCIFParser(QUIET=True)
    try:
        m_apo = parser.get_structure("apo", str(apo_cif))[0]
        m_holo = parser.get_structure("holo", str(holo_cif))[0]
    except Exception:
        return None

    # Find holo ligand heavy atoms (>= 12 heavy, >= 5 carbons) and nearest protein chain
    lig_coords = None
    for ch in m_holo:
        for res in ch:
            if res.get_resname().strip().upper() == lig_ccd.upper() and res.id[0] != " ":
                atoms = [a for a in res.get_atoms() if not str(a.element or a.get_name()[0]).upper().startswith("H")]
                n_c = sum(1 for a in atoms if str(a.element or a.get_name()[0]).upper() == "C")
                if len(atoms) >= 12 and n_c >= 5:
                    lig_coords = np.array([a.get_coord() for a in atoms], dtype=np.float64)
                    break
        if lig_coords is not None:
            break
    if lig_coords is None:
        return None

    # Pick holo chain closest to ligand
    holo_ch_id, holo_res = None, {}
    best_d = 1e9
    for ch in m_holo:
        rc = {}
        pts = []
        for res in ch:
            if res.id[0] == " " and "CA" in res and res.get_resname().upper() in THREE_TO_ONE:
                rc[int(res.id[1])] = (THREE_TO_ONE[res.get_resname().upper()], res["CA"])
                pts.append(res["CA"].get_coord())
        if len(rc) < 60:
            continue
        dmin = float(np.min(np.linalg.norm(np.asarray(pts)[:, None, :] - lig_coords[None, :, :], axis=-1)))
        if dmin < best_d:
            best_d = dmin
            holo_ch_id, holo_res = ch.id, rc
    if not holo_ch_id or best_d > 8.0:
        return None

    apo_best = _extract_chain_ca_and_seq(m_apo)
    if not apo_best:
        return None
    apo_ch_id, apo_res = apo_best

    # Common residue numbers with identical amino acid
    common = sorted(k for k in (set(apo_res) & set(holo_res)) if apo_res[k][0] == holo_res[k][0])
    cov = len(common) / max(min(len(apo_res), len(holo_res)), 1)
    if len(common) < 60 or cov < 0.80:
        return None

    sup = Superimposer()
    sup.set_atoms([apo_res[k][1] for k in common], [holo_res[k][1] for k in common])
    rmsd = float(sup.rms)
    if rmsd >= 4.0:
        return None
    rot, tran = sup.rotran
    lig_on_apo = lig_coords @ rot + tran

    # Verify apo has ZERO drug-like organic HETATM within 6.0 A of superimposed holo ligand
    for ch in m_apo:
        for res in ch:
            rn = res.get_resname().strip().upper()
            if res.id[0] == " " or rn in EXCLUDED_CCDS:
                continue
            pts = [a.get_coord() for a in res.get_atoms() if not str(a.element or a.get_name()[0]).upper().startswith("H")]
            if len(pts) >= 8:
                dmin = float(np.min(np.linalg.norm(np.asarray(pts)[:, None, :] - lig_on_apo[None, :, :], axis=-1)))
                if dmin < 6.0:
                    return None

    # Save clean protein-only apo PDB (standard residues only, single-letter chains)
    apo_pdb = pdb_dir / f"{up}_{apo_id}.pdb"
    io = PDBIO()

    class _ProtOnly:
        def accept_model(self, model): return model.id == 0
        def accept_chain(self, chain): return len(str(chain.id)) == 1
        def accept_residue(self, res): return res.id[0] == " " and res.get_resname().upper() in THREE_TO_ONE
        def accept_atom(self, atom): return not str(atom.element or atom.get_name()[0]).upper().startswith("H")

    io.set_structure(m_apo)
    io.save(str(apo_pdb), _ProtOnly())

    # Extract ground-truth binding residues (heavy atom <= 4.0 A from lig_on_apo) on apo_ch_id
    all_upos = sorted(apo_res.keys())
    gt_upos = []
    for res in m_apo[apo_ch_id]:
        if res.id[0] != " " or res.get_resname().upper() not in THREE_TO_ONE:
            continue
        pts = [a.get_coord() for a in res.get_atoms() if not str(a.element or a.get_name()[0]).upper().startswith("H")]
        if pts:
            dmin = float(np.min(np.linalg.norm(np.asarray(pts)[:, None, :] - lig_on_apo[None, :, :], axis=-1)))
            if dmin <= 4.0:
                gt_upos.append(int(res.id[1]))
    if len(gt_upos) < 5:
        return None

    seq_apo = "".join(apo_res[k][0] for k in all_upos)
    return {
        "name": f"{up}_{apo_id}_{holo_id}_{lig_ccd}",
        "uniprot": up,
        "apo_id": apo_id.lower(),
        "apo_chain": apo_ch_id,
        "holo_id": holo_id.lower(),
        "holo_chain": holo_ch_id,
        "lig_ccd": lig_ccd.upper(),
        "n_lig_heavy": int(len(lig_on_apo)),
        "align_rmsd_A": round(rmsd, 3),
        "align_cov": round(cov, 3),
        "n_chains_apo": sum(1 for ch in m_apo if len(str(ch.id)) == 1 and any(r.id[0] == " " for r in ch)),
        "apo_pdb": str(apo_pdb),
        "seq": seq_apo,
        "all_upos": all_upos,
        "gt_upos": sorted(set(gt_upos)),
        "lig_atoms": lig_on_apo.astype(np.float32),
    }


def main() -> int:
    t0 = time.time()
    blastp_bin = shutil.which("blastp")
    makeblastdb_bin = shutil.which("makeblastdb")
    assert blastp_bin and makeblastdb_bin and Path(f"{BLAST_DB}.pin").exists(), "Run audit_pocket_splits_v3_6.py first."

    print("[Blind2024-2026] Querying RCSB PDB for 2024-2026 high-res drug-like holo structures...", flush=True)
    holo_ids = _rcsb_search_recent_holo(n_rows=3500)
    print(f"  Retrieved {len(holo_ids)} candidate holo PDB IDs", flush=True)
    meta = _graphql_entry_meta(holo_ids)

    # Filter to single-UniProt entries with a valid drug-like non-excluded CCD ligand
    cand_by_up: dict[str, dict[str, Any]] = {}
    for e in meta:
        pe = (e.get("polymer_entities") or [])
        if len(pe) != 1:
            continue
        ups = (pe[0].get("rcsb_polymer_entity_container_identifiers") or {}).get("uniprot_ids") or []
        seq = (pe[0].get("entity_poly") or {}).get("pdbx_seq_one_letter_code_can") or ""
        if len(ups) != 1 or not seq or len(seq) < 80 or len(seq) > 950:
            continue
        up = str(ups[0]).strip()
        if up in cand_by_up:
            continue
        best_lig = None
        for npe in (e.get("nonpolymer_entities") or []):
            nc = npe.get("nonpolymer_comp") or {}
            cc = nc.get("chem_comp") or {}
            ci = nc.get("rcsb_chem_comp_info") or {}
            cid = str(cc.get("id") or "").upper()
            fw = float(cc.get("formula_weight") or 0.0)
            nh = int(ci.get("atom_count_heavy") or 0)
            if cid and cid not in EXCLUDED_CCDS and 180.0 <= fw <= 650.0 and nh >= 12:
                best_lig = (cid, fw, nh)
                break
        if best_lig:
            res_l = (e.get("rcsb_entry_info") or {}).get("resolution_combined") or [9.9]
            cand_by_up[up] = {
                "uniprot": up,
                "holo_id": str(e["rcsb_id"]).upper(),
                "holo_release": str((e.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10],
                "holo_res_A": float(res_l[0]),
                "lig_ccd": best_lig[0],
                "lig_mw": round(best_lig[1], 1),
                "lig_heavy": best_lig[2],
                "seq": seq,
            }
    print(f"  Unique UniProts with valid 2024-2026 drug-like holo: {len(cand_by_up)}", flush=True)

    # BLASTP screen against ALL 751+160+67 prior proteins (< 30% identity strictly enforced!)
    q_fa = BLIND_DIR / "cand_2024_2026.fasta"
    with q_fa.open("w", encoding="utf-8") as fh:
        for up, d in sorted(cand_by_up.items()):
            fh.write(f">{up}\n{d['seq']}\n")
    hit_tsv = BLIND_DIR / "cand_vs_prior_blastp.tsv"
    subprocess.run(
        [
            blastp_bin, "-query", str(q_fa), "-db", str(BLAST_DB),
            "-evalue", "1e-3", "-max_target_seqs", "50", "-num_threads", "4",
            "-outfmt", "6 qseqid sseqid pident length qlen slen qcovs bitscore evalue",
            "-out", str(hit_tsv),
        ],
        check=True,
    )
    excluded_hom = set()
    max_pid_prior: dict[str, float] = defaultdict(float)
    for ln in hit_tsv.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        q, s, pid, aln, ql, sl, qcov, bits, ev = ln.split("\t")
        pid_f, aln_i, qcov_f = float(pid), int(aln), float(qcov)
        cov_min = min(aln_i / max(int(ql), 1), aln_i / max(int(sl), 1)) * 100.0
        if cov_min >= 50.0 or (qcov_f >= 50.0 and aln_i >= 50) or aln_i >= 60:
            max_pid_prior[q] = max(max_pid_prior[q], pid_f)
            if pid_f >= 30.0:
                excluded_hom.add(q)

    novel_ups = [u for u in sorted(cand_by_up) if u not in excluded_hom]
    print(f"  Strictly <30% BLASTP identity to ALL prior datasets: {len(novel_ups)} / {len(cand_by_up)}", flush=True)

    # Cluster novel_ups all-vs-all at 30% identity to enforce 1 target per protein family!
    nov_fa = BLIND_DIR / "novel_2024_2026.fasta"
    with nov_fa.open("w", encoding="utf-8") as fh:
        for up in novel_ups:
            fh.write(f">{up}\n{cand_by_up[up]['seq']}\n")
    nov_db = BLIND_DIR / "novel_db"
    subprocess.run([makeblastdb_bin, "-in", str(nov_fa), "-dbtype", "prot", "-out", str(nov_db)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    nov_tsv = BLIND_DIR / "novel_self_blastp.tsv"
    subprocess.run(
        [
            blastp_bin, "-query", str(nov_fa), "-db", str(nov_db),
            "-evalue", "1e-3", "-max_target_seqs", "50", "-num_threads", "4",
            "-outfmt", "6 qseqid sseqid pident length qlen slen qcovs bitscore evalue",
            "-out", str(nov_tsv),
        ],
        check=True,
    )
    adj: dict[str, set[str]] = defaultdict(set)
    for ln in nov_tsv.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        q, s, pid, aln, ql, sl, qcov, bits, ev = ln.split("\t")
        if q != s and float(pid) >= 30.0 and (int(aln) >= 50):
            adj[q].add(s)
            adj[s].add(q)

    # Search for unbound apo partner for novel UniProts (stop once we have 48 verified independent families)
    print("  Searching RCSB for paired unbound apo structures across novel families...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        apo_lists = dict(zip(novel_ups[:350], ex.map(_find_apo_entries_for_uniprot, novel_ups[:350])))

    # Fetch nonpolymer metadata for candidate apo PDBs
    all_apo_cands = sorted({pid for lst in apo_lists.values() for pid in lst})
    apo_meta = {str(e["rcsb_id"]).upper(): e for e in _graphql_entry_meta(all_apo_cands)}

    def _is_clean_apo(pdb_id: str) -> bool:
        e = apo_meta.get(pdb_id.upper())
        if not e:
            return False
        for npe in (e.get("nonpolymer_entities") or []):
            cc = (npe.get("nonpolymer_comp") or {}).get("chem_comp") or {}
            ci = (npe.get("nonpolymer_comp") or {}).get("rcsb_chem_comp_info") or {}
            cid = str(cc.get("id") or "").upper()
            nh = int(ci.get("atom_count_heavy") or 0)
            if cid and cid not in EXCLUDED_CCDS and nh >= 8:
                return False
        return True

    verified_items: list[dict[str, Any]] = []
    used_fams: set[str] = set()
    target_n = 45
    for up in novel_ups[:350]:
        if len(verified_items) >= target_n:
            break
        if up in used_fams:
            continue
        d = cand_by_up[up]
        clean_apos = [p for p in apo_lists.get(up, []) if p.upper() != d["holo_id"] and _is_clean_apo(p)]
        if not clean_apos:
            continue
        for apo_id in clean_apos[:2]:
            item = _prepare_pair_geometry(up, apo_id, d["holo_id"], d["lig_ccd"])
            if item is not None:
                item["holo_release"] = d["holo_release"]
                item["holo_res_A"] = d["holo_res_A"]
                item["apo_res_A"] = float(((apo_meta[apo_id.upper()].get("rcsb_entry_info") or {}).get("resolution_combined") or [9.9])[0])
                item["lig_mw"] = d["lig_mw"]
                item["max_pident_to_prior"] = round(max_pid_prior.get(up, 0.0), 2)
                verified_items.append(item)
                # Mark entire 30% sequence-family neighborhood as used
                used_fams.add(up)
                used_fams.update(adj.get(up, set()))
                print(f"  [{len(verified_items):2d}/{target_n}] {up} apo={apo_id} holo={d['holo_id']} lig={d['lig_ccd']} (MW={d['lig_mw']}) rmsd={item['align_rmsd_A']}A prior_id={item['max_pident_to_prior']}%", flush=True)
                break

    with (BLIND_DIR / "blind_panel_items.pkl").open("wb") as fh:
        pickle.dump(verified_items, fh)

    man_rows = [{k: v for k, v in it.items() if k not in ("lig_atoms", "all_upos", "gt_upos", "seq")} | {"n_gt_res": len(it["gt_upos"]), "seq_len": len(it["seq"])} for it in verified_items]
    man_df = pd.DataFrame(man_rows)
    man_df.to_csv(RESULTS_DIR / "blind_2024_2026_panel_manifest.csv", index=False)
    print(f"[Blind2024-2026 DONE] Verified {len(verified_items)} strictly <30% family-disjoint apo-holo pairs in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
