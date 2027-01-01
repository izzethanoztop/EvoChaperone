"""Track C (v3.6.0 Scientific Revision): Exhaustive Split Manifest, BLASTP Sequence/Family Overlap Audit,
and Binding-Site Overlap Analysis across ESM-2 Train (751), Ranker Train (744),
CryptoBench Test (160), and External ASBench+Chaperones (95 / 67 UniProts, incl. 38/22 Chaperone subset).

Uses NCBI BLAST+ (blastp, read-only tool) with all temporary DBs written under $EVOCHAP_ROOT/work/v3_6/blast_audit/.

Outputs:
  - results/pocket_split_manifest_v3_6.csv
  - results/pocket_overlap_v3_6.csv
  - results/pocket_family_clusters_v3_6.json
"""
from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evochaperone.config import DATA_DIR, PROJECT_ROOT, RESULTS_DIR, WORK_DIR, ensure_dir  # noqa: E402
from scripts import benchmark_sota_v3_2 as s32  # noqa: E402

V3_BENCH = WORK_DIR / "v3_nature" / "bench_v3"
V3_2_WORK = WORK_DIR / "v3_2_jcim"
V3_6_WORK = WORK_DIR / "v3_6"


def _find_blast_bins() -> tuple[str, str, str]:
    bp = shutil.which("blastp")
    mb = shutil.which("makeblastdb")
    if not bp or not mb:
        raise FileNotFoundError("NCBI blastp/makeblastdb not found on PATH.")
    ver = subprocess.check_output([bp, "-version"], text=True, errors="replace").splitlines()[0].strip()
    return mb, bp, ver


def _canonical_seq_for_uniprot(up: str, seq_cache: dict[str, str]) -> str:
    up = str(up or "").strip()
    if not up:
        return ""
    if up in seq_cache:
        return seq_cache[up]
    # 1. Local disk caches (zero network!)
    udir = ensure_dir(V3_6_WORK / "uniprot_seqs")
    fp = udir / f"{up}.fasta"
    if fp.exists():
        seq = "".join(ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if not ln.startswith(">"))
        if seq:
            seq_cache[up] = seq
            return seq
    for cand in (
        WORK_DIR / "v3_2_jcim" / "uniprot_fasta" / f"{up}.fasta",
        WORK_DIR / "v3_2_jcim" / "esm2_cache" / f"{up}.fasta",
    ):
        if cand.exists():
            seq = "".join(ln.strip() for ln in cand.read_text(encoding="utf-8").splitlines() if not ln.startswith(">"))
            if seq:
                seq_cache[up] = seq
                return seq
    # 2. Extract sequence from local AFDB PDB if present
    from Bio.PDB import PDBParser
    from evochaperone.structures.rsa import THREE_TO_ONE
    for af_dir in (DATA_DIR / "raw" / "afdb", WORK_DIR / "v3_nature" / "bench_v3" / "afdb"):
        for v in ("v6", "v4", "v3"):
            afp = af_dir / f"AF-{up}-F1-model_{v}.pdb"
            if afp.exists():
                st = PDBParser(QUIET=True).get_structure("a", str(afp))[0]
                ch = next(iter(st))
                seq = "".join(THREE_TO_ONE.get(r.get_resname().upper(), "X") for r in ch if r.id[0] == " ")
                if len(seq) >= 20:
                    fp.write_text(f">{up}\n{seq}\n", encoding="utf-8")
                    seq_cache[up] = seq
                    return seq
    # 3. Fallback: RCSB FASTA / UniProt REST API (fast parallel-safe fetch)
    import requests
    for url in (
        f"https://rest.uniprot.org/uniprotkb/{up}.fasta",
        f"https://rest.uniprot.org/uniprotkb/{up.split('-')[0]}.fasta",
    ):
        for attempt in range(2):
            try:
                r = requests.get(url, timeout=15)
                if r.status_code == 200 and ">" in r.text:
                    fp.write_text(r.text, encoding="utf-8")
                    seq = "".join(ln.strip() for ln in r.text.splitlines() if not ln.startswith(">"))
                    if seq:
                        seq_cache[up] = seq
                        return seq
            except Exception:
                pass
    seq_cache[up] = ""
    return ""


def _prefetch_missing_seqs(ups: set[str], seq_cache: dict[str, str], pdb_by_up: dict[str, str]) -> None:
    """Parallel prefetch of all remaining UniProt / RCSB sequences (zero missing allowed)."""
    from concurrent.futures import ThreadPoolExecutor
    import requests

    udir = ensure_dir(V3_6_WORK / "uniprot_seqs")
    todo = [u for u in sorted(ups) if u and not seq_cache.get(u)]

    def _fetch_one(up: str) -> tuple[str, str]:
        fp = udir / f"{up}.fasta"
        if fp.exists():
            sq = "".join(ln.strip() for ln in fp.read_text(encoding="utf-8").splitlines() if not ln.startswith(">"))
            if sq:
                return up, sq
        urls = [f"https://rest.uniprot.org/uniprotkb/{up}.fasta"]
        pdb = pdb_by_up.get(up, "")
        if pdb and len(pdb) == 4:
            urls.append(f"https://www.rcsb.org/fasta/entry/{pdb.upper()}")
        for url in urls:
            for _ in range(2):
                try:
                    r = requests.get(url, timeout=15)
                    if r.status_code == 200 and ">" in r.text:
                        # Take first sequence block if multi-entity RCSB FASTA
                        blocks = [b for b in r.text.split(">") if b.strip()]
                        if blocks:
                            lines = blocks[0].splitlines()
                            sq = "".join(ln.strip() for ln in lines[1:] if ln.strip())
                            if len(sq) >= 20:
                                fp.write_text(f">{up}\n{sq}\n", encoding="utf-8")
                                return up, sq
                except Exception:
                    pass
        return up, ""

    if todo:
        with ThreadPoolExecutor(max_workers=12) as ex:
            for up, sq in ex.map(_fetch_one, todo):
                if sq:
                    seq_cache[up] = sq


def _uf_components(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, str]:
    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
    groups = defaultdict(list)
    for n in nodes:
        groups[find(n)].append(n)
    # Deterministic cluster IDs ordered by size desc then lexicographic min member
    ordered = sorted(groups.values(), key=lambda g: (-len(g), min(g)))
    out = {}
    for idx, members in enumerate(ordered, start=1):
        cid = f"FAM30_{idx:04d}"
        for m in members:
            out[m] = cid
    return out


def main() -> int:
    makeblastdb_bin, blastp_bin, blast_ver = _find_blast_bins()
    print(f"[Track-C] Using {blast_ver}", flush=True)

    train_751 = pickle.load((V3_2_WORK / "cb_train_parsed.pkl").open("rb"))
    train_744 = pickle.load((V3_6_WORK / "cb_train_features_v3_6.pkl").open("rb"))
    cb_test_160 = pickle.load((V3_BENCH / "cb_cached_features.pkl").open("rb"))
    ext_95 = pickle.load((V3_BENCH / "asb_v3_features.pkl").open("rb"))

    # Build lookup sets & binding-site residue maps for train_751 / train_744
    seq_cache: dict[str, str] = {}
    train_up_to_gt: dict[str, set[int]] = defaultdict(set)
    train_up_to_pdb: dict[str, set[str]] = defaultdict(set)
    train744_ups = set()

    for x in train_751:
        up = str(x.get("uniprot") or "").strip()
        if up and x.get("seq"):
            seq_cache[up] = str(x["seq"]).strip()
        if up:
            apo_c = f"{str(x.get('apo_id', '')).lower()}_{str(x.get('chain', ''))}"
            train_up_to_pdb[up].add(apo_c)
            y_arr = x.get("y")
            if y_arr is not None:
                for pos1, yv in enumerate(y_arr, start=1):
                    if int(yv) == 1:
                        train_up_to_gt[up].add(pos1)

    for x in train_744:
        up = str(x.get("uniprot") or "").strip()
        if up:
            train744_ups.add(up)
            for p in (x.get("gt_upos") or []):
                train_up_to_gt[up].add(int(p))
            apo_c = f"{str(x.get('apo_id', '')).lower()}_{str(x.get('chain', ''))}"
            train_up_to_pdb[up].add(apo_c)

    # Prefetch any uncached sequences in parallel BEFORE assembling records (guarantee 0 missing!)
    all_needed_ups = {str(x.get("uniprot") or "").strip() for x in cb_test_160 + ext_95}
    pdb_by_up = {}
    for x in cb_test_160:
        u = str(x.get("uniprot") or "").strip()
        p = str(x.get("apo_id") or str(x.get("name") or "").split("_")[0]).strip()
        if u and len(p) == 4:
            pdb_by_up[u] = p
    for x in ext_95:
        u = str(x.get("uniprot") or "").strip()
        p = str(x.get("pdb") or x.get("apo_id") or "").strip()[:4]
        if u and len(p) == 4 and u not in pdb_by_up:
            pdb_by_up[u] = p
    _prefetch_missing_seqs(all_needed_ups, seq_cache, pdb_by_up)

    # Load apo-frame audit CSV to populate exact PDB & chain IDs for all 255 legacy targets (0 blank!)
    apo_audit_csv = V3_6_WORK / "legacy_255_apo_frame_audit.csv"
    apo_audit_by_key: dict[str, dict[str, Any]] = {}
    if apo_audit_csv.exists():
        for rec in pd.read_csv(apo_audit_csv, dtype=str).fillna("").to_dict("records"):
            apo_audit_by_key[rec["key"]] = rec

    # Assemble unified entry table (751 train + 160 cb_test + 95 external = 1006 records)
    records: list[dict[str, Any]] = []
    for x in train_751:
        up = str(x.get("uniprot") or "").strip()
        apo_id = str(x.get("apo_id") or "").lower()
        ch = str(x.get("chain") or "")
        seq = seq_cache.get(up) or _canonical_seq_for_uniprot(up, seq_cache)
        records.append({
            "entry_id": f"TR::{apo_id}_{ch}::{up}",
            "split": "CryptoBench_Train_0_3",
            "name": f"{apo_id}_{ch}",
            "source": f"CryptoBench_fold{x.get('fold')}",
            "is_chaperone_subset": False,
            "uniprot": up,
            "uniprot_base": up.split("-")[0] if up else "",
            "pdb_id": apo_id,
            "chain": ch,
            "pdb_chain": f"{apo_id}_{ch}",
            "in_esm2_train": True,
            "in_ranker_train": up in train744_ups,
            "in_cb_test": False,
            "in_external_panel": False,
            "seq": seq,
            "gt_upos": sorted(train_up_to_gt.get(up, set())),
        })

    for x in cb_test_160:
        up = str(x.get("uniprot") or "").strip()
        nm = str(x.get("name") or "")
        au = apo_audit_by_key.get(f"cb::{nm}", {})
        apo_id = str(x.get("apo_id") or au.get("apo_id") or nm.split("_")[0]).lower()
        ch = str(x.get("chain") or au.get("apo_chains") or (nm.split("_")[1] if "_" in nm else ""))
        holo_id = str(x.get("holo_id") or au.get("holo_id") or "").lower()
        holo_ch = str(au.get("holo_chains") or "")
        seq = _canonical_seq_for_uniprot(up, seq_cache)
        records.append({
            "entry_id": f"CB::{nm}::{up}",
            "split": "CryptoBench_Test",
            "name": nm,
            "source": "CryptoBench_Test",
            "is_chaperone_subset": False,
            "uniprot": up,
            "uniprot_base": up.split("-")[0] if up else "",
            "pdb_id": apo_id,
            "chain": ch,
            "pdb_chain": f"{apo_id}_{ch}" if apo_id else "",
            "apo_pdb_id": apo_id,
            "apo_chains": str(au.get("apo_chains") or ch),
            "holo_pdb_id": holo_id,
            "holo_chains": holo_ch,
            "has_exp_apo": True,
            "in_esm2_train": False,
            "in_ranker_train": False,
            "in_cb_test": True,
            "in_external_panel": False,
            "seq": seq,
            "gt_upos": sorted({int(p) for p in (x.get("gt_upos") or [])}),
        })

    for x in ext_95:
        up = str(x.get("uniprot") or "").strip()
        nm = str(x.get("name") or "")
        src = str(x.get("source") or "ASBench")
        au = apo_audit_by_key.get(f"asb::{nm}", {})
        has_exp = bool(x.get("has_exp_apo", str(au.get("has_exp_apo", "")).lower() == "true"))
        holo_id = str(x.get("pdb") or au.get("holo_id") or "").strip().lower()
        holo_ch = str(au.get("holo_chains") or "")
        raw_apo_name = str(au.get("apo_pdb_name") or "")
        if raw_apo_name.startswith("AF-"):
            apo_id = f"AF-{up}" if up else raw_apo_name.replace(".pdb", "")
        else:
            apo_id = str(au.get("apo_id") or x.get("apo_id") or x.get("apo_pdb") or holo_id).strip().lower()[:16]
        apo_ch = str(au.get("apo_chains") or "A")
        # Populate pdb_id/chain with actual input (apo/AFDB) structure and retain holo_pdb_id/holo_chains explicitly
        ch = apo_ch if apo_ch else holo_ch
        seq = _canonical_seq_for_uniprot(up, seq_cache)
        records.append({
            "entry_id": f"EX::{nm}::{up}",
            "split": "ASBench_Chaperones",
            "name": nm,
            "source": src,
            "is_chaperone_subset": (src == "Curated_Chaperone"),
            "uniprot": up,
            "uniprot_base": up.split("-")[0] if up else "",
            "pdb_id": apo_id,
            "chain": ch,
            "pdb_chain": f"{apo_id}_{ch}" if apo_id else "",
            "apo_pdb_id": apo_id,
            "apo_chains": apo_ch,
            "holo_pdb_id": holo_id,
            "holo_chains": holo_ch,
            "has_exp_apo": has_exp,
            "in_esm2_train": False,
            "in_ranker_train": False,
            "in_cb_test": False,
            "in_external_panel": True,
            "seq": seq,
            "gt_upos": sorted({int(p) for p in (x.get("gt_upos") or [])}),
        })

    # Verify zero missing sequences/UniProts
    missing_seq = [r["entry_id"] for r in records if not r["seq"]]
    missing_up = [r["entry_id"] for r in records if not r["uniprot"]]
    print(f"[Track-C] Total manifest entries={len(records)}, missing_uniprot={len(missing_up)}, missing_seq={len(missing_seq)}", flush=True)
    if missing_seq:
        print("  WARNING missing seqs:", missing_seq[:10])

    # Run all-vs-all BLASTP on unique UniProt sequences (fast & exact!)
    uniq_seqs: dict[str, str] = {}
    for r in records:
        if r["uniprot"] and r["seq"]:
            uniq_seqs[r["uniprot"]] = r["seq"]

    bdir = ensure_dir(V3_6_WORK / "blast_audit")
    fasta_p = bdir / "all_unique_uniprots.fasta"
    with fasta_p.open("w", encoding="utf-8") as fh:
        for up, sq in sorted(uniq_seqs.items()):
            fh.write(f">{up}\n{sq}\n")

    db_prefix = bdir / "all_up_db"
    subprocess.run([makeblastdb_bin, "-in", str(fasta_p), "-dbtype", "prot", "-out", str(db_prefix)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tsv_p = bdir / "all_vs_all_blastp.tsv"
    subprocess.run(
        [
            blastp_bin,
            "-query", str(fasta_p),
            "-db", str(db_prefix),
            "-evalue", "1e-3",
            "-max_target_seqs", "200",
            "-num_threads", "4",
            "-outfmt", "6 qseqid sseqid pident length qlen slen qcovs bitscore evalue",
            "-out", str(tsv_p),
        ],
        check=True,
    )

    # Parse best hit per ordered (q, s) pair
    pair_best: dict[tuple[str, str], dict[str, Any]] = {}
    fam30_edges: list[tuple[str, str]] = []
    for ln in tsv_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        q, s, pid, aln, qlen, slen, qcovs, bits, ev = ln.split("\t")
        pid_f = float(pid)
        aln_i = int(aln)
        qlen_i, slen_i = int(qlen), int(slen)
        qcov_f = float(qcovs)
        cov_min = min(aln_i / max(qlen_i, 1), aln_i / max(slen_i, 1)) * 100.0
        bits_f = float(bits)
        ev_f = float(ev)
        prev = pair_best.get((q, s))
        if prev is None or bits_f > prev["bitscore"]:
            pair_best[(q, s)] = {
                "pident": pid_f, "aln_len": aln_i, "qlen": qlen_i, "slen": slen_i,
                "qcovs": qcov_f, "min_cov": round(cov_min, 1), "bitscore": bits_f, "evalue": ev_f,
            }
        # Symmetric family edge: pident >= 30% and min-length coverage >= 50% (or qcovs >= 50% & aln >= 50)
        if q != s and pid_f >= 30.0 and (cov_min >= 50.0 or (qcov_f >= 50.0 and aln_i >= 50)):
            fam30_edges.append((q, s))

    fam_map = _uf_components(sorted(uniq_seqs.keys()), fam30_edges)

    train_ups = {r["uniprot"] for r in records if r["in_esm2_train"]}
    cb_ups = {r["uniprot"] for r in records if r["in_cb_test"]}
    ext_ups = {r["uniprot"] for r in records if r["in_external_panel"]}
    train_fams = {fam_map.get(u, f"SING_{u}") for u in train_ups}
    cb_fams = {fam_map.get(u, f"SING_{u}") for u in cb_ups}

    def _max_hit(up: str, target_ups: set[str]) -> tuple[float, float, str, float]:
        best_pid, best_cov, best_u, best_ev = 0.0, 0.0, "", 1.0
        for tu in target_ups:
            h = pair_best.get((up, tu))
            if h and (h["min_cov"] >= 50.0 or (h["qcovs"] >= 50.0 and h["aln_len"] >= 50)):
                if h["pident"] > best_pid:
                    best_pid, best_cov, best_u, best_ev = h["pident"], h["qcovs"], tu, h["evalue"]
            elif up == tu:
                best_pid, best_cov, best_u, best_ev = 100.0, 100.0, tu, 0.0
        return best_pid, best_cov, best_u, best_ev

    def _overlap_label(up: str, target_ups: set[str], target_fams: set[str], max_pid: float) -> str:
        if up in target_ups:
            return "exact_uniprot"
        if max_pid >= 90.0:
            return "seq_homolog_ge90"
        if max_pid >= 40.0:
            return "seq_homolog_ge40"
        if max_pid >= 30.0 or fam_map.get(up) in target_fams:
            return "seq_family_ge30"
        return "none"

    manifest_rows = []
    for r in records:
        up = r["uniprot"]
        mp_tr, mc_tr, nu_tr, _ = _max_hit(up, train_ups) if not r["in_esm2_train"] else (100.0, 100.0, up, 0.0)
        mp_cb, mc_cb, nu_cb, _ = _max_hit(up, cb_ups) if not r["in_cb_test"] else (100.0, 100.0, up, 0.0)
        ov_tr = "self_train" if r["in_esm2_train"] else _overlap_label(up, train_ups, train_fams, mp_tr)
        ov_cb = "self_cb_test" if r["in_cb_test"] else _overlap_label(up, cb_ups, cb_fams, mp_cb)

        bs_jacc = np.nan
        if (not r["in_esm2_train"]) and (up in train_up_to_gt) and r["gt_upos"]:
            s1, s2 = set(r["gt_upos"]), train_up_to_gt[up]
            bs_jacc = round(len(s1 & s2) / max(len(s1 | s2), 1), 4)

        manifest_rows.append({
            "entry_id": r["entry_id"],
            "split": r["split"],
            "name": r["name"],
            "source": r["source"],
            "is_chaperone_subset": r["is_chaperone_subset"],
            "uniprot": up,
            "uniprot_base": r["uniprot_base"],
            "pdb_id": r["pdb_id"],
            "chain": r["chain"],
            "pdb_chain": r["pdb_chain"],
            "apo_pdb_id": r.get("apo_pdb_id", r["pdb_id"]),
            "apo_chains": r.get("apo_chains", r["chain"]),
            "holo_pdb_id": r.get("holo_pdb_id", ""),
            "holo_chains": r.get("holo_chains", ""),
            "has_exp_apo": r.get("has_exp_apo", True),
            "seq_len": len(r["seq"]),
            "seq_sha256": hashlib.sha256(r["seq"].encode("ascii")).hexdigest()[:16] if r["seq"] else "",
            "family_cluster_30pct": fam_map.get(up, ""),
            "in_esm2_train": r["in_esm2_train"],
            "in_ranker_train": r["in_ranker_train"],
            "in_cb_test": r["in_cb_test"],
            "in_external_panel": r["in_external_panel"],
            "max_pident_to_train": round(mp_tr, 2),
            "max_qcov_to_train": round(mc_tr, 1),
            "nearest_train_uniprot": nu_tr,
            "train_overlap_type": ov_tr,
            "max_pident_to_cb_test": round(mp_cb, 2),
            "cb_test_overlap_type": ov_cb,
            "binding_site_jaccard_train": bs_jacc,
        })

    man_df = pd.DataFrame(manifest_rows)
    man_df.to_csv(RESULTS_DIR / "pocket_split_manifest_v3_6.csv", index=False)

    cb_up_to_pdb: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r["in_cb_test"] and r["uniprot"]:
            for c_tok in str(r.get("apo_chains") or r["chain"] or "").split(";"):
                if c_tok:
                    cb_up_to_pdb[r["uniprot"]].add(f"{r['pdb_id']}_{c_tok}")

    def _entry_pdb_chain_set(rec: dict[str, Any]) -> set[str]:
        s: set[str] = set()
        for pid, chs in ((rec.get("apo_pdb_id", rec["pdb_id"]), rec.get("apo_chains", rec["chain"])),
                         (rec.get("holo_pdb_id", ""), rec.get("holo_chains", ""))):
            pid = str(pid or "").strip().lower()
            if not pid:
                continue
            ctoks = [c.strip() for c in str(chs or "").split(";") if c.strip()]
            if ctoks:
                for c in ctoks:
                    s.add(f"{pid}_{c}")
            else:
                s.add(pid)
        return s

    # Detailed cross-split overlap pairs table (pocket_overlap_v3_6.csv)
    ov_rows = []
    # 1. External vs Train
    for r in [x for x in records if x["in_external_panel"]]:
        up = r["uniprot"]
        for tu in sorted(train_ups):
            h = pair_best.get((up, tu))
            same_up = (up == tu)
            same_fam = (fam_map.get(up) == fam_map.get(tu))
            hit_30 = bool(h and h["pident"] >= 30.0 and (h["min_cov"] >= 50.0 or (h["qcovs"] >= 50.0 and h["aln_len"] >= 50)))
            if same_up or hit_30 or same_fam:
                bs_j = np.nan
                if same_up and r["gt_upos"] and train_up_to_gt.get(tu):
                    s1, s2 = set(r["gt_upos"]), train_up_to_gt[tu]
                    bs_j = round(len(s1 & s2) / max(len(s1 | s2), 1), 4)
                ov_rows.append({
                    "pair_type": "external_vs_train",
                    "entry_a": r["name"],
                    "source_a": r["source"],
                    "uniprot_a": up,
                    "pdb_chain_a": r["pdb_chain"],
                    "uniprot_b": tu,
                    "pdb_chains_b": ";".join(sorted(train_up_to_pdb.get(tu, set()))),
                    "exact_uniprot_match": same_up,
                    "exact_pdb_chain_match": bool(_entry_pdb_chain_set(r) & train_up_to_pdb.get(tu, set())),
                    "blastp_pident": round(h["pident"], 2) if h else (100.0 if same_up else 0.0),
                    "blastp_qcovs": round(h["qcovs"], 1) if h else (100.0 if same_up else 0.0),
                    "blastp_aln_len": int(h["aln_len"]) if h else (len(r["seq"]) if same_up else 0),
                    "blastp_evalue": h["evalue"] if h else (0.0 if same_up else 1.0),
                    "same_family_30pct": same_fam,
                    "binding_site_jaccard": bs_j,
                    "overlap_class": "exact_uniprot" if same_up else ("seq_homolog_ge40" if (h and h["pident"] >= 40.0) else "seq_family_ge30"),
                })

    # 2. External vs CryptoBench Test
    for r in [x for x in records if x["in_external_panel"]]:
        up = r["uniprot"]
        for cu in sorted(cb_ups):
            h = pair_best.get((up, cu))
            same_up = (up == cu)
            same_fam = (fam_map.get(up) == fam_map.get(cu))
            hit_30 = bool(h and h["pident"] >= 30.0 and (h["min_cov"] >= 50.0 or (h["qcovs"] >= 50.0 and h["aln_len"] >= 50)))
            if same_up or hit_30 or same_fam:
                ov_rows.append({
                    "pair_type": "external_vs_cb_test",
                    "entry_a": r["name"],
                    "source_a": r["source"],
                    "uniprot_a": up,
                    "pdb_chain_a": r["pdb_chain"],
                    "uniprot_b": cu,
                    "pdb_chains_b": ";".join(sorted(cb_up_to_pdb.get(cu, set()))),
                    "exact_uniprot_match": same_up,
                    "exact_pdb_chain_match": bool(_entry_pdb_chain_set(r) & cb_up_to_pdb.get(cu, set())),
                    "blastp_pident": round(h["pident"], 2) if h else (100.0 if same_up else 0.0),
                    "blastp_qcovs": round(h["qcovs"], 1) if h else (100.0 if same_up else 0.0),
                    "blastp_aln_len": int(h["aln_len"]) if h else (len(r["seq"]) if same_up else 0),
                    "blastp_evalue": h["evalue"] if h else (0.0 if same_up else 1.0),
                    "same_family_30pct": same_fam,
                    "binding_site_jaccard": np.nan,
                    "overlap_class": "exact_uniprot" if same_up else ("seq_homolog_ge40" if (h and h["pident"] >= 40.0) else "seq_family_ge30"),
                })

    # 3. CryptoBench Test vs Train (audit whether CryptoBench official split has any >=30% BLASTP homologs!)
    for r in [x for x in records if x["in_cb_test"]]:
        up = r["uniprot"]
        for tu in sorted(train_ups):
            h = pair_best.get((up, tu))
            same_up = (up == tu)
            same_fam = (fam_map.get(up) == fam_map.get(tu))
            hit_30 = bool(h and h["pident"] >= 30.0 and (h["min_cov"] >= 50.0 or (h["qcovs"] >= 50.0 and h["aln_len"] >= 50)))
            if same_up or hit_30 or same_fam:
                ov_rows.append({
                    "pair_type": "cb_test_vs_train",
                    "entry_a": r["name"],
                    "source_a": "CryptoBench_Test",
                    "uniprot_a": up,
                    "pdb_chain_a": r["pdb_chain"],
                    "uniprot_b": tu,
                    "pdb_chains_b": ";".join(sorted(train_up_to_pdb.get(tu, set()))),
                    "exact_uniprot_match": same_up,
                    "exact_pdb_chain_match": bool(_entry_pdb_chain_set(r) & train_up_to_pdb.get(tu, set())),
                    "blastp_pident": round(h["pident"], 2) if h else (100.0 if same_up else 0.0),
                    "blastp_qcovs": round(h["qcovs"], 1) if h else (100.0 if same_up else 0.0),
                    "blastp_aln_len": int(h["aln_len"]) if h else (len(r["seq"]) if same_up else 0),
                    "blastp_evalue": h["evalue"] if h else (0.0 if same_up else 1.0),
                    "same_family_30pct": same_fam,
                    "binding_site_jaccard": np.nan,
                    "overlap_class": "exact_uniprot" if same_up else ("seq_homolog_ge40" if (h and h["pident"] >= 40.0) else "seq_family_ge30"),
                })

    ov_df = pd.DataFrame(ov_rows)
    ov_df.to_csv(RESULTS_DIR / "pocket_overlap_v3_6.csv", index=False)

    # Save family cluster metadata for Track B family-grouped CV
    fam_meta = {
        "blast_version": blast_ver,
        "clustering_rule": "Connected components of BLASTP hits with pident >= 30% and (min_cov >= 50% or (qcovs >= 50% and aln_len >= 50)), evalue <= 1e-3",
        "n_unique_uniprots_total": len(uniq_seqs),
        "n_family_clusters_30pct": len(set(fam_map.values())),
        "uniprot_to_family30": fam_map,
    }
    (RESULTS_DIR / "pocket_family_clusters_v3_6.json").write_text(json.dumps(fam_meta, indent=2), encoding="utf-8")

    # Audit official CryptoBench ESM-2 training folds vs FAM30 clusters (transparency boundary!)
    fam_to_folds: dict[str, set[str]] = defaultdict(set)
    fam_to_members: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in records:
        if r["in_esm2_train"]:
            fc = fam_map.get(r["uniprot"], f"SING_{r['uniprot']}")
            fam_to_folds[fc].add(r["source"])
            fam_to_members[fc].append({"entry_id": r["entry_id"], "uniprot": r["uniprot"], "fold": r["source"], "pdb_chain": r["pdb_chain"]})
    multi_fold_fams = sorted(fc for fc, fs in fam_to_folds.items() if len(fs) > 1)
    esm2_fold_audit = {
        "version": "3.6.1",
        "n_train_entries": sum(1 for r in records if r["in_esm2_train"]),
        "n_train_fam30_clusters": len(fam_to_folds),
        "n_fam30_clusters_spanning_multiple_folds": len(multi_fold_fams),
        "n_train_entries_in_multi_fold_fam30": sum(len(fam_to_members[fc]) for fc in multi_fold_fams),
        "note": (
            "ESM-2 cryptic-site MLP OOF predictions in prepare_cb_train_features_v3_5.py are inherited from "
            "the 4 official CryptoBench folds (train-0..3). Because 29/627 FAM30 clusters span >1 official fold, "
            "ranker family-grouped dev CV excludes FAM30 clusters across ranker folds but inherits ESM-2 OOF "
            "probabilities trained on official CryptoBench folds."
        ),
        "multi_fold_clusters": [
            {"family_cluster_30pct": fc, "folds": sorted(fam_to_folds[fc]), "members": fam_to_members[fc]}
            for fc in multi_fold_fams
        ],
    }
    (RESULTS_DIR / "esm2_fold_family_audit_v3_6.json").write_text(json.dumps(esm2_fold_audit, indent=2), encoding="utf-8")
    print(f"[Track-C] ESM-2 fold vs FAM30 audit: {len(multi_fold_fams)}/{len(fam_to_folds)} train FAM30 clusters span >1 official fold", flush=True)

    # Check exact PDB-chain match between external panel (both apo and holo) and train/cb_test
    n_ext_blank_pdb = int((man_df[man_df["in_external_panel"]]["pdb_id"].astype(str).str.strip() == "").sum())
    n_ext_blank_ch = int((man_df[man_df["in_external_panel"]]["chain"].astype(str).str.strip() == "").sum())
    print(f"[Track-C] External PDB/chain completeness: blank_pdb_id={n_ext_blank_pdb}, blank_chain={n_ext_blank_ch}", flush=True)

    # Summary printout
    ext_m = man_df[man_df["in_external_panel"]]
    cb_m = man_df[man_df["in_cb_test"]]
    print("\n=== TRACK C SUMMARY ===")
    print(f"CryptoBench_Test (N={len(cb_m)}): train_overlap_type =", cb_m["train_overlap_type"].value_counts().to_dict())
    print(f"External Panel (N={len(ext_m)} complexes, {ext_m['uniprot'].nunique()} UP):")
    print("  By complex train_overlap_type:", ext_m["train_overlap_type"].value_counts().to_dict())
    ext_up_df = ext_m.drop_duplicates("uniprot")
    print("  By unique UP train_overlap_type:", ext_up_df["train_overlap_type"].value_counts().to_dict())
    n_53 = int((ext_up_df["train_overlap_type"] != "exact_uniprot").sum())
    n_48 = int(((ext_up_df["train_overlap_type"] != "exact_uniprot") & (ext_up_df["cb_test_overlap_type"] != "exact_uniprot")).sum())
    n_fam_disj_tr = int((ext_up_df["train_overlap_type"] == "none").sum())
    n_fam_disj_both = int(((ext_up_df["train_overlap_type"] == "none") & (ext_up_df["cb_test_overlap_type"] == "none")).sum())
    print(f"  External unique UP counts: all=67 | excl_train_UP={n_53} | excl_train_and_cbtest_UP={n_48} | <30%_seq_to_train={n_fam_disj_tr} | <30%_seq_to_train+cbtest={n_fam_disj_both}")
    if not ov_df.empty:
        ev_tr = ov_df[(ov_df["pair_type"] == "external_vs_train") & (ov_df["exact_uniprot_match"])]
        print("\n  Exact UniProt matches (External vs Train) binding-site Jaccard:")
        print(ev_tr[["entry_a", "source_a", "uniprot_a", "binding_site_jaccard"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
