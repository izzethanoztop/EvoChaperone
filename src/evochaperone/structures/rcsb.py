"""RCSB PDB experimental structures and biological assemblies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBParser
from Bio.Align import PairwiseAligner

from ..config import PROCESSED_DIR, RAW_DIR, ensure_dir
from ..util import download, get_json, sha256_file
from .afdb import THREE_TO_ONE, contacts

PDB_DIR = ensure_dir(RAW_DIR / "pdb")
CONTACT_DIR = PROCESSED_DIR / "contacts"

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
DATA_URL = "https://data.rcsb.org/rest/v1/core/entry"


def search_by_uniprot(acc: str, rows: int = 60) -> list[str]:
    payload = {
        "query": {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "operator": "exact_match", "value": acc}},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": rows}},
    }
    import requests
    r = requests.post(SEARCH_URL, json=payload, timeout=90,
                      headers={"Content-Type": "application/json"})
    if r.status_code != 200:
        raise RuntimeError(f"RCSB search failed {r.status_code}: {r.text[:200]}")
    return [x["identifier"] for x in r.json().get("result_set", [])]


def entry_quality(pdb_id: str) -> dict:
    meta = get_json(f"{DATA_URL}/{pdb_id}", cache_key=f"rcsb_entry_{pdb_id}")
    info = meta.get("rcsb_entry_info", {})
    res = info.get("resolution_combined") or [None]
    return {"pdb_id": pdb_id, "method": info.get("experimental_method"),
            "resolution": float(res[0]) if res and res[0] else None,
            "polymer_entity_count": info.get("polymer_entity_count"),
            "deposited": meta.get("rcsb_accession_info", {}).get("deposit_date")}


def candidates(acc: str, max_resolution: float = 3.5) -> list[dict]:
    cands = []
    for pid in search_by_uniprot(acc):
        try:
            q = entry_quality(pid)
        except Exception:
            continue
        if q["resolution"] is None or q["resolution"] > max_resolution:
            continue
        method = (q["method"] or "").lower()
        if not any(k in method for k in ("x-ray", "electron", "microscopy", "neutron")):
            continue
        cands.append(q)
    cands.sort(key=lambda x: x["resolution"])
    return cands


def best_experimental(acc: str, max_resolution: float = 3.5) -> dict | None:
    c = candidates(acc, max_resolution)
    return c[0] if c else None


def process_wt_assembly(gene: str, acc: str, uniprot_seq: str, *,
                        max_resolution: float = 3.5, min_coverage: float = 0.70,
                        min_identity: float = 0.995, max_tries: int = 10) -> dict:
    """Select the best experimental assembly that is full-length and WT-like.

    A structure is rejected if a mapped chain covers < min_coverage of the
    UniProt sequence or differs from it at > (1-min_identity) of positions
    (mutant constructs, tags, isoforms). Selection is deterministic.
    """
    tried = []
    for q in candidates(acc, max_resolution)[:max_tries]:
        pid = q["pdb_id"]
        try:
            path = download_assembly(pid, 1)
            chains, _ = parse_chains(path)
        except Exception as exc:
            tried.append({"pdb_id": pid, "reason": f"download/parse: {exc}"})
            continue
        best = None
        for cid, res in chains.items():
            mapped, ident = map_chain(res, uniprot_seq)
            cov = len(mapped) / len(uniprot_seq)
            if cov >= min_coverage and ident >= min_identity:
                best = (cid, mapped, ident, cov)
                break
        if best is None:
            tried.append({"pdb_id": pid, "reason": "coverage/identity gate failed"})
            continue
        all_res = []
        chain_qc = {}
        for cid, res in chains.items():
            mapped, ident = map_chain(res, uniprot_seq)
            cov = len(mapped) / len(uniprot_seq)
            if cov >= 0.5 and ident >= 0.90:
                all_res.extend(mapped)
                chain_qc[cid] = {"identity": round(ident, 4), "coverage": round(cov, 3)}
        df = contacts(all_res)
        df["gene"] = gene
        df["pdb_id"] = pid
        df.to_parquet(CONTACT_DIR / f"{gene}_pdb.parquet", index=False)
        pd.DataFrame([{k: v for k, v in r.items() if k != "atoms"} for r in all_res]) \
            .to_parquet(CONTACT_DIR / f"{gene}_pdb_residues.parquet", index=False)
        reg_path = PROCESSED_DIR / "pdb_assemblies.json"
        reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
        reg[gene] = {"pdb_id": pid, "path": str(path), "resolution": q["resolution"]}
        reg_path.write_text(json.dumps(reg, indent=1))
        return {"gene": gene, "pdb_id": pid, "path": str(path),
                "sha256": sha256_file(path), "resolution": q["resolution"],
                "method": q["method"], "n_chains_mapped": len(chain_qc),
                "chains": chain_qc, "n_residues_total": len(all_res),
                "n_contact_pairs": int(len(df) // 2), "rejected": tried}
    raise RuntimeError(f"{gene}: no WT-like experimental assembly passed the gate; tried={tried}")


def download_assembly(pdb_id: str, assembly: int = 1) -> Path:
    for suffix in (f"-assembly{assembly}.cif", f"-assembly{assembly}.pdb",
                   ".cif", ".pdb"):
        path = PDB_DIR / f"{pdb_id}{suffix}"
        if path.exists():
            return path
        try:
            download(f"https://files.rcsb.org/download/{pdb_id}{suffix}", path)
            return path
        except Exception:
            continue
    raise RuntimeError(f"could not download {pdb_id} assembly")


def parse_chains(path: Path) -> tuple[dict[str, list[dict]], str]:
    if path.suffix == ".cif":
        st = MMCIFParser(QUIET=True).get_structure(path.stem, str(path))
    else:
        st = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    chains: dict[str, list[dict]] = {}
    for model in st:
        for chain in model:
            residues = []
            for res in chain:
                if res.id[0] != " ":
                    continue
                aa = THREE_TO_ONE.get(res.get_resname().upper())
                ca = res["CA"] if "CA" in res else None
                if aa is None or ca is None:
                    continue
                residues.append({
                    "chain": chain.id, "resseq": int(res.id[1]),
                    "icode": str(res.id[2]).strip(), "aa": aa,
                    "ca": np.array(ca.get_coord(), float),
                    "bfactor": float(ca.get_bfactor()),
                    "atoms": [np.array(a.get_coord(), float)
                              for a in res.get_atoms() if a.element != "H"],
                })
            if residues:
                chains[chain.id] = residues
        break
    return chains, "".join(r["aa"] for r in next(iter(chains.values())))


def map_chain(residues: list[dict], uniprot_seq: str) -> tuple[list[dict], float]:
    seq = "".join(r["aa"] for r in residues)
    if seq == uniprot_seq:
        for r in residues:
            r["upos"] = r["resseq"]
        return residues, 1.0
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.target_end_gap_score = 0.0
    aligner.query_end_gap_score = 0.0
    aln = aligner.align(uniprot_seq, seq)[0]
    mapping = {}
    matches = aligned = 0
    for (u0, u1), (s0, s1) in zip(aln.aligned[0], aln.aligned[1]):
        block = min(u1 - u0, s1 - s0)
        for k in range(block):
            mapping[s0 + k] = u0 + k + 1
            aligned += 1
            if uniprot_seq[u0 + k] == seq[s0 + k]:
                matches += 1
    for i, r in enumerate(residues):
        r["upos"] = mapping.get(i)
    return [r for r in residues if r["upos"]], matches / max(aligned, 1)


def process_assembly(gene: str, acc: str, uniprot_seq: str, pdb_id: str,
                     assembly: int = 1) -> dict:
    path = download_assembly(pdb_id, assembly)
    chains, _ = parse_chains(path)
    all_res = []
    chain_qc = {}
    for cid, res in chains.items():
        mapped, ident = map_chain(res, uniprot_seq)
        if ident >= 0.95 and len(mapped) >= 0.5 * len(uniprot_seq):
            all_res.extend(mapped)
            chain_qc[cid] = {"identity": ident, "n_residues": len(mapped)}
    if not all_res:
        raise RuntimeError(f"{gene}: no chain maps to UniProt in {pdb_id}")
    df = contacts(all_res)
    df["gene"] = gene
    df["pdb_id"] = pdb_id
    df.to_parquet(CONTACT_DIR / f"{gene}_pdb.parquet", index=False)
    residues = pd.DataFrame([{k: v for k, v in r.items() if k != "atoms"}
                             for r in all_res])
    residues.to_parquet(CONTACT_DIR / f"{gene}_pdb_residues.parquet", index=False)
    return {"gene": gene, "pdb_id": pdb_id, "path": str(path),
            "sha256": sha256_file(path), "n_chains_mapped": len(chain_qc),
            "chains": chain_qc, "n_residues_total": len(all_res),
            "n_contact_pairs": int(len(df) // 2)}
