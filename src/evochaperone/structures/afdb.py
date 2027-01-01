"""AlphaFold DB v4 structures: download, pLDDT, residue mapping, contacts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from Bio.PDB import PDBParser
from Bio.Align import PairwiseAligner
from scipy.spatial import cKDTree

from ..config import MIN_PLDDT, PROCESSED_DIR, RAW_DIR, ensure_dir
from ..util import download, get_json, sha256_file

AFDB_API = "https://alphafold.ebi.ac.uk/api/prediction"
STRUCT_DIR = ensure_dir(RAW_DIR / "alphafold")
CONTACT_DIR = ensure_dir(PROCESSED_DIR / "contacts")

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "U", "PYL": "O",
}


def fetch_afdb(acc: str) -> dict:
    meta = get_json(f"{AFDB_API}/{acc}", cache_key=f"afdb_meta_{acc}")
    if not meta:
        raise RuntimeError(f"AlphaFold DB has no prediction for {acc}")
    return meta[0]


def download_afdb(acc: str) -> tuple[Path, dict]:
    meta = fetch_afdb(acc)
    url = meta.get("pdbUrl")
    if not url:
        raise RuntimeError(f"no pdbUrl for {acc}")
    path = STRUCT_DIR / f"AF-{acc}-F1-model_v{meta.get('latestVersion', 6)}.pdb"
    download(url, path)
    return path, meta


def parse_structure(path: Path) -> tuple[list[dict], str]:
    parser = PDBParser(QUIET=True)
    st = parser.get_structure(path.stem, str(path))
    residues = []
    seq_chars = []
    for model in st:
        for chain in model:
            for res in chain:
                if res.id[0] != " ":
                    continue
                aa = THREE_TO_ONE.get(res.get_resname().upper())
                if aa is None:
                    continue
                ca = res["CA"] if "CA" in res else None
                if ca is None:
                    continue
                b = float(ca.get_bfactor())
                residues.append({
                    "chain": chain.id, "resseq": int(res.id[1]),
                    "icode": str(res.id[2]).strip(), "aa": aa,
                    "ca": np.array(ca.get_coord(), dtype=float), "plddt": b,
                    "atoms": [np.array(a.get_coord(), dtype=float)
                              for a in res.get_atoms() if a.element != "H"],
                })
                seq_chars.append(aa)
        break
    return residues, "".join(seq_chars)


def contacts(residues: list[dict], cutoff: float = 10.0) -> pd.DataFrame:
    """All residue pairs (i<j) with min heavy-atom distance <= cutoff, keyed by UniProt position."""
    coords, owner = [], []
    for idx, r in enumerate(residues):
        for a in r["atoms"]:
            coords.append(a)
            owner.append(idx)
    if not coords:
        return pd.DataFrame(columns=["i", "j", "min_dist", "ca_dist"])
    tree = cKDTree(np.array(coords))
    owner = np.array(owner)
    seen: dict[tuple[int, int], float] = {}
    for i, r in enumerate(residues):
        hits = tree.query_ball_point(r["ca"], cutoff + 4.0)
        for h in hits:
            j = int(owner[h])
            if j <= i:
                continue
            for a in r["atoms"]:
                d = float(np.linalg.norm(a - coords[h]))
                key = (i, j)
                if d < seen.get(key, 1e9):
                    seen[key] = d
    ca = np.array([r["ca"] for r in residues])
    pos = [r["upos"] for r in residues]
    rows = []
    for (i, j), d in seen.items():
        if d <= cutoff and pos[i] != pos[j]:
            rows.append({"i": pos[i], "j": pos[j], "min_dist": d,
                         "ca_dist": float(np.linalg.norm(ca[i] - ca[j]))})
    df = pd.DataFrame(rows)
    if not df.empty:
        # symmetric lookup later: store both orders, then collapse duplicate
        # chain copies (biological assemblies repeat the same UniProt positions)
        rev = df.rename(columns={"i": "j", "j": "i"})
        df = pd.concat([df, rev], ignore_index=True)
        df = df.groupby(["i", "j"], as_index=False).agg(
            min_dist=("min_dist", "min"), ca_dist=("ca_dist", "min"))
    return df


def map_to_uniprot(residues: list[dict], uniprot_seq: str) -> tuple[list[dict], float, int]:
    """Assign UniProt positions; identical numbering passes through, else align."""
    seq = "".join(r["aa"] for r in residues)
    if len(seq) == len(uniprot_seq) and seq == uniprot_seq:
        for r in residues:
            r["upos"] = r["resseq"]
        return residues, 1.0, 0
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.target_end_gap_score = 0.0
    aligner.query_end_gap_score = 0.0
    aln = aligner.align(uniprot_seq, seq)[0]
    mapping: dict[int, int] = {}
    matches = aligned = 0
    for (u0, u1), (s0, s1) in zip(aln.aligned[0], aln.aligned[1]):
        block = min(u1 - u0, s1 - s0)
        for k in range(block):
            mapping[s0 + k] = u0 + k + 1
            aligned += 1
            if uniprot_seq[u0 + k] == seq[s0 + k]:
                matches += 1
    ident = matches / max(aligned, 1)
    for i, r in enumerate(residues):
        r["upos"] = mapping.get(i)
    return [r for r in residues if r["upos"]], ident, len(seq) - len(uniprot_seq)


def process_gene(gene: str, acc: str, uniprot_seq: str, force: bool = False) -> dict:
    cpath = CONTACT_DIR / f"{gene}.parquet"
    if cpath.exists() and not force:
        return {"status": "cached", "contacts": str(cpath)}
    path, meta = download_afdb(acc)
    residues, seq = parse_structure(path)
    residues, ident, length_delta = map_to_uniprot(residues, uniprot_seq)
    if ident < 0.995:
        raise RuntimeError(f"{gene}: AFDB sequence identity {ident:.4f} below 0.995")
    df = contacts(residues)
    df["gene"] = gene
    df["uniprot_acc"] = acc
    df.to_parquet(cpath, index=False)
    res_df = pd.DataFrame([{k: v for k, v in r.items() if k != "atoms"} for r in residues])
    res_df["gene"] = gene
    res_df.to_parquet(CONTACT_DIR / f"{gene}_residues.parquet", index=False)
    plddt = np.array([r["plddt"] for r in residues])
    return {
        "status": "ok", "gene": gene, "uniprot": acc, "pdb": str(path),
        "pdb_sha256": sha256_file(path), "length": len(residues),
        "identity_to_uniprot": ident, "length_delta_vs_uniprot": length_delta,
        "plddt_mean": float(plddt.mean()),
        "frac_plddt_ge70": float((plddt >= MIN_PLDDT).mean()),
        "frac_plddt_ge90": float((plddt >= 90).mean()),
        "n_contact_pairs": int(len(df) // 2), "contacts": str(cpath),
        "afdb_version": meta.get("latestVersion"),
        "global_metric": meta.get("globalMetricValue"),
    }
