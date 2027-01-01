"""Class III mutant-induced cavity scan (pyKVFinder) for pilot cavity-creating variants."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from Bio.PDB import PDBIO, PDBParser, Select

from ..config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, ensure_dir
from ..epistasis.physchem import delta as physchem_delta

PILOT = PROCESSED_DIR / "cpd"
CASES = ensure_dir(PROCESSED_DIR / "case_studies")
OUT = RESULTS_DIR / "class3_scan.parquet"
BACKBONE_CB = {"N", "CA", "C", "O", "CB"}


class _Clean(Select):
    def __init__(self, resseq=None, keep=None):
        self.resseq, self.keep = resseq, keep

    def accept_chain(self, c):
        return c.id == "A"

    def accept_residue(self, r):
        return r.id[0] == " "

    def accept_atom(self, a):
        if self.resseq is not None and a.get_parent().id[1] == self.resseq:
            return a.get_name() in self.keep
        return a.element != "H"


def write_variant(src: Path, out: Path, resseq: int | None = None) -> Path:
    st = PDBParser(QUIET=True).get_structure("s", str(src))
    for ch in st.get_chains():
        if ch.id == "A":
            ch.id = "A"
    io = PDBIO()
    io.set_structure(st)
    io.save(str(out), _Clean(resseq, BACKBONE_CB))
    return out


def cavities_touching(path: Path, resseq: int) -> dict:
    from pyKVFinder import run_workflow
    r = run_workflow(str(path), step=0.6, probe_in=1.4, probe_out=4.0,
                     volume_cutoff=5.0, include_depth=True, include_hydropathy=True)
    touching = {}
    for label, reslist in r.residues.items():
        if any(int(num) == resseq and ch == "A" for num, ch, name in reslist):
            touching[label] = {
                "volume": float(r.volume[label]),
                "area": float(r.area[label]),
                "avg_depth": float(r.avg_depth[label]) if r.avg_depth is not None else None,
                "avg_hydropathy": float(r.avg_hydropathy[label])
                if r.avg_hydropathy is not None else None,
            }
    return {"cavities": touching,
            "volume_touching": float(sum(v["volume"] for v in touching.values())),
            "total_volume": float(sum(r.volume.values())),
            "ncav": int(r.ncav)}


def structure_for(gene: str) -> tuple[Path | None, dict[int, int]]:
    """Return the AFDB PDB and a UniProt->PDB resseq map (AFDB can be offset)."""
    import glob
    variants = pd.read_parquet(PROCESSED_DIR / "pilot_variants.parquet")
    sub = variants[variants.gene_symbol == gene]
    if sub.empty:
        return None, {}
    acc = sub.uniprot_acc.iloc[0]
    hits = sorted(glob.glob(str(RAW_DIR / "alphafold" / f"AF-{acc}-F1-model_v*.pdb")))
    if not hits:
        return None, {}
    res = pd.read_parquet(PROCESSED_DIR / "contacts" / f"{gene}_residues.parquet")
    inv = {}
    for r in res.itertuples():
        inv.setdefault(int(r.upos), int(r.resseq))
    return Path(hits[-1]), inv


def run() -> pd.DataFrame:
    pairs = pd.concat([pd.read_parquet(f) for f in PILOT.glob("*_pairs_ddg.parquet")],
                      ignore_index=True)
    u = pairs.drop_duplicates(["gene", "cpd_pos", "cpd_mut"])[
        ["gene", "cpd_pos", "cpd_wt", "cpd_mut", "ddG_cpd"]]
    u["d_volume"] = [physchem_delta(w, m)["d_volume"] for w, m in zip(u.cpd_wt, u.cpd_mut)]
    u = u[(u.ddG_cpd >= 1.5) & (u.d_volume <= -40)]
    rows = []
    for r in u.to_dict("records"):
        gene, pos = r["gene"], int(r["cpd_pos"])
        src, inv = structure_for(gene)
        if src is None or pos not in inv:
            continue
        pdb_pos = inv[pos]
        wt = write_variant(src, CASES / f"{gene}_{pos}_wt.pdb")
        mut = write_variant(src, CASES / f"{gene}_{pos}_mut.pdb", resseq=pdb_pos)
        try:
            a = cavities_touching(wt, pdb_pos)
            b = cavities_touching(mut, pdb_pos)
        except Exception as exc:
            rows.append({"gene": gene, "pos": pos, "error": str(exc)[:200]})
            continue
        rows.append({
            "gene": gene, "pos": pos, "wt_aa": r["cpd_wt"], "mut_aa": r["cpd_mut"],
            "ddG_cpd": float(r["ddG_cpd"]), "d_volume": float(r["d_volume"]),
            "wt_cavity_volume": a["volume_touching"],
            "mut_cavity_volume": b["volume_touching"],
            "delta_cavity_volume": b["volume_touching"] - a["volume_touching"],
            "wt_n_cavities": a["ncav"], "mut_n_cavities": b["ncav"],
            "pdb_resseq": pdb_pos, "model_type": "sidechain_truncation",
            "wt_hydropathy": sum(v["avg_hydropathy"] or 0 for v in a["cavities"].values()),
            "mut_hydropathy": sum(v["avg_hydropathy"] or 0 for v in b["cavities"].values()),
        })
        print(gene, pos, rows[-1]["delta_cavity_volume"], flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT, index=False)
    return df


if __name__ == "__main__":
    print(run().to_string())
