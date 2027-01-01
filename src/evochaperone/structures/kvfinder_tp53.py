"""pyKVFinder validation of mutant-induced cavities (TP53 Y220C)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from Bio.PDB import PDBIO, PDBParser, Select

from ..config import PROCESSED_DIR, ensure_dir

OUT = ensure_dir(PROCESSED_DIR / "case_studies")


class _Clean(Select):
    def __init__(self, chain, resseq=None, keep=None):
        self.chain, self.resseq, self.keep = chain, resseq, keep

    def accept_chain(self, c):
        return c.id == self.chain

    def accept_residue(self, r):
        return r.id[0] == " "          # drop HOH and hetero atoms

    def accept_atom(self, a):
        if self.resseq is not None and a.get_parent().id[1] == self.resseq:
            return a.get_name() in self.keep
        return a.element != "H"


def write_structure(src: Path, out: Path, chain: str = "A",
                    resseq: int | None = None,
                    keep: set[str] | None = None) -> Path:
    st = PDBParser(QUIET=True).get_structure("s", str(src))
    for ch in st.get_chains():
        if ch.id == chain:
            ch.id = "A"
    io = PDBIO()
    io.set_structure(st)
    io.save(str(out), _Clean("A", resseq, keep or {"N", "CA", "C", "O", "CB"}))
    return out


def make_cys_model(src: Path, out: Path, resseq: int = 220, chain: str = "A") -> Path:
    """WT -> Cys at `resseq`: keep backbone+CB and add SG at the original OH."""
    from Bio.PDB import Atom
    st = PDBParser(QUIET=True).get_structure("s", str(src))
    res = st[0][chain][resseq]
    oh = None
    if "OH" in res:
        oh = res["OH"].get_coord().copy()
    for a in list(res):
        if a.get_name() not in {"N", "CA", "C", "O", "CB"}:
            res.detach_child(a.get_id())
    res.resname = "CYS"
    if oh is not None and "CB" in res:
        import numpy as np
        cb = res["CB"].get_coord()
        u = np.asarray(oh) - cb
        u = u / np.linalg.norm(u)
        sg_xyz = cb + 1.81 * u          # standard Cys CB-SG bond length
        sg = Atom.Atom("SG", sg_xyz, 1.0, 1.0, " ", " SG", 0, element="S")
        res.add(sg)
    io = PDBIO()
    io.set_structure(st)
    io.save(str(out))
    return out


def nearest_cavity(path: Path, resseq: int = 220) -> dict:
    from pyKVFinder import run_workflow
    st = PDBParser(QUIET=True).get_structure("s", str(path))
    cas = {int(r.id[1]): np.array(r["CA"].get_coord()) for r in st[0]["A"]
           if r.id[0] == " " and "CA" in r}
    target = cas[resseq]
    r = run_workflow(str(path), step=0.6, probe_in=1.4, probe_out=4.0,
                     volume_cutoff=5.0, include_depth=True, include_hydropathy=True)
    best = None
    touching = {}
    for label, reslist in r.residues.items():
        if any(int(num) == resseq and ch == "A" for num, ch, name in reslist):
            touching[label] = float(r.volume[label])
        ds = [np.linalg.norm(cas[int(num)] - target) for num, ch, name in reslist
              if ch == "A" and int(num) in cas]
        if not ds:
            continue
        dmin = float(min(ds))
        if best is None or dmin < best["distance_to_220"]:
            best = {"label": label, "distance_to_220": dmin,
                    "volume": float(r.volume[label]),
                    "area": float(r.area[label]),
                    "avg_depth": float(r.avg_depth[label]) if r.avg_depth is not None else None,
                    "avg_hydropathy": float(r.avg_hydropathy[label])
                    if r.avg_hydropathy is not None else None,
                    "n_lining": len([x for x in reslist if x[1] == "A"])}
    return {"total_cavities": int(r.ncav),
            "total_volume": float(sum(r.volume.values())),
            "cavities_touching_220": touching,
            "volume_touching_220": float(sum(touching.values())),
            "nearest_to_220": best}


def main() -> dict:
    wt_src = OUT / "TP53_wt_1TUP.pdb"
    mut_src = OUT / "TP53_y220c_37ZA.pdb"
    wt = write_structure(wt_src, OUT / "TP53_wt_clean.pdb")
    mut = write_structure(mut_src, OUT / "TP53_y220c_clean.pdb")
    model = make_cys_model(wt_src, OUT / "TP53_wt_Y220C_model.pdb")
    res = {"wt_1TUP": nearest_cavity(wt), "mut_37ZA": nearest_cavity(mut),
           "modeled_Y220C": nearest_cavity(model)}
    res["delta_model_minus_wt"] = (res["modeled_Y220C"]["volume_touching_220"]
                                   - res["wt_1TUP"]["volume_touching_220"])
    res["delta_experimental_minus_wt"] = (res["mut_37ZA"]["volume_touching_220"]
                                          - res["wt_1TUP"]["volume_touching_220"])
    (OUT / "TP53_kvfinder.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
