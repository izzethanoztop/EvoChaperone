"""Portable core structural analysis and Class I-IV pocket/cavity API."""
from __future__ import annotations

import itertools
import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from Bio.PDB import MMCIFParser, PDBIO, PDBParser, Select
from Bio.PDB.Chain import Chain
from Bio.PDB.Model import Model
from Bio.PDB.SASA import ShrakeRupley
from Bio.PDB.Structure import Structure
from scipy.spatial import cKDTree

from .config import (
    CACHE_DIR,
    JAVA_HOME,
    P2RANK_HOME,
    PROJECT_ROOT,
    RESULTS_DIR,
    ensure_dir,
)
from .epistasis.physchem import delta as physchem_delta
from .structures.pocket_ranker import (
    EvoPocketRanker,
    compute_wcn,
    predict_sequence_cryptic_probs_with_status,
)
from .structures.rsa import MAX_ASA, THREE_TO_ONE

_BSA_CACHE: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
_HAS_FREESASA: bool | None = None

AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

_MUT_RE = re.compile(r"^([A-Za-z])?(-?\d+)([A-Za-z])$")


def parse_mutation(mutation: str) -> tuple[str | None, int, str]:
    m = _MUT_RE.match(mutation.strip())
    if not m:
        raise ValueError(f"Invalid mutation format '{mutation}' (expected e.g. Y220C or 220C)")
    wt = m.group(1).upper() if m.group(1) else None
    pos = int(m.group(2))
    mut = m.group(3).upper()
    if mut not in AA1_TO_3:
        raise ValueError(f"Unsupported mutant amino acid '{mut}' in '{mutation}'")
    if wt and wt not in AA1_TO_3:
        raise ValueError(f"Unsupported wild-type amino acid '{wt}' in '{mutation}'")
    return wt, pos, mut


def _load_biopdb(path: Path) -> Structure:
    suf = path.suffix.lower()
    if suf in (".cif", ".mmcif"):
        return MMCIFParser(QUIET=True).get_structure(path.stem, str(path))
    return PDBParser(QUIET=True).get_structure(path.stem, str(path))


class _CleanPolymerSelect(Select):
    def __init__(self, keep_chains: set[str] | None = None, trunc_pos: tuple[str, int] | None = None):
        self.keep_chains = keep_chains
        self.trunc_pos = trunc_pos

    def accept_chain(self, chain):
        if self.keep_chains is not None:
            return chain.id in self.keep_chains
        return True

    def accept_residue(self, residue):
        return residue.id[0] == " " and residue.get_resname().upper() in THREE_TO_ONE

    def accept_atom(self, atom):
        if atom.element == "H":
            return False
        if atom.is_disordered() and atom.get_altloc() not in (" ", "A", ""):
            return False
        if self.trunc_pos is not None:
            ch_id = atom.get_parent().get_parent().id
            res_num = int(atom.get_parent().id[1])
            if (ch_id, res_num) == self.trunc_pos:
                return atom.get_name() in {"N", "CA", "C", "O", "CB"}
        return True


def _clean_structure_to_pdb(
    src_path: Path,
    out_pdb: Path,
    *,
    keep_chains: list[str] | None = None,
    trunc_pos: tuple[str, int] | None = None,
) -> tuple[Path, dict[str, str]]:
    """Write a clean heavy-atom PDB with single-letter chain IDs and return old->new chain map."""
    st = _load_biopdb(src_path)[0]
    out_st = Structure("clean")
    mod = Model(0)
    out_st.add(mod)
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    chain_map: dict[str, str] = {}
    idx = 0
    for ch in st:
        if keep_chains is not None and ch.id not in keep_chains:
            continue
        res_list = [r for r in ch if r.id[0] == " " and r.get_resname().upper() in THREE_TO_ONE]
        if len(res_list) < 5:
            continue
        new_cid = ch.id if (len(ch.id) == 1 and ch.id.isalnum() and ch.id not in chain_map.values()) else alpha[idx]
        while new_cid in chain_map.values():
            idx += 1
            new_cid = alpha[idx]
        idx += 1
        chain_map[ch.id] = new_cid
        nc = Chain(new_cid)
        for r in res_list:
            rc = r.copy()
            rc.id = (" ", int(r.id[1]), " ")
            rc.disordered = 0
            for atom in list(rc.get_atoms()):
                if atom.is_disordered():
                    chosen = atom.disordered_get("A") if atom.disordered_has_id("A") else atom.disordered_get_list()[0]
                    chosen_cp = chosen.copy()
                    chosen_cp.disordered_flag = 0
                    chosen_cp.altloc = " "
                    rc.detach_child(atom.get_id())
                    rc.add(chosen_cp)
                else:
                    atom.disordered_flag = 0
                    atom.altloc = " "
            try:
                nc.add(rc)
            except Exception:
                pass
        if len(nc):
            mod.add(nc)
    if not len(mod):
        raise ValueError(f"No standard amino-acid chains (>=5 residues) found in {src_path}")
    io = PDBIO()
    io.set_structure(out_st)
    new_trunc = (chain_map[trunc_pos[0]], trunc_pos[1]) if (trunc_pos and trunc_pos[0] in chain_map) else None
    with open(out_pdb, "w", encoding="utf-8") as fh:
        io.save(fh, _CleanPolymerSelect(trunc_pos=new_trunc))
    return out_pdb, chain_map


def _has_freesasa() -> bool:
    global _HAS_FREESASA
    if _HAS_FREESASA is None:
        try:
            import freesasa  # noqa: F401
            _HAS_FREESASA = True
        except Exception:
            _HAS_FREESASA = False
    return _HAS_FREESASA


def _sasa_area(pdb_path: Path) -> float:
    if _has_freesasa():
        try:
            import freesasa
            fs = freesasa.Structure(str(pdb_path))
            return float(freesasa.calc(fs).totalArea())
        except Exception:
            pass
    st = PDBParser(QUIET=True).get_structure("s", str(pdb_path))[0]
    sr = ShrakeRupley()
    sr.compute(st, level="S")
    return float(getattr(st, "sasa", 0.0))


def _sasa_model_in_memory(chains_list: list[Chain]) -> float:
    """Fast in-memory Shrake-Rupley SASA over a list of Bio.PDB chains (avoids disk I/O)."""
    mod = Model(0)
    for ch in chains_list:
        mod.add(ch.copy())
    sr = ShrakeRupley()
    sr.compute(mod, level="M")
    return float(getattr(mod, "sasa", 0.0))


def _compute_interface_bsa_from_model(st: Model, tmp: Path | None = None) -> list[dict[str, Any]]:
    """Compute pairwise chain BSA (>=400 A^2) using cKDTree contacts and cached/in-memory SASA."""
    chains = [c.id for c in st]
    if len(chains) < 2:
        return []

    use_fs = _has_freesasa() and tmp is not None
    chain_sasa: dict[str, float] = {}
    ca_trees: dict[str, cKDTree | None] = {}
    for cid in chains:
        if use_fs and tmp is not None:
            sub_p = tmp / f"ch_{cid}.pdb"
            io = PDBIO()
            io.set_structure(st)
            io.save(str(sub_p), _CleanPolymerSelect(keep_chains={cid}))
            chain_sasa[cid] = _sasa_area(sub_p)
        else:
            chain_sasa[cid] = _sasa_model_in_memory([st[cid]])
        ca_pts = [r["CA"].get_coord() for r in st[cid] if r.id[0] == " " and "CA" in r]
        ca_trees[cid] = cKDTree(np.asarray(ca_pts, dtype=np.float64)) if ca_pts else None

    interfaces = []
    for a, b in itertools.combinations(chains, 2):
        # Fast pre-check with cKDTree: chains with zero CA contacts within 16 A have BSA == 0
        ta, tb = ca_trees[a], ca_trees[b]
        n_contacts = 0
        near_16 = 0
        if ta is not None and tb is not None:
            near_16 = int(ta.count_neighbors(tb, r=16.0))
            if near_16 > 0:
                n_contacts = int(ta.count_neighbors(tb, r=8.0))
        if near_16 == 0:
            sab = chain_sasa[a] + chain_sasa[b]
            bsa = 0.0
        elif use_fs and tmp is not None:
            pair_p = tmp / f"pair_{a}_{b}.pdb"
            io = PDBIO()
            io.set_structure(st)
            io.save(str(pair_p), _CleanPolymerSelect(keep_chains={a, b}))
            sab = _sasa_area(pair_p)
            bsa = max(0.0, (chain_sasa[a] + chain_sasa[b] - sab) / 2.0)
        else:
            sab = _sasa_model_in_memory([st[a], st[b]])
            bsa = max(0.0, (chain_sasa[a] + chain_sasa[b] - sab) / 2.0)

        interfaces.append({
            "chain_a": a,
            "chain_b": b,
            "sasa_a": round(chain_sasa[a], 2),
            "sasa_b": round(chain_sasa[b], 2),
            "sasa_ab": round(sab, 2),
            "bsa_A2": round(bsa, 2),
            "n_ca_contacts_8A": n_contacts,
            "biological_interface": bool(bsa >= 400.0),
        })
    return interfaces


def compute_interface_bsa(struct_path: Path | str) -> list[dict[str, Any]]:
    """Compute pairwise chain buried surface area (BSA >= 400 A^2 biological interface gate)."""
    struct_path = Path(struct_path)
    cache_key: tuple[str, int, int] | None = None
    try:
        st_info = struct_path.stat()
        cache_key = (str(struct_path.resolve()), int(st_info.st_size), int(st_info.st_mtime_ns))
        if cache_key in _BSA_CACHE:
            return [dict(row) for row in _BSA_CACHE[cache_key]]
    except OSError:
        cache_key = None

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clean_pdb, _ = _clean_structure_to_pdb(struct_path, tmp / "clean.pdb")
        st = PDBParser(QUIET=True).get_structure("s", str(clean_pdb))[0]
        interfaces = _compute_interface_bsa_from_model(st, tmp=tmp)

    if cache_key is not None:
        if len(_BSA_CACHE) > 256:
            _BSA_CACHE.clear()
        _BSA_CACHE[cache_key] = [dict(row) for row in interfaces]
    return interfaces


def _compute_structure_rsa_from_model(st: Model) -> pd.DataFrame:
    """Compute Shrake-Rupley RSA (Tien et al., 2013 maxASA) directly on an in-memory Bio.PDB Model."""
    sr = ShrakeRupley()
    sr.compute(st, level="R")
    rows = []
    for ch in st:
        for res in ch:
            if res.id[0] != " ":
                continue
            aa = THREE_TO_ONE.get(res.get_resname().upper())
            if aa is None:
                continue
            asa = float(getattr(res, "sasa", np.nan))
            rows.append({
                "chain": ch.id,
                "resseq": int(res.id[1]),
                "aa": aa,
                "asa": round(asa, 2),
                "rsa": round(asa / MAX_ASA.get(aa, 200.0), 4),
            })
    return pd.DataFrame(rows)


def compute_structure_rsa(struct_path: Path) -> pd.DataFrame:
    """Compute Shrake-Rupley RSA (Tien et al., 2013 maxASA) for all chains/residues."""
    with tempfile.TemporaryDirectory() as td:
        clean_pdb, _ = _clean_structure_to_pdb(struct_path, Path(td) / "clean.pdb")
        st = PDBParser(QUIET=True).get_structure("s", str(clean_pdb))[0]
        return _compute_structure_rsa_from_model(st)


def _compute_model_wcn_by_res(st: Model) -> dict[int, float]:
    """Compute Cbeta/Calpha Weighted Contact Number (WCN) per residue index across a Bio.PDB Model."""
    pts: list[np.ndarray] = []
    rnums: list[int] = []
    for ch in st:
        for res in ch:
            if res.id[0] != " ":
                continue
            atom = res["CB"] if "CB" in res else (res["CA"] if "CA" in res else None)
            if atom is None:
                continue
            pts.append(np.asarray(atom.get_coord(), dtype=np.float64))
            rnums.append(int(res.id[1]))
    if len(pts) < 2:
        return {}
    wcn = compute_wcn(np.vstack(pts))
    agg: dict[int, list[float]] = {}
    for rn, val in zip(rnums, wcn):
        agg.setdefault(rn, []).append(float(val))
    return {rn: float(np.mean(vs)) for rn, vs in agg.items()}


def _p2rank_available() -> bool:
    exe_name = "prank.bat" if __import__("os").name == "nt" else "prank"
    prank_bin = P2RANK_HOME / exe_name
    if not prank_bin.exists():
        prank_bin = P2RANK_HOME / "prank"
    has_java = (JAVA_HOME is not None and JAVA_HOME.exists()) or shutil.which("java") is not None
    return prank_bin.exists() and has_java


def _detect_cavities_pykvfinder(clean_pdb: Path, rsa_df: pd.DataFrame, *, step: float = 0.6) -> list[dict[str, Any]]:
    from pyKVFinder import run_workflow

    st = PDBParser(QUIET=True).get_structure("s", str(clean_pdb))[0]
    ca_coords: dict[tuple[str, int], np.ndarray] = {}
    for ch in st:
        for res in ch:
            if res.id[0] == " " and "CA" in res:
                ca_coords[(ch.id, int(res.id[1]))] = np.array(res["CA"].get_coord(), float)

    rsa_map = {(str(r.chain), int(r.resseq)): float(r.rsa) for r in rsa_df.itertuples()} if not rsa_df.empty else {}
    res = run_workflow(
        str(clean_pdb),
        step=float(step),
        probe_in=1.4,
        probe_out=4.0,
        volume_cutoff=5.0,
        include_depth=True,
        include_hydropathy=True,
    )
    cavities: list[dict[str, Any]] = []
    if not res or not res.volume:
        return cavities

    sorted_keys = sorted(res.volume.keys(), key=lambda k: res.volume[k], reverse=True)
    for rank_i, label in enumerate(sorted_keys, 1):
        reslist = (res.residues or {}).get(label, [])
        res_pairs = sorted({(str(ch), int(num)) for num, ch, _ in reslist})
        pts = [ca_coords[p] for p in res_pairs if p in ca_coords]
        center = np.mean(pts, axis=0) if pts else np.array([0.0, 0.0, 0.0])
        chains = sorted({ch for ch, _ in res_pairs})
        rsas = [rsa_map[p] for p in res_pairs if p in rsa_map]
        cavities.append({
            "pocket_id": label,
            "source": "pykvfinder",
            "rank": rank_i,
            "score": round(float(res.volume[label]), 2),
            "volume_A3": round(float(res.volume[label]), 2),
            "area_A2": round(float((res.area or {}).get(label, 0.0)), 2),
            "avg_depth_A": round(float((res.avg_depth or {}).get(label, 0.0)), 2) if res.avg_depth else None,
            "avg_hydropathy": round(float((res.avg_hydropathy or {}).get(label, 0.0)), 3) if res.avg_hydropathy else None,
            "n_residues": len(res_pairs),
            "chains": chains,
            "mean_rsa": round(float(np.mean(rsas)), 4) if rsas else None,
            "center_x": round(float(center[0]), 3),
            "center_y": round(float(center[1]), 3),
            "center_z": round(float(center[2]), 3),
            "residue_tokens": [f"{ch}:{pos}" for ch, pos in res_pairs],
        })
    return cavities


def _detect_pockets_p2rank(clean_pdb: Path, out_tmp: Path) -> list[dict[str, Any]]:
    from .structures.pockets import run_p2rank

    csv_path = run_p2rank(clean_pdb, out_tmp, threads=2)
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    pockets = []
    for rec in df.to_dict("records"):
        tokens = str(rec.get("residue_ids", "")).split()
        res_pairs = []
        for tok in tokens:
            m = re.match(r"([A-Za-z0-9\-]+)_(-?\d+)([A-Za-z]?)", tok)
            if m:
                res_pairs.append((m.group(1), int(m.group(2))))
        if not res_pairs:
            continue
        chains = sorted({ch for ch, _ in res_pairs})
        pockets.append({
            "pocket_id": str(rec.get("name", "")).strip(),
            "source": "p2rank",
            "rank": int(rec["rank"]),
            "score": round(float(rec["score"]), 3),
            "probability": round(float(rec["probability"]), 4),
            "n_residues": len(set(res_pairs)),
            "chains": chains,
            "center_x": round(float(rec["center_x"]), 3),
            "center_y": round(float(rec["center_y"]), 3),
            "center_z": round(float(rec["center_z"]), 3),
            "residue_tokens": [f"{ch}:{pos}" for ch, pos in sorted(set(res_pairs))],
        })
    return pockets


def _local_kvfinder_box(clean_pdb: Path, resseq: int, chain_id: str = "A") -> dict[str, Any]:
    from pyKVFinder import run_workflow

    st = PDBParser(QUIET=True).get_structure("s", str(clean_pdb))
    ch = st[0][chain_id]
    if (" ", int(resseq), " ") not in ch or "CA" not in ch[(" ", int(resseq), " ")]:
        raise ValueError(f"Residue {chain_id}:{resseq} with CA atom not found in structure")
    ca = np.array(ch[(" ", int(resseq), " ")]["CA"].get_coord(), float)
    atom_coords: list[np.ndarray] = []
    atom_rids: list[Any] = []
    for r in ch:
        if r.id[0] != " ":
            continue
        for a in r.get_atoms():
            atom_coords.append(a.get_coord())
            atom_rids.append(r.id)
    if atom_coords:
        tree = cKDTree(np.asarray(atom_coords, dtype=np.float64))
        hit_idx = tree.query_ball_point(ca, r=26.0)
        keep = {atom_rids[i] for i in hit_idx}
    else:
        keep = set()

    class _Shell(Select):
        def accept_chain(self, c):
            return c.id == chain_id

        def accept_residue(self, res):
            return res.id in keep

    with tempfile.TemporaryDirectory() as td:
        shell_pdb = Path(td) / "shell.pdb"
        box_file = Path(td) / "box.toml"
        io = PDBIO()
        io.set_structure(st)
        io.save(str(shell_pdb), _Shell())
        R = 16.0
        cx, cy, cz = ca
        box_file.write_text(
            f"[box]\n"
            f"p1 = [{cx - R:.2f}, {cy - R:.2f}, {cz - R:.2f}]\n"
            f"p2 = [{cx + R:.2f}, {cy - R:.2f}, {cz - R:.2f}]\n"
            f"p3 = [{cx - R:.2f}, {cy + R:.2f}, {cz - R:.2f}]\n"
            f"p4 = [{cx - R:.2f}, {cy - R:.2f}, {cz + R:.2f}]\n",
            encoding="utf-8",
        )
        r = run_workflow(
            str(shell_pdb),
            box=str(box_file),
            step=0.6,
            probe_in=1.4,
            probe_out=4.0,
            volume_cutoff=5.0,
            include_depth=True,
            include_hydropathy=True,
        )
    touching = {}
    for label, reslist in (r.residues or {}).items():
        if any(int(num) == int(resseq) and ch_name == chain_id for num, ch_name, _ in reslist):
            touching[label] = {
                "volume": float(r.volume[label]),
                "area": float(r.area[label]),
                "avg_depth": float(r.avg_depth[label]) if r.avg_depth else None,
                "avg_hydropathy": float(r.avg_hydropathy[label]) if r.avg_hydropathy else None,
            }
    return {
        "volume_touching": round(float(sum(v["volume"] for v in touching.values())), 2),
        "total_box_volume": round(float(sum((r.volume or {}).values())), 2),
        "n_cavities_touching": len(touching),
        "cavities": touching,
    }


def _repack_mutant_openmm(src_pdb: Path, pos: int, mut_aa: str, out_pdb: Path) -> bool:
    """Chemically mutate `pos` -> `mut_aa` with PDBFixer and locally minimize with OpenMM."""
    try:
        from openmm import CustomExternalForce, LangevinMiddleIntegrator, Platform, unit
        from openmm.app import CutoffNonPeriodic, ForceField, HBonds, Modeller, PDBFile, Simulation
        from pdbfixer import PDBFixer

        st0 = PDBParser(QUIET=True).get_structure("s", str(src_pdb))[0]["A"]
        wt_res = st0[(" ", int(pos), " ")]
        wt3 = wt_res.get_resname().upper()
        mut3 = AA1_TO_3[mut_aa]
        fixer = PDBFixer(filename=str(src_pdb))
        fixer.removeHeterogens(keepWater=False)
        fixer.missingResidues = {}
        fixer.applyMutations([f"{wt3}-{int(pos)}-{mut3}"], "A")
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.addMissingHydrogens(7.0)

        ff = ForceField("amber14-all.xml")
        mod = Modeller(fixer.topology, fixer.positions)
        sys_om = ff.createSystem(
            mod.topology,
            nonbondedMethod=CutoffNonPeriodic,
            nonbondedCutoff=1.0 * unit.nanometer,
            constraints=HBonds,
        )
        pos_mut_ca = np.array(wt_res["CA"].get_coord(), float) / 10.0
        restraint = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restraint.addPerParticleParameter("k")
        restraint.addPerParticleParameter("x0")
        restraint.addPerParticleParameter("y0")
        restraint.addPerParticleParameter("z0")
        coords = mod.positions
        for atom in mod.topology.atoms():
            if atom.name == "CA":
                xyz = coords[atom.index].value_in_unit(unit.nanometer)
                d = np.linalg.norm(np.array(xyz) - pos_mut_ca)
                k = 500.0 if d < 0.8 else 5000.0
                restraint.addParticle(atom.index, [k, xyz[0], xyz[1], xyz[2]])
        sys_om.addForce(restraint)
        names = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
        plat_name = "OpenCL" if "OpenCL" in names else "CPU"
        plat = Platform.getPlatformByName(plat_name)
        integ = LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picoseconds)
        sim = Simulation(mod.topology, sys_om, integ, plat)
        sim.context.setPositions(mod.positions)
        sim.minimizeEnergy(maxIterations=400)
        state = sim.context.getState(getPositions=True)

        tmp = out_pdb.with_name(out_pdb.stem + "_raw.pdb")
        with open(tmp, "w", encoding="utf-8") as fh:
            PDBFile.writeFile(mod.topology, state.getPositions(), fh)
        orig_resnums = [int(r.id[1]) for r in st0 if r.id[0] == " "]
        pst = PDBParser(QUIET=True).get_structure("m", str(tmp))
        ren_st = Structure("m")
        ren_mod = Model(0)
        ren_ch = Chain("A")
        ren_st.add(ren_mod)
        ren_mod.add(ren_ch)
        for res, orig_num in zip([r for r in pst[0]["A"] if r.id[0] == " "], orig_resnums):
            rc = res.copy()
            rc.id = (" ", orig_num, " ")
            ren_ch.add(rc)
        io = PDBIO()
        io.set_structure(ren_st)
        io.save(str(out_pdb), _CleanPolymerSelect(keep_chains={"A"}))
        tmp.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def fetch_structure(
    *,
    pdb_id: str | None = None,
    uniprot: str | None = None,
    cache_dir: str | Path | None = None,
    assembly: int = 1,
    timeout: int = 35,
) -> Path:
    """Download and cache an RCSB biological assembly/mmCIF or AlphaFold DB PDB."""
    import requests

    if bool(pdb_id) == bool(uniprot):
        raise ValueError("Provide exactly one of 'pdb_id' or 'uniprot'")
    root = ensure_dir(Path(cache_dir) if cache_dir else (CACHE_DIR / "structures"))

    if pdb_id:
        pid = pdb_id.strip().upper()
        if not re.fullmatch(r"[A-Z0-9]{4}", pid):
            raise ValueError(f"Invalid 4-character PDB ID: '{pdb_id}'")
        rcsb_dir = ensure_dir(root / "rcsb")
        candidates = (
            [f"{pid}-assembly{assembly}.cif", f"{pid}.cif"]
            if assembly >= 1
            else [f"{pid}.cif"]
        )
        for fname in candidates:
            dest = rcsb_dir / fname
            if dest.exists() and dest.stat().st_size > 128:
                return dest
        for fname in candidates:
            dest = rcsb_dir / fname
            url = f"https://files.rcsb.org/download/{fname}"
            resp = requests.get(url, timeout=timeout)
            if resp.status_code == 200 and "_atom_site" in resp.text:
                dest.write_bytes(resp.content)
                return dest
        raise RuntimeError(f"Failed to download RCSB entry '{pid}' from RCSB PDB")

    acc = str(uniprot).strip().upper()
    if not re.fullmatch(r"[A-Z0-9]{6,12}", acc):
        raise ValueError(f"Invalid UniProt accession: '{uniprot}'")
    af_dir = ensure_dir(root / "alphafold")
    cached = sorted(af_dir.glob(f"AF-{acc}*.pdb"))
    if cached and cached[-1].stat().st_size > 128:
        return cached[-1]
    meta_resp = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}", timeout=timeout)
    if meta_resp.status_code != 200 or not meta_resp.json():
        raise RuntimeError(f"AlphaFold DB lookup failed for '{acc}' (HTTP {meta_resp.status_code})")
    meta = meta_resp.json()[0]
    pdb_url = meta.get("pdbUrl")
    if not pdb_url:
        raise RuntimeError(f"AlphaFold DB returned no pdbUrl for '{acc}'")
    ver = meta.get("latestVersion", 4)
    dest = af_dir / f"AF-{acc}-F1-model_v{ver}.pdb"
    pdb_resp = requests.get(pdb_url, timeout=timeout)
    pdb_resp.raise_for_status()
    dest.write_bytes(pdb_resp.content)
    return dest


def resolve_structure_path(
    pdb_path: str | Path | None = None,
    *,
    pdb_id: str | None = None,
    uniprot: str | None = None,
    cache_dir: str | Path | None = None,
) -> Path:
    """Resolve a local path or fetch from RCSB/AlphaFold DB with clean validation."""
    n_set = sum(x is not None and str(x).strip() != "" for x in (pdb_path, pdb_id, uniprot))
    if n_set != 1:
        raise ValueError("Provide exactly one structure source: pdb_path, pdb_id, or uniprot")
    if pdb_path is not None and str(pdb_path).strip() != "":
        p = Path(pdb_path)
        if not p.exists():
            raise FileNotFoundError(f"Structure file not found: {p}")
        return p
    return fetch_structure(pdb_id=pdb_id, uniprot=uniprot, cache_dir=cache_dir)


def scan_class3_mutation(
    pdb_path: str | Path | None,
    mutation: str,
    *,
    pdb_id: str | None = None,
    uniprot: str | None = None,
    chain: str | None = None,
    repack: bool = False,
    out_dir: str | Path | None = None,
    report_html: str | Path | None = None,
) -> dict[str, Any]:
    """Quantify WT vs mutant local Class III cryptic cavity volume change (Delta V)."""
    src = resolve_structure_path(pdb_path, pdb_id=pdb_id, uniprot=uniprot)
    wt_req, pos, mut_aa = parse_mutation(mutation)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clean_full, cmap = _clean_structure_to_pdb(src, tmp / "full.pdb")
        target_chain = cmap.get(chain, chain) if chain else next(iter(cmap.values()))
        st = PDBParser(QUIET=True).get_structure("s", str(clean_full))[0]
        if target_chain not in st:
            raise ValueError(f"Chain '{chain}' not found in {src.name}; available={list(cmap.keys())}")
        if (" ", pos, " ") not in st[target_chain]:
            raise ValueError(f"Residue {pos} not found in chain {target_chain} of {src.name}")

        res_obj = st[target_chain][(" ", pos, " ")]
        actual_wt = THREE_TO_ONE.get(res_obj.get_resname().upper(), "X")
        wt_aa = wt_req or actual_wt
        wt_mismatch_warning = None
        if wt_req and actual_wt != wt_req:
            wt_mismatch_warning = (
                f"Structure residue {target_chain}:{pos} is {actual_wt} (expected {wt_req})"
            )

        wt_pdb, _ = _clean_structure_to_pdb(clean_full, tmp / "wt_chainA.pdb", keep_chains=[target_chain])
        # Rename single extracted chain to A for uniform handling
        st_w = PDBParser(QUIET=True).get_structure("w", str(wt_pdb))[0]
        ch0 = next(iter(st_w))
        if ch0.id != "A":
            ch0.id = "A"
            io = PDBIO()
            io.set_structure(st_w)
            io.save(str(wt_pdb))

        rsa_df = compute_structure_rsa(wt_pdb)
        row_rsa = rsa_df[rsa_df["resseq"] == pos]
        wt_rsa = float(row_rsa["rsa"].iloc[0]) if not row_rsa.empty else None

        cw = _local_kvfinder_box(wt_pdb, pos, "A")
        mut_pdb = tmp / "mut_chainA.pdb"
        method = "sidechain_truncation"
        if repack and _repack_mutant_openmm(wt_pdb, pos, mut_aa, mut_pdb):
            method = "openmm_repack"
        else:
            _clean_structure_to_pdb(wt_pdb, mut_pdb, keep_chains=["A"], trunc_pos=("A", pos))
        cm = _local_kvfinder_box(mut_pdb, pos, "A")

    d_vol_sc = physchem_delta(wt_aa, mut_aa)["d_volume"] if wt_aa in AA1_TO_3 else None
    delta_v = round(cm["volume_touching"] - cw["volume_touching"], 2)
    report: dict[str, Any] = {
        "structure": src.name,
        "chain": target_chain,
        "mutation": f"{wt_aa}{pos}{mut_aa}",
        "pos": int(pos),
        "wt_aa_structure": actual_wt,
        "wt_aa_query": wt_aa,
        "mut_aa": mut_aa,
        "wt_rsa": wt_rsa,
        "sidechain_d_volume_A3": round(float(d_vol_sc), 2) if d_vol_sc is not None else None,
        "wt_cavity_vol_A3": cw["volume_touching"],
        "mut_cavity_vol_A3": cm["volume_touching"],
        "delta_cavity_vol_A3": delta_v,
        "is_class3_opener": bool(delta_v >= 10.0),
        "method": method,
        "warning": wt_mismatch_warning,
    }
    if out_dir is not None:
        op = Path(out_dir)
        if op.suffix.lower() == ".json":
            ensure_dir(op.parent)
            op.write_text(json.dumps(report, indent=2), encoding="utf-8")
        elif op.suffix.lower() == ".csv":
            ensure_dir(op.parent)
            pd.DataFrame([report]).to_csv(op, index=False)
        else:
            od = ensure_dir(op)
            (od / "class3_scan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            pd.DataFrame([report]).to_csv(od / "class3_scan.csv", index=False)
    if report_html is not None:
        from .reporting import build_structure_html_report
        pseudo_rep = {
            "structure": report["structure"],
            "detector": report["method"],
            "chains": {target_chain: 0},
            "n_biological_interfaces": 0,
            "interfaces": [],
            "n_pockets_total": 0,
            "class_counts": {"I": 0, "II": 0, "III": 1 if report["is_class3_opener"] else 0, "IV": 0},
            "pockets": [],
            "mutation_scan": report,
        }
        build_structure_html_report(pseudo_rep, struct_path=src, out_path=report_html)
    return report


def fuse_multistate_pockets(
    sources: list[dict[str, Any]],
    *,
    radius: float = 5.5,
    k_rrf: float = 3.0,
    interchain_boost: float = 0.20,
) -> list[dict[str, Any]]:
    """State-Aware Reciprocal Rank Fusion (RRF) across structural conformers and cavity detectors.

    Each source dict supplies ``name`` (e.g. ``'apo'``, ``'afdb'``, ``'kv'``, ``'vr'``, ``'rep'``,
    ``'pred'``), ``weight``, optional ``use_conf`` (True for calibrated ML pocket scorers), and
    ``pockets`` ordered descending by detector confidence with coordinates (``center`` array or
    ``center_x/y/z``) and optional ``score`` / ``interchain_frac``.
    """
    items: list[dict[str, Any]] = []
    for src in sources:
        w_base = float(src.get("weight", 1.0))
        use_conf = bool(src.get("use_conf", False))
        sname = str(src.get("name", "unknown"))
        for rank_idx, pk in enumerate(src.get("pockets") or [], start=1):
            if "center" in pk and pk["center"] is not None:
                c_xyz = np.asarray(pk["center"], dtype=float)
            else:
                c_xyz = np.array(
                    [float(pk.get("center_x", 0.0)), float(pk.get("center_y", 0.0)), float(pk.get("center_z", 0.0))],
                    dtype=float,
                )
            ic = float(pk.get("interchain_frac", 0.0))
            if ic == 0.0 and isinstance(pk.get("chains"), (list, tuple, set)) and len(pk["chains"]) >= 2:
                ic = 1.0
            conf_mult = 1.0
            if use_conf:
                sc_val = float(pk.get("score", 0.0))
                conf_mult = 0.70 + 0.60 * min(1.0, max(0.0, sc_val / 10.0))
            contrib = (w_base * conf_mult * (1.0 + interchain_boost * ic)) / (k_rrf + float(rank_idx))
            items.append({
                "center": c_xyz,
                "contrib": contrib,
                "src": sname,
                "is_ml": use_conf,
                "raw": pk,
            })

    clusters: list[dict[str, Any]] = []
    for it in sorted(items, key=lambda x: -x["contrib"]):
        best_cl = None
        best_d = radius + 1e-6
        for cl in clusters:
            d = float(np.linalg.norm(cl["anchor"] - it["center"]))
            if d <= radius and d < best_d:
                best_d = d
                best_cl = cl
        if best_cl is None:
            clusters.append({
                "anchor": it["center"],
                "ml_anchor": it["center"] if it["is_ml"] else None,
                "by_src": {it["src"]: it["contrib"]},
                "rep_raw": it["raw"],
            })
        else:
            if it["contrib"] > best_cl["by_src"].get(it["src"], 0.0):
                best_cl["by_src"][it["src"]] = it["contrib"]
            if best_cl["ml_anchor"] is None and it["is_ml"]:
                best_cl["ml_anchor"] = it["center"]

    fused: list[dict[str, Any]] = []
    for cl in clusters:
        cen = cl["ml_anchor"] if cl["ml_anchor"] is not None else cl["anchor"]
        srcs = set(cl["by_src"])
        n_ml = sum(1 for k in srcs if k in ("apo", "afdb", "rep", "pred", "p2rank"))
        n_geom = sum(1 for k in srcs if k in ("kv", "vr", "pykvfinder", "alphasphere"))
        synergy = 1.0 + (0.22 if (n_ml >= 1 and n_geom >= 1) else 0.0) + (0.18 if n_geom >= 2 else 0.0)
        rrf_score = float(sum(cl["by_src"].values())) * synergy
        fused.append({
            "center": cen,
            "center_x": round(float(cen[0]), 3),
            "center_y": round(float(cen[1]), 3),
            "center_z": round(float(cen[2]), 3),
            "score": round(rrf_score, 4),
            "rrf_score": round(rrf_score, 4),
            "n_states_consensus": int(len(srcs)),
            "consensus_sources": sorted(srcs),
        })
    fused.sort(key=lambda x: -x["rrf_score"])
    return fused


def analyze_structure(
    pdb_path: str | Path | None = None,
    *,
    pdb_id: str | None = None,
    uniprot: str | None = None,
    mutation: str | None = None,
    chain: str | None = None,
    use_p2rank: bool = True,
    ranker: str = "evopocket",
    repack: bool = False,
    download_esm2: bool = False,
    functional_residues: set[tuple[str, int]] | None = None,
    out_dir: str | Path | None = None,
    report_html: str | Path | None = None,
    smiles: str | None = None,
) -> dict[str, Any]:
    """Run full Class I-IV multi-state structural analysis on an arbitrary PDB/mmCIF or remote ID."""
    src = resolve_structure_path(pdb_path, pdb_id=pdb_id, uniprot=uniprot)
    ranker_mode = str(ranker or "evopocket").strip().lower()
    if ranker_mode not in ("evopocket", "geometric", "rrf"):
        raise ValueError(f"Unsupported ranker '{ranker}'; choose 'evopocket', 'geometric', or 'rrf'")

    # Fast geometric mode skips external P2Rank JVM startup & ESM-2 forward pass (< 2.5 s)
    effective_p2rank = bool(use_p2rank) and (ranker_mode != "geometric")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        clean_pdb, chain_map = _clean_structure_to_pdb(src, tmp / "clean.pdb")
        st = PDBParser(QUIET=True).get_structure("s", str(clean_pdb))[0]
        chain_lengths = {c.id: sum(1 for r in c if r.id[0] == " ") for c in st}
        chain_seqs: dict[str, tuple[str, list[int]]] = {}
        for ch_obj in st:
            seq_chars: list[str] = []
            res_nums: list[int] = []
            for res_obj in ch_obj:
                if res_obj.id[0] != " ":
                    continue
                aa1 = THREE_TO_ONE.get(res_obj.get_resname().strip().upper(), "")
                if aa1:
                    seq_chars.append(aa1)
                    res_nums.append(int(res_obj.id[1]))
            chain_seqs[ch_obj.id] = ("".join(seq_chars), res_nums)

        # Single-pass in-memory BSA, RSA, and WCN (zero redundant PDB re-cleaning/re-parsing)
        interfaces = _compute_interface_bsa_from_model(st, tmp=tmp)
        rsa_df = _compute_structure_rsa_from_model(st)
        wcn_by_res = _compute_model_wcn_by_res(st)

        bio_pairs = {
            tuple(sorted((iface["chain_a"], iface["chain_b"])))
            for iface in interfaces
            if iface["biological_interface"]
        }
        bsa_max = max((float(i["bsa_A2"]) for i in interfaces), default=0.0)

        pockets: list[dict[str, Any]] = []
        p2_list: list[dict[str, Any]] = []
        detector = "pykvfinder"
        p2rank_notice: str | None = None
        if effective_p2rank:
            if _p2rank_available():
                try:
                    p2_list = _detect_pockets_p2rank(clean_pdb, tmp / "p2rank_out")
                    pockets.extend(p2_list)
                    detector = "p2rank+pykvfinder"
                except Exception:
                    detector = "pykvfinder"
                    p2rank_notice = "P2Rank execution failed; fell back to built-in pyKVFinder + Shrake-Rupley detector."
            else:
                p2rank_notice = (
                    "P2Rank not found on PATH/P2RANK_HOME; using built-in pyKVFinder + Shrake-Rupley detector "
                    "(install P2Rank 2.5.1 and set P2RANK_HOME for full p2rank+pykvfinder mode)."
                )

        kv_step = 0.8 if ranker_mode == "geometric" else 0.6
        kv_list = _detect_cavities_pykvfinder(clean_pdb, rsa_df, step=kv_step)
        pockets.extend(kv_list)

        fused_clusters = fuse_multistate_pockets([
            {"name": "apo", "weight": 3.6, "use_conf": True, "pockets": p2_list},
            {"name": "kv", "weight": 0.72, "use_conf": False, "pockets": kv_list[:3]},
        ])
        for pk in pockets:
            c_xyz = np.array([float(pk.get("center_x", 0.0)), float(pk.get("center_y", 0.0)), float(pk.get("center_z", 0.0))])
            matched = [fc for fc in fused_clusters if float(np.linalg.norm(fc["center"] - c_xyz)) <= 5.5]
            if matched:
                best_fc = max(matched, key=lambda x: x["rrf_score"])
                pk["multistate_rrf_score"] = best_fc["rrf_score"]
                pk["n_states_consensus"] = best_fc["n_states_consensus"]
            else:
                pk["multistate_rrf_score"] = round(float(pk.get("score", 0.0)) * 0.01, 4)
                pk["n_states_consensus"] = 1

    target_chain = chain_map.get(chain, chain) if chain else next(iter(chain_lengths.keys()))
    mut_pos = parse_mutation(mutation)[1] if mutation else None

    # Classify pockets into Classes I-IV before EvoPocketRanker scoring (enables Class II BSA bonus)
    for p in pockets:
        chains_spanned = p.get("chains", [])
        toks = set(p.get("residue_tokens", []))
        is_bio_iface = False
        if len(chains_spanned) >= 2:
            for a, b in itertools.combinations(chains_spanned, 2):
                if tuple(sorted((a, b))) in bio_pairs:
                    is_bio_iface = True
                    break
        touches_func = bool(
            functional_residues
            and any(f"{ch}:{pos}" in toks for ch, pos in functional_residues)
        )
        touches_mut = bool(mut_pos is not None and f"{target_chain}:{mut_pos}" in toks)

        if touches_func:
            p["pocket_class"] = "IV"
        elif is_bio_iface:
            p["pocket_class"] = "II"
        elif touches_mut:
            p["pocket_class"] = "III"
        else:
            p["pocket_class"] = "I"
        p["interchain_frac"] = 1.0 if len(chains_spanned) >= 2 else 0.0
        p["residues"] = [int(t.split(":")[1]) for t in toks if ":" in t and t.split(":")[1].lstrip("-").isdigit()]

    esm2_used = False
    esm2_status = "skipped_ranker_mode"
    esm2_notice: str | None = None
    if ranker_mode in ("evopocket", "geometric"):
        ep_ranker = EvoPocketRanker()
        esm2_probs: dict[int, float] = {}
        if ranker_mode == "evopocket" and target_chain in chain_seqs:
            tseq, tres = chain_seqs[target_chain]
            esm2_probs, esm2_used, esm2_status = predict_sequence_cryptic_probs_with_status(
                tseq, tres, head=ep_ranker.esm2_head, allow_compute=True, allow_download=download_esm2
            )
            if esm2_status == "fallback_geometric_weights_missing":
                esm2_notice = (
                    "Local ESM-2 (650M) weights not found; scoring with geometric/P2Rank features. "
                    "Pass --download-esm2 or set EVOCHAP_ESM2_DIR to enable ESM-2 cryptic-site embeddings."
                )
        pockets = ep_ranker.rank_pockets(
            pockets,
            esm2_res_probs=esm2_probs or None,
            wcn_by_res=wcn_by_res,
            bsa_max_A2=bsa_max,
            mode=("geometric" if ranker_mode == "geometric" else "learned"),
        )
    else:
        pockets.sort(key=lambda x: (-float(x.get("multistate_rrf_score", 0.0)), -float(x.get("score", 0.0))))
        for idx, p in enumerate(pockets, start=1):
            p["evopocket_rank"] = idx

    # Drop internal helper integer list before serialization (residue_tokens already kept)
    for p in pockets:
        p.pop("residues", None)

    mut_report = None
    if mutation:
        mut_report = scan_class3_mutation(src, mutation, chain=chain, repack=repack)

    class_counts = {c: sum(1 for p in pockets if p["pocket_class"] == c) for c in ("I", "II", "III", "IV")}
    if mut_report and mut_report["is_class3_opener"] and class_counts["III"] == 0:
        class_counts["III"] = 1

    report: dict[str, Any] = {
        "structure": src.name,
        "detector": detector,
        "p2rank_notice": p2rank_notice,
        "ranker": ranker_mode,
        "esm2_used": esm2_used,
        "esm2_status": esm2_status,
        "esm2_notice": esm2_notice,
        "chains": chain_lengths,
        "chain_map_original_to_clean": chain_map,
        "n_biological_interfaces": sum(1 for x in interfaces if x["biological_interface"]),
        "interfaces": interfaces,
        "n_pockets_total": len(pockets),
        "class_counts": class_counts,
        "pockets": pockets,
        "mutation_scan": mut_report,
    }

    if out_dir is not None:
        op = Path(out_dir)
        p_df = pd.DataFrame(pockets)
        if not p_df.empty:
            p_df["chains"] = p_df["chains"].apply(lambda xs: ";".join(xs) if isinstance(xs, list) else xs)
            p_df["residue_tokens"] = p_df["residue_tokens"].apply(
                lambda xs: ";".join(xs) if isinstance(xs, list) else xs
            )
        if op.suffix.lower() == ".json":
            ensure_dir(op.parent)
            op.write_text(json.dumps(report, indent=2), encoding="utf-8")
        elif op.suffix.lower() == ".csv":
            ensure_dir(op.parent)
            p_df.to_csv(op, index=False)
        else:
            od = ensure_dir(op)
            (od / "analysis_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            p_df.to_csv(od / "pockets.csv", index=False)
            pd.DataFrame(interfaces).to_csv(od / "interfaces.csv", index=False)

    if report_html is not None:
        from .reporting import build_structure_html_report
        mc_res = None
        if smiles:
            try:
                from .medchem_qc import assess_molecule_medchem
                mc_res = assess_molecule_medchem(smiles)
            except ImportError:
                mc_res = None
        build_structure_html_report(report, struct_path=src, medchem_result=mc_res, out_path=report_html)
    return report


def _batch_worker_item(job: dict[str, Any]) -> dict[str, Any]:
    """Top-level ProcessPoolExecutor worker for parallel batch_analyze."""
    rep = analyze_structure(
        Path(job["resolved_local"]) if job["resolved_local"] else None,
        pdb_id=job["pdb_id"],
        uniprot=job["uniprot"],
        mutation=job["mutation"],
        chain=job["chain"],
        use_p2rank=bool(job["use_p2rank"]),
        ranker=str(job["ranker"]),
        repack=bool(job["repack"]),
        report_html=Path(job["item_html_path"]) if job["item_html_path"] else None,
        smiles=job["smiles"],
    )
    mc_res = None
    if job["smiles"]:
        try:
            from .medchem_qc import assess_molecule_medchem
            mc_res = assess_molecule_medchem(job["smiles"])
        except ImportError:
            mc_res = None

    ms = rep.get("mutation_scan") or {}
    cc = rep.get("class_counts") or {}
    return {
        "name": job["name"],
        "structure": rep["structure"],
        "detector": rep["detector"],
        "ranker": rep.get("ranker", job["ranker"]),
        "n_chains": len(rep.get("chains") or {}),
        "n_biological_interfaces": rep["n_biological_interfaces"],
        "n_pockets_total": rep["n_pockets_total"],
        "class_I": cc.get("I", 0),
        "class_II": cc.get("II", 0),
        "class_III": cc.get("III", 0),
        "class_IV": cc.get("IV", 0),
        "mutation": ms.get("mutation"),
        "delta_cavity_vol_A3": ms.get("delta_cavity_vol_A3"),
        "is_class3_opener": ms.get("is_class3_opener"),
        "medchem_verdict": mc_res.get("medchem_verdict") if mc_res else None,
        "qed": mc_res.get("qed") if mc_res else None,
        "sa_score": mc_res.get("sa_score") if mc_res else None,
        "item_html": job["item_html_rel"],
    }


def batch_analyze(
    input_csv: str | Path,
    out_dir: str | Path,
    *,
    use_p2rank: bool = False,
    ranker: str = "evopocket",
    repack: bool = False,
    write_html: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    """Analyze a CSV batch of structures/mutations/SMILES into summary tables and HTML reports."""
    csv_p = Path(input_csv)
    if not csv_p.exists():
        raise FileNotFoundError(f"Batch input CSV not found: {csv_p}")
    df = pd.read_csv(csv_p)
    if df.empty:
        raise ValueError(f"Batch CSV {csv_p} contains zero rows")

    op_out = Path(out_dir)
    is_file_out = op_out.suffix.lower() in (".json", ".csv")
    od = ensure_dir(op_out.parent if is_file_out else op_out)
    items_dir = ensure_dir(od / "items") if (write_html and not is_file_out) else None
    jobs: list[dict[str, Any]] = []

    for idx, row in df.iterrows():
        def _val(col: str) -> str | None:
            if col not in df.columns:
                return None
            v = row[col]
            if pd.isna(v):
                return None
            s = str(v).strip()
            return s if s else None

        raw_pdb = _val("pdb") or _val("pdb_path")
        pdb_id = _val("pdb_id")
        uniprot = _val("uniprot")
        resolved_local: Path | None = None
        if raw_pdb is not None:
            cand = Path(raw_pdb)
            if not cand.is_absolute():
                if (csv_p.parent / cand).exists():
                    cand = csv_p.parent / cand
                elif (PROJECT_ROOT / cand).exists():
                    cand = PROJECT_ROOT / cand
            resolved_local = cand

        name = _val("name") or _val("target") or (resolved_local.stem if resolved_local else (pdb_id or uniprot or f"target_{idx + 1}"))
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
        mutation = _val("mutation")
        chain = _val("chain")
        smiles = _val("smiles")

        item_html_rel = None
        item_html_path = None
        if write_html and items_dir is not None:
            item_html_rel = f"items/{safe_name}.html"
            item_html_path = str(od / item_html_rel)

        jobs.append({
            "name": name,
            "resolved_local": str(resolved_local) if resolved_local else None,
            "pdb_id": pdb_id,
            "uniprot": uniprot,
            "mutation": mutation,
            "chain": chain,
            "smiles": smiles,
            "use_p2rank": use_p2rank,
            "ranker": ranker,
            "repack": repack,
            "item_html_rel": item_html_rel,
            "item_html_path": item_html_path,
        })

    n_workers = max(1, int(workers))
    if n_workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs))) as ex:
            summary_rows = list(ex.map(_batch_worker_item, jobs))
    else:
        summary_rows = [_batch_worker_item(job) for job in jobs]

    sum_df = pd.DataFrame(summary_rows)
    payload = {
        "n_targets": len(summary_rows),
        "workers": n_workers,
        "ranker": ranker,
        "input_csv": str(csv_p.name),
        "out_dir": str(op_out if is_file_out else od),
        "items": summary_rows,
    }
    if is_file_out:
        if op_out.suffix.lower() == ".csv":
            sum_df.to_csv(op_out, index=False)
        else:
            op_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    else:
        sum_df.to_csv(od / "batch_summary.csv", index=False)
        (od / "batch_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if write_html:
            from .reporting import build_batch_html_report
            build_batch_html_report(summary_rows, out_path=od / "batch_report.html")
            payload["batch_html"] = str(od / "batch_report.html")
    return payload


def query_atlas(
    *,
    gene: str | None = None,
    uniprot: str | None = None,
    tier: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Query the persisted EvoChaperone Atlas gene and variant tables."""
    genes_path = RESULTS_DIR / "evochaperone_genes_v5.csv"
    atlas_path = RESULTS_DIR / "evochaperone_atlas_v5.parquet"
    if not genes_path.exists():
        raise FileNotFoundError(f"Atlas gene table not found at {genes_path}")

    gdf = pd.read_csv(genes_path)
    if gene:
        gdf = gdf[gdf["gene"].astype(str).str.upper() == gene.strip().upper()]
    if uniprot:
        gdf = gdf[gdf["uniprot"].astype(str).str.upper() == uniprot.strip().upper()]
    if tier:
        gdf = gdf[gdf["priority_tier"].astype(str).str.lower() == tier.strip().lower()]
    gdf = gdf.head(limit)

    variants_summary: list[dict[str, Any]] = []
    if atlas_path.exists() and not gdf.empty and (gene or uniprot):
        adf = pd.read_parquet(atlas_path)
        sel_genes = set(gdf["gene"].astype(str))
        sub = adf[adf["gene"].isin(sel_genes)].sort_values(
            ["is_cpd", "n_carriers", "pos"], ascending=[False, False, True]
        )
        keep = [
            c for c in [
                "gene", "uniprot", "pos", "wt_aa", "mut_aa", "sig_class", "is_cpd",
                "n_carriers", "dist_to_pocket", "rsa", "nearest_pocket_class",
                "delta_cavity_volume", "ddG_cpd", "priority_tier",
            ] if c in sub.columns
        ]
        variants_summary = json.loads(sub[keep].head(limit).to_json(orient="records"))

    return {
        "n_genes_matched": int(len(gdf)),
        "genes": json.loads(gdf.to_json(orient="records")),
        "variants_preview": variants_summary,
    }


def get_benchmark_summary() -> dict[str, Any]:
    """Load verified external benchmark, clinical TRI, epistasis, PMF, NIM, and MD summaries (v1–v3)."""
    out: dict[str, Any] = {}
    mapping = {
        # Backward-compatible v1 keys
        "asbench_chaperones": RESULTS_DIR / "benchmark_asbench_chaperone_v5_summary.json",
        "cryptobench": RESULTS_DIR / "benchmark_cryptobench_v5_summary.json",
        "tsuboyama_epistasis": RESULTS_DIR / "tsuboyama_v5_summary.json",
        "pagel_ctmc": RESULTS_DIR / "pagel_top_pairs_summary.json",
        "proteome_enrichment": RESULTS_DIR / "proteome_enrichment_v4_summary.json",
        # v2.0 Q1+ flagship summaries
        "tri_atlas": RESULTS_DIR / "tri_atlas_v2_summary.json",
        "proteome_enrichment_v2": RESULTS_DIR / "proteome_enrichment_v2_summary.json",
        "pagel_full_v2": RESULTS_DIR / "pagel_full_v2_summary.json",
        "tsuboyama_v2": RESULTS_DIR / "tsuboyama_v2_summary.json",
        "asbench_chaperones_v2": RESULTS_DIR / "benchmark_asbench_chaperone_v2_summary.json",
        "cryptobench_v2": RESULTS_DIR / "benchmark_cryptobench_v2_summary.json",
        "class3_scan_v2": RESULTS_DIR / "class3_scan_v2_summary.json",
        "medchem_novelty_v2": RESULTS_DIR / "medchem_novelty_v2.json",
        "two_model_crossscore_v2": RESULTS_DIR / "two_model_crossscore_v2.json",
        # v3.0 Nature-family & NVIDIA NIM flagship summaries
        "nim_v3_health": RESULTS_DIR / "nim_v3_health.json",
        "clinical_amenable_summary_v3": RESULTS_DIR / "clinical_amenable_summary_v3.json",
        "evo2_clinical_summary_v3": RESULTS_DIR / "evo2_clinical_summary_v3.json",
        "tri_atlas_v3": RESULTS_DIR / "tri_atlas_v3_summary.json",
        "asbench_chaperones_v3": RESULTS_DIR / "benchmark_asbench_chaperone_v3_summary.json",
        "cryptobench_v3": RESULTS_DIR / "benchmark_cryptobench_v3_summary.json",
        "class3_scan_v3": RESULTS_DIR / "class3_scan_v3_summary.json",
        "design_v3": RESULTS_DIR / "design_v3_summary.json",
        "md_v3": RESULTS_DIR / "md_v3_summary.json",
        # v3.2 / v3.3 flagship zero-pseudoreplication summaries
        "nim_v3_2_health": RESULTS_DIR / "nim_v3_2_health.json",
        "kermt_nim_probe_v3_4": RESULTS_DIR / "kermt_nim_probe_v3_4.json",
        "benchmark_sota_v3_2": RESULTS_DIR / "benchmark_sota_v3_2.json",
        "benchmark_sota_v3_3": RESULTS_DIR / "benchmark_sota_v3_3.json",
        "benchmark_sota_v3_4": RESULTS_DIR / "benchmark_sota_v3_4.json",
        "benchmark_sota_v3_5": RESULTS_DIR / "benchmark_sota_v3_5.json",
        "benchmark_sota_v3_6": RESULTS_DIR / "benchmark_sota_v3_6.json",
        "tri_atlas_v3_2": RESULTS_DIR / "tri_atlas_v3_2_summary.json",
        "tri_atlas_v3_4": RESULTS_DIR / "tri_atlas_v3_4_summary.json",
        "tri_atlas_v3_5": RESULTS_DIR / "tri_atlas_v3_5_summary.json",
        "tri_atlas_v3_6": RESULTS_DIR / "tri_atlas_v3_6_summary.json",
        "evo2_clinical_v3_2": RESULTS_DIR / "evo2_clinical_summary_v3_2.json",
        "evo2_clinical_v3_6": RESULTS_DIR / "evo2_clinical_summary_v3_6.json",
        "class3_experimental_v3_3": RESULTS_DIR / "class3_experimental_pairs_v3_3.json",
        "class3_experimental_v3_4": RESULTS_DIR / "class3_experimental_pairs_v3_4.json",
        "decoy_benchmark_v3_2": RESULTS_DIR / "decoy_benchmark_40act_v3_2_summary.json",
        "decoy_benchmark_v3_3": RESULTS_DIR / "decoy_benchmark_40act_v3_3_summary.json",
        "decoy_benchmark_v3_5": RESULTS_DIR / "decoy_benchmark_40act_v3_5_summary.json",
        "decoy_benchmark_v3_6": RESULTS_DIR / "decoy_benchmark_40act_v3_6_summary.json",
        "pmf_ttr_unbind_v3_2": RESULTS_DIR / "pmf_ttr_unbind_v3_2.json",
        "pmf_ttr_unbind_v3_3": RESULTS_DIR / "pmf_ttr_unbind_v3_3.json",
        "pmf_ttr_unbind_v3_4": RESULTS_DIR / "pmf_ttr_unbind_v3_4.json",
        "pmf_ttr_unbind_v3_5": RESULTS_DIR / "pmf_ttr_unbind_v3_5.json",
        "pmf_ttr_unbind_v3_6": RESULTS_DIR / "pmf_ttr_unbind_v3_6.json",
        "md_v3_3": RESULTS_DIR / "md_v3_3_summary.json",
        "md_v3_4": RESULTS_DIR / "md_v3_4_summary.json",
        "md_v3_5": RESULTS_DIR / "md_v3_5_summary.json",
        "md_v3_6": RESULTS_DIR / "md_v3_6_summary.json",
    }
    for k, p in mapping.items():
        if p.exists():
            out[k] = json.loads(p.read_text(encoding="utf-8"))

    for csv_nm, key in (
        ("tri_v3_2_logo_benchmark.csv", "tri_v3_2_logo_benchmark"),
        ("tri_v3_2_same_am_benchmark.csv", "tri_v3_2_same_am_benchmark"),
        ("tri_v3_4_logo_benchmark.csv", "tri_v3_4_logo_benchmark"),
        ("tri_v3_4_same_am_benchmark.csv", "tri_v3_4_same_am_benchmark"),
        ("tri_v3_5_logo_benchmark.csv", "tri_v3_5_logo_benchmark"),
        ("tri_v3_5_same_am_benchmark.csv", "tri_v3_5_same_am_benchmark"),
        ("tri_v3_6_logo_benchmark.csv", "tri_v3_6_logo_benchmark"),
        ("tri_v3_6_same_am_benchmark.csv", "tri_v3_6_same_am_benchmark"),
    ):
        cp = RESULTS_DIR / csv_nm
        if cp.exists():
            out[key] = json.loads(pd.read_csv(cp).to_json(orient="records"))

    fda3_p = RESULTS_DIR / "fda_screen_v3_summary.json"
    if fda3_p.exists():
        f3 = json.loads(fda3_p.read_text(encoding="utf-8"))
        out["fda_screen_v3"] = {
            "n_fda_library_total": f3.get("n_fda_library_total"),
            "n_oral_therapeutic_docked": f3.get("n_oral_therapeutic_docked"),
            "fluorescein_excluded": f3.get("fluorescein_excluded"),
            "ldlr_w490g_fix": f3.get("ldlr_w490g_fix"),
            "multi_engine_decoy_benchmark": f3.get("multi_engine_decoy_benchmark", {}),
        }

    fda_p = RESULTS_DIR / "fda_screen_v2_summary.json"
    if fda_p.exists():
        fda_raw = json.loads(fda_p.read_text(encoding="utf-8"))
        out["fda_screen_v2"] = {
            "n_fda_library_total": fda_raw.get("n_fda_library_total"),
            "n_fda_medchem_qc_screened": fda_raw.get("n_fda_medchem_qc_screened"),
            "n_fda_docked_3d": fda_raw.get("n_fda_docked_3d"),
            "n_targets": fda_raw.get("n_targets"),
            "n_total_dockings_stage1": fda_raw.get("n_total_dockings_stage1"),
            "decoy_benchmark": fda_raw.get("decoy_benchmark", {}),
            "n_bioisosteres": len(fda_raw.get("ttr_bioisostere_panel", [])),
        }

    pmf_p = RESULTS_DIR / "pmf_ttr_dissociation_v2.json"
    if pmf_p.exists():
        pmf_raw = json.loads(pmf_p.read_text(encoding="utf-8"))
        out["pmf_ttr_dissociation_v2"] = [
            {
                "arm": x.get("arm"),
                "d0_native_A": x.get("d0_native_A"),
                "n_windows": x.get("n_windows"),
                "delta_g_dissoc_kcal_mol": x.get("delta_g_dissoc_kcal_mol"),
                "delta_g_dissoc_sem_kcal_mol": x.get("delta_g_dissoc_sem_kcal_mol"),
                "ti_dg_dissoc_kcal_mol": x.get("ti_dg_dissoc_kcal_mol"),
            }
            for x in pmf_raw.get("pmfs", [])
        ]

    for fname, key in [
        ("md_rescue_v6_summary.csv", "md_v6"),
        ("md_rescue_v5_summary.csv", "md_v5"),
        ("md_v2_extended_summary.csv", "md_v2"),
        ("md_ie_dielectric_v2.csv", "md_ie_dielectric_v2"),
        ("md_dccm_allostery_v2.csv", "md_dccm_allostery_v2"),
    ]:
        mp = RESULTS_DIR / fname
        if mp.exists():
            df = pd.read_csv(mp)
            out[key] = json.loads(df.to_json(orient="records"))
    return out
