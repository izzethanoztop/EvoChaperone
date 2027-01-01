"""RDKit medicinal chemistry, reactive/anti-aromatic ring, and synthetic accessibility QC."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem, RDConfig
from rdkit.Chem import Descriptors, FilterCatalog, QED

_SASCORER: Any | None = None


def _get_sascorer() -> Any | None:
    """Lazy-load RDKit's Ertl & Schuffenhauer SA_Score contrib module."""
    global _SASCORER
    if _SASCORER is not None:
        return _SASCORER
    sa_dir = Path(RDConfig.RDContribDir) / "SA_Score"
    if sa_dir.exists() and str(sa_dir) not in sys.path:
        sys.path.append(str(sa_dir))
    try:
        import sascorer  # type: ignore
        _SASCORER = sascorer
    except Exception:
        _SASCORER = None
    return _SASCORER


def _build_catalog(kind: Any) -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(kind)
    return FilterCatalog.FilterCatalog(params)


_PAINS_CAT = _build_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_BRENK_CAT = _build_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
_NIH_CAT = _build_catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.NIH)

# Explicit anti-aromatic / strained cross-conjugated reactive ring alerts missed by PAINS
_REACTIVE_RING_SMARTS: dict[str, tuple[Chem.Mol, ...]] = {
    "cyclopentadienone": tuple(
        p for p in (
            Chem.MolFromSmarts("[#8]=[#6]1[#6]=[#6][#6]=[#6]1"),
            Chem.MolFromSmarts("[#8]=[C,c]1[C,c]=[C,c][C,c]=[C,c]1"),
        ) if p is not None
    ),
    "fulvene": tuple(
        p for p in (
            Chem.MolFromSmarts("[#6;X3]=[#6]1[#6]=[#6][#6]=[#6]1"),
            Chem.MolFromSmarts("[C,c]=[C,c]1[C,c]=[C,c][C,c]=[C,c]1"),
        ) if p is not None
    ),
    "cyclobutadiene": tuple(
        p for p in (
            Chem.MolFromSmarts("[#6;X3]1=[#6;X3][#6;X3]=[#6;X3]1"),
            Chem.MolFromSmarts("[c]1[c][c][c]1"),
        ) if p is not None
    ),
}

# Explicit aliphatic/non-aromatic vinyl halide alerts missed by PAINS/Brenk in v1.x
_VINYL_HALIDE_SMARTS: dict[str, tuple[Chem.Mol, ...]] = {
    "vic_vinyl_dihalide": tuple(
        p for p in (
            Chem.MolFromSmarts("[C;!a;X3]([Cl,Br,I])=[C;!a;X3]([Cl,Br,I])"),
        ) if p is not None
    ),
    "gem_vinyl_dihalide": tuple(
        p for p in (
            Chem.MolFromSmarts("[C;!a;X3]([Cl,Br,I])([Cl,Br,I])=[C;!a;X3]"),
        ) if p is not None
    ),
    "vinyl_halide": tuple(
        p for p in (
            Chem.MolFromSmarts("[C;!a;X3]([Cl,Br,I])=[C;!a;X3]"),
        ) if p is not None
    ),
}


def detect_reactive_rings(mol: Chem.Mol) -> list[str]:
    """Return sorted alert names for anti-aromatic or reactive cross-conjugated rings."""
    hits: list[str] = []
    for label, patterns in _REACTIVE_RING_SMARTS.items():
        if any(mol.HasSubstructMatch(pat) for pat in patterns):
            hits.append(label)
    return sorted(hits)


def detect_vinyl_halides(mol: Chem.Mol) -> list[str]:
    """Return sorted alert names for non-aromatic vinyl halide / dihalovinyl motifs."""
    hits: list[str] = []
    for label, patterns in _VINYL_HALIDE_SMARTS.items():
        if any(mol.HasSubstructMatch(pat) for pat in patterns):
            hits.append(label)
    return sorted(hits)


def compute_sa_score(mol: Chem.Mol) -> float | None:
    """Compute Ertl & Schuffenhauer Synthetic Accessibility (1=easy .. 10=hard)."""
    scorer = _get_sascorer()
    if scorer is None:
        return None
    try:
        return round(float(scorer.calculateScore(mol)), 3)
    except Exception:
        return None


def _catalog_alerts(catalog: FilterCatalog.FilterCatalog, mol: Chem.Mol) -> list[str]:
    return sorted({entry.GetDescription() for entry in catalog.GetMatches(mol)})


def assess_molecule_medchem(smiles: str, *, flag_vinyl_halides: bool = True) -> dict[str, Any]:
    """Evaluate drug-likeness, PAINS/BRENK/NIH filters, reactive rings, vinyl halides, and SA score."""
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return {
            "valid_smiles": False,
            "canonical_smiles": None,
            "mw": None,
            "clogp": None,
            "hbd": None,
            "hba": None,
            "tpsa": None,
            "rotatable_bonds": None,
            "qed": None,
            "sa_score": None,
            "ro5_violations": None,
            "pains_alerts": "invalid_smiles",
            "brenk_alerts": "",
            "nih_alerts": "",
            "reactive_ring_alerts": "",
            "vinyl_halide_alerts": "",
            "n_pains": 0,
            "n_brenk": 0,
            "n_nih": 0,
            "n_reactive_rings": 0,
            "n_vinyl_halides": 0,
            "reactive_ring_flag": False,
            "vinyl_halide_flag": False,
            "passes_standard_pains_qed": False,
            "passes_medchem_qc": False,
            "medchem_verdict": "invalid_smiles",
        }

    mw = float(Descriptors.MolWt(mol))
    clogp = float(Descriptors.MolLogP(mol))
    hbd = int(Descriptors.NumHDonors(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    tpsa = float(Descriptors.TPSA(mol))
    rot = int(Descriptors.NumRotatableBonds(mol))
    qed_val = float(QED.qed(mol))
    sa_val = compute_sa_score(mol)

    ro5_violations = sum([
        mw > 500.0,
        clogp > 5.0,
        hbd > 5,
        hba > 10,
    ])

    pains = _catalog_alerts(_PAINS_CAT, mol)
    brenk = _catalog_alerts(_BRENK_CAT, mol)
    nih = _catalog_alerts(_NIH_CAT, mol)
    reactive_rings = detect_reactive_rings(mol)
    vinyl_halides = detect_vinyl_halides(mol)

    passes_std = (ro5_violations <= 1) and (qed_val >= 0.55) and (len(pains) == 0)
    reactive_flag = len(reactive_rings) > 0
    vinyl_flag = len(vinyl_halides) > 0
    passes_qc = (
        ro5_violations <= 1
        and (qed_val >= 0.55)
        and (len(pains) == 0)
        and (len(brenk) == 0)
        and (len(nih) == 0)
        and (not reactive_flag)
        and (not (flag_vinyl_halides and vinyl_flag))
        and (sa_val is None or sa_val <= 6.0)
    )

    if passes_qc:
        verdict = "PASS"
    elif reactive_flag:
        verdict = "FAIL_REACTIVE_RING:" + "+".join(reactive_rings)
    elif flag_vinyl_halides and vinyl_flag:
        verdict = "FAIL_VINYL_HALIDE:" + "+".join(vinyl_halides)
    elif pains or brenk or nih:
        alerts = pains + brenk + nih
        verdict = "FLAG_SUBSTRUCT:" + "+".join(alerts[:3])
    elif ro5_violations > 1 or qed_val < 0.55:
        verdict = "BEYOND_RO5_OR_LOW_QED"
    else:
        verdict = "HIGH_SA"

    return {
        "valid_smiles": True,
        "canonical_smiles": Chem.MolToSmiles(mol),
        "mw": round(mw, 2),
        "clogp": round(clogp, 3),
        "hbd": hbd,
        "hba": hba,
        "tpsa": round(tpsa, 2),
        "rotatable_bonds": rot,
        "qed": round(qed_val, 3),
        "sa_score": sa_val,
        "ro5_violations": int(ro5_violations),
        "pains_alerts": "; ".join(pains) if pains else "none",
        "brenk_alerts": "; ".join(brenk) if brenk else "none",
        "nih_alerts": "; ".join(nih) if nih else "none",
        "reactive_ring_alerts": "; ".join(reactive_rings) if reactive_rings else "none",
        "vinyl_halide_alerts": "; ".join(vinyl_halides) if vinyl_halides else "none",
        "n_pains": len(pains),
        "n_brenk": len(brenk),
        "n_nih": len(nih),
        "n_reactive_rings": len(reactive_rings),
        "n_vinyl_halides": len(vinyl_halides),
        "reactive_ring_flag": reactive_flag,
        "vinyl_halide_flag": vinyl_flag,
        "passes_standard_pains_qed": bool(passes_std),
        "passes_medchem_qc": bool(passes_qc),
        "medchem_verdict": verdict,
    }


def _assess_chunk(items: list[tuple[str, str, bool]]) -> list[dict[str, Any]]:
    """Top-level worker helper for ProcessPoolExecutor batch MedChem QC."""
    out: list[dict[str, Any]] = []
    for mol_id, smi, flag_vh in items:
        rec = assess_molecule_medchem(smi, flag_vinyl_halides=flag_vh)
        rec["id"] = mol_id
        rec["input_smiles"] = smi
        out.append(rec)
    return out


def assess_smiles_batch(
    records: list[tuple[str, str]],
    *,
    workers: int = 1,
    flag_vinyl_halides: bool = True,
    chunk_size: int = 250,
) -> pd.DataFrame:
    """High-throughput batch MedChem QC over `(id, smiles)` pairs using ProcessPoolExecutor."""
    if not records:
        return pd.DataFrame()
    n_workers = max(1, int(workers))
    payload = [(str(mid), str(smi), bool(flag_vinyl_halides)) for mid, smi in records]
    if n_workers == 1 or len(payload) < max(64, chunk_size):
        rows = _assess_chunk(payload)
    else:
        from concurrent.futures import ProcessPoolExecutor

        chunks = [payload[i : i + chunk_size] for i in range(0, len(payload), chunk_size)]
        rows = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for chunk_res in ex.map(_assess_chunk, chunks):
                rows.extend(chunk_res)
    df = pd.DataFrame(rows)
    lead_cols = [c for c in ("id", "input_smiles", "canonical_smiles") if c in df.columns]
    rest = [c for c in df.columns if c not in lead_cols]
    return df[lead_cols + rest]


def assess_smiles_file(
    input_path: str | Path,
    *,
    out_path: str | Path | None = None,
    smiles_col: str = "smiles",
    id_col: str | None = None,
    workers: int = 1,
    flag_vinyl_halides: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Screen a .smi / .txt / .csv / .tsv molecular library with parallel MedChem QC."""
    import time

    t0 = time.perf_counter()
    in_p = Path(input_path)
    if not in_p.exists():
        raise FileNotFoundError(f"SMILES input file not found: {in_p}")

    suf = in_p.suffix.lower()
    records: list[tuple[str, str]] = []
    if suf in (".csv", ".tsv"):
        sep = "\t" if suf == ".tsv" else ","
        df_in = pd.read_csv(in_p, sep=sep)
        scol = smiles_col if smiles_col in df_in.columns else next(
            (c for c in df_in.columns if "smiles" in c.lower()), df_in.columns[0]
        )
        icol = id_col if (id_col and id_col in df_in.columns) else next(
            (c for c in df_in.columns if c.lower() in ("id", "name", "compound_id", "chembl_id", "mol_id")),
            None,
        )
        for idx, row in enumerate(df_in.itertuples(index=False), start=1):
            smi = str(getattr(row, scol) if hasattr(row, scol) else df_in.iloc[idx - 1][scol]).strip()
            mid = str(getattr(row, icol)) if (icol and hasattr(row, icol)) else f"MOL_{idx:06d}"
            records.append((mid, smi))
    else:
        for idx, raw in enumerate(in_p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            ln = raw.strip()
            if not ln or ln.startswith("#"):
                continue
            parts = ln.split()
            smi = parts[0]
            mid = parts[1] if len(parts) >= 2 else f"MOL_{idx:06d}"
            records.append((mid, smi))

    qc_df = assess_smiles_batch(records, workers=workers, flag_vinyl_halides=flag_vinyl_halides)
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    n_total = int(len(qc_df))
    n_pass = int(qc_df["passes_medchem_qc"].sum()) if ("passes_medchem_qc" in qc_df.columns and n_total) else 0
    n_valid = int(qc_df["valid_smiles"].sum()) if ("valid_smiles" in qc_df.columns and n_total) else 0
    summary = {
        "input_file": in_p.name,
        "n_molecules": n_total,
        "n_valid": n_valid,
        "n_pass_medchem_qc": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(n_total, 1), 2),
        "workers": max(1, int(workers)),
        "elapsed_s": round(elapsed_s, 3),
        "throughput_mol_per_min": round(60.0 * n_total / elapsed_s, 1),
    }
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        if op.suffix.lower() == ".json":
            op.write_text(
                __import__("json").dumps({"summary": summary, "records": qc_df.to_dict("records")}, indent=2),
                encoding="utf-8",
            )
        else:
            qc_df.to_csv(op, index=False)
    return qc_df, summary


def assess_dataframe_medchem(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    *,
    flag_vinyl_halides: bool = True,
    workers: int = 1,
) -> pd.DataFrame:
    """Append MedChem QC metrics onto a copy of ``df`` indexed cleanly."""
    if workers > 1 and len(df) >= 64:
        recs = [(str(i), str(s)) for i, s in zip(df.index, df[smiles_col].astype(str))]
        qc_df = assess_smiles_batch(recs, workers=workers, flag_vinyl_halides=flag_vinyl_halides)
        qc_df = qc_df.drop(columns=["id", "input_smiles"], errors="ignore")
        qc_df.index = df.index
    else:
        rows = [assess_molecule_medchem(s, flag_vinyl_halides=flag_vinyl_halides) for s in df[smiles_col].astype(str)]
        qc_df = pd.DataFrame(rows, index=df.index)
    # Preserve existing columns unless explicitly replaced by QC columns
    out = df.copy()
    for col in qc_df.columns:
        out[col] = qc_df[col]
    return out
