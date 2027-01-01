"""High-level hosted NVIDIA BioNeMo NIM workflows with explicit allow_hosted gating."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .client import NimError, call, is_hosted_allowed


def _extract_a3m(msa_resp: dict[str, Any]) -> str | None:
    aln = msa_resp.get("alignments") or {}
    for db in aln.values():
        if isinstance(db, dict) and isinstance(db.get("a3m"), dict):
            txt = db["a3m"].get("alignment")
            if isinstance(txt, str) and txt.strip():
                return txt
    return None


def run_nim_cofold(
    sequences: list[str],
    *,
    ligand_smiles: list[str] | None = None,
    use_msa: bool = True,
    recycling_steps: int = 3,
    sampling_steps: int = 50,
    diffusion_samples: int = 1,
    allow_hosted: bool = False,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run Boltz-2 NIM co-folding (optionally with ColabFold MSA NIM) for public sequences."""
    seqs = [s.strip().upper() for s in sequences if s and s.strip()]
    if not seqs:
        raise ValueError("At least one protein amino-acid sequence is required")
    if not is_hosted_allowed(allow_hosted):
        raise NimError(
            "NIM co-folding requires --allow-hosted (or allow_hosted=True / NIMCODE_ALLOW_HOSTED=1) "
            "after confirming that sequences are public."
        )

    msa_cache: dict[str, dict[str, Any]] = {}
    chains = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    polymers: list[dict[str, Any]] = []
    for idx, seq in enumerate(seqs):
        poly: dict[str, Any] = {
            "id": chains[idx],
            "molecule_type": "protein",
            "sequence": seq,
        }
        if use_msa:
            if seq not in msa_cache:
                mres = call(
                    "msa",
                    {
                        "sequence": seq,
                        "e_value": 0.0001,
                        "iterations": 1,
                        "output_alignment_formats": ["a3m"],
                    },
                    allow_hosted=True,
                    timeout_s=600,
                ).response
                a3m_txt = _extract_a3m(mres)
                if a3m_txt:
                    msa_cache[seq] = {"uniref90": {"a3m": {"alignment": a3m_txt, "format": "a3m"}}}
            if seq in msa_cache:
                poly["msa"] = msa_cache[seq]
        polymers.append(poly)

    lig_list: list[dict[str, Any]] = []
    for l_idx, smi in enumerate([x.strip() for x in (ligand_smiles or []) if x and x.strip()], start=1):
        lig_list.append({
            "id": f"L{l_idx}",
            "smiles": smi,
            "predict_affinity": True,
        })

    body: dict[str, Any] = {
        "polymers": polymers,
        "output_format": "mmcif",
        "recycling_steps": int(recycling_steps),
        "sampling_steps": int(sampling_steps),
        "diffusion_samples": int(diffusion_samples),
    }
    if lig_list:
        body["ligands"] = lig_list

    res = call("boltz2", body, allow_hosted=True, timeout_s=1200)
    resp = res.response
    cif_txt = str((resp.get("structures") or [{}])[0].get("structure", ""))

    cif_path: str | None = None
    if out_dir is not None and cif_txt:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        cpath = od / f"boltz2_{res.request_sha256[:12]}.cif"
        cpath.write_text(cif_txt, encoding="utf-8")
        cif_path = str(cpath)

    payload = {
        "tool": "boltz2",
        "request_sha256": res.request_sha256,
        "cache_hit": res.cache_hit,
        "n_chains": len(polymers),
        "n_ligands": len(lig_list),
        "used_msa_nim": use_msa and bool(msa_cache),
        "iptm_scores": resp.get("iptm_scores") or [],
        "ptm_scores": resp.get("ptm_scores") or [],
        "complex_plddt_scores": resp.get("complex_plddt_scores") or [],
        "affinities": resp.get("affinities") or {},
        "cif_path": cif_path,
        "cif_chars": len(cif_txt),
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / f"boltz2_{res.request_sha256[:12]}_summary.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    return payload
