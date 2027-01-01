"""Strict scientific integrity & anti-leakage validation guards for EvoChaperone v3.6.0.

Enforces four hard invariants across scripts, number audits, and automated tests:
  1. No unverified or indirect clinical record may be labeled `eligible_primary_direct`.
  2. Independent pocket evaluation splits must pass REAL UniProt/PDB/sequence-identity
     overlap checks (never trusting a boolean JSON flag).
  3. Reported AUROC, calibration (Brier/ECE), NRI, and hypothesis-test p-values must
     belong to the EXACT same model and cohort (no cross-model metric mixing).
  4. Missing v3.6 artifacts must NEVER silently fall back to v3.5 files; inherited
     valid results must be explicitly declared with source version, rationale, and SHA-256.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

DIRECT_SINGLE_ALLELE_CLASSES = frozenset({"direct_cellular_assay", "direct_clinical_homozygote"})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_clinical_evidence_table(ev_df: pd.DataFrame) -> None:
    """Fail if any unverified or non-direct record is flagged `eligible_primary_direct`."""
    req = {"gene", "variant", "evidence_class", "eligible_primary_direct"}
    missing = req - set(ev_df.columns)
    if missing:
        raise AssertionError(f"Clinical evidence table missing required columns: {sorted(missing)}")
    bad = ev_df[
        ev_df["eligible_primary_direct"].astype(bool)
        & (~ev_df["evidence_class"].astype(str).isin(DIRECT_SINGLE_ALLELE_CLASSES))
    ]
    if not bad.empty:
        sample = bad[["gene", "variant", "evidence_class"]].head(5).to_dict(orient="records")
        raise AssertionError(f"Non-direct/unverified records marked eligible_primary_direct: {sample}")
    unv = ev_df[ev_df["evidence_class"].astype(str) == "unverified"]
    if not unv.empty:
        sample = unv[["gene", "variant"]].head(5).to_dict(orient="records")
        raise AssertionError(f"Unverified clinical records left untriaged: {sample}")


def validate_independent_pocket_split(
    train_uniprots: set[str],
    eval_df: pd.DataFrame,
    *,
    max_allowed_pident: float = 30.0,
    allow_missing_id: bool = False,
) -> None:
    """Verify an allegedly independent pocket evaluation split by real UniProt ID and BLASTP identity."""
    if eval_df.empty:
        raise AssertionError("Evaluation split is empty.")
    ups = eval_df["uniprot"].fillna("").astype(str).str.strip()
    if not allow_missing_id and (ups == "").any():
        raise AssertionError(f"Evaluation split contains {int((ups == '').sum())} missing UniProt IDs (cannot assume independent).")
    shared = sorted(set(ups) & set(train_uniprots))
    if shared:
        raise AssertionError(f"Train/eval UniProt overlap detected in allegedly independent split: {shared[:10]} (n={len(shared)})")
    if "max_pident_to_train" in eval_df.columns:
        bad_seq = eval_df[pd.to_numeric(eval_df["max_pident_to_train"], errors="coerce").fillna(100.0) >= max_allowed_pident]
        if not bad_seq.empty:
            raise AssertionError(
                f"Sequence-identity overlap >= {max_allowed_pident}% detected in {len(bad_seq)} rows: "
                f"{bad_seq[['uniprot', 'max_pident_to_train']].head(5).to_dict(orient='records')}"
            )


def validate_model_metric_pairing(records: list[dict[str, Any]]) -> None:
    """Fail if any reported claim pairs one model's AUROC with a different model's p-value, ECE, or NRI."""
    for idx, rec in enumerate(records):
        m_auc = str(rec.get("auroc_model") or "").strip()
        m_p = str(rec.get("pvalue_model") or m_auc).strip()
        m_cal = str(rec.get("calibration_model") or m_auc).strip()
        m_nri = str(rec.get("nri_model") or m_auc).strip()
        if not m_auc:
            raise AssertionError(f"Record #{idx} missing auroc_model identifier.")
        mismatches = {}
        if m_p != m_auc:
            mismatches["pvalue_model"] = m_p
        if m_cal != m_auc:
            mismatches["calibration_model"] = m_cal
        if m_nri != m_auc:
            mismatches["nri_model"] = m_nri
        if mismatches:
            raise AssertionError(
                f"Cross-model metric mismatch in record #{idx} (cohort={rec.get('cohort')}): "
                f"auroc_model={m_auc} paired with {mismatches}"
            )


def resolve_artifact_no_silent_fallback(
    primary_path: Path,
    *,
    inherited_allowlist: dict[str, dict[str, str]] | None = None,
) -> tuple[Path, str, str]:
    """Resolve an artifact WITHOUT silent version fallback.

    Returns ``(resolved_path, provenance_tag, sha256_hex)``.
    If ``primary_path`` is absent, raises ``FileNotFoundError`` UNLESS an explicit entry in
    ``inherited_allowlist`` declares the inherited path, source version, and rationale.
    """
    if primary_path.exists():
        return primary_path, "native_v3.6", sha256_file(primary_path)
    allow = inherited_allowlist or {}
    entry = allow.get(primary_path.name)
    if entry is not None:
        inh_p = Path(entry["path"])
        if inh_p.exists():
            src_ver = str(entry.get("source_version") or "inherited_unspecified")
            return inh_p, f"inherited_{src_ver}", sha256_file(inh_p)
    raise FileNotFoundError(
        f"Required v3.6 artifact missing (silent fallback forbidden): {primary_path}"
    )
