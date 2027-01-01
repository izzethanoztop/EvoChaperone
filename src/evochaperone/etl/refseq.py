"""Transcript (RefSeq NM_) -> UniProt canonical residue mapping.

Fail-closed: a transcript is only usable when the RefSeq protein aligns to the
UniProt canonical sequence with >= 95% identity over >= 90% of the shorter
sequence. Every mapping records the offset table so variant positions can be
translated exactly and audited.
"""
from __future__ import annotations

from dataclasses import dataclass

from Bio.Align import PairwiseAligner

from ..util import get_text


@dataclass
class TranscriptMap:
    transcript: str
    protein: str
    uniprot_acc: str
    identity: float
    coverage: float
    pos_map: dict[int, int]      # refseq protein position (1-based) -> uniprot position
    valid: bool
    reason: str = ""


_ALIGNER = PairwiseAligner()
_ALIGNER.mode = "global"
_ALIGNER.match_score = 2
_ALIGNER.mismatch_score = -1
_ALIGNER.open_gap_score = -10
_ALIGNER.extend_gap_score = -0.5


def fetch_np(np_acc: str) -> str:
    import time
    time.sleep(0.34)  # NCBI eutils limit: 3 requests/s without an API key
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
           f"db=protein&id={np_acc}&rettype=fasta&retmode=text")
    text = get_text(url, cache_path=None, timeout=60, retries=5)
    return "".join(ln.strip() for ln in text.splitlines()
                   if ln.strip() and not ln.startswith(">"))


def build_transcript_map(transcript: str, np_acc: str, uniprot_acc: str,
                         uniprot_seq: str, ref_seq: str | None = None,
                         min_identity: float = 0.95, min_coverage: float = 0.90) -> TranscriptMap:
    if ref_seq is None:
        try:
            ref_seq = fetch_np(np_acc)
        except Exception as exc:
            return TranscriptMap(transcript, np_acc, uniprot_acc, 0.0, 0.0, {},
                                 False, f"refseq_fetch_failed: {exc}")
    if not ref_seq:
        return TranscriptMap(transcript, np_acc, uniprot_acc, 0.0, 0.0, {},
                             False, "empty_refseq")
    if ref_seq == uniprot_seq:
        return TranscriptMap(transcript, np_acc, uniprot_acc, 1.0, 1.0,
                             {i + 1: i + 1 for i in range(len(ref_seq))}, True)

    aln = _ALIGNER.align(ref_seq, uniprot_seq)[0]
    pos_map: dict[int, int] = {}
    matches = 0
    aligned = 0
    for (r0, r1), (u0, u1) in zip(aln.aligned[0], aln.aligned[1]):
        block = min(r1 - r0, u1 - u0)
        for k in range(block):
            pos_map[r0 + k + 1] = u0 + k + 1
            aligned += 1
            if ref_seq[r0 + k] == uniprot_seq[u0 + k]:
                matches += 1
    identity = matches / max(aligned, 1)
    coverage = aligned / max(min(len(ref_seq), len(uniprot_seq)), 1)
    valid = identity >= min_identity and coverage >= min_coverage
    reason = "" if valid else f"identity={identity:.3f} coverage={coverage:.3f}"
    return TranscriptMap(transcript, np_acc, uniprot_acc, identity, coverage,
                         pos_map, valid, reason)


def transcript_to_protein(uniprot: dict, transcript: str) -> tuple[str | None, str]:
    """Resolve NM_ accession (with or without version) to its NP_ protein."""
    base = transcript.split(".")[0]
    for ref in uniprot.get("refseq", []):
        nt = ref.get("transcript") or ""
        if nt.split(".")[0] == base:
            return ref["protein"], "uniprot_xref"
    return None, "no_refseq_xref"
