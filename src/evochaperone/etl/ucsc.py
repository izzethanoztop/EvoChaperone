"""UCSC 100-way exonAA alignments: streaming parser and human-referenced matrix.

File: hg38 multiz100way knownCanonical.exonAA.fa.gz
Header: >ENST00000367772.8_hg38_1_13 55 0 0 chr1:...
Records are grouped by transcript; species and exon order vary but all exons of
a transcript appear together.
"""
from __future__ import annotations

import gzip
import re
from io import StringIO
from pathlib import Path

from Bio import Phylo
from Bio.Align import PairwiseAligner

from ..config import RAW_DIR

HEADER_RE = re.compile(r"^>(ENST\d+\.\d+)_([A-Za-z0-9]+)_(\d+)_(\d+)\s")
ALIGN_DIR = RAW_DIR / "alignments"
EXONAA = ALIGN_DIR / "knownCanonical.exonAA.fa.gz"
TREE = ALIGN_DIR / "hg38.100way.nh"


def iter_transcripts(path: Path = EXONAA, targets: set[str] | None = None):
    """Yield (transcript, {species: {exon_index: sequence}}) for target transcripts."""
    cur_tx = None
    cur: dict[str, dict[int, str]] = {}
    cur_sp = None
    cur_exon = None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                m = HEADER_RE.match(line)
                tx = m.group(1).split(".")[0] if m else None
                if tx != cur_tx:
                    if cur_tx is not None and (targets is None or cur_tx in targets):
                        yield cur_tx, cur
                    cur_tx = tx
                    cur = {}
                if m and (targets is None or tx in targets):
                    cur_sp, cur_exon = m.group(2), int(m.group(3))
                    cur.setdefault(cur_sp, {})[cur_exon] = ""
                else:
                    cur_sp = None
                continue
            if cur_sp is not None:
                cur[cur_sp][cur_exon] += line.strip()
    if cur_tx is not None and (targets is None or cur_tx in targets):
        yield cur_tx, cur


def concat_exons(exons: dict[int, str]) -> str:
    return "".join(exons[k] for k in sorted(exons))


def load_tree(path: Path = TREE) -> dict:
    tree = Phylo.read(StringIO(Path(path).read_text()), "newick")

    def conv(clade) -> dict:
        kids = [conv(c) for c in clade.clades]
        d = {"branch_length": clade.branch_length if clade.branch_length else 0.0,
             "children": kids}
        if not kids:
            d["_key"] = clade.name
        return d

    return conv(tree.root)


def build_matrix(human_ens: str, species: dict[str, str], uniprot_seq: str,
                 min_coverage: float = 0.6) -> tuple[list[dict], dict[str, dict]]:
    """Map a UCSC species alignment to UniProt positions.

    Returns columns [{pos, human, res:{species: aa}}] and species metadata.
    """
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.target_end_gap_score = 0.0
    aligner.query_end_gap_score = 0.0

    if human_ens == uniprot_seq:
        ens_to_up = {i + 1: i + 1 for i in range(len(human_ens))}
        ident = 1.0
    else:
        aln = aligner.align(uniprot_seq, human_ens)[0]
        ens_to_up, matches, aligned_n = {}, 0, 0
        for (u0, u1), (e0, e1) in zip(aln.aligned[0], aln.aligned[1]):
            block = min(u1 - u0, e1 - e0)
            for k in range(block):
                ens_to_up[e0 + k + 1] = u0 + k + 1
                aligned_n += 1
                if uniprot_seq[u0 + k] == human_ens[e0 + k]:
                    matches += 1
        ident = matches / max(aligned_n, 1)
    if ident < 0.80:
        raise RuntimeError(f"human Ensembl vs UniProt identity {ident:.3f} < 0.80")

    cols = [{"pos": i + 1, "human": aa, "res": {}} for i, aa in enumerate(uniprot_seq)]
    meta = {}
    for sp, seq in species.items():
        if len(seq) != len(human_ens):
            # UCSC blocks should be equal length; if not, pad/truncate conservatively
            if len(seq) < len(human_ens):
                seq = seq + "-" * (len(human_ens) - len(seq))
            else:
                seq = seq[:len(human_ens)]
        valid = 0
        for j, (a, b) in enumerate(zip(human_ens, seq)):
            up = ens_to_up.get(j + 1)
            if up is None:
                continue
            if a != "-":
                valid += 1
            if b != "-" and a != "-":
                cols[up - 1]["res"][sp] = b
        cov = valid / max(len(human_ens), 1)
        if cov >= min_coverage:
            meta[sp] = {"coverage": cov, "taxon": sp}
    # drop species that failed coverage
    keep = set(meta)
    for c in cols:
        c["res"] = {k: v for k, v in c["res"].items() if k in keep}
    return cols, meta
