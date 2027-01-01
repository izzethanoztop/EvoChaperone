"""Ortholog alignments from Ensembl Compara (REST).

Primary source for the pilot: Ensembl Compara one-to-one orthologues, which
provide human-referenced pairwise alignments (`align_seq`) plus a gene tree with
branch lengths. Zoonomia/TOGA bulk alignments are not exposed as a per-gene HTTP
API; the deviation from TOGA-primary to Ensembl-Compara-primary is recorded in
PROJECT_STATUS.md and the manuscript Methods. UCSC multiz100way is retained as a
secondary, deeper-evolution check where available.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from Bio.Align import PairwiseAligner

from ..util import get_json

ENSEMBL = "https://rest.ensembl.org"
SPECIES = "homo_sapiens"


@dataclass
class OrthologAlignment:
    gene: str
    human_seq: str
    columns: list[dict[str, Any]]          # per human position
    species: dict[str, dict]               # key -> metadata
    tree: dict | None
    n_one2one: int
    notes: list[str] = field(default_factory=list)

    def matrix(self) -> dict[str, str]:
        """species_key -> gapped string aligned to human positions (1-based)."""
        out: dict[str, str] = {}
        for key in self.species:
            out[key] = "".join(col["res"].get(key, "-") for col in self.columns)
        return out


def _norm_species(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")


def fetch_homology(gene: str) -> dict:
    url = (f"{ENSEMBL}/homology/symbol/{SPECIES}/{gene}"
           "?type=orthologues;content-type=application/json")
    return get_json(url, cache_key=f"ensembl_homology_{gene}")


def fetch_genetree(gene: str) -> dict:
    url = (f"{ENSEMBL}/genetree/member/symbol/{SPECIES}/{gene}"
           "?content-type=application/json;aligned=1;sequence=protein")
    return get_json(url, cache_key=f"ensembl_genetree_{gene}", timeout=180)


def _gapped_pair(src: str, tgt: str, cigar: str | None) -> tuple[str, str]:
    """Return equal-length gapped (human, ortholog) strings."""
    if len(src) == len(tgt):
        return src, tgt
    if not cigar:
        raise ValueError("unequal alignment without CIGAR")
    s_out, t_out = [], []
    si = ti = 0
    for n, op in re.findall(r"(\d+)([MID])", cigar):
        n = int(n)
        if op == "M":
            s_out.append(src[si:si + n]); t_out.append(tgt[ti:ti + n]); si += n; ti += n
        elif op == "I":      # insertion in target
            t_out.append(tgt[ti:ti + n]); s_out.append("-" * n); ti += n
        elif op == "D":      # deletion in target
            s_out.append(src[si:si + n]); t_out.append("-" * n); si += n
    if len("".join(s_out)) != len("".join(t_out)):
        raise ValueError("CIGAR reconstruction failed")
    return "".join(s_out), "".join(t_out)


def _tree_leaves(node: dict, acc: list[dict]) -> None:
    kids = node.get("children") or []
    if not kids:
        acc.append(node)
    for k in kids:
        _tree_leaves(k, acc)


def _prune(node: dict, keep: set[str]) -> dict | None:
    kids = node.get("children") or []
    if not kids:
        return node if node.get("_key") in keep else None
    new_kids = [p for p in (_prune(k, keep) for k in kids) if p is not None]
    if not new_kids:
        return None
    out = {k: v for k, v in node.items() if k != "children"}
    out["children"] = new_kids
    return out


def build_alignment(gene: str, human_seq: str, *, with_tree: bool = True,
                    max_orthologs: int | None = None) -> OrthologAlignment:
    hom = fetch_homology(gene)
    if "data" not in hom or not hom["data"]:
        raise RuntimeError(f"no homology data for {gene}: {str(hom)[:200]}")
    entries = hom["data"][0]["homologies"]
    one2one = [h for h in entries if h.get("type") == "ortholog_one2one"]
    notes: list[str] = []

    # Human-referenced columns are built from the UniProt canonical sequence.
    cols: list[dict] = [{"pos": i + 1, "human": aa, "res": {}}
                        for i, aa in enumerate(human_seq)]
    meta: dict[str, dict] = {}
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.target_end_gap_score = 0.0   # target (human) free end gaps
    aligner.query_end_gap_score = 0.0    # ortholog free end gaps

    def _pairwise_pairs(t_seq: str) -> tuple[dict[int, str], float, float]:
        aln = aligner.align(human_seq, t_seq)[0]
        pairs, matches, aligned = {}, 0, 0
        for (h0, h1), (t0, t1) in zip(aln.aligned[0], aln.aligned[1]):
            block = min(h1 - h0, t1 - t0)
            for k in range(block):
                hp = h0 + k + 1
                pairs[hp] = t_seq[t0 + k]
                aligned += 1
                if human_seq[h0 + k] == t_seq[t0 + k]:
                    matches += 1
        return pairs, matches / max(aligned, 1), aligned / max(len(human_seq), len(t_seq), 1)

    # ---- fast path: reuse Ensembl's own human-referenced pairwise alignments ----
    human_ens, ens_to_up, fast = None, None, False
    for h in one2one:
        try:
            s, _ = _gapped_pair(h["source"]["align_seq"], h["target"]["align_seq"],
                                h["target"].get("cigar_line"))
        except Exception:
            continue
        cand = s.replace("-", "").upper()
        if len(cand) < 20:
            continue
        if cand == human_seq:
            human_ens = cand
            ens_to_up = {i + 1: i + 1 for i in range(len(cand))}
            fast = True
        else:
            pairs, ident, _ = _pairwise_pairs(cand)
            if ident >= 0.90 and len(pairs) >= 0.8 * len(human_seq):
                human_ens = cand
                ens_to_up = pairs
                fast = True
        break

    for h in one2one:
        tgt = h["target"]
        t_seq = (tgt.get("align_seq") or "").replace("-", "").upper()
        if len(t_seq) < 20:
            continue
        key = _norm_species(tgt.get("species") or str(tgt.get("taxon_id")))
        if key in meta:
            key = f"{key}_{tgt.get('protein_id')}"
        used_fast = False
        if fast and human_ens is not None:
            try:
                s, t = _gapped_pair(h["source"]["align_seq"], tgt["align_seq"],
                                    tgt.get("cigar_line"))
            except Exception:
                s, t = None, None
            if s is not None and s.replace("-", "").upper() == human_ens:
                pairs, matches, aligned = {}, 0, 0
                hp_ens = 0
                for a, b in zip(s, t):
                    if a == "-":
                        continue
                    hp_ens += 1
                    up = ens_to_up.get(hp_ens)
                    if up is None or b == "-":
                        continue
                    pairs[up] = b
                    aligned += 1
                    if human_seq[up - 1] == b:
                        matches += 1
                identity = matches / max(aligned, 1)
                coverage = aligned / max(len(human_seq), len(t_seq), 1)
                used_fast = True
        if not used_fast:
            pairs, identity, coverage = _pairwise_pairs(t_seq)
        meta[key] = {
            "species": tgt.get("species"),
            "taxon_id": tgt.get("taxon_id"),
            "protein_id": tgt.get("protein_id"),
            "perc_id": identity,
            "perc_pos": coverage,
            "taxonomy_level": h.get("taxonomy_level"),
            "dn_ds": h.get("dn_ds"),
        }
        for hp, aa in pairs.items():
            cols[hp - 1]["res"][key] = aa
    notes.append(f"{len(meta)} one-to-one orthologs aligned to UniProt canonical "
                 f"({'Ensembl pairwise (fast)' if fast else 'de novo pairwise'})")

    if max_orthologs:
        keep_keys = list(meta)[:max_orthologs]
        for col in cols:
            col["res"] = {k: v for k, v in col["res"].items() if k in keep_keys}
        meta = {k: meta[k] for k in keep_keys}

    tree = None
    if with_tree:
        try:
            gt = fetch_genetree(gene)
            acc_to_key = {m["protein_id"]: k for k, m in meta.items() if m.get("protein_id")}
            found: list[tuple[str, int, dict]] = []

            def _collect(node: dict) -> None:
                kids = node.get("children") or []
                if not kids:
                    seq_ids = (node.get("sequence") or {}).get("id") or []
                    accs = {s.get("accession") for s in seq_ids} if isinstance(seq_ids, list) else set()
                    key = next((acc_to_key[a] for a in accs if a in acc_to_key), None)
                    rank = 0
                    if key is None:
                        sp = _norm_species((node.get("taxonomy") or {}).get("scientific_name"))
                        cands = [k for k, m in meta.items() if _norm_species(m.get("species")) == sp]
                        if len(cands) == 1:
                            key = cands[0]
                            rank = 1
                    if key is not None:
                        found.append((key, rank, node))
                    return
                for k in kids:
                    _collect(k)

            _collect(gt["tree"])
            best: dict[str, tuple[int, int, dict]] = {}
            for order_i, (key, rank, node) in enumerate(found):
                if key not in best or (rank, order_i) < (best[key][0], best[key][1]):
                    best[key] = (rank, order_i, node)
            allowed = {id(v[2]) for v in best.values()}
            n_acc = sum(1 for v in best.values() if v[0] == 0)

            def _prune_allowed(node: dict) -> dict | None:
                kids = node.get("children") or []
                if not kids:
                    if id(node) not in allowed:
                        return None
                    key = next(k for k, v in best.items() if v[2] is node)
                    return {**node, "_key": key, "children": []}
                new_kids = [p for p in (_prune_allowed(k) for k in kids) if p is not None]
                if not new_kids:
                    return None
                return {**{k: v for k, v in node.items() if k != "children"}, "children": new_kids}

            tree = _prune_allowed(gt["tree"])
            if tree:
                kept = len(best)
                notes.append(f"gene tree pruned to {kept} one-to-one ortholog leaves "
                             f"({n_acc} accession-matched, {kept - n_acc} species-matched)")
            else:
                notes.append("gene tree pruning produced empty tree")
        except Exception as exc:
            notes.append(f"gene tree unavailable: {exc}")

    return OrthologAlignment(gene=gene, human_seq=human_seq, columns=cols,
                             species=meta, tree=tree, n_one2one=len(one2one),
                             notes=notes)
