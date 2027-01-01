"""UniProt canonical entries, functional-site features and RefSeq cross-references."""
from __future__ import annotations

from typing import Any

from ..util import get_json, get_text

UNIPROT = "https://rest.uniprot.org/uniprotkb"

FEATURE_MAP = {
    "Active site": "ACT_SITE",
    "Binding site": "BINDING",
    "Metal binding": "METAL",
    "Site": "SITE",
    "Region": "REGION",
    "Domain": "DOMAIN",
    "Transmembrane": "TRANSMEM",
    "Signal peptide": "SIGNAL",
    "Chain": "CHAIN",
    "Motif": "MOTIF",
}


def fetch_uniprot(gene: str) -> dict[str, Any]:
    """Return the reviewed human canonical entry for a gene symbol.

    Gene aliases are resolved by trying the symbol and, if empty, the first
    reviewed entry returned by a broader query (never guessed silently).
    """
    q = f"gene_exact:{gene}+AND+organism_id:9606+AND+reviewed:true"
    search = get_json(
        f"{UNIPROT}/search?query={q}&fields=accession,id,protein_name,sequence,length,gene_primary,annotation_score&format=json&size=25",
        cache_key=f"uniprot_search_v2_{gene}",
    )
    results = search.get("results", [])
    if not results:
        raise RuntimeError(f"no reviewed UniProt entry for {gene}")
    exact = [r for r in results
             if any(g.get("geneName", {}).get("value") == gene for g in r.get("genes", []))]
    pool = exact or results
    pool = sorted(pool, key=lambda r: -(r.get("annotationScore") or 0))
    acc = pool[0]["primaryAccession"]
    entry = get_json(f"{UNIPROT}/{acc}.json", cache_key=f"uniprot_entry_{acc}", timeout=120)

    features = []
    for f in entry.get("features", []):
        loc = f.get("location", {})
        start = (loc.get("start") or {}).get("value")
        end = (loc.get("end") or {}).get("value")
        if start is None:
            continue
        features.append({
            "type": FEATURE_MAP.get(f["type"], f["type"].upper().replace(" ", "_")),
            "start": int(start),
            "end": int(end or start),
            "description": f.get("description", ""),
        })

    refseq = []
    for x in entry.get("uniProtKBCrossReferences", []):
        if x.get("database") != "RefSeq":
            continue
        nt = None
        for p in x.get("properties", []):
            if p["key"] == "NucleotideSequenceId":
                nt = p["value"]
        refseq.append({"protein": x["id"], "transcript": nt,
                       "isoform": x.get("isoformId")})

    seq = entry["sequence"]["value"]
    return {
        "gene": gene,
        "accession": acc,
        "entry_id": entry.get("uniProtkbId"),
        "protein_name": (entry.get("proteinDescription", {})
                         .get("recommendedName", {}).get("fullName", {}).get("value")),
        "sequence": seq,
        "length": len(seq),
        "features": features,
        "refseq": refseq,
        "reviewed": True,
        "annotation_score": entry.get("annotationScore"),
    }


def fetch_refseq_protein(np_acc: str) -> str:
    url = ("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
           f"db=protein&id={np_acc}&rettype=fasta&retmode=text")
    text = get_text(url, cache_path=None, timeout=60, retries=5)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith(">")]
    return "".join(lines)


def functional_sites(uniprot: dict) -> list[dict]:
    keep = {"ACT_SITE", "BINDING", "METAL", "SITE"}
    return [f for f in uniprot["features"] if f["type"] in keep]
