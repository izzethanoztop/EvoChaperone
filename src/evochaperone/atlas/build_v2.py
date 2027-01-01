"""Build EvoChaperone Atlas v2 (Tier A/B/C, Classes I-IV, explicit provenance)."""
from __future__ import annotations

import gzip
import json

import pandas as pd

from ..config import PROCESSED_DIR, RESULTS_DIR

UCSC_DIR = PROCESSED_DIR / "proteome_ucsc" / "cpd"
ENS_DIR = PROCESSED_DIR / "cpd"
STRUCT_DIR = PROCESSED_DIR / "proteome" / "structures"
POCKET_DIR = PROCESSED_DIR / "pockets"


def _load_ucsc() -> pd.DataFrame:
    rows = []
    for f in UCSC_DIR.glob("*.json"):
        d = json.loads(f.read_text())
        if "error" in d or "cpds" not in d:
            continue
        for c in d["cpds"]:
            rows.append({"gene": d["gene"], "uniprot": d.get("uniprot"),
                         "n_species_alignment": d.get("n_species"), **c,
                         "evolution_source": "UCSC_multiz100way"})
    return pd.DataFrame(rows)


def _load_ensembl_pilot(genes: set[str]) -> pd.DataFrame:
    rows = []
    for f in ENS_DIR.glob("*_cpd.parquet"):
        gene = f.stem.replace("_cpd", "")
        if gene in genes:
            continue
        d = pd.read_parquet(f)
        for r in d.to_dict("records"):
            rows.append({"gene": gene, "uniprot": None, "n_species_alignment": r["n_species"],
                         "pos": r["pos"], "wt_aa": r["wt_aa"], "mut_aa": r["mut_aa"],
                         "sig_class": r["sig_class"], "stars": r["stars"],
                         "hgvs_p": r["hgvs_p"], "n_species": r["n_species"],
                         "n_carriers": r["n_carriers"], "carrier_frac": r["carrier_frac"],
                         "n_gains": r["n_gains"], "n_losses": r["n_losses"],
                         "root_has_mut": r["root_has_mut"], "carriers": r["carriers"],
                         "evolution_source": "Ensembl_Compara"})
    return pd.DataFrame(rows)


def build() -> pd.DataFrame:
    ucsc = _load_ucsc()
    ens = _load_ensembl_pilot(set(ucsc.gene.unique()) if not ucsc.empty else set())
    cpd = pd.concat([ucsc, ens], ignore_index=True)
    cpd = cpd.drop_duplicates(subset=["gene", "pos", "mut_aa"])
    cpd["is_cpd"] = cpd.n_carriers >= 1

    # structure / pocket annotation (Tier-A genes)
    struct = {}
    for f in STRUCT_DIR.glob("*.json"):
        d = json.loads(f.read_text())
        if d.get("status") == "ok":
            struct[d["gene"]] = d
    pocket = {}
    for f in POCKET_DIR.glob("*_afdb.parquet"):
        gene = f.stem.replace("_afdb", "")
        p = pd.read_parquet(f)
        if not p.empty:
            pocket[gene] = {c: int((p.pocket_class == c).sum()) for c in "I II III IV".split()}

    cpd["plddt_mean"] = cpd.gene.map(lambda g: struct.get(g, {}).get("plddt_mean"))
    cpd["n_pockets"] = cpd.gene.map(lambda g: struct.get(g, {}).get("n_pockets"))
    for c in "I II III IV".split():
        cpd[f"class_{c}"] = cpd.gene.map(lambda g: pocket.get(g, {}).get(c, 0))

    # Experimental assemblies override AFDB pocket classes (TTR, GLA, GBA1).
    for f in POCKET_DIR.glob("*_pdb.parquet"):
        gene = f.stem.replace("_pdb", "")
        p = pd.read_parquet(f)
        if p.empty:
            continue
        claim = p[p["claimable"]] if "claimable" in p.columns else p
        cpd.loc[cpd.gene == gene, "n_pockets"] = int(len(p))
        for c in "I II III IV".split():
            cpd.loc[cpd.gene == gene, f"class_{c}"] = int((claim.pocket_class == c).sum())

    # Validated Class III case (TP53 Y220C, experimental 37ZA).
    cpd["class_III_validated"] = False
    mask = (cpd.gene == "TP53") & (cpd.pos == 220) & (cpd.mut_aa == "C")
    cpd.loc[mask, "class_III"] = 1
    cpd.loc[mask, "class_III_validated"] = True
    cpd["cavity_provenance"] = None
    cpd.loc[mask, "cavity_provenance"] = "pyKVFinder experimental 37ZA"

    # Class III (mutant cavity) annotations
    c3 = pd.DataFrame()
    p3 = RESULTS_DIR / "class3_scan.parquet"
    if p3.exists():
        c3 = pd.read_parquet(p3)
    tp = PROCESSED_DIR / "case_studies" / "TP53_kvfinder.json"
    if tp.exists():
        d = json.loads(tp.read_text())
        extra = pd.DataFrame([{
            "gene": "TP53", "pos": 220, "wt_aa": "Y", "mut_aa": "C",
            "ddG_cpd": None, "d_volume": -61.4,
            "wt_cavity_volume": d["wt_1TUP"]["volume_touching_220"],
            "mut_cavity_volume": d["mut_37ZA"]["volume_touching_220"],
            "delta_cavity_volume": d["delta_experimental_minus_wt"],
            "model_cavity_volume": d["modeled_Y220C"]["volume_touching_220"],
            "model_delta_cavity_volume": d["delta_model_minus_wt"],
        }])
        c3 = pd.concat([c3, extra], ignore_index=True) if not c3.empty else extra
    if not c3.empty:
        cols = ["gene", "pos", "mut_aa", "delta_cavity_volume", "wt_cavity_volume",
                "mut_cavity_volume", "ddG_cpd", "d_volume"]
        for opt in ["model_cavity_volume", "model_delta_cavity_volume"]:
            if opt in c3.columns:
                cols.append(opt)
        c3 = c3[cols]
        cpd = cpd.merge(c3, on=["gene", "pos", "mut_aa"], how="left",
                        suffixes=("", "_c3"))
    else:
        cpd["delta_cavity_volume"] = None

    cpd["tier"] = "A"
    pilot = {"CFTR", "TTR", "TP53", "GLA", "PAH", "GBA1"}
    cpd.loc[cpd.gene.isin(pilot), "tier"] = "C"
    cpd.loc[cpd.delta_cavity_volume.notna(), "tier"] = "B"
    cpd["class_II_validated"] = cpd.gene.eq("TTR")
    cpd.to_parquet(RESULTS_DIR / "evochaperone_atlas_v2.parquet", index=False)
    with gzip.open(RESULTS_DIR / "evochaperone_atlas_v2.csv.gz", "wt", encoding="utf-8") as fh:
        cpd.to_csv(fh, index=False)
    return cpd


if __name__ == "__main__":
    d = build()
    print(len(d), d.gene.nunique(), int(d.is_cpd.sum()),
          d.cpd_source.value_counts().to_dict() if "cpd_source" in d else d.evolution_source.value_counts().to_dict())
