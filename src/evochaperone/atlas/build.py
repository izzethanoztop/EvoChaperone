"""Build the EvoChaperone atlas v1 from Tier-A artifacts."""
from __future__ import annotations

import gzip
import json

import pandas as pd

from ..config import PROCESSED_DIR, RESULTS_DIR
from ..etl.proteome import CPD_DIR

STRUCT_DIR = PROCESSED_DIR / "proteome" / "structures"
POCKET_DIR = PROCESSED_DIR / "pockets"


def build() -> pd.DataFrame:
    rows = []
    for f in sorted(CPD_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        gene = d["gene"]
        st = STRUCT_DIR / f"{gene}.json"
        sinfo = json.loads(st.read_text()) if st.exists() else {}
        pk = POCKET_DIR / f"{gene}_afdb.parquet"
        classes = {}
        top_score = None
        if pk.exists():
            p = pd.read_parquet(pk)
            if not p.empty:
                classes = p.pocket_class.value_counts().to_dict()
                top_score = float(p.score.max())
        for c in d.get("cpds", []):
            rows.append({
                "gene": gene, "uniprot": d.get("uniprot"),
                "protein_length": d.get("length"),
                "pos": c["pos"], "wt_aa": c["wt_aa"], "mut_aa": c["mut_aa"],
                "hgvs_p": c["hgvs_p"], "transcript": c.get("transcript"),
                "stars": c["stars"], "sig_class": c["sig_class"],
                "n_species": c["n_species"], "n_carriers": c["n_carriers"],
                "carrier_frac": c["carrier_frac"], "n_gains": c["n_gains"],
                "n_losses": c["n_losses"], "root_has_mut": c["root_has_mut"],
                "carriers": c["carriers"],
                "plddt_mean": sinfo.get("plddt_mean"),
                "n_pockets": sinfo.get("n_pockets"),
                "n_claimable": sinfo.get("n_claimable"),
                "class_I": classes.get("I", 0), "class_II": classes.get("II", 0),
                "class_III": classes.get("III", 0), "class_IV": classes.get("IV", 0),
                "top_pocket_score": top_score,
                "structure_status": sinfo.get("status", "missing"),
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["gene", "pos", "mut_aa"])
    df["is_cpd"] = df.n_carriers >= 1
    df["tier"] = "A"
    df.loc[df.gene.isin(["CFTR", "TTR", "TP53", "GLA", "PAH", "GBA1"]), "tier"] = "C"
    df.to_parquet(RESULTS_DIR / "evochaperone_atlas_v1.parquet", index=False)
    with gzip.open(RESULTS_DIR / "evochaperone_atlas_v1.csv.gz", "wt", encoding="utf-8") as fh:
        df.to_csv(fh, index=False)
    return df


if __name__ == "__main__":
    d = build()
    print(len(d), d.gene.nunique(), int(d.is_cpd.sum()))
    print(d.groupby("gene").size().sort_values(ascending=False).head(10))
