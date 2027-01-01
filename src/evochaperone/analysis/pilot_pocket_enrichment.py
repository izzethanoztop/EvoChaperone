"""Phase 0 structural enrichment: CPD proximity to druggable pockets.

Primary test is within-gene (paired across genes) to avoid confounding by gene;
pooled tests are reported as secondary.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, wilcoxon

from ..config import PILOT_GENES, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, RESULTS_DIR
from ..etl.pilot_annotate import ALIAS
from ..structures.afdb import CONTACT_DIR

POCKET_DIR = PROCESSED_DIR / "pockets"


def _coords(gene: str, kind: str) -> dict[int, np.ndarray]:
    suffix = "_residues.parquet" if kind == "afdb" else "_pdb_residues.parquet"
    df = pd.read_parquet(CONTACT_DIR / f"{gene}{suffix}")
    out: dict[int, list] = {}
    for r in df.itertuples():
        out.setdefault(int(r.upos), []).append(np.asarray(r.ca, dtype=float))
    return {k: np.vstack(v) for k, v in out.items()}


def _structure_paths(gene: str, kind: str) -> tuple[str | None, str | None]:
    """Resolve structure and residue-table paths for a gene/state."""
    import glob
    import json

    if kind == "pdb":
        reg = PROCESSED_DIR / "pdb_assemblies.json"
        if reg.exists():
            info = json.loads(reg.read_text()).get(gene)
            if info and Path(info["path"]).exists():
                return info["path"], str(CONTACT_DIR / f"{gene}_pdb_residues.parquet")
        return None, None
    manifest = PROJECT_ROOT / "data" / "manifests" / "pilot_structures.json"
    if manifest.exists():
        info = json.loads(manifest.read_text()).get("genes", {}).get(gene, {})
        if info.get("pdb") and Path(info["pdb"]).exists():
            return info["pdb"], str(CONTACT_DIR / f"{gene}_residues.parquet")
    variants = pd.read_parquet(PROCESSED_DIR / "pilot_variants.parquet")
    variants = variants.rename(columns={"gene": "gene_raw"})
    sub = variants[variants.gene_symbol == gene]
    if sub.empty:
        return None, None
    acc = sub.uniprot_acc.iloc[0]
    hits = sorted(glob.glob(str(RAW_DIR / "alphafold" / f"AF-{acc}-F1-model_v*.pdb")))
    if hits:
        return hits[-1], str(CONTACT_DIR / f"{gene}_residues.parquet")
    return None, None


def variant_distances(gene: str, variants: pd.DataFrame, kind: str = "afdb",
                      structure_path: str | None = None,
                      residues_path: str | None = None) -> pd.DataFrame:
    """Distance from each variant to the nearest claimable pocket.

    Primary metric is the minimum heavy-atom distance (`dist_to_pocket_ha`);
    the Cα distance is retained as `dist_to_pocket_ca` for sensitivity analysis.
    """
    from ..structures.geometry import min_distance, structure_atoms

    pk = pd.read_parquet(POCKET_DIR / f"{gene}_{kind}.parquet")
    pk = pk[pk.claimable] if "claimable" in pk else pk
    empty = variants.copy()
    empty["dist_to_pocket_ha"] = np.nan
    empty["dist_to_pocket_ca"] = np.nan
    empty["dist_to_pocket"] = np.nan
    empty["nearest_pocket_score"] = np.nan
    empty["nearest_pocket_class"] = None
    empty["pocket_metric"] = "none"
    if pk.empty:
        return empty

    coords = _coords(gene, kind)
    atoms = None
    if structure_path and Path(structure_path).exists():
        res_map = None
        if residues_path and Path(residues_path).exists():
            res = pd.read_parquet(residues_path)
            res_map = {(str(r.chain), int(r.resseq)): int(r.upos) for r in res.itertuples()}
        try:
            atoms = structure_atoms(structure_path, res_map)
        except Exception:
            atoms = None

    pockets = []
    for r in pk.itertuples():
        res_ids = [p for p in r.residues if p in coords]
        ca_atoms = np.vstack([coords[p] for p in res_ids]) if res_ids else None
        ha_atoms = np.vstack([atoms[p] for p in r.residues
                              if atoms is not None and p in atoms]) if atoms is not None else None
        pockets.append((ca_atoms, ha_atoms, r.score, r.pocket_class))

    recs = variants.to_dict("records")
    ha_out, ca_out, scores, classes, metric = [], [], [], [], []
    for v in recs:
        pos = v.get("pos_uniprot")
        if pos is None or pd.isna(pos) or int(pos) not in coords:
            ha_out.append(np.nan); ca_out.append(np.nan)
            scores.append(np.nan); classes.append(None); metric.append("none")
            continue
        xyz = coords[int(pos)]
        var_atoms = atoms.get(int(pos)) if atoms is not None else None
        best_ca, best_ha, best_score, best_cls = np.inf, np.inf, np.nan, None
        for ca_atoms, ha_atoms, score, cls in pockets:
            if ca_atoms is not None:
                d = float(np.min(np.linalg.norm(ca_atoms[:, None, :] - xyz[None, :, :], axis=2)))
                if d < best_ca:
                    best_ca, best_score, best_cls = d, score, cls
            if var_atoms is not None and ha_atoms is not None:
                d2 = min_distance(var_atoms, ha_atoms)
                if np.isfinite(d2) and d2 < best_ha:
                    best_ha = d2
        use_ha = np.isfinite(best_ha)
        ha_out.append(best_ha if use_ha else np.nan)
        ca_out.append(best_ca if np.isfinite(best_ca) else np.nan)
        scores.append(best_score); classes.append(best_cls)
        metric.append("heavy_atom" if use_ha else "ca")
    out = variants.copy()
    out["dist_to_pocket_ha"] = ha_out
    out["dist_to_pocket_ca"] = ca_out
    out["dist_to_pocket"] = [h if np.isfinite(h) else c for h, c in zip(ha_out, ca_out)]
    out["nearest_pocket_score"] = scores
    out["nearest_pocket_class"] = classes
    out["pocket_metric"] = metric
    return out


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    gt = sum((x > y) for x in a for y in b)
    lt = sum((x < y) for x in a for y in b)
    return (gt - lt) / (len(a) * len(b))


def bootstrap_ci(x: np.ndarray, stat=np.median, n: int = 10000, seed: int = 20261129):
    rng = np.random.default_rng(seed)
    x = x[~np.isnan(x)]
    if len(x) < 5:
        return (float("nan"), float("nan"))
    vals = [stat(rng.choice(x, len(x), replace=True)) for _ in range(n)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n: int = 10000,
                      seed: int = 20261129):
    rng = np.random.default_rng(seed)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) < 5 or len(b) < 5:
        return (float("nan"), float("nan"))
    vals = [np.median(rng.choice(a, len(a), replace=True))
            - np.median(rng.choice(b, len(b), replace=True)) for _ in range(n)]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def run() -> dict:
    variants = pd.read_parquet(PROCESSED_DIR / "pilot_variants.parquet")
    variants = variants.rename(columns={"gene": "gene_raw"})
    cpd_files = sorted((PROCESSED_DIR / "cpd").glob("*_cpd.parquet"))
    cpd_all = pd.concat([pd.read_parquet(f) for f in cpd_files], ignore_index=True) \
        if cpd_files else pd.DataFrame(columns=["gene", "pos", "n_carriers", "is_cpd"])
    cpd_all = cpd_all.drop_duplicates(subset=["gene", "pos", "mut_aa"])
    variants = variants.merge(
        cpd_all[["gene", "pos", "mut_aa", "n_carriers", "is_cpd"]],
        left_on=["gene_symbol", "pos_uniprot", "mut_aa"],
        right_on=["gene", "pos", "mut_aa"],
        how="left", suffixes=("", "_cpd"), validate="many_to_one")
    variants["gene"] = variants["gene_symbol"]
    variants = (variants.sort_values("stars", ascending=False)
                .drop_duplicates(subset=["gene_symbol", "pos_uniprot", "mut_aa"]))
    assert variants["gene_symbol"].nunique() == len(PILOT_GENES), "pilot gene split error"
    assert not variants["gene_symbol"].str.contains(";").any(), "multi-gene symbol"
    frames = []
    for gene in PILOT_GENES:
        canon = ALIAS.get(gene, gene)
        sub = variants[(variants.gene_symbol == canon) & variants.aa_match]
        if sub.empty:
            continue
        kind = "pdb" if (POCKET_DIR / f"{canon}_pdb.parquet").exists() and canon == "TTR" else "afdb"
        try:
            spath, rpath = _structure_paths(canon, kind)
            frames.append(variant_distances(canon, sub, kind, spath, rpath))
        except Exception as exc:
            print(f"[fail] {gene}: {exc}")
    df = pd.concat(frames, ignore_index=True)
    cpd = df[df.sig_class == "pathogenic"].copy()
    cpd["group"] = np.where(cpd.n_carriers >= 1, "cpd", "non_cpd_pathogenic")
    benign = df[df.sig_class == "benign"].copy()
    benign["group"] = "benign"
    allv = pd.concat([cpd, benign], ignore_index=True)

    results = {}
    for a, b in [("cpd", "non_cpd_pathogenic"), ("cpd", "benign")]:
        A = allv[allv.group == a]["dist_to_pocket"].dropna()
        B = allv[allv.group == b]["dist_to_pocket"].dropna()
        if len(A) < 5 or len(B) < 5:
            continue
        u = mannwhitneyu(A, B, alternative="two-sided")
        results[f"{a}_vs_{b}"] = {
            "n_a": int(len(A)), "n_b": int(len(B)),
            "median_a": float(A.median()), "median_b": float(B.median()),
            "median_diff": float(A.median() - B.median()),
            "median_diff_ci": bootstrap_diff_ci(A.values, B.values),
            "cliffs_delta": cliffs_delta(A.values, B.values),
            "mannwhitney_p": float(u.pvalue),
            "frac_within_8A_a": float((A <= 8).mean()),
            "frac_within_8A_b": float((B <= 8).mean()),
        }
        tab = [[int((A <= 8).sum()), int((A > 8).sum())],
               [int((B <= 8).sum()), int((B > 8).sum())]]
        results[f"{a}_vs_{b}"]["fisher_within8_p"] = float(fisher_exact(tab)[1])

    # within-gene paired analysis (primary)
    paired = []
    for gene, g in allv.groupby("gene_symbol"):
        a = g[g.group == "cpd"]["dist_to_pocket"].dropna()
        b = g[g.group == "non_cpd_pathogenic"]["dist_to_pocket"].dropna()
        if len(a) >= 3 and len(b) >= 3:
            paired.append({"gene": gene, "median_cpd": float(a.median()),
                           "median_noncpd": float(b.median()),
                           "frac8_cpd": float((a <= 8).mean()),
                           "frac8_noncpd": float((b <= 8).mean()),
                           "n_cpd": len(a), "n_noncpd": len(b)})
    pdf = pd.DataFrame(paired)
    if len(pdf) >= 5:
        w = wilcoxon(pdf.median_cpd, pdf.median_noncpd)
        results["within_gene"] = {
            "n_genes": int(len(pdf)),
            "median_of_median_diff": float((pdf.median_cpd - pdf.median_noncpd).median()),
            "wilcoxon_p": float(w.pvalue),
            "genes_cpd_closer": int((pdf.median_cpd < pdf.median_noncpd).sum()),
        }
    allv.to_parquet(RESULTS_DIR / "phase0_variant_pocket_distances.parquet", index=False)
    # RSA-adjusted logistic model (controls burial and gene identity)
    rsa_frames = []
    for f in (PROCESSED_DIR / "contacts").glob("*_rsa.parquet"):
        rsa_frames.append(pd.read_parquet(f))
    if rsa_frames:
        rsa = pd.concat(rsa_frames, ignore_index=True).groupby(["gene", "upos"], as_index=False)["rsa"].mean()
        rsa = rsa.rename(columns={"gene": "gene_symbol"})
        m = allv.merge(rsa, left_on=["gene_symbol", "pos_uniprot"],
                       right_on=["gene_symbol", "upos"], how="left")
        m = m[m.group.isin(["cpd", "non_cpd_pathogenic"]) & m.rsa.notna()
              & m.dist_to_pocket.notna()].copy()
        m["within8"] = (m.dist_to_pocket <= 8).astype(int)
        m["is_cpd"] = (m.group == "cpd").astype(int)
        try:
            import statsmodels.formula.api as smf
            fit = smf.logit("within8 ~ is_cpd + rsa + C(gene_symbol)", data=m).fit(
                disp=0, method="bfgs", maxiter=500)
            coef = float(fit.params["is_cpd"])
            ci = fit.conf_int().loc["is_cpd"].tolist()
            results["rsa_adjusted_logit"] = {
                "n": int(len(m)), "odds_ratio": float(np.exp(coef)),
                "or_ci95": [float(np.exp(ci[0])), float(np.exp(ci[1]))],
                "p": float(fit.pvalues["is_cpd"]),
                "converged": bool(fit.mle_retvals.get("converged", False)),
                "median_rsa_cpd": float(m[m.is_cpd == 1].rsa.median()),
                "median_rsa_noncpd": float(m[m.is_cpd == 0].rsa.median()),
            }
        except Exception as exc:
            results["rsa_adjusted_logit"] = {"error": str(exc)}
    results["primary_metric"] = "heavy_atom"
    ca = {}
    for a, b in [("cpd", "non_cpd_pathogenic"), ("cpd", "benign")]:
        A = allv[allv.group == a]["dist_to_pocket_ca"].dropna()
        B = allv[allv.group == b]["dist_to_pocket_ca"].dropna()
        if len(A) >= 5 and len(B) >= 5:
            ca[f"{a}_vs_{b}"] = {
                "n_a": int(len(A)), "n_b": int(len(B)),
                "median_a": float(A.median()), "median_b": float(B.median()),
                "median_diff": float(A.median() - B.median()),
                "mannwhitney_p": float(mannwhitneyu(A, B, alternative="two-sided").pvalue),
                "cliffs_delta": cliffs_delta(A.values, B.values),
            }
    results["ca_sensitivity"] = ca
    results["pocket_metric_counts"] = allv["pocket_metric"].value_counts().to_dict()
    (RESULTS_DIR / "phase0_pocket_enrichment.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
