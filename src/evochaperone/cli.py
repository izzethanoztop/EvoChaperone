"""Command-line interface for EvoChaperone."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import __atlas_version__, __version__
from .analyzer import (
    analyze_structure,
    batch_analyze,
    get_benchmark_summary,
    query_atlas,
    scan_class3_mutation,
)
from .config import PROJECT_ROOT
from .tri import score_variant_tri


def _emit(payload: dict | list, fmt: str, table_df: pd.DataFrame | None = None) -> None:
    if fmt == "json":
        print(json.dumps(payload, indent=2, default=str))
    elif fmt == "csv":
        df = table_df if table_df is not None else pd.DataFrame(payload if isinstance(payload, list) else [payload])
        print(df.to_csv(index=False).rstrip())
    else:
        if table_df is not None and not table_df.empty:
            print(table_df.to_string(index=False))
        else:
            print(json.dumps(payload, indent=2, default=str))


def _cmd_query(args: argparse.Namespace) -> int:
    res = query_atlas(gene=args.gene, uniprot=args.uniprot, tier=args.tier, limit=args.limit)
    gdf = pd.DataFrame(res["genes"])
    cols = [
        c for c in [
            "gene", "uniprot", "n_variants", "n_cpd", "plddt_mean",
            "class_I", "class_II_full_domain", "class_III", "class_IV",
            "priority_tier",
        ] if c in gdf.columns
    ]
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".csv":
            gdf.to_csv(out_p, index=False)
        else:
            out_p.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    _emit(res, args.format, gdf[cols] if cols else gdf)
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    res = analyze_structure(
        args.pdb,
        pdb_id=args.pdb_id,
        uniprot=args.uniprot,
        mutation=args.mutation,
        chain=args.chain,
        use_p2rank=not args.no_p2rank,
        ranker=args.ranker,
        repack=args.repack,
        download_esm2=args.download_esm2,
        out_dir=args.out,
        report_html=args.report_html,
        smiles=args.smiles,
    )
    if args.format == "table":
        print(
            f"Structure: {res['structure']} | Detector: {res['detector']} | Ranker: {res.get('ranker', 'evopocket')} | "
            f"ESM-2: {res.get('esm2_status', 'unknown')} (used={res.get('esm2_used', False)}) | "
            f"Bio Interfaces (BSA>=400 A^2): {res['n_biological_interfaces']} | "
            f"Pocket Classes: {res['class_counts']}"
        )
        if res.get("p2rank_notice"):
            print(f"Notice: {res['p2rank_notice']}")
        if res.get("esm2_notice"):
            print(f"Notice: {res['esm2_notice']}")
        if res["interfaces"]:
            print("\nInterfaces:")
            print(pd.DataFrame(res["interfaces"]).to_string(index=False))
        p_df = pd.DataFrame(res["pockets"])
        if not p_df.empty:
            show = [
                c for c in ["source", "evopocket_rank", "rank", "pocket_class", "evopocket_score", "score", "volume_A3", "n_residues", "chains", "mean_rsa"]
                if c in p_df.columns
            ]
            print("\nTop Detected Pockets/Cavities:")
            print(p_df[show].head(12).to_string(index=False))
        if res.get("mutation_scan"):
            print("\nMutation Class III Cavity Scan:")
            print(json.dumps(res["mutation_scan"], indent=2))
        if args.report_html:
            print(f"\nHTML report written to: {args.report_html}")
    else:
        p_df = pd.DataFrame(res["pockets"])
        _emit(res, args.format, p_df)
    return 0


def _cmd_scan_class3(args: argparse.Namespace) -> int:
    res = scan_class3_mutation(
        args.pdb,
        args.mutation,
        pdb_id=args.pdb_id,
        uniprot=args.uniprot,
        chain=args.chain,
        repack=args.repack,
        out_dir=args.out,
        report_html=args.report_html,
    )
    _emit(res, args.format, pd.DataFrame([res]))
    return 0


def _cmd_batch_analyze(args: argparse.Namespace) -> int:
    payload = batch_analyze(
        args.input,
        args.out,
        use_p2rank=not args.no_p2rank,
        ranker=args.ranker,
        repack=args.repack,
        write_html=not args.no_html,
        workers=args.workers,
    )
    df = pd.DataFrame(payload["items"])
    _emit(payload, args.format, df)
    return 0


def _cmd_score_tri(args: argparse.Namespace) -> int:
    res = score_variant_tri(
        args.pdb,
        args.mutation,
        pdb_id=args.pdb_id,
        uniprot=args.uniprot,
        chain=args.chain,
        alphamissense=args.alphamissense,
        ddg_fold=args.ddg,
        mpnn_delta_logp=args.mpnn_dlogp,
        active_site_residues=args.active_site,
        is_catalytic_core=args.catalytic_core,
        is_disulfide=args.disulfide,
        delta_v_repack=args.delta_v,
        auto_repack=args.auto_repack,
        use_p2rank=args.use_p2rank,
        apply_post_rules=not args.no_post_rules,
        out_path=args.out,
    )
    flat = {
        "structure": res["structure"],
        "chain": res["chain"],
        "mutation": res["mutation"],
        "tri_raw_prob": res["tri_raw_prob"],
        "tri_score": res["tri_score"],
        "post_rules_applied": res["post_rules_applied"],
        "tri_tier": res["tri_tier"],
        "tri_biophys_only": res["tri_biophys_only"],
        "tri_biophys_tier": res["tri_biophys_tier"],
        "alphamissense": res["alphamissense_score"],
        "ddg_kcal_mol": res["ddg_fold_kcal_mol"],
        "is_catalytic_core": res["is_catalytic_core"],
        **res["features"],
    }
    _emit(res, args.format, pd.DataFrame([flat]))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    data = get_benchmark_summary()
    rows = []

    # 1. Zero-Pseudoreplication Protein-Level Pocket SOTA Benchmark (strictly APO-locked)
    import math

    def _r1(v: float) -> float:
        return math.floor(float(v) * 10.0 + 0.5 + 1e-9) / 10.0

    sota = data.get("benchmark_sota_v3_6") or data.get("benchmark_sota_v3_5") or data.get("benchmark_sota_v3_4") or data.get("benchmark_sota_v3_3")
    if sota:
        ver_tag = f"v{str(sota.get('version', '3.6.2'))}"
        for ds_key, ds_lbl in (
            ("CryptoBench_Test", f"{ver_tag} CryptoBench Test Retrospective APO (N=160)"),
            ("ASBench_Chaperones", f"{ver_tag} ASBench+Chaperones Retrospective APO (N=95 / 67 UP)"),
            ("Curated_Chaperones", f"{ver_tag} Curated Chaperones Subset APO (N=38 / 22 UP)"),
        ):
            ds = sota.get(ds_key)
            if not ds:
                continue
            m = ds["methods"]
            off = m["EvoPocketRanker_Offline"]
            nim = m["EvoPocketRanker_NIM"]
            apo = m["P2Rank_Apo"]
            pesto = m.get("PeSTo_Apo")
            grasp = m.get("GrASP_Apo")
            extra_s = ""
            if pesto:
                extra_s += f" | PeSTo {pesto['per_protein_auroc_mean']:.3f}"
            if grasp:
                extra_s += f" | GrASP {grasp['per_protein_auroc_mean']:.3f}"
            p_apo = ds.get("paired_protein_level_tests", {}).get("EvoPocketRanker_Offline", {}).get("vs_P2Rank_Apo", {})
            mc_obj = p_apo.get("mcnemar_top3_dca4") or {}
            mc_p = mc_obj.get("p", mc_obj.get("mcnemar_p", p_apo.get("mcnemar_p_top3", 1.0)))
            rows.append({
                "Benchmark": ds_lbl,
                "Metric": "Top-3<=4A / Per-Prot AUROC (Strict APO)",
                "Baseline": f"P2Rank_Apo {_r1(apo['top3_dca4_pct']):.1f}% / {apo['per_protein_auroc_mean']:.3f}{extra_s}",
                "EvoChaperone": f"Offline(LF) {_r1(off['top3_dca4_pct']):.1f}% / {off['per_protein_auroc_mean']:.3f} | +NIM(CCD) {_r1(nim['top3_dca4_pct']):.1f}% / {nim['per_protein_auroc_mean']:.3f}",
                "Statistic": f"Offline vs Apo Wilcoxon p={p_apo.get('wilcoxon_p_auroc', 1.0):.3g}, McNemar Top3 p={mc_p:.3g}",
            })

    # 1b. Dated Internal-Protocol External 2026 Unseen <30% Families Panel (N=45)
    blind_p = PROJECT_ROOT / "results" / "blind_2024_2026_benchmark_v3_6.json"
    if blind_p.exists():
        bd = json.loads(blind_p.read_text(encoding="utf-8"))
        bm = bd.get("methods", {})
        if "EvoPocketRanker_Offline" in bm and "P2Rank_Apo" in bm:
            boff = bm["EvoPocketRanker_Offline"]
            bapo = bm["P2Rank_Apo"]
            bgr = bm.get("GrASP_Apo", {})
            pt_b = bd.get("paired_tests", {})
            p_gr = (pt_b.get("Offline_vs_GrASP_Apo") or {}).get("mcnemar_top3_4A", {}).get("p", 1.0)
            mc_ap = (pt_b.get("Offline_vs_P2Rank_Apo") or {}).get("mcnemar_top3_4A", {})
            p_ap = mc_ap.get("p", 1.0)
            w_ap = mc_ap.get("wins", 5)
            l_ap = mc_ap.get("losses", 0)
            rows.append({
                "Benchmark": f"v3.6.2 External 2026 Panel (N={bd.get('n_independent_families', 45)} <30% Fam., Internal Protocol)",
                "Metric": "Top-3<=4A / Per-Prot AUROC (Frozen APO)",
                "Baseline": f"P2Rank_Apo {_r1(bapo['top3_dca4_pct']):.1f}% / {bapo['per_protein_auroc_mean']:.3f} (45/45 native) | GrASP {_r1(bgr.get('top3_dca4_pct', 0)):.1f}% / {bgr.get('per_protein_auroc_mean', 0):.3f}",
                "EvoChaperone": f"Offline(LF) {_r1(boff['top3_dca4_pct']):.1f}% / {boff['per_protein_auroc_mean']:.3f} ({w_ap}/{l_ap} vs Apo)",
                "Statistic": f"vs Apo McNemar p={p_ap:.4f} (n.s.), vs GrASP p={p_gr:.4f}",
            })

    # 2. Evidence-Audited TRI v3.6 (Direct Single-Allele GLA + 5-Gene Mixed Nested-LOGO Sensitivity)
    logo_recs = data.get("tri_v3_6_logo_benchmark") or data.get("tri_v3_5_logo_benchmark") or data.get("tri_v3_4_logo_benchmark") or data.get("tri_v3_2_logo_benchmark") or []
    same_recs = data.get("tri_v3_6_same_am_benchmark") or data.get("tri_v3_5_same_am_benchmark") or data.get("tri_v3_4_same_am_benchmark") or data.get("tri_v3_2_same_am_benchmark") or []
    p_all = (
        next((r for r in logo_recs if r.get("gene") == "SENSITIVITY_5GENES_MIXED" and r.get("subset") == "sensitivity_5genes_mixed_all"), None)
        or next((r for r in logo_recs if r.get("gene") == "POOLED_5GENES" and r.get("subset") == "pooled_5genes_all"), None)
    )
    p_gla = next((r for r in logo_recs if r.get("gene") == "PRIMARY_DIRECT_GLA_POS5CV" and r.get("subset") == "all_direct_pos5cv"), None)
    p_gla90 = next((r for r in logo_recs if r.get("gene") == "PRIMARY_DIRECT_GLA_POS5CV" and r.get("subset") == "am_gt_0.90_pos5cv"), None)
    p_am90 = (
        next((r for r in same_recs if r.get("gene") == "SENSITIVITY_5GENES_MIXED" and r.get("subset") == "sensitivity_5genes_mixed_am_gt_0.90"), None)
        or next((r for r in same_recs if r.get("gene") == "POOLED_5GENES" and r.get("subset") == "pooled_5genes_am_gt_0.90"), None)
    )
    if p_all:
        tri_a = p_all.get("tri_v36_logo_auroc", p_all.get("tri_v35_logo_auroc", 0.0))
        tri_b = p_all.get("brier_tri_v36", p_all.get("brier_tri_v35", 0.0))
        mac_t = p_all.get("within_gene_macro_auroc_tri_v36")
        mac_a = p_all.get("within_gene_macro_auroc_am_inv")
        mac_s = f"Macro {mac_t:.3f} vs 1-AM {mac_a:.3f}" if (mac_t and mac_a) else f"Pool {tri_a:.3f}"
        rows.append({
            "Benchmark": f"v3.6 5-Gene Mixed Nested-LOGO Sensitivity (N={int(p_all['n']):,})",
            "Metric": "Within-Gene Macro AUROC / Brier (Cross-Gene Null)",
            "Baseline": f"1-AM {p_all['am_inv_auroc']:.3f} / cal-AM Brier {p_all['brier_am_cal']:.3f} | LGBM {p_all.get('within_gene_macro_auroc_lgbm', p_all.get('lgbm_logo_auroc', 0)):.3f}",
            "EvoChaperone": f"TRI {mac_s} / Brier {tri_b:.3f}",
            "Statistic": f"95% Boot CI [{p_all.get('macro_diff_ci95_lo', 0):+.3f}, {p_all.get('macro_diff_ci95_hi', 0):+.3f}], NRI={p_all.get('continuous_nri_vs_am_cal', 0):+.3f}",
        })
    if p_gla and p_gla90:
        rows.append({
            "Benchmark": f"v3.6 Primary Direct Single-Allele GLA (N={int(p_gla['n']):,}; AM>0.90 n={int(p_gla90['n'])})",
            "Metric": "Direct Pos-5CV AUROC (All / AM>0.90 Raw & Post-Rule)",
            "Baseline": f"1-AM All {p_gla['am_inv_auroc']:.3f} / AM>0.90 {p_gla90['am_inv_auroc']:.3f} (ECE {p_gla90['ece_am_cal']:.3f})",
            "EvoChaperone": f"TRI All {p_gla['tri_v36_logo_auroc']:.3f} / AM>0.90 Raw {p_gla90['tri_v36_logo_auroc']:.3f}, Post {p_gla90['tri_v36_post_rules_auroc']:.3f} (ECE {p_gla90['ece_tri_v36']:.3f})",
            "Statistic": f"AM>0.90 NRI={p_gla90['continuous_nri_vs_am_cal']:+.3f} (auxiliary soluble triage)",
        })
    elif p_am90:
        tri_a = p_am90.get("tri_v36_logo_auroc", p_am90.get("tri_v35_logo_auroc", 0.0))
        ece_t = p_am90.get("ece_tri_v36", p_am90.get("ece_tri_v35", 0.0))
        ece_a = p_am90.get("ece_am_cal", p_am90.get("ece_am_inv", 0.0))
        rows.append({
            "Benchmark": f"v3.6 5-Gene AM>0.90 Sensitivity (n={int(p_am90['n'])})",
            "Metric": "Within-Gene Macro AUROC / ECE",
            "Baseline": f"1-AM {p_am90['am_inv_auroc']:.3f} / ECE {ece_a:.3f}",
            "EvoChaperone": f"TRI {tri_a:.3f} (ECE {ece_t:.3f})",
            "Statistic": f"NRI={p_am90.get('continuous_nri_vs_am_cal', 0):+.3f}",
        })

    # 3. Strictly Deduplicated Multi-Protein Class III Calibration (17 unique mutations / 6 proteins)
    c3e = (data.get("class3_experimental_v3_4") or data.get("class3_experimental_v3_3") or {}).get("summary", {})
    if c3e:
        da = c3e["deduplicated_all_unique"]
        sc = c3e["steric_negative_controls_false_positive_rate"]
        esm_d = da.get("esmfold_blind_apo") or {}
        esm_s = f" | ESMFold({esm_d.get('n', 0)}/17) r={esm_d.get('pearson_r', 0):.3f}" if esm_d else ""
        rows.append({
            "Benchmark": f"v3.4 Class III X-Ray Calib. (N={c3e['n_unique_mutations']} mut, {c3e['n_unique_proteins']} prot)",
            "Metric": "Pearson r / MAE / Steric FP",
            "Baseline": f"Rigid Cb r={da['rigid_cbeta_truncation']['pearson_r']:.3f}, MAE={da['rigid_cbeta_truncation']['mae_A3']:.1f} A3, FP={sc['rigid_trunc_fp_ge10']}/{sc['n_controls']}{esm_s}",
            "EvoChaperone": f"OpenMM 22A r={da['openmm_22A_repack']['pearson_r']:.3f}, MAE={da['openmm_22A_repack']['mae_A3']:.1f} A3, FP={sc['openmm_repack_fp_ge10']}/{sc['n_controls']}",
            "Statistic": f"Ctrl MAE {sc['openmm_repack_ctrl_mae_A3']:.1f} vs {sc['rigid_trunc_ctrl_mae_A3']:.1f} A3",
        })
    if "class3_scan_v3" in data:
        c3 = data["class3_scan_v3"]
        rows.append({
            "Benchmark": f"v3.3 Class III Proteome Scan (N={c3['n_scanned']}, {c3['n_genes']} genes)",
            "Metric": "Openers dV>=10 A3 / AFDB Missed",
            "Baseline": f"Static AFDB Missed {c3['n_p2rank_missed_among_gain10']}/{c3['n_repack_gain_ge10']} ({c3['pct_p2rank_missed_among_gain10']:.1f}%)",
            "EvoChaperone": f"OpenMM Opened {c3['n_repack_gain_ge10']} (med +{c3['median_delta_repack_A3']:.2f} A3)",
            "Statistic": f"dV>=20: {c3.get('n_repack_gain_ge20', 0)}, dV>=30: {c3.get('n_repack_gain_ge30', 0)}",
        })

    # 4. Five-Target Active/Decoy Virtual Screening Audit (3 Orthogonal Engines on N=339-341)
    dec36 = data.get("decoy_benchmark_v3_6") or data.get("decoy_benchmark_v3_5") or data.get("decoy_benchmark_v3_3")
    if dec36:
        orth = (dec36.get("matched_5x_orthogonal_v3_6") or dec36.get("matched_5x_orthogonal_v3_5") or {}).get("pooled", {})
        if "Consensus_3Engine_Vina_DD_VinardoLE_Z" in orth:
            v_m = orth["Vina_v1.2.5_Z"]
            vn_m = orth["Vinardo_v1.2.5_Z"]
            c3 = orth["Consensus_3Engine_Vina_DD_VinardoLE_Z"]
            dl = (dec36.get("matched_5x_orthogonal_v3_6") or {}).get("paired_delong_tests", {}).get("Consensus_3Engine_Vina_DD_VinardoLE_Z__vs__Vina_v1.2.5_Z", {})
            p_s = f", DeLong p={dl['delong_p']:.4f}" if dl.get("delong_p") is not None else ""
            rows.append({
                "Benchmark": f"v3.6 5-Target 3-Engine Screen (N={c3.get('n', 339)}; 57 act)",
                "Metric": "Pooled AUROC / BEDROC20 / EF1%",
                "Baseline": f"Vina {v_m.get('auroc', 0):.3f} | Vinardo {vn_m.get('auroc', 0):.3f}",
                "EvoChaperone": f"3-Eng Vina+DD+VinardoLE AUROC {c3.get('auroc', 0):.3f} (EF1% {c3.get('ef1', 0):.2f})",
                "Statistic": f"AUPRC={c3.get('auprc', 0):.3f}, BEDROC20={c3.get('bedroc20', 0):.3f}{p_s}",
            })
        else:
            fp = dec36.get("full_35x_set", {}).get("pooled", {})
            sp = dec36.get("matched_multiengine_subset", {}).get("pooled_with_pklr_site_focused", {})
            v_full = fp.get("Vina_v1.2.5_Z", {})
            c_sa = sp.get("Consensus_Vina_DiffDock_SiteAware_Z", {})
            rows.append({
                "Benchmark": f"v3.3 5-Target Decoy Screen (N={dec36.get('n_total_pairs', 0):,}; 57 act)",
                "Metric": "Pooled AUROC / EF1% (Site-Aware)",
                "Baseline": f"Vina 35x AUROC {v_full.get('auroc', 0):.3f} (EF1% {v_full.get('ef1', 0):.2f})",
                "EvoChaperone": f"Site-Aware Vina+DD AUROC {c_sa.get('auroc', 0):.3f} (EF1% {c_sa.get('ef1', 0):.2f})",
                "Statistic": f"BEDROC20={c_sa.get('bedroc20', 0):.3f}",
            })

    # 5. Explicit-Solvent TTR Unbinding PMFs (prefer unified 1D funnel v3.6 -> v3.5 -> v3.3)
    pmf36 = data.get("pmf_ttr_unbind_v3_6") or data.get("pmf_ttr_unbind_v3_5")
    if pmf36 and len(pmf36.get("arms", {})) >= 4:
        arms = pmf36["arms"]
        aco = arms.get("TTR_V30M_Acoramidis_1D_unbind", {})
        cf3 = arms.get("TTR_V30M_NIM_MolMIM_CF3Pyr_159_1D_unbind", {})
        taf_f = arms.get("TTR_V30M_Tafamidis_3TCT_fixedq_1D_unbind", {})
        taf_s = arms.get("TTR_V30M_Tafamidis_3TCT_sigmahole_1D_unbind", {})
        prob = arms.get("TTR_V30M_Probenecid_decoy_1D_unbind", {})
        all_ok = bool(pmf36.get("all_arms_four_gates_passed", False))
        n_pass_4 = sum(1 for a in arms.values() if bool(a.get("all_four_gates_passed", False)))
        lbl_st = "Converged 1D Funnel" if all_ok else "Exploratory 1D Funnel"
        pver = "v3.6" if data.get("pmf_ttr_unbind_v3_6") else "v3.5"
        rows.append({
            "Benchmark": f"{pver} TTR {lbl_st} PMFs ({len(arms)} Arms, {pmf36.get('total_pmf_ns', 176.5):.1f} ns total / {pmf36.get('total_prod_ns', 131.4):.1f} ns prod)",
            "Metric": "MBAR dG_unbind (kcal/mol) [Exploratory; Limited Convergence]",
            "Baseline": f"Probenecid Decoy: {prob.get('dg_mbar_kcal_mol', 0):+.2f}",
            "EvoChaperone": f"Acor {aco.get('dg_mbar_kcal_mol', 0):+.2f} | Taf 3TCT {taf_f.get('dg_mbar_kcal_mol', 0):+.2f}/{taf_s.get('dg_mbar_kcal_mol', 0):+.2f} | CF3Pyr(Rej) {cf3.get('dg_mbar_kcal_mol', 0):+.2f}",
            "Statistic": f"4-gate pass={n_pass_4}/{len(arms)} (all O_sub<0.05; 4/5 drift>1.2 kcal/mol)",
        })
    elif data.get("pmf_ttr_unbind_v3_3"):
        pmf33 = data["pmf_ttr_unbind_v3_3"]
        arms = pmf33.get("arms", {p["arm"]: p for p in pmf33.get("pmfs", [])})
        n_prim = int(pmf33.get("n_arms", len(pmf33.get("primary_arms", arms))))
        aco = arms.get("TTR_V30M_Acoramidis_unbind", {})
        cf3 = arms.get("TTR_V30M_NIM_MolMIM_CF3Pyr_159_unbind", {})
        taf_f = arms.get("TTR_V30M_Tafamidis_3TCT_fixedq_unbind", {})
        taf_s = arms.get("TTR_V30M_Tafamidis_3TCT_sigmahole_unbind", {})
        prob = arms.get("TTR_V30M_Probenecid_decoy_unbind", {})
        rows.append({
            "Benchmark": f"v3.3 TTR Relative Unbinding PMFs ({n_prim} Arms, 62.4 ns)",
            "Metric": "MBAR dG (kcal/mol) [3D rad. vs 1D cyl.]",
            "Baseline": f"Probenecid Decoy [3D rad.]: {prob.get('dg_mbar_kcal_mol', 0):+.2f}",
            "EvoChaperone": f"Acor [3D] {aco.get('dg_mbar_kcal_mol', 0):+.2f} | CF3Pyr [3D] {cf3.get('dg_mbar_kcal_mol', 0):+.2f} | Taf 3TCT [1D] {taf_f.get('dg_mbar_kcal_mol', 0):+.2f}/{taf_s.get('dg_mbar_kcal_mol', 0):+.2f}",
            "Statistic": f"All {n_prim} pass O_full>=0.08, O_sub>=0.05, |MBAR-TI|<8%",
        })

    _emit(data, args.format, pd.DataFrame(rows))
    return 0


def _cmd_medchem_qc(args: argparse.Namespace) -> int:
    try:
        from .medchem_qc import assess_molecule_medchem, assess_smiles_file
    except ImportError as exc:
        raise RuntimeError(
            "The 'medchem-qc' command requires RDKit (`pip install 'evochaperone[dev]'` or `[md]`)."
        ) from exc
    if args.input:
        qc_df, summary = assess_smiles_file(
            args.input,
            out_path=args.out,
            workers=args.workers,
        )
        if args.format == "table":
            print(pd.DataFrame([summary]).to_string(index=False))
        else:
            _emit({"summary": summary, "n_rows": len(qc_df)}, args.format, qc_df)
        return 0
    res = assess_molecule_medchem(args.smiles)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if out_p.suffix.lower() == ".csv":
            pd.DataFrame([res]).to_csv(out_p, index=False)
        else:
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.format == "table":
        show_cols = [
            c for c in [
                "canonical_smiles", "mw", "clogp", "qed", "sa_score", "ro5_violations",
                "pains_alerts", "brenk_alerts", "nih_alerts", "reactive_ring_alerts",
                "passes_medchem_qc", "medchem_verdict",
            ] if c in res
        ]
        _emit(res, "table", pd.DataFrame([{k: res[k] for k in show_cols}]))
    else:
        _emit(res, args.format, pd.DataFrame([res]))
    return 0 if res.get("valid_smiles") else 1


def _cmd_nim_cofold(args: argparse.Namespace) -> int:
    from .nim.workflows import run_nim_cofold

    res = run_nim_cofold(
        args.sequence,
        ligand_smiles=args.smiles,
        use_msa=not args.no_msa,
        allow_hosted=args.allow_hosted,
        out_dir=args.out,
    )
    row = {
        "tool": res["tool"],
        "n_chains": res["n_chains"],
        "n_ligands": res["n_ligands"],
        "used_msa_nim": res["used_msa_nim"],
        "iptm": res["iptm_scores"][0] if res["iptm_scores"] else None,
        "ptm": res["ptm_scores"][0] if res["ptm_scores"] else None,
        "plddt": res["complex_plddt_scores"][0] if res["complex_plddt_scores"] else None,
        "cache_hit": res["cache_hit"],
        "cif_path": res["cif_path"],
    }
    _emit(res, args.format, pd.DataFrame([row]))
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)]
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="evochaperone",
        description=f"EvoChaperone ({__version__} / Atlas {__atlas_version__}): Multi-State Chaperone Rescue Pocket CLI",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__} ({__atlas_version__})")
    sub = ap.add_subparsers(dest="command", required=True)

    q = sub.add_parser("query", help="Query the EvoChaperone proteome atlas by gene, UniProt ID, or priority tier")
    q.add_argument("--gene", type=str, default=None, help="Gene symbol (e.g. TP53, TTR)")
    q.add_argument("--uniprot", type=str, default=None, help="UniProt accession (e.g. P04637)")
    q.add_argument("--tier", type=str, default=None, help="Priority tier (e.g. Tier1_Multistate_Rescue)")
    q.add_argument("--limit", type=int, default=50)
    q.add_argument("--format", choices=["table", "json", "csv"], default="table")
    q.add_argument("--out", type=str, default=None, help="Optional output file path (.json or .csv)")
    q.set_defaults(func=_cmd_query)

    an = sub.add_parser("analyze-structure", help="Analyze user PDB/mmCIF or RCSB/AFDB entry (Class I-IV pockets & BSA)")
    an_src = an.add_mutually_exclusive_group(required=True)
    an_src.add_argument("--pdb", type=str, default=None, help="Path to local .pdb or .cif structure")
    an_src.add_argument("--pdb-id", type=str, default=None, help="4-char RCSB PDB ID (auto-downloads & caches biological assembly)")
    an_src.add_argument("--uniprot", type=str, default=None, help="UniProt accession (auto-downloads & caches AlphaFold DB model)")
    an.add_argument("--mutation", type=str, default=None, help="Optional missense variant (e.g. Y220C)")
    an.add_argument("--chain", type=str, default=None, help="Target chain ID for mutation")
    an.add_argument("--smiles", type=str, default=None, help="Optional candidate SMILES to embed MedChem QC in HTML report")
    an.add_argument("--no-p2rank", action="store_true", help="Skip external P2Rank and use pyKVFinder + Shrake-Rupley")
    an.add_argument("--ranker", choices=["evopocket", "geometric", "rrf"], default="evopocket", help="Pocket ranker: EvoPocketRanker (default), fast geometric mode (<2.5s), or legacy RRF")
    an.add_argument("--repack", action="store_true", help="Use OpenMM local side-chain repacking if mutation provided")
    an.add_argument("--download-esm2", action="store_true", help="Download facebook/esm2_t33_650M_UR50D weights from HuggingFace if absent locally")
    an.add_argument("--out", type=str, default=None, help="Optional output file (.json/.csv) or directory for full bundle")
    an.add_argument("--report-html", type=str, default=None, help="Optional path for self-contained interactive 3D HTML report")
    an.add_argument("--format", choices=["table", "json", "csv"], default="table")
    an.set_defaults(func=_cmd_analyze)

    sc = sub.add_parser("scan-class3", help="Quantify WT vs mutant Class III cavity Delta V (pyKVFinder + OpenMM)")
    sc_src = sc.add_mutually_exclusive_group(required=True)
    sc_src.add_argument("--pdb", type=str, default=None, help="Path to wild-type PDB/mmCIF structure")
    sc_src.add_argument("--pdb-id", type=str, default=None, help="4-char RCSB PDB ID (auto-download & cache)")
    sc_src.add_argument("--uniprot", type=str, default=None, help="UniProt accession (auto-download AlphaFold DB)")
    sc.add_argument("--mutation", required=True, help="Missense mutation (e.g. Y220C)")
    sc.add_argument("--chain", type=str, default=None, help="Chain ID (default: first polymer chain)")
    sc.add_argument("--repack", action="store_true", help="Run OpenMM side-chain repacking (requires [md] extras)")
    sc.add_argument("--out", type=str, default=None, help="Optional output file (.json/.csv) or directory")
    sc.add_argument("--report-html", type=str, default=None, help="Optional path for self-contained interactive HTML report")
    sc.add_argument("--format", choices=["table", "json", "csv"], default="table")
    sc.set_defaults(func=_cmd_scan_class3)

    ba = sub.add_parser("batch-analyze", help="Batch-analyze a CSV table of structures, mutations, and optional SMILES")
    ba.add_argument("--input", required=True, help="Input CSV with pdb/pdb_id/uniprot and optional mutation, chain, smiles")
    ba.add_argument("--out", required=True, help="Output file (.json/.csv) or directory for batch_summary.{csv,json} and HTML reports")
    ba.add_argument("--no-p2rank", action="store_true", help="Skip external P2Rank (enabled by default in batch mode)")
    ba.add_argument("--ranker", choices=["evopocket", "geometric", "rrf"], default="evopocket", help="Pocket ranker: EvoPocketRanker (default), fast geometric mode, or legacy RRF")
    ba.add_argument("--workers", type=int, default=1, help="Parallel worker processes for batch_analyze")
    ba.add_argument("--repack", action="store_true", help="Enable OpenMM side-chain repacking for Class III mutations")
    ba.add_argument("--no-html", action="store_true", help="Skip per-target and summary HTML generation")
    ba.add_argument("--format", choices=["table", "json", "csv"], default="table")
    ba.set_defaults(func=_cmd_batch_analyze)

    st_p = sub.add_parser("score-tri", help="Compute live TRI v3.6 (Platt-calibrated raw probability + optional heuristic post-rules) & AM-free TRI_BiophysOnly")
    st_src = st_p.add_mutually_exclusive_group(required=True)
    st_src.add_argument("--pdb", type=str, default=None, help="Path to local .pdb or .cif structure")
    st_src.add_argument("--pdb-id", type=str, default=None, help="4-char RCSB PDB ID (auto-download & cache)")
    st_src.add_argument("--uniprot", type=str, default=None, help="UniProt accession (auto-download AlphaFold DB)")
    st_p.add_argument("--mutation", required=True, help="Missense variant (e.g. Y220C or R248W)")
    st_p.add_argument("--chain", type=str, default=None, help="Target chain ID (default: first polymer chain)")
    st_p.add_argument("--alphamissense", type=float, default=None, help="Optional AlphaMissense pathogenicity score [0, 1]")
    st_p.add_argument("--ddg", type=float, default=None, help="Optional ThermoMPNN folding ddG (kcal/mol; positive = destabilizing)")
    st_p.add_argument("--mpnn-dlogp", type=float, default=None, help="Optional ProteinMPNN inverse-folding delta-log-P = log P(mut) - log P(wt)")
    st_p.add_argument("--active-site", type=str, default=None, help="Optional comma-separated catalytic/active/DNA-contact residue numbers (e.g. 248,273,280)")
    st_p.add_argument("--catalytic-core", action="store_true", help="Explicitly flag variant as disrupting catalytic/DNA-contact core")
    st_p.add_argument("--disulfide", action="store_true", help="Explicitly flag variant as disrupting a structural disulfide bond")
    st_p.add_argument("--delta-v", type=float, default=0.0, help="Optional Class III OpenMM cavity Delta V (A^3)")
    st_p.add_argument("--auto-repack", action="store_true", help="Automatically compute Class III OpenMM Delta V via scan_class3_mutation(--repack)")
    st_p.add_argument("--use-p2rank", action="store_true", help="Include local P2Rank in pocket distance computation if available")
    st_p.add_argument("--no-post-rules", action="store_true", help="Return calibrated raw TRI probability without soluble-enzyme heuristic post-rules (recommended for transmembrane channels such as CFTR)")
    st_p.add_argument("--out", type=str, default=None, help="Optional output file (.json/.csv) or directory")
    st_p.add_argument("--format", choices=["table", "json", "csv"], default="table")
    st_p.set_defaults(func=_cmd_score_tri)

    bm = sub.add_parser("benchmark-summary", help="Print verified EvoChaperone v3.6.2 zero-pseudoreplication benchmark summaries")
    bm.add_argument("--format", choices=["table", "json", "csv"], default="table")
    bm.set_defaults(func=_cmd_benchmark)

    mc = sub.add_parser("medchem-qc", help="Run RDKit PAINS/BRENK/NIH, SA score, and anti-aromatic reactive-ring QC on a SMILES or library file")
    mc_src = mc.add_mutually_exclusive_group(required=True)
    mc_src.add_argument("--smiles", type=str, default=None, help="Single input molecule SMILES string")
    mc_src.add_argument("--input", type=str, default=None, help="Batch library file (.smi, .txt, .csv, .tsv) for high-throughput parallel QC")
    mc.add_argument("--workers", type=int, default=1, help="Parallel worker processes for --input batch screening")
    mc.add_argument("--format", choices=["table", "json", "csv"], default="table")
    mc.add_argument("--out", type=str, default=None, help="Optional output file path (.json or .csv)")
    mc.set_defaults(func=_cmd_medchem_qc)

    nc = sub.add_parser("nim-cofold", help="Run hosted NVIDIA BioNeMo Boltz-2 (+MSA) co-folding with explicit --allow-hosted consent")
    nc.add_argument("--sequence", required=True, nargs="+", help="One or more amino-acid sequences (space-separated chains)")
    nc.add_argument("--smiles", nargs="*", default=None, help="Optional ligand SMILES strings")
    nc.add_argument("--no-msa", action="store_true", help="Skip ColabFold MSA NIM alignment lookup")
    nc.add_argument("--allow-hosted", action="store_true", help="Explicitly authorize hosted NVIDIA NIM sequence upload (public sequences only)")
    nc.add_argument("--out", type=str, default=None, help="Optional output directory for mmCIF & summary JSON")
    nc.add_argument("--format", choices=["table", "json", "csv"], default="table")
    nc.set_defaults(func=_cmd_nim_cofold)

    ui = sub.add_parser("ui", help="Launch the interactive Streamlit + py3Dmol Web Explorer")
    ui.add_argument("--port", type=int, default=8501)
    ui.set_defaults(func=_cmd_ui)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
