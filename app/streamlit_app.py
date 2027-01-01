"""EvoChaperone v3.6.1 — Multi-State Rescue Pocket & Chaperone Discovery Explorer."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import py3Dmol
import streamlit as st

from evochaperone.analyzer import analyze_structure, fetch_structure
from evochaperone.reporting import build_structure_html_report
from evochaperone.config import (
    CLASS3_V5_DIR,
    DOCK_V5_DIR,
    EXAMPLES_DIR,
    RAW_DIR,
    RESULTS_DIR,
)

st.set_page_config(
    page_title="EvoChaperone v3.6.1",
    layout="wide",
    initial_sidebar_state="expanded",
)

DOCK_V5 = DOCK_V5_DIR
C3_V5 = CLASS3_V5_DIR


@st.cache_data(show_spinner=False)
def _load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _find_structures_for_gene(gene: str, uniprot: str | None, class2_source: str | None) -> dict[str, Path]:
    states: dict[str, Path] = {}
    if uniprot and (RAW_DIR / "alphafold").exists():
        af = sorted((RAW_DIR / "alphafold").glob(f"AF-{uniprot}-F1-model_v*.pdb"))
        if af:
            states["AFDB Monomer (Static WT)"] = af[-1]
    if (RAW_DIR / "pdb_assemblies").exists():
        for p in sorted((RAW_DIR / "pdb_assemblies").glob(f"{gene}_*.pdb")):
            states[f"PDB Assembly ({p.stem})"] = p
    if class2_source and str(class2_source).startswith("pdb:"):
        pdb_id = str(class2_source).split(":", 1)[1].strip()
        if pdb_id:
            for cand in [RAW_DIR / "pdb" / f"{pdb_id}-assembly1.cif", RAW_DIR / "pdb" / f"{pdb_id}.pdb"]:
                if cand.exists():
                    states[f"PDB Assembly ({pdb_id})"] = cand
                    break
    bz_oligo = RESULTS_DIR / "boltz_oligomers" / f"{gene}_n2.pdb"
    if bz_oligo.exists():
        states[f"Boltz-2 Homodimer ({gene}_n2)"] = bz_oligo
    if DOCK_V5.exists():
        for cif in sorted(DOCK_V5.glob(f"boltz_{gene}*.cif")):
            states[f"Boltz-2 Co-Fold ({cif.stem.replace('boltz_', '')})"] = cif
    if gene == "TP53":
        for label, p in [
            ("TP53 WT Crystal (1TUP)", EXAMPLES_DIR / "TP53_1TUP_wt.pdb"),
            ("TP53 Y220C Holo Cavity Crystal (37ZA)", EXAMPLES_DIR / "TP53_37ZA_y220c.pdb"),
            ("Boltz-2 Y220C + Rezatapopt", C3_V5 / "boltz_Y220C_Rezatapopt.cif"),
            ("Boltz-2 Y220C + PhiKan083", C3_V5 / "boltz_Y220C_PhiKan083.cif"),
        ]:
            if p.exists():
                states[label] = p
    elif gene == "TTR" and (EXAMPLES_DIR / "TTR_1F41_dimer.pdb").exists():
        states.setdefault("TTR Asymmetric Dimer Subunit Example (1F41)", EXAMPLES_DIR / "TTR_1F41_dimer.pdb")
    elif gene == "CFTR":
        c5 = RAW_DIR / "pdb" / "5UAK-assembly1.cif"
        if c5.exists():
            states["CFTR Cryo-EM Full-Length (5UAK)"] = c5
    return states


def _render_3d(
    struct_path: Path,
    pockets_df: pd.DataFrame,
    cpd_positions: list[int],
    focus_pos: int | None = None,
) -> None:
    text = struct_path.read_text(encoding="utf-8", errors="ignore")
    fmt = "cif" if struct_path.suffix.lower() in (".cif", ".mmcif") else "pdb"
    view = py3Dmol.view(width=760, height=520)
    view.addModel(text, fmt)
    view.setStyle({"cartoon": {"colorscheme": "chain", "opacity": 0.88}})
    view.addStyle(
        {"hetflag": True, "not": {"resn": ["HOH", "WAT"]}},
        {"stick": {"colorscheme": "greenCarbon", "radius": 0.25}},
    )
    if cpd_positions:
        view.addStyle(
            {"resi": [int(p) for p in cpd_positions[:40]]},
            {"stick": {"color": "#E69F00", "radius": 0.18}},
        )
    if focus_pos is not None:
        view.addStyle(
            {"resi": int(focus_pos)},
            {"stick": {"color": "#D55E00", "radius": 0.30}},
        )
    class_colors = {"I": "#0072B2", "II": "#D55E00", "III": "#009E73", "IV": "#CC79A7"}
    if not pockets_df.empty and {"center_x", "center_y", "center_z"}.issubset(pockets_df.columns):
        sub = pockets_df
        if "claimable" in sub.columns:
            sub = sub[sub.claimable == True]  # noqa: E712
        for r in sub.head(8).itertuples():
            col = class_colors.get(str(getattr(r, "pocket_class", "IV")), "#CC79A7")
            view.addSphere({
                "center": {"x": float(r.center_x), "y": float(r.center_y), "z": float(r.center_z)},
                "radius": 2.4,
                "color": col,
                "opacity": 0.65,
            })
    view.zoomTo()
    st.iframe(view._make_html(), height=540)


def _fetch_remote_structure(identifier: str, source: str, out_dir: Path) -> Path:
    if source == "RCSB PDB":
        return fetch_structure(pdb_id=identifier.strip(), cache_dir=out_dir)
    return fetch_structure(uniprot=identifier.strip(), cache_dir=out_dir)


def _render_live_analysis_tab() -> None:
    st.subheader("Live Multi-State Structural & Pocket Analysis (Custom Protein / Variant)")
    st.markdown(
        "Upload any `.pdb`/`.cif` structure, choose a bundled example, or fetch from RCSB/AlphaFold DB "
        "to compute biological-interface `BSA >= 400 Å²`, `pyKVFinder`/P2Rank pocket classes (`I–IV`), "
        "optional Class III mutation cavity opening (`ΔV`), and interactive 3D visualization."
    )

    col_in1, col_in2 = st.columns([1.2, 1.0])
    with col_in1:
        mode = st.radio(
            "Structure Input Source",
            ["Built-in Example", "Upload PDB / mmCIF", "Fetch PDB / UniProt ID"],
            horizontal=True,
        )
        example_map = {
            "TTR 1F41 Dimer Subunit (Class II)": EXAMPLES_DIR / "TTR_1F41_dimer.pdb",
            "TP53 1TUP WT (Class III)": EXAMPLES_DIR / "TP53_1TUP_wt.pdb",
            "TP53 37ZA Y220C (Holo Cavity)": EXAMPLES_DIR / "TP53_37ZA_y220c.pdb",
        }
        uploaded = None
        remote_id = ""
        remote_src = "RCSB PDB"
        chosen_example = None
        if mode == "Built-in Example":
            ex_name = st.selectbox("Select Example Structure", list(example_map.keys()))
            chosen_example = example_map[ex_name]
        elif mode == "Upload PDB / mmCIF":
            uploaded = st.file_uploader("Upload structure file", type=["pdb", "cif", "mmcif", "ent"])
        else:
            c_r1, c_r2 = st.columns([1, 1])
            with c_r1:
                remote_src = st.selectbox("Database", ["RCSB PDB", "AlphaFold DB (UniProt)"])
            with c_r2:
                remote_id = st.text_input("Entry ID (e.g., 1F41 or P02766)", value="1F41")

    with col_in2:
        default_mut = "Y220C" if (mode == "Built-in Example" and chosen_example and "TP53_1TUP" in chosen_example.name) else ""
        mutation_str = st.text_input("Missense Mutation (optional, e.g., Y220C)", value=default_mut).strip()
        chain_str = st.text_input("Target Chain ID (optional)", value="").strip() or None
        use_p2rank = st.checkbox("Use local P2Rank if available", value=False)
        use_repack = st.checkbox("OpenMM side-chain repacking for Class III scan", value=False)
        ranker_choice = st.selectbox("Pocket Ranker", ["evopocket", "geometric", "rrf"], index=0)
        with st.expander("Optional Live TRI v3.6.2 Variant Scoring Inputs", expanded=False):
            tri_am_str = st.text_input("AlphaMissense score [0–1] (leave blank for AM-free BiophysOnly)", value="").strip()
            tri_ddg_str = st.text_input("ThermoMPNN ΔΔG_fold (kcal/mol, optional)", value="").strip()
            tri_act_str = st.text_input("Active-site / DNA-contact residues (comma-separated, e.g. 248,273,280)", value="").strip()
            tri_apply_rules = st.checkbox(
                "Apply soluble-enzyme heuristic post-rules (uncheck for transmembrane channels such as CFTR)",
                value=True,
                help="Raw Platt-calibrated probability is always reported. Soluble-enzyme catalytic/disulfide post-rules degrade transmembrane CFTR discrimination (AUROC 0.737 -> 0.604) and should be disabled for membrane channels.",
            )

    run_live = st.button("Run Live Analysis", type="primary")
    if run_live:
        try:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                if mode == "Built-in Example":
                    if not chosen_example or not chosen_example.exists():
                        st.error(f"Missing example file: {chosen_example}")
                        return
                    struct_path = chosen_example
                elif mode == "Upload PDB / mmCIF":
                    if uploaded is None:
                        st.warning("Please upload a `.pdb` or `.cif` file first.")
                        return
                    struct_path = tmp / uploaded.name
                    struct_path.write_bytes(uploaded.getvalue())
                else:
                    if not remote_id.strip():
                        st.warning("Please enter a PDB or UniProt ID.")
                        return
                    struct_path = _fetch_remote_structure(remote_id, remote_src, tmp)

                with st.spinner("Computing interfaces (BSA), cavities/pockets, and Class I-IV annotations..."):
                    report = analyze_structure(
                        struct_path,
                        mutation=mutation_str or None,
                        chain=chain_str,
                        use_p2rank=use_p2rank,
                        repack=use_repack,
                        ranker=ranker_choice,
                    )
                st.session_state["live_analysis_report"] = report
                st.session_state["live_analysis_struct_text"] = struct_path.read_text(encoding="utf-8", errors="ignore")
                st.session_state["live_analysis_struct_name"] = struct_path.name
                if mutation_str:
                    from evochaperone.tri import score_variant_tri

                    am_val = float(tri_am_str) if tri_am_str else None
                    ddg_val = float(tri_ddg_str) if tri_ddg_str else None
                    dv_val = float((report.get("mutation_scan") or {}).get("delta_cavity_vol_A3") or 0.0)
                    st.session_state["live_tri_report"] = score_variant_tri(
                        struct_path,
                        mutation_str,
                        chain=chain_str,
                        alphamissense=am_val,
                        ddg_fold=ddg_val,
                        active_site_residues=tri_act_str or None,
                        delta_v_repack=dv_val,
                        use_p2rank=use_p2rank,
                        apply_post_rules=tri_apply_rules,
                    )
                else:
                    st.session_state.pop("live_tri_report", None)
        except Exception as exc:
            st.error(f"Live analysis error: {exc}")
            return

    if "live_analysis_report" in st.session_state:
        rep = st.session_state["live_analysis_report"]
        st.success(
            f"Analyzed `{rep['structure']}` via `{rep['detector']}` | Ranker: `{rep.get('ranker', 'evopocket')}` | "
            f"ESM-2: `{rep.get('esm2_status', 'unknown')}` (used={rep.get('esm2_used', False)})"
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Polymer Chains", len(rep.get("chains", {})))
        m2.metric("Bio Interfaces (BSA >= 400 Å²)", rep.get("n_biological_interfaces", 0))
        m3.metric("Pockets / Cavities", rep.get("n_pockets_total", 0))
        cc = rep.get("class_counts", {})
        m4.metric("Class I / II / III / IV", f"{cc.get('I', 0)} / {cc.get('II', 0)} / {cc.get('III', 0)} / {cc.get('IV', 0)}")

        if "live_tri_report" in st.session_state:
            tr = st.session_state["live_tri_report"]
            st.markdown("#### Live TRI v3.6.2 Variant Rescueability Triage (Raw Probability vs Post-Rule Index)")
            tc1, tc2, tc3, tc4 = st.columns(4)
            tc1.metric("Raw Calibrated TRI", f"{tr.get('tri_raw_prob', tr['tri_score']):.3f}", "Platt OOF prob.")
            post_lbl = tr["tri_tier"] if tr.get("post_rules_applied", True) else "Post-rules OFF"
            tc2.metric("Active Output TRI", f"{tr['tri_score']:.3f}", post_lbl)
            tc3.metric("TRI_BiophysOnly (AM-Free)", f"{tr['tri_biophys_only']:.3f}", tr["tri_biophys_tier"])
            tc4.metric("Active-Site Dist / WCN", f"{tr['features']['dist_to_active_site_A']:.1f} Å", f"WCN {tr['features']['wcn_packing']:.1f}")
            if tr.get("post_rules_applied", True):
                st.caption("Note: Post-rule triage scores are non-calibrated heuristic indices; disable post-rules above for transmembrane channels (e.g., CFTR).")
            with st.expander("TRI Feature Breakdown JSON", expanded=False):
                st.json(tr)

        if rep.get("mutation_scan"):
            ms = rep["mutation_scan"]
            st.markdown("#### Class III Cryptic Cavity Mutation Scan")
            st.json(ms)

        if rep.get("interfaces"):
            st.markdown("#### Chain Interfaces (BSA >= 400 Å² Gate)")
            st.dataframe(pd.DataFrame(rep["interfaces"]), width="stretch")

        p_df = pd.DataFrame(rep.get("pockets", []))
        col_v, col_t = st.columns([1.4, 1.0])
        with col_v:
            with tempfile.TemporaryDirectory() as td:
                viz_p = Path(td) / st.session_state["live_analysis_struct_name"]
                viz_p.write_text(st.session_state["live_analysis_struct_text"], encoding="utf-8")
                focus = rep["mutation_scan"]["pos"] if rep.get("mutation_scan") else None
                _render_3d(viz_p, p_df, [], focus_pos=focus)
        with col_t:
            st.markdown("#### Classified Pockets & Cavities")
            if not p_df.empty:
                show_cols = [
                    c for c in ["source", "rank", "pocket_class", "score", "volume_A3", "n_residues", "chains", "mean_rsa"]
                    if c in p_df.columns
                ]
                st.dataframe(p_df[show_cols], width="stretch", height=360)
                csv_df = p_df.copy()
                for c in ("chains", "residue_tokens"):
                    if c in csv_df.columns:
                        csv_df[c] = csv_df[c].apply(lambda xs: ";".join(xs) if isinstance(xs, list) else xs)
                st.download_button(
                    "Download Pockets CSV",
                    csv_df.to_csv(index=False).encode("utf-8"),
                    f"{Path(rep['structure']).stem}_pockets.csv",
                    "text/csv",
                )
            st.download_button(
                "Download Full JSON Report",
                json.dumps(rep, indent=2).encode("utf-8"),
                f"{Path(rep['structure']).stem}_analysis.json",
                "application/json",
            )
            html_str = build_structure_html_report(
                rep,
                struct_text=st.session_state.get("live_analysis_struct_text"),
                struct_fmt="cif" if str(st.session_state.get("live_analysis_struct_name", "")).lower().endswith((".cif", ".mmcif")) else "pdb",
                medchem_result=st.session_state.get("live_medchem_qc"),
            )
            st.download_button(
                "Download Self-Contained HTML Report",
                html_str.encode("utf-8"),
                f"{Path(rep['structure']).stem}_report.html",
                "text/html",
            )

    st.divider()
    st.subheader("Quick Ligand MedChem QC (SMILES)")
    st.caption(
        "Check any candidate SMILES against Lipinski Ro5, QED, Ertl SA score, PAINS/BRENK/NIH catalogs, "
        "anti-aromatic/reactive rings (cyclopentadienone, fulvene, cyclobutadiene), and vinyl halides."
    )
    qc_col1, qc_col2 = st.columns([3.0, 1.0])
    with qc_col1:
        smiles_in = st.text_input(
            "Ligand SMILES (optional MedChem QC)",
            value="O=C(O)c1ccc2ccc(C(=O)N3CCC(C(F)(F)F)CC3)cc2c1",
        ).strip()
    with qc_col2:
        st.write("")
        run_mc = st.button("Run MedChem QC", type="secondary")
    if run_mc:
        if not smiles_in:
            st.warning("Enter a SMILES string first.")
        else:
            try:
                from evochaperone.medchem_qc import assess_molecule_medchem
                mc_res = assess_molecule_medchem(smiles_in)
                st.session_state["live_medchem_qc"] = mc_res
            except ImportError:
                st.warning("RDKit is not installed in this Python environment (`pip install 'evochaperone[dev]'`).")
    if "live_medchem_qc" in st.session_state:
        mc_res = st.session_state["live_medchem_qc"]
        if not mc_res.get("valid_smiles"):
            st.error("Invalid SMILES string.")
        else:
            verdict = mc_res["medchem_verdict"]
            if mc_res["passes_medchem_qc"]:
                st.success(f"MedChem Verdict: {verdict} | QED={mc_res['qed']} | SA={mc_res['sa_score']}")
            else:
                st.warning(f"MedChem Verdict: {verdict} | QED={mc_res['qed']} | SA={mc_res['sa_score']}")
            st.dataframe(pd.DataFrame([mc_res]), width="stretch")

    st.divider()
    st.subheader("Optional NVIDIA BioNeMo NIM Cloud Co-Fold (Opt-In, Public Sequences Only)")
    nim_allow = st.checkbox(
        "Authorize NVIDIA BioNeMo NIM hosted dispatch (--allow-hosted; public sequences only)",
        value=False,
    )
    nim_c1, nim_c2 = st.columns([2.0, 1.5])
    with nim_c1:
        nim_seq = st.text_area(
            "Protein Chain Sequences (one per line)",
            value="",
            height=90,
            placeholder="Paste public amino-acid sequence(s) here...",
        )
    with nim_c2:
        nim_lig = st.text_input("Optional Ligand SMILES", value="")
        nim_msa = st.checkbox("Fetch ColabFold MSA via NIM", value=True)
    if st.button("Run Boltz-2 NIM Co-Fold", type="secondary"):
        if not nim_allow:
            st.warning("Hosted sequence privacy guard: check `--allow-hosted` authorization first.")
        elif not nim_seq.strip():
            st.warning("Enter at least one protein sequence.")
        else:
            try:
                from evochaperone.nim.workflows import run_nim_cofold

                seqs = [ln.strip() for ln in nim_seq.splitlines() if ln.strip()]
                ligs = [nim_lig.strip()] if nim_lig.strip() else None
                with st.spinner("Running MSA + Boltz-2 NVIDIA NIM co-fold..."):
                    cres = run_nim_cofold(seqs, ligand_smiles=ligs, use_msa=nim_msa, allow_hosted=True)
                st.session_state["live_nim_cofold"] = cres
            except Exception as exc:
                st.error(f"NIM co-fold error: {exc}")
    if "live_nim_cofold" in st.session_state:
        st.json(st.session_state["live_nim_cofold"])


def main() -> None:
    st.title("EvoChaperone Multi-State Rescue Pocket Atlas (v3.6.0)")
    st.caption(
        "Confounder-controlled evolutionary rescue audit (UCSC 100-way, Ensembl Compara, full-family Pagel CTMC), "
        "within-gene calibrated Therapeutic Rescueability Index (TRI v3.6 with ProteinMPNN 2,841 & Evo 2 40B 1,129), "
        "zero-touch out-of-sample EvoPocketRanker v3.6 vs untruncated PeSTo & official-clustered GrASP (Class I–IV), "
        "3-engine virtual screening with DeLong/bootstrap CIs, 3×50 ns explicit-solvent MD & unified 1D funnel PMFs, and live analysis."
    )

    atlas_path = RESULTS_DIR / "evochaperone_atlas_v5.parquet"
    if not atlas_path.exists():
        st.error(f"Missing `{atlas_path}`. Ensure repository `results/` tables are present.")
        return

    atlas = _load_table(atlas_path)
    genes_df = _load_table(RESULTS_DIR / "evochaperone_genes_v5.csv")
    pockets_all = _load_table(RESULTS_DIR / "evochaperone_pockets_v5.parquet")
    summary_v5 = _load_json(RESULTS_DIR / "atlas_v5_summary.json") or {}
    tri_sum = (
        _load_json(RESULTS_DIR / "tri_atlas_v3_6_summary.json")
        or _load_json(RESULTS_DIR / "tri_atlas_v3_5_summary.json")
        or _load_json(RESULTS_DIR / "tri_atlas_v3_4_summary.json")
        or _load_json(RESULTS_DIR / "tri_atlas_v3_2_summary.json")
        or {}
    )
    c3_sum = _load_json(RESULTS_DIR / "class3_scan_v3_summary.json") or _load_json(RESULTS_DIR / "class3_scan_v2_summary.json") or {}

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Atlas Variants", f"{len(atlas):,}")
    c2.metric("Genes (ClinVar)", f"{atlas['gene'].nunique():,}")
    tri_tiers = tri_sum.get("tri_v32_tier_counts") or tri_sum.get("tri_v3_tier_counts") or tri_sum.get("tri_tier_counts") or {}
    c3.metric(
        "TRI High-Actionable",
        f"{tri_tiers.get('TRI_High_Actionable', int(atlas['is_cpd'].sum())):,}",
    )
    c4.metric(
        "Class II Full-Domain Genes",
        f"{summary_v5.get('class_II_genes_full_domain', int((genes_df.class_II_full_domain > 0).sum()) if 'class_II_full_domain' in genes_df else 0)}",
    )
    c5.metric(
        "Class III Repacked (>=10 Å³)",
        f"{c3_sum.get('n_repack_gain_ge10', summary_v5.get('class_III_genes', 51))}",
    )

    st.sidebar.header("Atlas Filters")
    tiers = sorted(genes_df["priority_tier"].dropna().unique()) if "priority_tier" in genes_df.columns else []
    sel_tiers = st.sidebar.multiselect("Priority Tier", tiers, default=tiers)
    sources = sorted(genes_df["evolution_source"].dropna().unique()) if "evolution_source" in genes_df.columns else []
    sel_sources = st.sidebar.multiselect("Evolution Source", sources, default=sources)
    only_cpd_genes = st.sidebar.checkbox("Genes with >= 1 CPD", value=False)
    only_full_c2 = st.sidebar.checkbox("Class II Full-Domain Only", value=False)
    only_c3 = st.sidebar.checkbox("Class III Cavity-Opening Only", value=False)

    gf = genes_df.copy()
    if sel_tiers and "priority_tier" in gf.columns:
        gf = gf[gf["priority_tier"].isin(sel_tiers)]
    if sel_sources and "evolution_source" in gf.columns:
        gf = gf[gf["evolution_source"].isin(sel_sources)]
    if only_cpd_genes and "n_cpd" in gf.columns:
        gf = gf[gf["n_cpd"] > 0]
    if only_full_c2 and "class_II_full_domain" in gf.columns:
        gf = gf[gf["class_II_full_domain"] > 0]
    if only_c3 and "class_III" in gf.columns:
        gf = gf[gf["class_III"] > 0]

    gene_choices = sorted(gf["gene"].dropna().unique().tolist())
    default_idx = gene_choices.index("TTR") if "TTR" in gene_choices else (gene_choices.index("TP53") if "TP53" in gene_choices else 0)
    sel_gene = st.sidebar.selectbox("Inspect Gene", gene_choices, index=default_idx) if gene_choices else None

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Atlas & Gene Explorer",
        "2. Multi-State 3D Viewer",
        "3. Chaperone Design & MD",
        "4. Benchmarks & Epistasis",
        "5. Run Live Analysis (Custom Protein / Variant)",
    ])

    with tab1:
        st.subheader(f"Filtered Genes ({len(gf):,})")
        st.dataframe(gf.sort_values(["n_cpd", "class_II_full_domain", "class_III"], ascending=False), width="stretch", height=280)
        st.download_button("Download Filtered Gene CSV", gf.to_csv(index=False).encode("utf-8"), "evochaperone_genes_filtered.csv", "text/csv")

        if sel_gene:
            st.subheader(f"{sel_gene} Variant Records")
            gv = atlas[atlas["gene"] == sel_gene].sort_values(["is_cpd", "n_carriers", "pos"], ascending=[False, False, True])
            cols = [c for c in ["gene", "uniprot", "pos", "wt_aa", "mut_aa", "sig_class", "is_cpd",
                                "n_carriers", "carrier_frac", "n_gains", "dist_to_pocket", "rsa",
                                "nearest_pocket_class", "delta_cavity_volume", "ddG_cpd", "priority_tier"] if c in gv.columns]
            st.dataframe(gv[cols], width="stretch", height=280)

    with tab2:
        if not sel_gene:
            st.info("No gene matches the active sidebar filter.")
        else:
            grow = genes_df[genes_df["gene"] == sel_gene].iloc[0]
            c2_src = grow.get("class_II_source") if hasattr(grow, "get") else None
            states = _find_structures_for_gene(sel_gene, str(grow["uniprot"]), c2_src)
            if not states:
                st.warning(f"No structure files found locally for {sel_gene}. Use Tab 5 to run live analysis or fetch from RCSB/AFDB.")
            else:
                state_name = st.selectbox("Structure State", list(states.keys()))
                struct_p = states[state_name]
                gp = pockets_all[pockets_all["gene"] == sel_gene] if not pockets_all.empty else pd.DataFrame()
                if "structure_kind" in gp.columns:
                    if "Boltz-2 Homodimer" in state_name:
                        gp = gp[gp["structure_kind"] == "boltz2_multimer"]
                    elif "Assembly" in state_name or "Example (1F41)" in state_name:
                        gp = gp[gp["structure_kind"] == "pdb_assembly"]
                    elif "5UAK" in state_name:
                        gp = gp[gp["structure_kind"] == "cryoem_5UAK"]
                    elif "AFDB" in state_name:
                        gp = gp[gp["structure_kind"] == "afdb"]

                cpds = sorted(atlas[(atlas["gene"] == sel_gene) & (atlas["is_cpd"])]["pos"].dropna().astype(int).unique().tolist())
                focus = 220 if sel_gene == "TP53" else (30 if sel_gene == "TTR" else (cpds[0] if cpds else None))
                col_view, col_pk = st.columns([2, 1])
                with col_view:
                    _render_3d(struct_p, gp, cpds, focus_pos=focus)
                    st.caption("Spheres = claimable pockets (I Blue, II Orange, III Green, IV Magenta). Orange sticks = CPD positions.")
                with col_pk:
                    st.markdown(f"**{sel_gene}** (`{grow['uniprot']}`)")
                    st.write(f"- Priority Tier: `{grow.get('priority_tier', grow.get('tier'))}`")
                    st.write(f"- Mean AFDB pLDDT: `{grow.get('plddt_mean')}`")
                    st.write(f"- Class I / II (full) / III / IV: `{int(grow['class_I'])}` / `{int(grow.get('class_II_full_domain', grow['class_II']))}` / `{int(grow['class_III'])}` / `{int(grow['class_IV'])}`")
                    if not gp.empty:
                        show_c = [c for c in ["rank", "pocket_class", "score", "mean_plddt", "claimable", "bsa_max"] if c in gp.columns]
                        st.dataframe(gp[show_c].sort_values("rank"), width="stretch", height=320)

    with tab3:
        nim_health = _load_json(RESULTS_DIR / "nim_v3_2_health.json") or _load_json(RESULTS_DIR / "nim_v3_health.json")
        if nim_health and nim_health.get("results"):
            st.subheader(
                f"NVIDIA BioNeMo NIM v3 Catalog Status ({nim_health.get('n_ok', 0)}/"
                f"{len(nim_health.get('results', {}))} Active Endpoints)"
            )
            h_rows = [
                {
                    "Tool": k,
                    "Status": v.get("status"),
                    "Elapsed (s)": v.get("elapsed_s"),
                    "Keys / Note": ", ".join(v.get("response_keys", [])) or str(v.get("error", ""))[:90],
                }
                for k, v in nim_health["results"].items()
            ]
            st.dataframe(pd.DataFrame(h_rows), width="stretch", height=220)

        fda_v3 = _load_json(RESULTS_DIR / "fda_screen_v3_summary.json")
        if fda_v3:
            st.subheader(
                f"v3 Systemic Oral FDA Repurposing ({fda_v3.get('n_oral_therapeutic_docked', 418)} Oral Therapeutics, "
                "FLUORESCEIN Excluded) & Fixed LDLR W490G Multi-Engine Calibration"
            )
            st.json({
                "ldlr_w490g_fix": fda_v3.get("ldlr_w490g_fix"),
                "multi_engine_decoy_benchmark": fda_v3.get("multi_engine_decoy_benchmark"),
            })

        par_v3 = _load_table(RESULTS_DIR / "pareto_ttr_candidates_v3.csv")
        if not par_v3.empty:
            st.subheader("v3 NIM MolMIM / GenMol Pareto-Optimal TTR Chaperone Frontier")
            st.dataframe(par_v3, width="stretch", height=240)

        mp_gate = _load_json(RESULTS_DIR / "miniprotein_gate_v3_1.json")
        if mp_gate:
            st.subheader("Miniprotein Design Hard-Gate Audit (Strict Pre-Publication QC)")
            st.json(mp_gate)

        cs3_df = _load_table(RESULTS_DIR / "two_model_crossscore_v3.csv")
        if not cs3_df.empty:
            st.subheader("v3 Two-Model Vina + OpenMM GBn2 Orthogonal Cross-Scoring (TTR + Pareto Leads)")
            st.dataframe(cs3_df, width="stretch", height=240)

        md3_rep = _load_table(RESULTS_DIR / "md_v3_6_replicate_stats.csv")
        if md3_rep.empty:
            md3_rep = _load_table(RESULTS_DIR / "md_v3_5_replicate_stats.csv")
        if md3_rep.empty:
            md3_rep = _load_table(RESULTS_DIR / "md_v3_3_replicate_stats.csv")
        if not md3_rep.empty:
            st.subheader("Replicate-Level MD (ε_in=1,2,4 MM-GBSA, Schlitter -TΔS_QH, Screened IE, pymbar N_eff)")
            st.dataframe(md3_rep, width="stretch", height=280)

        md3_allo = _load_table(RESULTS_DIR / "md_v3_6_tp53_allostery.csv")
        if md3_allo.empty:
            md3_allo = _load_table(RESULTS_DIR / "md_v3_5_tp53_allostery.csv")
        if md3_allo.empty:
            md3_allo = _load_table(RESULTS_DIR / "md_v3_3_tp53_allostery.csv")
        if not md3_allo.empty:
            st.subheader("TP53 Zn²⁺ Lange–Grubmüller Generalized Correlation (r_MI) & Loop RMSF (n=3)")
            st.dataframe(md3_allo, width="stretch")

        fda_v2 = _load_json(RESULTS_DIR / "fda_screen_v2_summary.json")
        if fda_v2:
            st.subheader("v2 TTR Vinyl-Halide-Free Bioisostere Panel")
            bio_df = pd.DataFrame(fda_v2.get("ttr_bioisostere_panel", []))
            if not bio_df.empty:
                st.dataframe(bio_df, width="stretch", height=240)

        nov_v2 = _load_json(RESULTS_DIR / "medchem_novelty_v2.json")
        if nov_v2 and nov_v2.get("panel"):
            st.subheader(
                f"Chemical Novelty vs {nov_v2.get('n_reference_chembl_compounds', 2941):,} ChEMBL Drugs & CNS-MPO ADMET"
            )
            st.dataframe(pd.DataFrame(nov_v2["panel"]), width="stretch", height=240)

        pmf_v31 = (
            _load_json(RESULTS_DIR / "pmf_ttr_unbind_v3_6.json")
            or _load_json(RESULTS_DIR / "pmf_ttr_unbind_v3_5.json")
            or _load_json(RESULTS_DIR / "pmf_ttr_unbind_v3_3.json")
        )
        if pmf_v31 and pmf_v31.get("pmfs"):
            pmf_hdr = (
                "Converged Unified 1D Funnel TTR V30M A/C Channel PMF"
                if pmf_v31.get("all_arms_four_gates_passed")
                else "Unified 1D Funnel TTR V30M A/C Channel MBAR vs TI PMF (4-Gate Audit)"
            )
            st.subheader(pmf_hdr)
            pmf_rows = [
                {
                    "Arm": x.get("arm"),
                    "Windows": x.get("n_windows"),
                    "Total ns": x.get("arm_total_ns"),
                    "d0 Eq (Å)": x.get("d0_eq_A"),
                    "O_full / O_sub": f"{x.get('uniform_full_min_adjacent_mbar_overlap', x.get('min_adjacent_mbar_overlap')):.3f} / {x.get('subsampled_min_adjacent_mbar_overlap', 0):.3f}",
                    "MBAR ΔG_unbind (kcal/mol)": x.get("dg_mbar_kcal_mol", x.get("delta_g_dissoc_kcal_mol")),
                    "MBAR SEM": x.get("delta_g_dissoc_sem_kcal_mol"),
                    "TI ΔG_unbind (kcal/mol)": x.get("dg_ti_kcal_mol", x.get("ti_dg_dissoc_kcal_mol")),
                    "Half-Drift": x.get("block_drift_kcal_mol"),
                    "Tail 3Å": x.get("bulk_tail_last3A_delta_kcal_mol"),
                    "4-Gate Pass": x.get("all_four_gates_passed", False),
                }
                for x in pmf_v31["pmfs"]
            ]
            st.dataframe(pd.DataFrame(pmf_rows), width="stretch")

        md_v2 = _load_table(RESULTS_DIR / "md_v2_extended_summary.csv")
        if not md_v2.empty:
            st.subheader("pH 7.4 Explicit-Solvent MD v2 (TP53 Zn²⁺ Tetrahedral Core + TTR V30M Extended)")
            st.dataframe(md_v2, width="stretch")

        ie_v2 = _load_table(RESULTS_DIR / "md_ie_dielectric_v2.csv")
        if not ie_v2.empty:
            st.subheader("Dielectric Sensitivity (ε_in = 1, 2, 4) & Screened Interaction Entropy (pymbar N_eff)")
            st.dataframe(ie_v2, width="stretch", height=260)

        dccm_v2 = _load_table(RESULTS_DIR / "md_dccm_allostery_v2.csv")
        if not dccm_v2.empty:
            st.subheader("TP53 Y220C Pocket-to-Loop L2/L3/S7-S8 DCCM Allosteric Shortest Paths")
            st.dataframe(dccm_v2, width="stretch")

        pos_cal = _load_json(RESULTS_DIR / "positive_control_calibration_v5.json")
        if pos_cal:
            st.subheader("Positive-Control Calibration (Vina + Boltz-2)")
            st.dataframe(pd.DataFrame(pos_cal.get("vina", [])), width="stretch", height=220)

        cofold = _load_table(RESULTS_DIR / "chaperone_cofold_v6.csv")
        if not cofold.empty:
            st.subheader("MolMIM / GenMol Candidates, Boltz-2 Affinity & MedChem QC (PAINS/BRENK/Anti-Aromatic/SA)")
            show_cf = [
                c for c in [
                    "target", "candidate", "role", "chemical_class", "vina_kcal",
                    "boltz_iptm", "affinity_pic50", "qed", "sa_score",
                    "reactive_ring_alerts", "brenk_alerts", "passes_medchem_qc", "medchem_verdict",
                ] if c in cofold.columns
            ]
            st.dataframe(cofold[show_cf] if show_cf else cofold, width="stretch", height=280)

        md_v6 = _load_table(RESULTS_DIR / "md_rescue_v6_summary.csv")
        if not md_v6.empty:
            st.subheader("Baseline 240 ns Explicit-Solvent OpenMM 8.6 MD Verification (12 Arms × 2 × 10 ns)")
            st.dataframe(md_v6, width="stretch")
        mm_df = _load_table(RESULTS_DIR / "md_mmgbsa_summary.csv")
        if not mm_df.empty:
            st.subheader("Single-Trajectory OpenMM GBn2 + Shrake-Rupley MM-GBSA Energy Decomposition (5–10 ns)")
            st.dataframe(mm_df, width="stretch")
        fp_df = _load_table(RESULTS_DIR / "md_per_residue_footprint.csv")
        if not fp_df.empty:
            st.subheader("Per-Residue Binding Footprint (TP53 Y220C & TTR V30M Homotetramer, 5–10 ns)")
            st.dataframe(fp_df, width="stretch", height=280)

    with tab4:
        col_a, col_b = st.columns(2)
        with col_a:
            tri3 = _load_json(RESULTS_DIR / "tri_atlas_v3_6_summary.json") or _load_json(RESULTS_DIR / "tri_atlas_v3_5_summary.json")
            if tri3:
                st.subheader("TRI v3.6 Within-Gene Nested-LOGO & Direct-Experimental Benchmarks (N=2,815)")
                st.json(tri3.get("logo_clinical_validation", tri3.get("clinical_positive_and_negative_controls", {})))
            evo2_3 = _load_json(RESULTS_DIR / "evo2_clinical_summary_v3_6.json") or _load_json(RESULTS_DIR / "evo2_clinical_summary_v3_2.json")
            if evo2_3:
                st.subheader(f"NVIDIA NIM Evo 2 40B Clinical Amenability Benchmark (N = {evo2_3.get('n_evaluated', 1129)})")
                st.json(evo2_3)
            tsub_v2 = _load_json(RESULTS_DIR / "tsuboyama_v2_summary.json")
            if tsub_v2:
                st.subheader("Uncensored De-Globalized Tsuboyama Epistasis (11,705 Doubles)")
                st.json(tsub_v2.get("qc_and_deglobalization", {}))
                st.json(tsub_v2.get("spearman", {}).get("distal_gt_12A", {}))
            pagel_v2 = _load_json(RESULTS_DIR / "pagel_full_v2_summary.json")
            if pagel_v2:
                st.subheader("Full-Family Pagel 1994 CTMC (1,733 Matched Pairs)")
                st.json({
                    k: pagel_v2[k]
                    for k in ("n_strict_cpd", "pagel_case_median_lrt", "pagel_ctrl_median_lrt", "pagel_case_vs_ctrl_lrt_p", "full_family_fdr05")
                    if k in pagel_v2
                })
            pe_v2 = _load_json(RESULTS_DIR / "proteome_enrichment_v2_summary.json")
            if pe_v2:
                st.subheader("Zero-Bias cKDTree Proteome Confounder Audit (17,473 Variants)")
                st.json(pe_v2.get("cutoffs", {}).get("6A", {}))
        with col_b:
            sota32 = _load_json(RESULTS_DIR / "benchmark_sota_v3_6.json") or _load_json(RESULTS_DIR / "benchmark_sota_v3_5.json")
            if sota32:
                st.subheader("v3.6 Zero-Touch Out-of-Sample EvoPocketRanker vs Untruncated PeSTo & Official GrASP")
                st.json(sota32.get("CryptoBench_Test", {}).get("methods", sota32.get("datasets", {})))
            cb3 = _load_json(RESULTS_DIR / "benchmark_cryptobench_v3_summary.json") or _load_json(RESULTS_DIR / "benchmark_cryptobench_v2_summary.json")
            if cb3:
                st.subheader(f"v3 State-Aware CryptoBench Disease Cryptic Sites (N = {cb3.get('n_targets', 160)})")
                st.json(cb3.get("methods", {}))
            asb3 = _load_json(RESULTS_DIR / "benchmark_asbench_chaperone_v3_summary.json") or _load_json(RESULTS_DIR / "benchmark_asbench_chaperone_v2_summary.json")
            if asb3:
                st.subheader(f"v3 State-Aware ASBench + Curated Chaperones (N = {asb3.get('n_targets', 95)})")
                st.json(asb3.get("methods", {}))
            c3_v3 = _load_json(RESULTS_DIR / "class3_scan_v3_summary.json") or _load_json(RESULTS_DIR / "class3_scan_v2_summary.json")
            if c3_v3:
                st.subheader(f"v3 Class III Repacked Cavity Scan ({c3_v3.get('n_scanned', 750)} Variants / {c3_v3.get('n_genes', 610)} Genes)")
                st.json(c3_v3)

    with tab5:
        _render_live_analysis_tab()


if __name__ == "__main__":
    main()
