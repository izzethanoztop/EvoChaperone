# Changelog

All notable changes to EvoChaperone are documented in this file.

## [3.6.2] - 2026-12-18 (Input-Only Residue-List Closure, 35/33/27 Input-Regime Stratification, Table 3B Audit, UI Toggle & Print-Grade Figure Overhaul)

- **Complete Closure of Legacy Holo Residue-List Dependency (`255/255` Input-Only):**
  - Replaced legacy `all_upos` (which carried holo-structure residue lists on 95/95 external targets and 3/160 CryptoBench targets) in `scripts/build_legacy_apo_frame_v3_6.py` and `scripts/benchmark_sota_v3_6.py` with `input_upos` derived strictly from the unbound input structure (`apo_pdb` / fallback structure).
  - Upgraded the automated holo-invariance audit (`results/holo_invariance_audit_v3_6.json`) to run end-to-end from raw input-residue selection and ESM-2 feature extraction across all `255` targets (`255/255` exact `input_upos` match, `1,020/1,020` checks passed, `0.00000 Å` center diff, `0.0` score/residue-probability diff).
  - Explicitly archived unmodeled ground-truth positive counts (`44` residues across `11/95` external targets, `1` on CryptoBench `1vsn`), common-intersection AUROC sensitivity (`53` excl-train UP: `0.8147 vs 0.7894`, `p = 0.0127` input-only; `0.8098 vs 0.7844`, `p = 0.0151` common intersection), matched `156`-target CryptoBench `ESM2_pLM_NN` comparison (`0.819 vs 0.826`, `p = 0.290`), and Holm-2 adjusted `4 Å / 5 Å` Top-3 p-values (`0.0449`).
- **Explicit 35 / 33 / 27 Input-Type Stratification of the 95 External Complexes:**
  - Added `results/benchmark_sota_v3_6_input_stratified.csv` (and `TableS9`) separating `35` experimental single-chain apo PDBs (`16/35` Evo, `17/35` P2Rank Apo, `14/35` P2Rank AFDB), `33` experimental multi-chain apo PDBs (`16/33 = 48.5%` Evo, `15/33 = 45.5%` P2Rank Apo vs **`2/33 = 6.1%` static AFDB monomer**, McNemar `p = 0.00052`), and `27` AlphaFold monomer fallbacks where no experimental unbound PDB existed (`3/27` Evo, `4/27` P2Rank Apo/AFDB).
- **External 2026 Sensitivity Table Audit, Streamlit UI Toggle & Reproducibility Guard:**
  - Synchronized and programmatically audited every cell of the external 2026 post-hoc sensitivity slices (`n = 43, 41, 40, 20`: `n=41` Wilcoxon `p = 0.0034`, `n=40` `0.937 vs 0.914`, `p = 0.0057`, `n=20` `0.935 vs 0.903`, `p = 0.1769`).
  - Added an explicit soluble-enzyme post-rule toggle checkbox in `app/streamlit_app.py` (showing raw calibrated TRI alongside active output TRI with a transmembrane/CFTR warning) and a clear pre-flight archival-data check in `scripts/reproduce_all_figures_and_tables.py`.
- **Print-Width Q1 Figure Redesign & Streamlined Academic Narrative:**
  - Redesigned Main Figures 1–6, Graphical Abstract, and Supplementary Figures at true print-calibrated widths (`9.6–10.5 in` with large `9.5–13 pt` fonts and zero text collisions) for razor-sharp readability in both Word and PDF, and streamlined the manuscript title, abstract, and prose for clarity and focus.

## [3.6.1] - 2026-12-17 (Pre-Submission Audit Remediation: Apo-Locked Pocket Pipeline, Uniform External 2026 Audit, CFTR/TRI Statistical Separation & Exploratory PMF Framing)

- **Strictly Apo-Locked Legacy 255-Target Pocket Re-Evaluation & Oligomer Frame Unification:**
  - Removed `holo_ca_wcn_cache.pkl` completely from `scripts/benchmark_sota_v3_6.py` and rebuilt strictly APO-frame caches (`scripts/build_legacy_apo_frame_v3_6.py`) using canonical APO $\text{C}\alpha$ coordinates (matching training and external 2026 evaluation), with APO heavy-atom residue centroids logged as secondary sensitivity.
  - Added automated 255-target holo-invariance verification (`results/holo_invariance_audit_v3_6.json`: `1,020/1,020` target $\times$ mode checks passed, `max_center_diff = 0.0 Å`) and fixed production `EvoPocketRanker._build_pocket_feature_context` `log1p` feature-scaling parity (`src/evochaperone/structures/pocket_ranker.py`).
  - Unified `GrASP_Apo`, `PeSTo_Apo`, and `DiffDock_NIM_Blind` back onto the exact native APO oligomer frame (resolving prior mean-across-chains Kabsch misalignment on symmetric homo-oligomers).
  - Populated `pdb_id`, `chain`, `apo_pdb_id`, `apo_chains`, `holo_pdb_id`, and `holo_chains` for all `95/95` external rows in `results/pocket_split_manifest_v3_6.csv` (`0` blank) and documented the `29/627` `FAM30` clusters spanning `>1` official CryptoBench ESM-2 training fold (`results/esm2_fold_family_audit_v3_6.json`).
- **Dated Internal-Protocol External 2026 Panel Audit (`N = 45`):**
  - Re-designated `Blind2024_2026_ApoHolo` as a dated internal-protocol retrospective external 2026 evaluation (`results/pocket_eval_protocol_v3_6.md` Section 4 addendum), documenting the `5.5 Å` dev-fold centroid deviation, `45/45` pair-level eligibility (`results/blind_2024_2026_eligibility_audit_v3_6.csv`), and post-hoc sensitivity slices (`N = 43, 41, 40, 20`).
  - Added `P2Rank_AFDB` (`41/45` covered: `85.4%` Top-3) and prior `EvoPocketRanker_v3_5_Base` (`68.9%` Top-3 vs v3.6.1 `82.2%`, `6/0`, `p = 0.0313`), fixed `P2Rank_Apo` residue scoring to read P2Rank's native `_residues.csv` (`45/45` coverage, `0.9084` vs `Evo` `0.9328`, exact Wilcoxon `p = 0.0117`, Holm-6 `p = 0.0468`), and preserved full floating-point precision for all p-values with Holm–Bonferroni multiplicity adjustments.
- **Clinical Provenance, CFTR Coverage Flow & Separate Raw/Post-Rule TRI Statistics:**
  - Documented *GLA* numeric provenance breakdown (`1,261` API binary calls; `556` Benjamin 2017/API of which `284` have verified numeric fold and absolute increase) and exact *CFTR* DMS `100 -> 96` inner-join exclusion reasons (`results/cftr_dms_coverage_flow_v3_6.csv`, `4` positive variants dropped by legacy 563-variant table join despite full AFDB v6/cryo-EM coverage; `19/96` discordant with mixed FDA/ClinVar labels).
  - Fixed `tri_v3_6_revision_comparison.json` variant-count fields (`100` source / `96` analyzed), saved separate CFTR DMS GLA-transfer and pos-5CV prediction CSVs, added separate position-clustered bootstrap 95% CIs and DeLong p-values for raw vs post-rule scores, added `--no-post-rules` / `apply_post_rules=False` with calibration disclaimer in `src/evochaperone/tri.py` & `cli.py`, and replaced cross-gene "equivalence" wording with "superiority not demonstrated".
- **Exploratory 1D PMF Framing & Canonical Archive Links:**
  - Reconciled 1D PMF sampling totals (`176.50 ns` total = `131.40 ns` production + `43.80 ns` equilibration + `1.30 ns` SMD), displayed exact four-decimal $O_{\text{sub}}$ (`0.0498`), and reframed 1D PMFs as exploratory limited-convergence analyses (`0/5` passing all four gates).
  - Replaced placeholder repository and archive identifiers with `https://github.com/izzethanoztop/EvoChaperone` and reserved Zenodo DOI `10.5281/zenodo.25340749`.

## [3.6.0] - 2026-12-17 (Scientific Hardening, Blind 2024–2026 Validation & Full 3×50 ns Biophysics Release)

- **Fail-Closed Clinical Provenance Audit & Within-Gene `TRI v3.6` (Track A & Track D):**
  - Classified all `2,841` curated clinical alleles under a fail-closed provenance audit (`scripts/audit_clinical_evidence_v3_6.py`, `0` unverified), separating 100% direct single-allele cohorts (*GLA* `N = 1,817`, external *CFTR* corrector DMS `N = 96`) from proxy-negative and phenotype-inferred cohorts (`N = 2,813` five-gene sensitivity excluding 13 *GBA1* mechanistic controls and ambiguous *PAH* R68S).
  - Enforced strict inner-LOGO regularization, true in-fold gene-balanced Platt calibration, and unified `AM_CLIP_EPS = 0.01` train–inference parity (`data/models/tri_v3_6_params.json`, `src/evochaperone/tri.py`, `evochaperone score-tri --auto-repack`). Scoped `TRI v3.6` transparently as an auxiliary within-gene soluble-enzyme triage and mechanistic veto module (direct *GLA* `AM > 0.90` post-rule AUROC `0.738` vs `0.662`; `12/13` excluded *GBA1* controls vetoed; cross-gene equivalence to `1 - AM` `0.743 vs 0.744`, CI `[-0.005, +0.002]`).
  - Expanded live NVIDIA BioNeMo NIM `ProteinMPNN` to `2,841/2,841` curated variants and `Evo 2 40B` to `1,129` clinical SNVs, with a three-way proteome atlas missingness sensitivity audit (`0.00000` shift, `100.0%` tier agreement).
- **Outward-Normal ESM-2 `EvoPocketRanker`, BLASTP Overlap Audit & Pre-Registered Blind 2024–2026 Panel (Track B & Track C):**
  - Implemented `+3.2 Å` outward-normal ESM-2 cavity projection (`project_esm_hotspot_outward`), cavity-centroid labeling (`<= 5.5 Å`), strictly non-negative Top-3-weighted pairwise training on `CryptoBench train-0..3` (`N = 744`), and a streamlined 3-parameter physical Class II/III gate (`data/models/evopocket_ranker_v3_6.json`, `< 1e-6` CLI parity in `tests/test_v36_parity.py`).
  - Audited all `1,006` prior structures via NCBI `blastp 2.17.0+` (`results/pocket_overlap_v3_6.csv`) and executed live untruncated `PeSTo_Apo` and officially atom-clustered `GrASP_Apo` across all `300/300` unbound targets (`255` prior + `45` pre-registered unseen `<30%` 2024–2026 families, max identity `28.96%`).
  - `EvoPocketRanker_Offline` significantly beats `P2Rank_Apo` on `CryptoBench_Test` (`47.5% vs 41.9%` Top-3 `<= 4 Å`, Holm `p = 0.0117`; `48.6% vs 42.4%` on `144` `<30%` BLASTP targets) and achieves `82.2%` Top-3 `<= 4 Å` with zero losses on the Blind 2024–2026 panel (vs `GrASP` `64.4%`, `p = 0.00781`; `PeSTo` `31.1%`, `p < 1e-6`; `P2Rank_Apo` `71.1%`, `p = 0.0625`; AUROC `0.910`), while matching `P2Rank_Apo` on overlap-cleaned external Top-3 (`40.6%`, `53` train-disjoint UniProts) with higher AUROC (`0.806 vs 0.771`, `p = 0.0094`).
- **Statistically Certified 3-Engine Virtual Screening & Complete `3 × 50 ns` Explicit-Solvent MD Suite:**
  - Certified `Vina + DiffDock + Vinardo_LE` (`AUROC = 0.758 [0.686, 0.821]`, `BEDROC20 = 0.537`, `EF1% = 3.97`) with 2,000-resample stratified bootstrap CIs and paired DeLong tests (`p = 0.00105` vs Vina, `p = 0.0470` vs Vinardo).
  - Completed `3 × 50 ns` explicit-solvent production for `TP53_Y220C_Zn_Gen_TP53_2_MolMIM` (`RMSD = 2.79 ± 0.32 Å`, `100%` occupancy across 3/3 replicates, $\Delta G_{\text{GBSA+IE},\varepsilon=4} = -27.82 \pm 3.87\text{ kcal mol}^{-1}$, `N_eff = 72.1`), bringing the full MD archive to `1,319.7 ns` across all 7 showcase arms plus the 5-arm unified 1D cylindrical-funnel PMF suite (`172 ns`).

## [3.5.0] - 2026-12-17 (Zero-Touch Out-of-Sample & Extended Biophysics Release)

- **Zero-Circularity Clinical Amenability (`TRI v3.5`) & Sensitivity Audits:**
  - Removed pure synthetic UniProt *GBA1* controls from 5-gene nested-LOGO training/testing (`N = 2,815`) and reported them separately in `results/tri_v3_5_mechanistic_controls.csv`.
  - Disclosed unassayed severe proxy negatives in *CFTR* (96) and *GAA* (99) and added formal sensitivity cohorts.
- **Zero-Touch Out-of-Sample `EvoPocketRanker`, Live `GrASP` & Class II Gate Ablation:**
  - Extracted features across official `CryptoBench train-0..3` (`N = 744`), fit the 10-feature offline logistic pocket ranker exclusively on `train-0..3`, executed live `tiwarylab/GrASP` across 255 unbound apo targets alongside `PeSTo_Apo`, and added the Class II Biological Interface Gate ON vs OFF ablation table.
- **Orthogonal 3-Engine Virtual Screening (`Vinardo v1.2.5`):**
  - Added physics-tuned `Vinardo` + `Vinardo_LE` rescoring across 339 matched 5-target screening poses (`AUROC = 0.758`, `AUPRC = 0.419`, `EF1% = 3.97`, `BEDROC20 = 0.537`).
- **Executed GPU Extended Biophysics Suite:**
  - Completed all 5 *TTR* V30M ABCD arms on the identical unified 1D axial cylindrical-funnel CV (`r_cyl <= 4.0 Å`, `z -> 23.5–25.1 Å`, `146` windows, `176.50 ns` total) and 6 core showcase MD arms at `n = 3 × 50 ns` with dense `20–50 ns` 2D Boltzmann FELs.

## [3.4.0] - 2026-12-13 (Parity, GBDT Baselines & Live PeSTo Release)

- Rewrote production `EvoPocketRanker` to execute the trained 10-feature offline / 14-feature optional NIM logistic ranker (`--ranker geometric` isolated for fast mode).
- Fixed constant-1.0 `s_wcn_open` scaling in `TRI`, added LightGBM/XGBoost and Platt-calibrated AlphaMissense ECE baselines, executed live `PeSTo_Apo` on 255 targets, and completed all 17/17 blind apo ESMFold Class III predictions.

## [3.3.1] - 2026-12-13 (Integrity Audit & CLI TRI Scorer)

- Strictly separated Ligand-Free Blind Methods from Ligand-Informed Native-CCD Docking Fusion (`DiffDock_NIM_Blind`, `EvoPocketRanker_NIM`), corrected `G6PD+NADP` to successful cytosolic multi-state rescue, added `evochaperone score-tri`, and aligned neutral-parent QED/SA metrics.

## [3.3.0] - 2026-12-13 (Physical Class II Gate & Deduplicated Class III Calibration)

- Added zero-leakage physical Class II Biological Interface Gate (`BSA >= 400 Å²`), SHA-256 fp16 ESM-2 embedding cache, parallel `medchem-qc --workers 4` (`26,604 mol/min`), deduplicated 6-protein / 17-unique-mutation Class III X-ray calibration (`0/6` steric FP), and verified `3TCT` crystal cylindrical + C–Cl $\sigma$-hole PMFs.

## [3.2.0] - 2026-12-10 (Parallel BioNeMo NIM & Learned Pocket Ranker)

- Added 10-key parallel NVIDIA BioNeMo NIM dispatch (`allow_hosted=False` privacy default), 4-fold `ESM-2 (650M)` cryptic-site head (`data/models/evopocket_esm2_head_v3_3.npz`), 5-gene clinical cohort (`N = 2,841`), 5-target active/decoy calibration, and vectorized `cKDTree` Shrake–Rupley BSA cache.

## [3.1.0] - 2026-12-10 (Validation Gates & Offline Reproducibility)

- Added miniprotein validation gate (`results/miniprotein_gate_v3_1.json`), symmetry-aware ligand RMSD, fixed `pymbar.FES.get_fes()` scaling, and bundled offline reproduction datasets (`make reproduce-paper`).

## [3.0.0] - 2026-12-08 (BioNeMo NIM & Multi-State Benchmark Upgrade)

- Added BioNeMo NIM client (`allow_hosted=False` default), clinical LOGO validation, and multi-state RRF benchmarks.

## [2.0.0] - 2026-12-07 (Zero-Bias Proteome & Physics Verification Release)

- Zero-dropout `cKDTree` proteome geometry audit (`17,473` variants), full-family bounded Pagel CTMC (`3,466` pairs), uncensored de-globalized Tsuboyama epistasis (`11,705` doubles), `750`-mutant OpenMM Class III scan, and vinyl-halide MedChem QC.

## [1.1.0] - 2026-12-05

- Added `--pdb-id`, `--uniprot`, standalone HTML report (`reporting.py`), `batch-analyze`, per-residue MD footprints, and non-NSAID decoy controls.

## [1.0.0] - 2026-12-04

- Public `EvoChaperone v1.0.0`: GBn2 MM-GBSA across explicit-solvent MD trajectories, decoy controls, and `evochaperone medchem-qc`.

## [0.1.0] - 2026-03-01

- Initial cross-platform CLI, Streamlit 5-tab interactive explorer, and `TTR` homotetramer / `TP53` Y220C explicit-solvent MD benchmarks.
