# Pre-Registered Independent Blind Apo–Holo Pocket Evaluation Protocol (EvoChaperone v3.6.0)

- **Protocol Timestamp (UTC):** `2026-12-17T15:32:00Z`
- **Repository Baseline Commit:** `edd84ff8ab0befcb2c968f2797f7aa61ea89d736` (`v3.5.0` -> `v3.6.0` working tree)
- **Status:** LOCKED BEFORE blind panel assembly, model selection, or any single inference on blind targets.
- **Scope Rule:** Previously inspected panels (`CryptoBench_Test` $N=160$, `ASBench+Chaperones` $N=95/67$ UP, and its subset `Curated_Chaperones` $N=38/22$ UP) are explicitly treated as retrospective / development-exposed benchmarks and are NOT labeled prospective blind tests.

## 1. Blind Panel Eligibility & Exclusion Criteria (`Blind2024_2026_ApoHolo`)

1. **Temporal Novelty:** Holo and/or apo crystal/cryo-EM structures released in RCSB PDB between `2024-01-01` and `2026-12-17`, experimental resolution $\le 2.5\,\text{\AA}$ (X-ray or cryo-EM).
2. **Paired Apo–Holo Requirement:** Each target must map to a canonical UniProt accession possessing:
   - One **holo complex** containing a genuine drug-like non-polymer organic ligand (`MW 180–650 Da`, $\ge 12$ heavy atoms, $\ge 5$ carbon atoms; strictly excluding crystallographic buffers, ions, cryoprotectants, detergents, glycans, covalent fragments, and ubiquitous cofactors: `HOH, SO4, PO4, GOL, EDO, PEG, PGE, DMS, MES, TRS, CIT, ACT, NAG, MAN, BMA, FUC, ATP, ADP, AMP, GTP, GDP, GMP, NAD, NAI, NAP, NDP, FAD, FMN, HEM, HEC, SAM, SAH, COA, ACO, PLP, TPP, MG, ZN, CA, FE, MN, CU, NA, K, CL, BR, IOD`).
   - One **unbound apo structure** of the same UniProt ($\ge 80\%$ alignment overlap to the holo chain, Kabsch $\text{C}\alpha$ alignment RMSD $< 4.0\,\text{\AA}$ on the binding chain, zero non-solvent/non-ion heavy atoms within $6.0\,\text{\AA}$ of the superimposed holo ligand).
3. **Strict Zero-Homology Exclusion (`< 30%` Sequence Identity):** Every candidate target is searched via **NCBI `blastp 2.17.0+`** (`-evalue 1e-3`) against the union of ALL `751` CryptoBench `train-0..3` proteins, ALL `160` CryptoBench `Test` proteins, and ALL `67` `ASBench+Chaperones` UniProt sequences. Any candidate with $\ge 30\%$ sequence identity over $\ge 50\%$ alignment coverage (or $\ge 50$ aligned residues) to ANY prior protein is **strictly excluded**.
4. **Zero Family Pseudoreplication:** Remaining candidates are clustered all-vs-all at $\ge 30\%$ BLASTP identity ($\ge 50\%$ coverage), and **strictly one representative target per 30% protein family** is retained.
5. **Sample Size Rationale:** Target size is **$N = 40$–$50$ independent protein families** (1 complex = 1 UniProt = 1 sequence family). At $N = 45$ independent pairs, exact two-sided McNemar testing provides interpretable paired discordant-pair power while capping 95% bootstrap confidence-interval half-widths near $\pm 12$–$14\text{ pp}$ without target or family inflation.

## 2. Locked Metrics, Comparators, and Statistical Analysis

- **Primary Metric:** Per-protein **Top-3 DCA $\le 4.0\,\text{\AA}$** (fraction of independent protein families where at least one of the top-3 predicted pocket centers lies within $4.0\,\text{\AA}$ of any heavy atom of the superimposed holo ligand).
- **Secondary Metrics:** Top-3 DCA $\le 5.0\,\text{\AA}$, Top-1 DCA $\le 4.0\,\text{\AA}$, per-protein residue **AUROC** and **AUPRC** (ligand-contacting residues within $4.0\,\text{\AA}$ vs remaining protein residues).
- **Primary Comparator:** **`P2Rank_Apo`** (`P2Rank 2.5.1` on the exact same unbound apo biological assembly).
- **Additional Ligand-Free Comparators (Identical Apo Input & Equal Top-3 Budget):**
  - `GrASP_Apo` (full untruncated length, official `site_metrics.py` atom clustering)
  - `PeSTo_Apo` (full untruncated length, ligand channel 3)
  - `pyKVFinder_Apo`
  - `P2Rank_AFDB` (static AlphaFold DB monomer where available)
  - `EvoPocketRanker_v3.6_Base` (current v3.6 model prior to Track B dev-fold ablation)
  - `EvoPocketRanker_v3.6_Selected` (single model frozen after strictly family-grouped `train-0..3` dev-fold selection)
- **Statistical Inference:**
  - Binary localization (`Top-3 <= 4 Å` primary; `Top-3 <= 5 Å` and `Top-1 <= 4 Å` secondary): exact two-sided McNemar test on paired discordant targets, paired effect size ($\Delta\text{pp}$) with 20,000-resample paired bootstrap 95% CI, and Holm–Bonferroni multiplicity adjustment across secondary endpoints/comparators.
  - Continuous residue ranking (`AUROC`, `AUPRC`): paired two-sided Wilcoxon signed-rank test + 20,000-resample paired bootstrap 95% CI on per-protein differences.

## 3. Model-Selection Freeze & Anti-Leakage Governance

- All algorithmic development (error decomposition, multi-source spatial fusion / NMS deduplication, group-wise Top-3 ranking loss / residual reranking, ESM-2 weighting, and physical gate verification) MUST occur **exclusively inside protein-family-grouped cross-validation on `CryptoBench train-0..3` ($N = 744$)**.
- The single winning model configuration is selected solely by `train-0..3` family-grouped CV **Top-3 DCA $\le 4.0\,\text{\AA}$** (with residue AUROC as tie-breaker), written and SHA-256 frozen in `data/models/evopocket_ranker_v3_6.json`.
- The frozen model and code are then executed **EXACTLY ONCE** on `Blind2024_2026_ApoHolo`. No post-hoc tuning, threshold adjustment, or target dropping is allowed after inspecting blind-panel results; null or negative outcomes are reported verbatim.

---

## 4. Pre-Submission Audit Addendum (`v3.6.1`, 2026-12-17)

1. **Timestamp & Designation Transparency:** Although local file creation timestamps indicate this protocol file preceded execution on the 45-target panel, the protocol first entered Git version control in the same commit (`9458095`) as the benchmark outputs without an independent external pre-evaluation registry timestamp or cryptographic pre-commitment hash. Accordingly, all manuscript and archival descriptions designate `Blind2024_2026_ApoHolo` as a **dated internal-protocol retrospective external 2026 evaluation** rather than a pre-registered prospective validation study.
2. **Dev-Fold Metric Deviation:** Section 3 specified `Top-3 DCA <= 4.0 A` to ligand atoms for dev-fold model selection; however, the precomputed `CryptoBench train-0..3` cache (`cb_train_features_v3_6.pkl`, `N = 744`) stores binding-site lining-residue heavy atoms (`gt_atoms`) rather than ligand coordinates. Consequently, `scripts/dev_pocket_experiments_v3_6.py` selected the frozen configuration (`Exp3`: `+3.2 A` outward-normal ESM-2 projection + Top-3-weighted cavity-centroid pairwise ranker) using distance `<= 5.5 A` to the binding-site residue-atom centroid (`mean(gt_atoms)`), which closely tracks ligand-atom DCA difficulty (`P2Rank_Apo` `41.53%` on dev vs `41.88%` on `CryptoBench_Test`).
3. **Uniform Pair-Level Eligibility Audit & Post-Hoc Sensitivity:** In `v3.6.0`, `build_blind_2024_2026_panel.py` omitted two crystallographic buffers (`9PL7` `BTB` [BIS-TRIS] and `40VE` `MPO` [MOPS]) from its ligand exclusion list and excluded `EXCLUDED_CCDS` cofactors/glycans from its `6.0 A` apo-occupancy distance filter (admitting two apo structures occupied at the binding site by cofactors absent in holo — `36YY` `ATP` at `0.54 A` and `6RHF` `FMN` at `0.11 A` — plus one glycan-occupied apo pocket `6TID` `FUC` at `0.02 A`, where `P2Rank_Apo` emitted 0 pockets, and 13 apo structures containing a co-bound cofactor also present in holo). All 45 holo entries have 2026 release dates. Per Section 3, primary inference remains locked on the full `N = 45` panel (`results/blind_2024_2026_eligibility_audit_v3_6.csv`), with post-hoc sensitivity slices (`N = 43`, `N = 41`, `N = 40`, `strict_clean`) reported transparently without altering primary target selection.
4. **Protocol-Complete Comparator & Multiplicity Audit:** `v3.6.1` (`scripts/audit_blind_2024_2026_v3_6.py`) completes the remaining Section 2 comparators (`P2Rank_AFDB` where AFDB models exist, `EvoPocketRanker_v3_5_Base`), preserves full floating-point p-value precision without 5–6 decimal rounding, and records Holm–Bonferroni multiplicity-adjusted p-values across secondary endpoints and comparators.
