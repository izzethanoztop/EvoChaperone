# EvoChaperone v3.6.2 — Evaluating Unbound Protein Structures & Evolutionary Priors for Drug-Binding Pocket Discovery

**EvoChaperone** is an MIT-licensed cheminformatics and computational biophysics toolkit, parallel CLI, self-contained 3D HTML report generator, interactive Streamlit atlas explorer, and structural proteomics resource unifying 20,722 ClinVar pathogenic missense variants across 1,710 human Mendelian disease genes.

- **Author:** İzzethan Öztop (`izzethanoztop@gmail.com`, ORCID: `0000-0002-3735-2910`)
- **Affiliation:** Department of Molecular Biology and Genetics, Graduate School of Natural and Applied Sciences, Karadeniz Technical University, 61080 Trabzon, Türkiye
- **Repository:** `https://github.com/izzethanoztop/EvoChaperone`
- **Zenodo FAIR Archive (Reserved DOI):** `10.5281/zenodo.25340749` (`https://doi.org/10.5281/zenodo.25340749`)

## Key Scientific & Software Highlights (`v3.6.2`)

1. **Strictly Input-Only Unbound Multi-State Pocket Discovery (`EvoPocketRanker`) & Structural Regime Analysis:** Trained exclusively on official `CryptoBench train-0..3` (`N = 744`, unbound $\text{C}\alpha$ coordinates) with `+3.2 Å` outward-normal ESM-2 cavity projection, cavity-centroid labeling (`<= 5.5 Å`), strictly non-negative weights, and a 3-parameter physical Class II/III gate (`data/models/evopocket_ranker_v3_6.json`, verified end-to-end across `255/255` exact input-structure residue sets and `1,020` holo-invariance checks with `0.0 Å` shift in `results/holo_invariance_audit_v3_6.json` and `< 1e-6` CLI parity in `tests/test_v36_parity.py`):
   - *Retrospective Cryptic Panel (`CryptoBench_Test`, $N = 160$, input-only unbound $\text{C}\alpha$):* Ligand-free `EvoPocketRanker_Offline` reaches `45.0%` (`72/160`) Top-3 $\le 4\text{ \AA}$ vs `P2Rank_Apo` `41.9%` (`67/160`; `6/1` discordant, exact McNemar `p = 0.125`, non-significant at $\alpha = 0.05$) and oligomer-aligned `GrASP_Apo` `42.5%` (`68/160`, `p = 0.608`), while improving Top-3 $\le 5\text{ \AA}$ (`52.5%` vs `46.9%`, `11/2`, raw `p = 0.0225`, Holm-2 `p = 0.0449`) and per-protein residue AUROC (`0.8155` vs `0.7822`, Wilcoxon `p = 4.04e-9`; `144` strictly `<30%` train-disjoint targets `0.8102` vs `0.7787`, `p = 1.49e-7`). Across the `156` matched targets with ESM-2 features, `EvoPocketRanker_Offline` (`0.8190`) matches standalone `ESM2_pLM_NN` (`0.8262`, `p = 0.290`) while adding 3D pocket localization.
   - *External Chaperone & Allosteric Panel (`ASBench+Chaperones`, $N = 95$ / `67` UniProts) Stratified by Actual Input Type (`results/benchmark_sota_v3_6_input_stratified.csv`):* Separating the 95 complexes by actual structural input reveals the primary biological regime boundary: on **experimental multi-chain unbound PDBs (`n = 33`)**, static AFDB monomers collapse to **`2/33` (`6.1%`)** Top-3 $\le 4\text{ \AA}$, whereas multi-chain unbound inputs recover **`16/33` (`48.5%`, `Evo`, McNemar `p = 0.00052` vs AFDB; AUROC `0.846` vs `P2Rank_Apo` `0.824`, `p = 0.0244`)** and **`15/33` (`45.5%`, `P2Rank_Apo`)**. On **experimental single-chain unbound PDBs (`n = 35`)**, `Evo` (`16/35 = 45.7%`), `P2Rank_Apo` (`17/35 = 48.6%`), and `P2Rank_AFDB` (`14/35 = 40.0%`) perform comparably; on the **27 targets lacking an experimental apo PDB (AlphaFold monomer fallback)**, all ligand-free methods struggle (`3/27 = 11.1%` vs `4/27 = 14.8%`). On the `53` train-disjoint UniProts (input-only residue evaluation), `Evo` lifts equal-UniProt AUROC over `P2Rank_Apo` (`0.8147` vs `0.7894`, `p = 0.0127`; common-intersection sensitivity `0.8098` vs `0.7844`, `p = 0.0151`), while Top-3 $\le 4\text{ \AA}$ is `36.8%` vs `40.6%` (`p = 0.317`).
   - *Dated Internal-Protocol External 2026 Panel ($N = 45$ unseen `<30%` protein families, max identity `28.96%`):* Frozen `EvoPocketRanker_Offline` reaches `82.2%` (`37/45`) Top-3 $\le 4\text{ \AA}$ vs `P2Rank_Apo` `71.1%` (`32/45`, `5/0` discordant, `8` shared misses, exact McNemar `p = 0.0625`, superiority not proved at $\alpha = 0.05$), while improving secondary Top-1 (`62.2%` vs `44.4%`, `8/0`, Holm `p = 0.0313`), Top-3 vs `GrASP_Apo` (`64.4%`, `8/0`, Holm `p = 0.0234`), `PeSTo_Apo` (`31.1%`, `23/0`, Holm `p = 1.19e-6`), `pyKVFinder_Apo` (`55.6%`, `12/0`, Holm `p = 1.95e-3`), and prior `EvoPocketRanker_v3.5_Base` (`68.9%`, `6/0`, raw `p = 0.0313`), and lifting native-residue AUROC across all `45/45` targets (`0.9328` vs `P2Rank_Apo` `0.9084`, Wilcoxon `p = 0.0117`, Holm-6 `p = 0.0468`; AUPRC `0.4829` vs `0.4343`). On `41/45` targets with AFDB models, `P2Rank_AFDB` achieves `85.4%` (`35/41`) Top-3 vs `Evo` `82.9%` (`34/41`, `p = 1.0`), contrasting sharply with AFDB collapse on multi-chain complexes. Full pair-level eligibility (`results/blind_2024_2026_eligibility_audit_v3_6.csv`) and post-hoc sensitivity slices (`N = 43, 41, 40, 20`) are archived alongside the primary `N = 45` result.
2. **Evidence-Audited Auxiliary Within-Gene Clinical Triage (`TRI v3.6`) + `ProteinMPNN` (`2,841`) & `Evo 2 40B` (`1,129`):** Fail-closed provenance auditing across all 2,841 curated variants separates primary direct single-allele cohorts (*GLA* `N = 1,817`: `1,261` Galafold API binary calls + `556` Benjamin 2017/API of which `284` have verified numeric fold and absolute increase; external *CFTR* VX-661+VX-445 surface-expression DMS `N = 100` source / `96` analyzed, `19` discordant with mixed FDA/ClinVar labels) from mixed-evidence cohorts (`N = 2,813` five-gene sensitivity excluding 13 *GBA1* mechanistic controls and ambiguous *PAH* R68S). Cross-gene raw `TRI` does not demonstrate superiority over `1 - AM` (`0.743` vs `0.744`, 95% position-bootstrap CI `[-0.0046, +0.0017]`) and is positioned transparently as an auxiliary within-gene soluble-enzyme triage and mechanistic veto module (`12/13` *GBA1* controls vetoed; `--no-post-rules` in CLI and an explicit checkbox in the Streamlit UI disable soluble-enzyme rules for transmembrane channels such as *CFTR*, where post-rules degrade AUROC from `0.737` to `0.604`). Raw Platt probability (`tri_raw_prob`) is separated from heuristic post-rule triage scores (`tri_score`, which increase *GLA* `AM > 0.90` ECE from `0.042` to `0.217`).
3. **Class II Interface Quarantine & Complete 17/17 Class III Cavity Calibration:** Unrestrained `22 Å` OpenMM repacking achieves `r = 0.835`, `MAE = 14.4 Å³`, and **`0/6` steric-control false positives** across 17 unique WT/mutant X-ray pairs in 6 proteins vs rigid C$\beta$ truncation (`3/6` FP, `MAE = 30.2 Å³`) and complete 17/17 blind apo ESMFold (`2/6` FP), discovering 424 cavity openers across 750 buried variants (`80.7%` missed by static AFDB `P2Rank`).
4. **Statistically Certified 3-Engine Virtual Screening & Reactive-Ring MedChem QC:** Parallel `evochaperone medchem-qc --workers 4` screens **`26,604 molecules/min`** against PAINS/BRENK/NIH + cyclopentadienone/fulvene/vinyl-dihalide SMARTS rules. Orthogonal 3-engine consensus (`Vina + DiffDock + Vinardo_LE`) reaches pooled **`AUROC = 0.758 [95% CI: 0.686, 0.821]`**, **`BEDROC20 = 0.537 [0.381, 0.689]`**, **`EF1% = 3.96`** (`3.965`; paired DeLong `p = 0.00105` vs Vina `0.620`, `p = 0.0470` vs Vinardo `0.685`).
5. **Explicit-Solvent $3 \times 50\text{ ns}$ MD & Exploratory 1D Cylindrical-Funnel PMF Audits:** Triplicate $50\text{ ns}$ pH 7.4 explicit-solvent OpenMM trajectories across all seven *TP53* Y220C $+\text{Zn}^{2+}$ and *TTR* V30M ABCD showcase arms (including clean generative `Gen_TP53_2_MolMIM`, `100%` occupancy, RMSD `2.79 ± 0.32 Å`; `1,319.7 ns` unbiased MD total) track ligand retention versus matched decoys and expose docking-passing metastable slips (`NIM_MolMIM_CF3Pyr_159`). Complementary 5-arm unified 1D axial cylindrical-funnel PMFs (`146` windows, `176.50 ns` total = `131.40 ns` production + `43.80 ns` equilibration + `1.30 ns` SMD) are reported strictly as **exploratory analyses with limited convergence** because **no PMF arm (`0/5`) passed all four convergence tests** (all five have subsampled overlap $O_{\text{sub}} < 0.05$, max `0.0498`, and `4/5` exceed the `1.2 kcal/mol` half-block drift gate).
6. **Production Software Engineering:** Unified `--out` file-vs-directory contract, `--auto-repack` and `--no-post-rules` in `score-tri`, `--download-esm2` flag, fast `--ranker geometric` (`1.29 s`) vs warm-cached `--ranker evopocket` (`3.53 s`), vectorized BSA cache (`0.25 ms`, `773x`), parallel `batch-analyze --workers 4`, and privacy-first NVIDIA BioNeMo NIM client (`allow_hosted=False` default, zero API-key logging).

## Installation & Quick Start

```bash
git clone https://github.com/izzethanoztop/EvoChaperone.git
cd EvoChaperone
pip install -e ".[app]"
```

### Raw Data, Trained Models & Benchmark Archive (Zenodo)

All complete raw/processed datasets, frozen model weights, 20,722-variant proteome atlas files, clinical and pocket benchmark outputs, explicit-solvent MD/PMF structures and replicate timeseries, and machine-readable archival tables (`TableS1`–`TableS18`) are deposited in the companion Zenodo FAIR archive (`10.5281/zenodo.25340749`, `https://doi.org/10.5281/zenodo.25340749`).

### CLI Examples

```bash
evochaperone --help
evochaperone --version
evochaperone query --gene TP53
evochaperone analyze-structure --pdb examples/TTR_1F41_dimer.pdb --ranker evopocket --report-html ttr_report.html
evochaperone analyze-structure --pdb examples/TTR_1F41_dimer.pdb --ranker geometric --out ttr_analysis.json
evochaperone scan-class3 --pdb examples/TP53_1TUP_wt.pdb --mutation Y220C --repack --out y220c.json
evochaperone score-tri --pdb examples/TP53_1TUP_wt.pdb --mutation Y220C --alphamissense 0.96 --ddg 3.2 --active-site 248,273,280 --auto-repack
evochaperone score-tri --pdb examples/TP53_1TUP_wt.pdb --mutation Y220C --alphamissense 0.96 --ddg 3.2 --no-post-rules
evochaperone medchem-qc --smiles "O=C(O)c1ccc2ccc(C(=O)NC3CC(F)(F)C3)cc2c1"
evochaperone medchem-qc --input library.smi --out qc.csv --workers 4
evochaperone batch-analyze --input examples/batch_demo.csv --out batch_out/ --workers 4
evochaperone benchmark-summary
evochaperone ui
```

Hosted NVIDIA BioNeMo NIM inference (`evochaperone nim-cofold`) requires explicit user opt-in (`--allow-hosted` or `NIMCODE_ALLOW_HOSTED=1`) and is strictly disabled by default (`allow_hosted=False`).

## Testing

```bash
EVOCHAP_ROOT="" pytest tests -q    # Portable CI & v3.6.2 parity suite (no external disk/GPU required)
pytest tests -m local_data -q      # Full local-drive validation suite
```

## License & Citation

MIT License — see [LICENSE](LICENSE), [CITATION.cff](CITATION.cff), [codemeta.json](codemeta.json), and [.zenodo.json](.zenodo.json).
