# EvoChaperone v3.6.2 — Scientific Revision & Pre-Submission Audit Summary

**Version:** `v3.6.2` (Base history: `v3.5.0` -> `v3.6.0` `9458095` -> `v3.6.1` `a443024` -> `v3.6.2`)  
**Author:** İzzethan Öztop (`izzethanoztop@gmail.com`, ORCID: `0000-0002-3735-2910`)  
**Affiliation:** Department of Molecular Biology and Genetics, Graduate School of Natural and Applied Sciences, Karadeniz Technical University, 61080 Trabzon, Türkiye  
**Repository / Archival DOI (packaged for release):** `https://github.com/izzethanoztop/EvoChaperone` | `10.5281/zenodo.25340749`

> **Core Principle:** Software correctness and scientific superiority are kept strictly separate. All neutral or negative results, limited-convergence diagnostics, and post-hoc eligibility audits are reported transparently with exact paired statistical tests and confidence intervals.

---

## Executive Summary of v3.6.0 -> v3.6.2 Scientific Corrections

| Audit Area | Root Issue Identified | v3.6.2 Resolution & Verification | Verified Outcome |
|---|---|---|---|
| **1. Strict Input-Only Unbound Inference (`255` legacy targets)** | v3.6.0 read holo protein coordinates (`holo_ca_wcn_cache.pkl`); v3.6.1 still passed holo-derived residue index lists (`all_upos`) on `78/95` external and `3/160` CryptoBench targets. | Both holo coordinates and `all_upos` completely eliminated; `input_upos` derived solely from unbound input PDBs; banned via `FORBIDDEN_PRED_KEYS`; end-to-end holo-invariance audit upgraded. | **`255/255` exact input-residue matches**; **`0.00000 Å`** max shift and **`0.0`** score/probability change across **`1,020`** checks (`results/holo_invariance_audit_v3_6.json`). |
| **2. Input-Type Stratification (`35/33/27`) on External 95 Complexes** | External 95 complexes mixed experimental single-chain apo (`35`), experimental multi-chain apo (`33`), and AlphaFold monomer fallbacks (`27`). | Stratified explicitly in `results/benchmark_sota_v3_6_input_stratified.csv`, Table 4A, Table S9, and Main Fig. 3b. | **Multi-chain apo (`n=33`):** AFDB monomer collapses to **`2/33` (`6.1%`)** vs **`16/33` (`48.5%`)** Evo (`p=0.00052`) & **`15/33` (`45.5%`)** P2Rank Apo (`p=0.00098`). Single-chain (`n=35`): `16/35` vs `17/35` vs `14/35`. AFDB fallback (`n=27`): `3/27` vs `4/27` vs `4/27`. |
| **3. External 2026 Panel (`N=45`) & Table 3B Post-Hoc Audit** | v3.6.1 Table 3B had 3 manual transcription errors (`n=41, 40, 20`) vs `blind_2024_2026_benchmark_v3_6.json`. | All 4 post-hoc rows corrected verbatim and locked under programmatic audit in `scripts/number_audit_v3_6.py`. | Primary `N=45`: `82.2% vs 71.1%` (`5/0`, `p=0.0625`), native AUROC `0.933 vs 0.908` (`p=0.0117`, Holm-6 `0.0468`). Corrected Table 3B: `n=43` (`p=0.0044`), `n=41` (`p=0.0034`), `n=40` (`0.937/0.914`, `p=0.0057`), `n=20` (`0.935/0.903`, `p=0.1769`). |
| **4. Multiplicity, Matched ESM-2 & Coverage Audits** | Need Holm-2 `4 Å/5 Å` CryptoBench p-values, matched `156`-target ESM-2 comparison, and unmodeled GT residue tracking (`44` on `11/95`; `1` on `1vsn`). | Added directly to `benchmark_sota_v3_6.py`, `audit_pocket_overlap_stats_v3_6.py`, Table 2, and Table S9. | CryptoBench `5 Å`: raw `p=0.0225`, Holm-2 **`p=0.0449`** (`144` UP Holm-2 `0.0771` n.s.); matched `156` Evo vs ESM-2 (`0.819 vs 0.826`, `p=0.290`); `53`-UP AUROC **`0.815 vs 0.789` (`p=0.0127`; common `0.810 vs 0.784, p=0.0151`)**. |
| **5. Clinical Evidence Audit & Auxiliary `TRI v3.6` UI** | Direct single-allele cohorts (`GLA` `1,817`; `CFTR` DMS `96`) separated from mixed-evidence 5-gene LOGO (`2,813`); membrane-channel post-rule drop (`0.737 -> 0.604`) needed visible UI control. | Added visible `apply_post_rules` toggle & side-by-side raw vs post-rule output with `CFTR` warning in `app/streamlit_app.py`; documented `1,261` API-only vs `284` quantitative `GLA` and `100->96` `CFTR` DMS flow. | Cross-gene 5G macro `0.743 vs 0.744` (`p=0.470`) — no superiority claimed; scoped strictly to auxiliary within-gene enzyme triage and mechanistic veto (`12/13` `GBA1` controls vetoed). |
| **6. Biophysics & Exploratory 1D Funnel PMFs** | All five 1D funnel PMF arms (`176.50 ns` total / `131.40 ns` production) have `all_four_gates_passed = False` (`O_sub < 0.05`, max `0.0498`; `4/5` drift `> 1.2`). | Clearly framed as exploratory kinetic-exit analyses with limited convergence; removed any `"MD validates"` or ambiguous `"0/5 gates"` phrasing. | `3×50 ns` explicit-solvent MD tracks pose stability across all 7 showcase arms (`47` runs, `1,319.7 ns`); PMFs strictly designated exploratory. |

---

## Reproducibility & Verification Commands

```bash
# Offline unit, parity, and holo-invariance tests (no GPU / no external APIs)
EVOCHAP_ROOT="" pytest tests -q

# Full figure & table reproduction (requires full Zenodo archival dataset)
python scripts/reproduce_all_figures_and_tables.py
```
