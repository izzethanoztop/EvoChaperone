# EvoChaperone

**Evaluating unbound protein structures and evolutionary priors for drug-binding pocket discovery**

[![Zenodo dataset DOI 10.5281/zenodo.25340749](https://zenodo.org/badge/DOI/10.5281/zenodo.25340749.svg)](https://doi.org/10.5281/zenodo.25340749)
[![Version 3.6.2](https://img.shields.io/badge/version-3.6.2-136F63)](CHANGELOG.md)
[![Python 3.10 or later](https://img.shields.io/badge/python-3.10%2B-326996)](pyproject.toml)
[![Software license MIT](https://img.shields.io/badge/code-MIT-485569)](LICENSE)

EvoChaperone ranks potential drug-binding pockets in unbound protein structures. Its Python package, command-line interface and Streamlit app connect structural analyses to an atlas of **20,722 ClinVar missense variants across 1,710 human genes**.

[Quick start](#quick-start) · [Benchmark results](#benchmark-results) · [Scientific audit](reports/v3_6_scientific_revision.md) · [Citation](#citation) · [Original v3.6.2 ZIP](https://github.com/izzethanoztop/EvoChaperone/raw/64c9f7b0322269d614c46d1a969aacf3a20b184d/EvoChaperone_v3.6.2_GitHub.zip)

**Research data on Zenodo** [10.5281/zenodo.25340749](https://doi.org/10.5281/zenodo.25340749)  
The published archive includes trained models, the variant atlas, benchmark tables, simulation outputs, supplementary tables S1–S18 and file checksums.

## Quick start

Use Python 3.10 or later in a fresh virtual environment. Install from a checkout so the CLI can locate the bundled atlas, models and examples.

```bash
git clone https://github.com/izzethanoztop/EvoChaperone.git
cd EvoChaperone
python -m pip install -e ".[app]"
evochaperone --version
evochaperone query --gene TP53
```

The query reads the bundled atlas and returns a gene summary for **TP53**. Run `evochaperone ui` to explore the atlas in a browser or `evochaperone --help` to list commands.

### Generate a structure report

This example uses the bundled transthyretin dimer and the geometric ranker. It runs without a separate Zenodo download.

```bash
evochaperone analyze-structure --pdb examples/TTR_1F41_dimer.pdb --ranker geometric --no-p2rank --out runs/ttr --report-html runs/ttr/report.html
```

Inspect `runs/ttr/analysis_report.json` or open `runs/ttr/report.html` in a browser. The interactive viewer loads 3Dmol.js from a CDN. For more examples, see the [Python walkthrough](examples/quickstart.py) and [example files](examples/).

## Benchmark results

A **Top-3 hit** means at least one of the three highest-ranked pocket centers lies within 4 Å of a heavy atom in the aligned reference ligand. The model ranks pockets from the unbound input. The bound structure supplies the evaluation reference.

| Evaluation panel | EvoPocketRanker Offline | P2Rank Apo | Paired *p* |
|:--|--:|--:|--:|
| [CryptoBench test set](results/benchmark_sota_v3_6_per_target.csv) | 72/160 (45.0%) | 67/160 (41.9%) | 0.125 |
| [ASBench and chaperones](results/benchmark_sota_v3_6_input_stratified.csv) | 35/95 (36.8%) | 36/95 (37.9%) | 1.000 |
| [2026 external panel](results/blind_2024_2026_per_target_v3_6.csv) | 37/45 (82.2%) | 32/45 (71.1%) | 0.0625 |

The first two panels are retrospective. The third follows the project's [dated evaluation protocol](results/pocket_eval_protocol_v3_6.md) and [eligibility audit](results/blind_2024_2026_eligibility_audit_v3_6.csv). None of the three paired comparisons reached significance at 0.05 by the two-sided exact McNemar test.

**Structure choice matters.** On the 33 multi-chain complexes with experimental unbound structures, EvoPocketRanker located 16 pockets and P2Rank located 15. P2Rank using AlphaFold DB monomers located 2. The [input-stratified analysis](results/benchmark_sota_v3_6_input_stratified.csv) also reports the 35 single-chain structures and 27 monomer fallbacks separately.

**Interpretation limits.** The [input audit](results/holo_invariance_audit_v3_6.json) reports exact input-residue matches for 255 targets and unchanged predictions in 1,020 checks. TRI scores support exploratory within-gene research only. None of the five free-energy profiles passed all four convergence checks. See the [scientific report](reports/v3_6_scientific_revision.md) for secondary metrics, variant evidence, screening results and simulation limitations.

## Repository guide

| Resource | Contents |
|:--|:--|
| [Python package](src/evochaperone/) · [Streamlit app](app/streamlit_app.py) | Library, CLI, reporting and interactive atlas |
| [Models](data/models/) · [Results](results/) | Frozen parameters, [gene index](results/evochaperone_genes_v5.csv), atlas and per-target outputs |
| [Examples](examples/) · [Tests](tests/) | Example structures, batch input, regression checks and software parity tests |
| [Analysis scripts](scripts/) · [Changelog](CHANGELOG.md) | Benchmark and audit scripts, version history and corrections |

The original [GitHub ZIP](EvoChaperone_v3.6.2_GitHub.zip) is preserved for reproducibility. The repository presents its files directly with updated documentation and citation metadata. The [Zenodo dataset](https://zenodo.org/records/25340749) is a separate download.

### Testing

```bash
python -m pip install -e ".[app,dev]"
python -m pytest tests -q
ruff check src app tests examples
```

The default suite excludes tests marked `local_data` and `live_nim`. Some checks require optional packages or additional research files. Hosted NVIDIA NIM inference requires explicit opt-in. See the [test configuration](pyproject.toml) and [CI workflow](.github/workflows/ci.yml).

## Citation

**Software** Öztop, İ. (2026). *EvoChaperone: Evaluating Unbound Protein Structures and Evolutionary Priors for Drug-Binding Pocket Discovery* (v3.6.2). [GitHub](https://github.com/izzethanoztop/EvoChaperone) · [CITATION.cff](CITATION.cff) · [CodeMeta](codemeta.json)

**Dataset** Öztop, İ. (2026). *EvoChaperone v3.6.2 Archival Dataset*. Zenodo. [https://doi.org/10.5281/zenodo.25340749](https://doi.org/10.5281/zenodo.25340749)

**Author** [İzzethan Öztop](https://orcid.org/0000-0002-3735-2910) · [Email](mailto:izzethanoztop@gmail.com)  
Department of Molecular Biology and Genetics, Graduate School of Natural and Applied Sciences, Karadeniz Technical University, 61080 Trabzon, Türkiye

The software is distributed under the [MIT License](LICENSE). The [Zenodo record](https://zenodo.org/records/25340749) lists CC BY 4.0 for the deposited dataset.
