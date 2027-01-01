# EvoChaperone examples

Run the examples from the repository root after following the [installation instructions](../README.md#quick-start). The bundled PDB structures support local analysis. Commands that fetch structures by identifier require a network connection.

- `TTR_1F41_dimer.pdb`: Transthyretin (`TTR`, PDB `1F41` chains A–B asymmetric dimer subunit) illustrating **Class II** biological-interface pockets (`BSA >= 400 Å²`).
- `TP53_1TUP_wt.pdb`: Wild-type p53 DNA-binding domain (`TP53`, PDB `1TUP` chain A).
- `TP53_37ZA_y220c.pdb`: Mutant p53 `Y220C` (`TP53`, PDB `37ZA` chain A) illustrating **Class III** mutant-induced cryptic cavity opening.
- `batch_demo.csv`: Ready-to-run 3-target CSV input for `evochaperone batch-analyze`.
- `demo_ttr_report.html`: HTML report with interactive 3D (`py3Dmol`) + 2D MedChem QC + BSA generated from `TTR_1F41_dimer.pdb`.

The 3D viewer loads 3Dmol.js from a CDN. The compound filter uses RDKit (included in the `dev` extra). Repacking requires the additional molecular dynamics dependencies listed in [pyproject.toml](../pyproject.toml).

## Quick start

```bash
# Python API demo
python examples/quickstart.py

# CLI examples (local file, RCSB/AFDB auto-fetch, HTML report, MedChem QC, and batch mode)
evochaperone query --gene TP53
evochaperone analyze-structure --pdb examples/TTR_1F41_dimer.pdb --report-html runs/ttr_report.html
evochaperone analyze-structure --pdb-id 1F41 --out runs/ttr_rcsb
evochaperone analyze-structure --uniprot P04637 --mutation Y220C --report-html runs/tp53_afdb.html
evochaperone scan-class3 --pdb examples/TP53_1TUP_wt.pdb --mutation Y220C --repack
evochaperone medchem-qc --smiles "O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1" --format json
evochaperone batch-analyze --input examples/batch_demo.csv --out runs/batch_demo
evochaperone benchmark-summary
```
