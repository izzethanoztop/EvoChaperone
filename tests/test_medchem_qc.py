"""Unit tests for EvoChaperone medicinal chemistry and anti-aromatic ring QC."""
from __future__ import annotations

import pandas as pd

from evochaperone.medchem_qc import assess_dataframe_medchem, assess_molecule_medchem, detect_reactive_rings
from rdkit import Chem


def test_gen_ttr_1_and_2_caught_by_reactive_ring_filter():
    # Gen_TTR_1_MolMIM carries a cyclopentadienone ring yet passes PAINS + QED >= 0.55
    r1 = assess_molecule_medchem("O=C1C=CC(c2c(Cl)c(Cl)cc3cc(C(=O)O)ccc23)=C1")
    assert r1["valid_smiles"] is True
    assert r1["n_pains"] == 0
    assert r1["passes_standard_pains_qed"] is True
    assert r1["reactive_ring_flag"] is True
    assert "cyclopentadienone" in r1["reactive_ring_alerts"]
    assert r1["passes_medchem_qc"] is False

    # Gen_TTR_2_MolMIM carries a fulvene ring yet passes PAINS + QED >= 0.55
    r2 = assess_molecule_medchem("O=C(O)c1ccc(C=C2C=C(Cl)C=C2Cl)cc1C(=O)O")
    assert r2["n_pains"] == 0
    assert r2["passes_standard_pains_qed"] is True
    assert r2["reactive_ring_flag"] is True
    assert "fulvene" in r2["reactive_ring_alerts"]
    assert r2["passes_medchem_qc"] is False


def test_clean_ttr_and_tp53_leads_pass_medchem_qc():
    # Legacy Gen_TTR_3_MolMIM carries a vicinal vinyl-dichloride alert caught by v2.0 QC
    r3 = assess_molecule_medchem("O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1")
    assert r3["reactive_ring_flag"] is False
    assert r3["vinyl_halide_flag"] is True
    assert r3["n_pains"] == 0 and r3["n_brenk"] == 0 and r3["n_nih"] == 0
    assert r3["passes_medchem_qc"] is False
    assert r3["medchem_verdict"].startswith("FAIL_VINYL_HALIDE:")
    assert assess_molecule_medchem("O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1", flag_vinyl_halides=False)["passes_medchem_qc"] is True

    # v2.0 vinyl-free bioisostere lead TTR_Bioiso_CF3Pip passes all checks
    b1 = assess_molecule_medchem("O=C(O)c1ccc2ccc(C(=O)N3CCC(C(F)(F)F)CC3)cc2c1")
    assert b1["vinyl_halide_flag"] is False
    assert b1["reactive_ring_flag"] is False
    assert b1["n_pains"] == 0 and b1["n_brenk"] == 0 and b1["n_nih"] == 0
    assert b1["passes_medchem_qc"] is True
    assert b1["sa_score"] is not None and 1.0 <= b1["sa_score"] <= 4.0

    taf = assess_molecule_medchem("C1=CC2=C(C=C1C(=O)O)OC(=N2)C3=CC(=CC(=C3)Cl)Cl")
    assert taf["passes_medchem_qc"] is True

    # Gen_TP53_2_MolMIM
    tp2 = assess_molecule_medchem("CN1c2ccccc2CC[C@H]1CNc1cccc(C(F)(F)F)c1C#N")
    assert tp2["reactive_ring_flag"] is False
    assert tp2["n_pains"] == 0 and tp2["n_brenk"] == 0 and tp2["n_nih"] == 0
    assert tp2["passes_medchem_qc"] is True


def test_cyclobutadiene_and_batch_dataframe():
    cbd = Chem.MolFromSmiles("C1=CC=C1")
    assert "cyclobutadiene" in detect_reactive_rings(cbd)
    cb = Chem.MolFromSmiles("C1CCC1")
    assert detect_reactive_rings(cb) == []

    df = pd.DataFrame([
        {"candidate": "TTR_Bioiso_CF3Pip", "smiles": "O=C(O)c1ccc2ccc(C(=O)N3CCC(C(F)(F)F)CC3)cc2c1"},
        {"candidate": "Gen_TTR_3_MolMIM", "smiles": "O=C(O)c1ccc2ccc(C(=O)N3CCC(Cl)=C(Cl)C3)cc2c1"},
        {"candidate": "Invalid", "smiles": "NOT_A_SMILES"},
    ])
    out = assess_dataframe_medchem(df)
    assert list(out["passes_medchem_qc"]) == [True, False, False]
    assert out.loc[2, "medchem_verdict"] == "invalid_smiles"
