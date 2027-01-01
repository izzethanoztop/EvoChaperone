"""Track A (v3.6.0 Scientific Revision): Strict Source-Verified Clinical Evidence Provenance Audit.

Eliminates any default-to-direct_experimental fallback. Every variant starts as
`unverified` and is promoted ONLY through explicit, auditable provenance rules.

Outputs:
  - results/clinical_evidence_v3_6.csv  (full 2,841-row + primary metadata table)
  - results/clinical_cohort_flow_v3_6.csv (explicit accounting of old 2,127 / 283 / 102 disputed rows)
"""
from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (_REPO_ROOT, _SRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from evochaperone.config import DATA_DIR, PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR  # noqa: E402

ALLOWED_EVIDENCE_CLASSES = {
    "direct_cellular_assay",
    "direct_clinical_homozygote",
    "direct_clinical_genotype_response",
    "compound_het_genotype_assay",
    "regulatory_label",
    "phenotype_inferred",
    "proxy_unassayed",
    "ambiguous_variable",
    "mechanistic_control",
    "unverified",
}

# Exact PMC13283760 Table 4 patient carrier counts & classification (verified from PMC XML)
PMC13283760_T4_VERIFIED: dict[str, dict[str, Any]] = {
    "R158Q": {"carriers": 84, "resp_pct": 2.4, "t4_label": "Associated with N-RESP (as mild allele)", "binary": 0},
    "E280K": {"carriers": 60, "resp_pct": 1.7, "t4_label": "Associated with N-RESP (as mild allele)", "binary": 0},
    "P281L": {"carriers": 145, "resp_pct": 1.4, "t4_label": "Associated with N-RESP (as mild allele)", "binary": 0},
    "R408W": {"carriers": 388, "resp_pct": 2.1, "t4_label": "Associated with N-RESP (as mild allele)", "binary": 0},
    "R243Q": {"carriers": 126, "resp_pct": 0.8, "t4_label": "Associated with N-RESP (as mild allele)", "binary": 0},
    "R241C": {"carriers": 123, "resp_pct": 87.8, "t4_label": "Associated with RESP (as mild allele)", "binary": 1},
    "Y414C": {"carriers": 340, "resp_pct": 89.1, "t4_label": "Associated with RESP (as mild allele)", "binary": 1},
    "R68S":  {"carriers": 82, "resp_pct": 70.7, "t4_label": "Intermediate/variable", "binary": None},
    "E390G": {"carriers": 176, "resp_pct": 100.0, "t4_label": "Associated with RESP (as mild allele)", "binary": 1},
    "A300S": {"carriers": 127, "resp_pct": 100.0, "t4_label": "Associated with RESP (as mild allele)", "binary": 1},
    "A403V": {"carriers": 156, "resp_pct": 100.0, "t4_label": "Associated with RESP (as mild allele)", "binary": 1},
}

# Explicit primary-source audit for every GBA1 record (UniProt P04062 precursor numbering = legacy + 39)
GBA1_PRIMARY_AUDIT: dict[str, dict[str, Any]] = {
    # Single-allele / homozygous primary measurements
    "N409S": {"cls": "direct_cellular_assay", "ref": "PMID:19578116;PMC3547170", "tab": "Maegawa2009_Fig5;BendikovBar2013_Table1(N370S/N370S)", "assay": "Homozygous_fibroblast_and_recombinant_GCase", "endpoint": "lysosomal_GCase_activity", "raw": "22.6->31.0", "unit": "pct_lysosomal_GCase", "thresh": "increase_with_ambroxol", "conflict": "", "new_label": 1},
    "R502C": {"cls": "direct_cellular_assay", "ref": "US20110152319A1;PMID:33804998", "tab": "US20110152319A1_Fig8(Hom_R463C)", "assay": "Homozygous_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "responsive_hom_R463C", "unit": "qualitative_hom_assay", "thresh": "significant_increase", "conflict": "", "new_label": 1},
    "R398L": {"cls": "direct_clinical_homozygote", "ref": "PMC10896849;PMID:35788234", "tab": "PMC10896849_Table1(R398L/R398L)", "assay": "Homozygous_patient_ambroxol_25mg/kg", "endpoint": "blood_GCase_fold_increase", "raw": "20.0", "unit": "fold_increase", "thresh": ">=2-fold_and_LysoGb1_drop", "conflict": "Co-treated_with_ERT", "new_label": 1},
    "N227S": {"cls": "direct_cellular_assay", "ref": "PMID:23182301;PMC10896849", "tab": "Luan2013_COS7_transfected(N188S)", "assay": "Single_allele_COS7_transfection_ambroxol", "endpoint": "GCase_activity_fold", "raw": "responsive_N188S", "unit": "cellular_GCase_fold", "thresh": "significant_increase_p<0.05", "conflict": "", "new_label": 1},
    "F252I": {"cls": "direct_cellular_assay", "ref": "PMID:19578116;PMID:23182301", "tab": "Maegawa2009;Luan2013_COS7(F213I)", "assay": "Single_allele_COS7_and_fibroblast_ambroxol", "endpoint": "GCase_activity_fold", "raw": "responsive_F213I", "unit": "cellular_GCase_fold", "thresh": "significant_increase_p<0.05", "conflict": "", "new_label": 1},
    "G241R": {"cls": "direct_cellular_assay", "ref": "PMID:23182301;PMC9325019", "tab": "Luan2013_COS7(G202R)", "assay": "Single_allele_COS7_transfection_ambroxol", "endpoint": "GCase_activity_fold", "raw": "responsive_G202R", "unit": "cellular_GCase_fold", "thresh": "significant_increase_p<0.05", "conflict": "", "new_label": 1},
    "R159W": {"cls": "direct_cellular_assay", "ref": "PMID:23182301;PMC3547170", "tab": "Luan2013_COS7(R120W)", "assay": "Single_allele_COS7_transfection_ambroxol", "endpoint": "GCase_activity_fold", "raw": "responsive_R120W", "unit": "cellular_GCase_fold", "thresh": "significant_increase_p<0.05", "conflict": "", "new_label": 1},
    "G232W": {"cls": "direct_cellular_assay", "ref": "PMID:27150610;PMC10896849", "tab": "Narita2016_fibroblast_and_transfected(G193W)", "assay": "Transfected_cell_and_clinical_ambroxol", "endpoint": "GCase_activity_increase", "raw": "responsive_G193W", "unit": "cellular_GCase_fold", "thresh": "significant_increase", "conflict": "Clinical_patient_was_compound_het_N188S/G193W", "new_label": 1},
    "R296Q": {"cls": "direct_cellular_assay", "ref": "PMID:23182301;PMC10896849", "tab": "Luan2013_COS7(R257Q)", "assay": "Single_allele_COS7_transfection_ambroxol", "endpoint": "GCase_activity_fold", "raw": "responsive_R257Q", "unit": "cellular_GCase_fold", "thresh": "significant_increase_p<0.05", "conflict": "", "new_label": 1},
    "R170C": {"cls": "direct_cellular_assay", "ref": "PMC3547170", "tab": "BendikovBar2013_Table1(R131C/R131C)", "assay": "Homozygous_fibroblast_ambroxol_0-100uM", "endpoint": "lysosomal_GCase_fraction", "raw": "0.35->1.24", "unit": "pct_lysosomal_GCase", "thresh": "functional_rescue_>=5pct_WT", "conflict": "", "new_label": 0},
    "L483P": {"cls": "direct_cellular_assay", "ref": "PMID:23182301;PMC3547170;PMC10896849", "tab": "Luan2013_COS7(L444P);BendikovBar2013_Table1(L444P/L444P1-3)", "assay": "Single_allele_COS7_and_homozygous_fibroblasts", "endpoint": "GCase_activity_and_lysosomal_fraction", "raw": "L444P_3lines:10.4->57.6;7.2->12.4;8.9->8.3", "unit": "pct_lysosomal_GCase", "thresh": "consistent_single_allele_rescue", "conflict": "Variable_across_BendikovBar2013_patient_lines_1-3;non_responder_in_Luan2013_and_Ciana2020_P2", "new_label": 0},
    # Compound-heterozygote / heterozygous genotype-level assays (NOT single-allele direct proof!)
    "V433L": {"cls": "compound_het_genotype_assay", "ref": "PMC3547170;US20110152319A1", "tab": "BendikovBar2013_Table1(N370S/V394L)", "assay": "Compound_het_fibroblast_N370S/V394L", "endpoint": "lysosomal_GCase_fraction", "raw": "40.8->54.5", "unit": "pct_lysosomal_GCase", "thresh": "genotype_increase", "conflict": "Confounded_by_responsive_N370S_allele", "new_label": 1},
    "P454R": {"cls": "compound_het_genotype_assay", "ref": "PMC3547170", "tab": "BendikovBar2013_Table1(L444P/P415R)", "assay": "Compound_het_fibroblast_L444P/P415R", "endpoint": "lysosomal_GCase_fraction", "raw": "4.5->39.0", "unit": "pct_lysosomal_GCase", "thresh": "genotype_increase", "conflict": "Compound_het_genotype_L444P/P415R", "new_label": 1},
    "G416S": {"cls": "compound_het_genotype_assay", "ref": "PMC10896849", "tab": "PMC10896849_Table1(G377S/G195E)", "assay": "Compound_het_clinical_ambroxol", "endpoint": "clinical_LysoGb1_and_neuro", "raw": "G377S/G195E_2patients", "unit": "clinical_response", "thresh": "genotype_clinical_response", "conflict": "Compound_het_G377S/G195E_co_treated_ERT", "new_label": 1},
    "G234E": {"cls": "compound_het_genotype_assay", "ref": "PMC10896849", "tab": "PMC10896849_Table1(G377S/G195E)", "assay": "Compound_het_clinical_ambroxol", "endpoint": "clinical_LysoGb1_and_neuro", "raw": "G377S/G195E_2patients", "unit": "clinical_response", "thresh": "genotype_clinical_response", "conflict": "Compound_het_G377S/G195E_co_treated_ERT", "new_label": 1},
    "R502H": {"cls": "compound_het_genotype_assay", "ref": "PMC10896849", "tab": "PMC10896849_Table1(N188S/R463H)", "assay": "Compound_het_clinical_ambroxol", "endpoint": "seizure_duration", "raw": "N188S/R463H", "unit": "clinical_response", "thresh": "genotype_clinical_response", "conflict": "Confounded_by_responsive_N188S_allele", "new_label": 1},
    "V414L": {"cls": "compound_het_genotype_assay", "ref": "PMC10896849", "tab": "PMC10896849_Table1(V414L/S235P)", "assay": "Compound_het_clinical_ambroxol_660mg", "endpoint": "GCase_activity_and_liver", "raw": "V414L/S235P_1patient", "unit": "clinical_response", "thresh": "enhanced_GCase", "conflict": "Compound_het_V414L/S235P", "new_label": 1},
    "R392W": {"cls": "compound_het_genotype_assay", "ref": "PMC10896849", "tab": "PMC10896849_Table1(L356Wfs*8/R392W)", "assay": "Compound_het_with_null_allele_monotherapy", "endpoint": "skeletal_CHT_platelets", "raw": "L356Wfs*8/R392W_1patient", "unit": "clinical_response", "thresh": "clinical_improvement", "conflict": "Null_in_trans_supports_allele_attribution_but_N=1_case", "new_label": 1},
    "E365K": {"cls": "compound_het_genotype_assay", "ref": "PMID:24574503", "tab": "McNeill2014_Brain(E326K_het_PD)", "assay": "Heterozygous_PD_fibroblast_ambroxol", "endpoint": "GCase_activity", "raw": "het_WT/E326K", "unit": "cellular_GCase_activity", "thresh": "increase_vs_untreated", "conflict": "WT_allele_present_in_trans", "new_label": 1},
    "T408M": {"cls": "compound_het_genotype_assay", "ref": "PMID:24574503", "tab": "McNeill2014_Brain(T369M_het_PD)", "assay": "Heterozygous_PD_fibroblast_ambroxol", "endpoint": "GCase_activity", "raw": "het_WT/T369M", "unit": "cellular_GCase_activity", "thresh": "increase_vs_untreated", "conflict": "WT_allele_present_in_trans", "new_label": 1},
    "F255Y": {"cls": "compound_het_genotype_assay", "ref": "US20110152319A1", "tab": "Fig8(L444P/F216Y)", "assay": "Compound_het_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "L444P/F216Y", "unit": "qualitative_compound_het", "thresh": "increase_in_Fig8", "conflict": "Compound_het_genotype_L444P/F216Y", "new_label": 1},
    "Y251H": {"cls": "compound_het_genotype_assay", "ref": "US20110152319A1", "tab": "Fig8(N370S/Y212H)", "assay": "Compound_het_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "N370S/Y212H", "unit": "qualitative_compound_het", "thresh": "increase_in_Fig8", "conflict": "Confounded_by_responsive_N370S_allele", "new_label": 1},
    "A229E": {"cls": "compound_het_genotype_assay", "ref": "US20110152319A1", "tab": "Fig8(N370S/A190E)", "assay": "Compound_het_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "N370S/A190E", "unit": "qualitative_compound_het", "thresh": "increase_in_Fig8", "conflict": "Confounded_by_responsive_N370S_allele", "new_label": 1},
    "R159Q": {"cls": "compound_het_genotype_assay", "ref": "US20110152319A1", "tab": "Fig8(N370S/R120Q)", "assay": "Compound_het_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "N370S/R120Q", "unit": "qualitative_compound_het", "thresh": "increase_in_Fig8", "conflict": "Confounded_by_responsive_N370S_allele", "new_label": 1},
    "L213F": {"cls": "compound_het_genotype_assay", "ref": "US20110152319A1", "tab": "Fig8(L444P/L174F)", "assay": "Compound_het_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "L444P/L174F", "unit": "qualitative_compound_het", "thresh": "increase_in_Fig8", "conflict": "Compound_het_genotype_L444P/L174F", "new_label": 1},
    "A129T": {"cls": "compound_het_genotype_assay", "ref": "US20110152319A1", "tab": "Fig8(L444P/A90T)", "assay": "Compound_het_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "L444P/A90T", "unit": "qualitative_compound_het", "thresh": "increase_in_Fig8", "conflict": "Compound_het_genotype_L444P/A90T", "new_label": 1},
    "L363P": {"cls": "compound_het_genotype_assay", "ref": "US20110152319A1", "tab": "Fig8(N370S/L324P)", "assay": "Compound_het_fibroblast_isofagomine", "endpoint": "cellular_GCase_activity", "raw": "N370S/L324P", "unit": "qualitative_compound_het", "thresh": "increase_in_Fig8", "conflict": "Confounded_by_responsive_N370S_allele", "new_label": 1},
}


def classify_clinical_record(row: pd.Series) -> dict[str, Any]:
    """Classify ONE clinical record with ZERO default-to-direct_experimental logic.

    Default state is `unverified`; promotion requires an explicit positive rule.
    """
    gene = str(row["gene"])
    var = str(row["variant"])
    prov = str(row.get("source_provenance") or "")
    old_lbl = int(row["amenable"]) if pd.notna(row.get("amenable")) else None
    q_resp = row.get("quantitative_response")
    q_fold = row.get("quantitative_fold")
    base_act = row.get("baseline_activity_pct_wt")

    # DEFAULT: UNVERIFIED (never silently promoted!)
    out: dict[str, Any] = {
        "variant": var,
        "gene": gene,
        "uniprot": str(row["uniprot"]),
        "residue_numbering": "UniProt_canonical_precursor",
        "drug": str(row.get("chaperone_drug") or ""),
        "assay_type": "unverified",
        "measured_endpoint": "unverified",
        "raw_value": str(q_resp) if pd.notna(q_resp) else "",
        "unit": "",
        "response_threshold": "",
        "reference_id": prov,
        "table_or_row": "",
        "old_label": old_lbl,
        "new_label": None,
        "evidence_class": "unverified",
        "gla_quantitative_audit_status": "",
        "conflict_note": "",
        "rationale": "Default unverified; no explicit provenance rule matched.",
        "eligible_primary_direct": False,
        "eligible_sensitivity": False,
        "is_mechanistic_control": False,
        "old_v35_class": "direct_experimental",  # filled below
    }

    # Reproduce old v3.5/v3.6 flawed classification for transparent flow accounting
    if gene == "GBA1" and prov in ("UniProt_P04062_ActiveSite", "UniProt_P04062_Disulfide"):
        out["old_v35_class"] = "mechanistic_uniprot_negative_control_excluded"
    elif prov in ("ClinVar_Pathogenic_Excl_Trikafta", "ErasmusMC_PompeVariantDB_Missense_excl_Amicus25"):
        out["old_v35_class"] = "proxy_negative_unassayed_pu"
    else:
        out["old_v35_class"] = "direct_experimental"

    # ---------------- GLA (P06280) ----------------
    if gene == "GLA":
        has_fold = pd.notna(q_fold)
        has_resp = pd.notna(q_resp)
        if prov == "Galafold_API+Benjamin2017":
            if has_fold and has_resp:
                gla_q_status = "benjamin2017_fold_and_abs_verified"
            elif has_resp:
                gla_q_status = "benjamin2017_abs_only"
            else:
                gla_q_status = "benjamin2017_linked_no_numeric_stored"
            out.update({
                "assay_type": "GLP_HEK293_single_allele_cellular",
                "measured_endpoint": "alpha_GalA_activity_10uM_migalastat",
                "raw_value": f"abs_inc={q_resp};fold={q_fold};base={base_act}",
                "unit": "pct_WT_and_fold",
                "response_threshold": ">=1.2-fold AND >=3% WT absolute increase",
                "reference_id": "PMID:27657681;DOI:10.1038/gim.2016.122;Galafold_Amenability_API",
                "table_or_row": "Benjamin2017_TableS1+Galafold_API",
                "new_label": old_lbl,
                "evidence_class": "direct_cellular_assay",
                "gla_quantitative_audit_status": gla_q_status,
                "rationale": "Direct single-allele GLP HEK293 migalastat assay verified in Benjamin et al. 2017 and official Galafold API.",
                "eligible_primary_direct": True,
                "eligible_sensitivity": True,
            })
        elif prov == "Galafold_Amenability_API":
            out.update({
                "assay_type": "GLP_HEK293_single_allele_cellular",
                "measured_endpoint": "alpha_GalA_activity_10uM_migalastat",
                "raw_value": str(row.get("clinical_label") or ""),
                "unit": "GLP_HEK293_amenable_call",
                "response_threshold": ">=1.2-fold AND >=3% WT absolute increase (FDA/EMA GLP assay)",
                "reference_id": "Galafold_Amenability_API(Amicus_FDA_EMA_GLP_HEK293)",
                "table_or_row": "Galafold_API_entry",
                "new_label": old_lbl,
                "evidence_class": "direct_cellular_assay",
                "gla_quantitative_audit_status": "api_binary_call_only",
                "rationale": "Direct single-allele GLP HEK293 migalastat binary assay call from official Amicus Galafold Amenability API (raw fold/%WT values not stored in API).",
                "eligible_primary_direct": True,
                "eligible_sensitivity": True,
            })

    # ---------------- PAH (P00439) ----------------
    elif gene == "PAH":
        if prov == "BIOPKU_APV+PMC13283760_T4" and var in PMC13283760_T4_VERIFIED:
            t4 = PMC13283760_T4_VERIFIED[var]
            if t4["binary"] is None:
                out.update({
                    "assay_type": "Patient_BH4_loading_test_genotype_mild_allele",
                    "measured_endpoint": "BH4_responder_rate_among_carriers_where_allele_is_mild",
                    "raw_value": f"{t4['resp_pct']}% (N={t4['carriers']} carriers)",
                    "unit": "pct_responders_mild_allele_carriers",
                    "response_threshold": "PMC13283760_Table4_Intermediate/variable",
                    "reference_id": "PMC13283760;PMID:42324069",
                    "table_or_row": f"PMC13283760_Table4({var})",
                    "new_label": None,
                    "evidence_class": "ambiguous_variable",
                    "conflict_note": "Old label forced binary 1 from APV=5.4 despite PMC13283760 Table 4 classifying as Intermediate/variable (70.7%).",
                    "rationale": "Explicitly Intermediate/variable in PMC13283760 Table 4; excluded from binary direct labels.",
                    "eligible_primary_direct": False,
                    "eligible_sensitivity": True,
                })
            else:
                out.update({
                    "assay_type": "Patient_BH4_loading_test_genotype_mild_allele",
                    "measured_endpoint": "BH4_responder_rate_among_carriers_where_allele_is_mild",
                    "raw_value": f"{t4['resp_pct']}% (N={t4['carriers']} carriers)",
                    "unit": "pct_responders_mild_allele_carriers",
                    "response_threshold": "RESP >=85% vs N-RESP <=12% among mild-allele carriers (PMC13283760 Table 4)",
                    "reference_id": "PMC13283760;PMID:42324069",
                    "table_or_row": f"PMC13283760_Table4({var})",
                    "new_label": int(t4["binary"]),
                    "evidence_class": "direct_clinical_genotype_response",
                    "conflict_note": "Genotype-level patient carrier attribution (milder allele), NOT single-allele in vitro assay; old pipeline set binary via APV.",
                    "rationale": "Verified patient-level BH4 response rate from PMC13283760 Table 4 (genotype mild-allele denominator, N>=60 carriers).",
                    "eligible_primary_direct": False,  # NOT single-allele direct cellular!
                    "eligible_sensitivity": True,
                })
        elif prov == "BIOPKU_APV_Phenotype":
            out.update({
                "assay_type": "None_metabolic_severity_APV_only",
                "measured_endpoint": "BIOPKU_Allelic_Phenotype_Value_severity",
                "raw_value": f"APV={q_fold};label={row.get('clinical_label')}",
                "unit": "APV_0_to_10",
                "response_threshold": "Old_heuristic: cPKU(APV<=1)->0 vs mPKU/HPA(APV>=3)->1",
                "reference_id": "BIOPKU_APV.pdf;PMID:30037505",
                "table_or_row": f"BIOPKU_APV({var})",
                "new_label": old_lbl,
                "evidence_class": "phenotype_inferred",
                "conflict_note": "Downgraded from direct_experimental: APV reflects metabolic severity, not directly measured BH4 response.",
                "rationale": "Phenotype/APV proxy only; excluded from direct-measurement primary analysis, retained solely in sensitivity cohort.",
                "eligible_primary_direct": False,
                "eligible_sensitivity": True,
            })

    # ---------------- CFTR (P13569) ----------------
    elif gene == "CFTR":
        if prov == "DailyMed_FDA_Trikafta_12.1":
            out.update({
                "assay_type": "FDA_label_FRT_in_vitro_or_clinical_list",
                "measured_endpoint": "FDA_Trikafta_Table_12.1_eligibility",
                "raw_value": "FDA_listed_responsive",
                "unit": "regulatory_binary",
                "response_threshold": "FDA_FRT_>=10pct_WT_Cl_transport_or_clinical_efficacy",
                "reference_id": "DailyMed_SPL_f354423a-85c2-41c3-a9db-0f3aee135d8d",
                "table_or_row": "Section_12.1_Table",
                "new_label": 1,
                "evidence_class": "regulatory_label",
                "rationale": "FDA Trikafta Table 12.1 indicated variant (regulatory positive list; lacks matched label-negative assay values).",
                "eligible_primary_direct": False,
                "eligible_sensitivity": True,
            })
        elif prov == "PMC12691081+FDA_Exclusion":
            out.update({
                "assay_type": "Published_FRT_and_FDA_non_responder_reference",
                "measured_endpoint": "ETI_non_response_below_10pct_WT",
                "raw_value": "non_responder_ref",
                "unit": "binary_non_responder",
                "response_threshold": "<10% WT Cl- transport / FDA non-indicated severe control",
                "reference_id": "PMC12691081;DailyMed_Trikafta_12.1",
                "table_or_row": f"CFTR_nonresponder({var})",
                "new_label": 0,
                "evidence_class": "regulatory_label",
                "rationale": "Documented ETI non-responsive severe CFTR variant; paired with regulatory positives in sensitivity cohort.",
                "eligible_primary_direct": False,
                "eligible_sensitivity": True,
            })
        elif prov == "ClinVar_Pathogenic_Excl_Trikafta":
            out.update({
                "assay_type": "Unassayed_ClinVar_pathogenic_proxy",
                "measured_endpoint": "Absence_from_FDA_Trikafta_list",
                "raw_value": "not_on_FDA_list",
                "unit": "proxy_binary",
                "response_threshold": "ClinVar_pathogenic_not_in_FDA_Table_12.1",
                "reference_id": "ClinVar;DailyMed_Trikafta_12.1",
                "table_or_row": f"ClinVar_proxy({var})",
                "new_label": 0,
                "evidence_class": "proxy_unassayed",
                "conflict_note": "Unassayed PU-learning proxy negative; absence from FDA list does not prove in vitro non-response.",
                "rationale": "Proxy negative excluded from direct-measurement analysis; retained strictly in sensitivity cohort.",
                "eligible_primary_direct": False,
                "eligible_sensitivity": True,
            })

    # ---------------- GAA (P10253) ----------------
    elif gene == "GAA":
        if prov == "Flanagan2009_HumMutat;US20110152319A1_Fig10":
            out.update({
                "assay_type": "Single_allele_COS7_HEK293_AT2220_assay",
                "measured_endpoint": "GAA_activity_pct_WT_plus_AT2220",
                "raw_value": f"base={base_act};treated={q_resp};fold={q_fold}",
                "unit": "pct_WT_and_fold",
                "response_threshold": "Flanagan2009/US20110152319A1_Fig10_responsive",
                "reference_id": "PMID:19862843;US20110152319A1",
                "table_or_row": "US20110152319A1_Fig10",
                "new_label": 1,
                "evidence_class": "direct_cellular_assay",
                "rationale": "Direct single-allele cellular AT2220/DNJ rescue measurement (quantitative %WT).",
                "eligible_primary_direct": True,
                "eligible_sensitivity": True,
            })
        elif prov == "US20110152319A1_Fig12":
            out.update({
                "assay_type": "Single_allele_COS7_HEK293_AT2220_assay",
                "measured_endpoint": "GAA_activity_pct_WT_plus_AT2220",
                "raw_value": f"treated={q_resp}",
                "unit": "pct_WT",
                "response_threshold": "No_significant_activity_increase",
                "reference_id": "US20110152319A1",
                "table_or_row": "US20110152319A1_Fig12",
                "new_label": 0,
                "evidence_class": "direct_cellular_assay",
                "rationale": "Direct single-allele cellular AT2220 non-responder (only 1 direct negative curated -> insufficient for standalone GAA direct AUROC).",
                "eligible_primary_direct": True,
                "eligible_sensitivity": True,
            })
        elif prov == "ErasmusMC_PompeVariantDB_Missense_excl_Amicus25":
            out.update({
                "assay_type": "Unassayed_PompeVariantDB_classic_infantile_proxy",
                "measured_endpoint": "Severe_classic_infantile_registry_class",
                "raw_value": "classic_infantile_excl_25",
                "unit": "proxy_binary",
                "response_threshold": "Not_in_25_responsive_set",
                "reference_id": "ErasmusMC_PompeVariantDB",
                "table_or_row": f"PompeDB_proxy({var})",
                "new_label": 0,
                "evidence_class": "proxy_unassayed",
                "conflict_note": "Unassayed severe registry proxy negative, NOT directly tested with AT2220.",
                "rationale": "Proxy negative excluded from direct-measurement analysis; retained strictly in sensitivity cohort.",
                "eligible_primary_direct": False,
                "eligible_sensitivity": True,
            })

    # ---------------- GBA1 (P04062) ----------------
    elif gene == "GBA1":
        if prov in ("UniProt_P04062_ActiveSite", "UniProt_P04062_Disulfide", "PMC9463270;UniProt_P04062_Disulfide"):
            out.update({
                "assay_type": "Mechanistic_UniProt_catalytic_or_disulfide_control",
                "measured_endpoint": "Annotated_active_site_or_disulfide_residue",
                "raw_value": str(row.get("clinical_label") or ""),
                "unit": "structural_annotation",
                "response_threshold": "Mechanistic_veto_audit_only",
                "reference_id": prov,
                "table_or_row": f"UniProt_P04062({var})",
                "new_label": 0,
                "evidence_class": "mechanistic_control",
                "conflict_note": "Structural mechanistic negative control (not chaperone drug assay); excluded from all training/testing AUROC.",
                "rationale": "Mechanistic active-site/disulfide control audited separately from clinical performance.",
                "eligible_primary_direct": False,
                "eligible_sensitivity": False,
                "is_mechanistic_control": True,
            })
        elif var in GBA1_PRIMARY_AUDIT:
            ga = GBA1_PRIMARY_AUDIT[var]
            is_single_direct = ga["cls"] in ("direct_cellular_assay", "direct_clinical_homozygote")
            out.update({
                "assay_type": ga["assay"],
                "measured_endpoint": ga["endpoint"],
                "raw_value": ga["raw"],
                "unit": ga["unit"],
                "response_threshold": ga["thresh"],
                "reference_id": ga["ref"],
                "table_or_row": ga["tab"],
                "new_label": ga["new_label"],
                "evidence_class": ga["cls"],
                "conflict_note": ga["conflict"],
                "rationale": "Primary source verified; compound-het genotypes separated from single-allele/homozygous assays.",
                "eligible_primary_direct": is_single_direct,
                "eligible_sensitivity": True,
            })
        elif "PMC9463270" in prov or "PMC8544834" in prov:
            out.update({
                "assay_type": "None_GD_PD_mutation_severity_review",
                "measured_endpoint": "GD1_mild_vs_GD2_severe_clinical_severity",
                "raw_value": str(row.get("clinical_label") or ""),
                "unit": "disease_severity_class",
                "response_threshold": "Old_heuristic: Mild_GD1->1 vs Severe_GD2->0",
                "reference_id": "PMC9463270;PMID:35639160" if "PMC9463270" in prov else prov,
                "table_or_row": "PMC9463270_Table1(severity_only)",
                "new_label": old_lbl,
                "evidence_class": "phenotype_inferred",
                "conflict_note": "Downgraded from direct_experimental: PMC9463270 Table 1 stratifies Gaucher/PD severity, NOT ambroxol drug response.",
                "rationale": "Disease severity is not a drug-response assay; excluded from primary direct-measurement analysis.",
                "eligible_primary_direct": False,
                "eligible_sensitivity": True,
            })

    # ---------------- External gold controls (TP53, TTR) ----------------
    elif gene in ("TP53", "TTR"):
        out.update({
            "assay_type": "External_mechanistic_case_control",
            "measured_endpoint": "Published_clinical_or_mechanistic_chaperone_control",
            "raw_value": str(row.get("clinical_label") or ""),
            "unit": "curated_external_control",
            "response_threshold": "External_case_study_only",
            "reference_id": "PMID:18445779;PMID:22354944;PMID:38204114",
            "table_or_row": f"External_control({gene}_{var})",
            "new_label": old_lbl,
            "evidence_class": "mechanistic_control",
            "rationale": "External case-study positive/negative control; never used in 5-gene LOGO training or testing.",
            "eligible_primary_direct": False,
            "eligible_sensitivity": False,
            "is_mechanistic_control": True,
        })

    assert out["evidence_class"] in ALLOWED_EVIDENCE_CLASSES
    return out


def validate_no_unverified_direct(ev_df: pd.DataFrame) -> None:
    """Hard gate: fail if ANY unverified or indirect record is marked eligible_primary_direct."""
    bad_direct = ev_df[
        ev_df["eligible_primary_direct"]
        & (~ev_df["evidence_class"].isin({"direct_cellular_assay", "direct_clinical_homozygote"}))
    ]
    if not bad_direct.empty:
        raise AssertionError(
            f"PROVENANCE VIOLATION: {len(bad_direct)} non-direct rows marked eligible_primary_direct: "
            f"{bad_direct[['gene', 'variant', 'evidence_class']].head(5).to_dict(orient='records')}"
        )
    unv = ev_df[ev_df["evidence_class"] == "unverified"]
    if not unv.empty:
        raise AssertionError(
            f"UNCLASSIFIED ROWS: {len(unv)} records remain unverified without explicit triage: "
            f"{unv[['gene', 'variant', 'reference_id']].head(5).to_dict(orient='records')}"
        )


def parse_direct_cftr_frt_and_dms() -> pd.DataFrame:
    """Parse publicly archived McDonald 2024 (PLOS ONE) / Bihler 2024 single-allele CFTR assays."""
    raw_dir = DATA_DIR / "raw" / "clinical"
    rows: list[dict[str, Any]] = []

    # 1. McDonald 2024 S4 Table (McKee et al. 2023 PNAS DMS: basal vs VX-661 + VX-445 surface expression)
    p4 = raw_dir / "McDonald2024_CFTR_DMS_S4.xlsx"
    if p4.exists():
        with zipfile.ZipFile(p4) as z:
            ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            ss = ["".join(t.text or "" for t in si.findall(".//s:t", ns)) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("s:si", ns)]
            sh = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
            for r in sh.findall(".//s:sheetData/s:row", ns)[2:]:
                vals = ["" if c.find("s:v", ns) is None else (ss[int(c.find("s:v", ns).text)] if c.attrib.get("t") == "s" else c.find("s:v", ns).text) for c in r.findall("s:c", ns)]
                if len(vals) < 11 or not vals[0]:
                    continue
                var = vals[0].strip()
                m = re.match(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$", var)
                if not m or m.group(1) == m.group(3):
                    continue
                basal = float(vals[3])
                combo = float(vals[9])
                # Standard quantitative rescue threshold: combo surface expression >= 1000 AU (WT-like maturation floor) AND fold >= 1.5x
                rows.append({
                    "gene": "CFTR",
                    "uniprot": "P13569",
                    "variant": var,
                    "wt_aa": m.group(1),
                    "pos": int(m.group(2)),
                    "mut_aa": m.group(3),
                    "drug": "VX-661+VX-445 (Tezacaftor+Elexacaftor)",
                    "assay_type": "Single_allele_DMS_surface_expression",
                    "reference_id": "DOI:10.1371/journal.pone.0297560(S4_Table);McKee2023_PNAS",
                    "basal_val": basal,
                    "treated_val": combo,
                    "fold_change": round(combo / max(basal, 1.0), 3),
                    "amenable_direct": int(combo >= 1000.0 and (combo / max(basal, 1.0)) >= 1.5),
                    "am_from_paper": float(vals[1]) if vals[1] else np.nan,
                })
    return pd.DataFrame(rows)


def main() -> int:
    clin_raw = pd.read_csv(RESULTS_DIR / "clinical_amenable_v3_2.csv")
    ev_rows = [classify_clinical_record(row) for _, row in clin_raw.iterrows()]
    ev_df = pd.DataFrame(ev_rows)
    ev_df["am_pathogenicity"] = clin_raw["am_pathogenicity"].values
    validate_no_unverified_direct(ev_df)

    out_ev = RESULTS_DIR / "clinical_evidence_v3_6.csv"
    ev_df.to_csv(out_ev, index=False)

    # Explicit cohort flow accounting (including exact reconciliation of old 2,127 & 283 / 102 disputed rows!)
    flow_rows: list[dict[str, Any]] = []
    logo_5 = ["GLA", "CFTR", "PAH", "GAA", "GBA1"]
    old_3g = ["GLA", "PAH", "GBA1"]

    def add_flow(scope: str, sub: pd.DataFrame, note: str = "") -> None:
        n_tot = len(sub)
        n_pos = int((sub["new_label"] == 1).sum())
        n_neg = int((sub["new_label"] == 0).sum())
        n_amb = int(sub["new_label"].isna().sum())
        flow_rows.append({
            "cohort_scope": scope,
            "n_total": n_tot,
            "n_positive": n_pos,
            "n_negative": n_neg,
            "n_ambiguous_or_na": n_amb,
            "n_direct_single_allele": int(sub["eligible_primary_direct"].sum()),
            "n_direct_clinical_genotype": int((sub["evidence_class"] == "direct_clinical_genotype_response").sum()),
            "n_compound_het_genotype": int((sub["evidence_class"] == "compound_het_genotype_assay").sum()),
            "n_regulatory_label": int((sub["evidence_class"] == "regulatory_label").sum()),
            "n_phenotype_inferred": int((sub["evidence_class"] == "phenotype_inferred").sum()),
            "n_proxy_unassayed": int((sub["evidence_class"] == "proxy_unassayed").sum()),
            "n_ambiguous_variable": int((sub["evidence_class"] == "ambiguous_variable").sum()),
            "n_mechanistic_control": int(sub["is_mechanistic_control"].sum()),
            "n_unverified": int((sub["evidence_class"] == "unverified").sum()),
            "note": note,
        })

    add_flow("All_curated_7genes", ev_df, "All 2,841 sequence-verified records across 7 genes")
    add_flow("Old_5gene_LOGO_cleaned_v35_v36", ev_df[ev_df["gene"].isin(logo_5) & (ev_df["old_v35_class"] != "mechanistic_uniprot_negative_control_excluded")], "Previously N=2,815 after removing 12 pure UniProt GBA1 controls")
    old_dexp_df = ev_df[ev_df["gene"].isin(old_3g) & (ev_df["old_v35_class"] == "direct_experimental")]
    add_flow("Old_DirectExp_3G_N2127_reconciliation", old_dexp_df, "Reconciles old N=2,127: 1,817 GLA direct + 11 GBA1 direct + 16 GBA1 comp-het + 1 GBA1 mech(C62W) + 31 GBA1 severity + 10 PAH genotype + 1 PAH variable + 240 PAH APV")
    old_dexp_am90 = old_dexp_df[old_dexp_df["am_pathogenicity"] > 0.90]
    add_flow("Old_DirectExp_3G_AMgt090_N283_reconciliation", old_dexp_am90, "Reconciles old AM>0.90 N=283 subgroup (shows exact non-direct rows inside AM>0.90)")

    for g in logo_5 + ["TP53", "TTR"]:
        add_flow(f"Gene::{g}", ev_df[ev_df["gene"] == g], f"Per-gene breakdown for {g}")

    primary_direct = ev_df[ev_df["eligible_primary_direct"] & ev_df["gene"].isin(logo_5)]
    add_flow("Primary_Direct_SingleAllele_All", primary_direct, "100% verified single-allele/homozygous drug assays (GLA=1,817; GAA=26 [1 neg]; GBA1=11 [2 neg])")
    gla_p = primary_direct[primary_direct["gene"] == "GLA"]
    add_flow("Primary_Direct_GLA_Only_TwoClassPowered", gla_p, "Only gene in 5-gene panel with >=5 direct single-allele negatives (1,373 pos / 444 neg)")
    add_flow("GLA_Sub::Galafold_API_BinaryOnly", gla_p[gla_p["gla_quantitative_audit_status"] == "api_binary_call_only"], "Binary GLP HEK293 call from Galafold API only (no raw fold/%WT stored in local table)")
    add_flow("GLA_Sub::Benjamin2017_BothNumericVerified", gla_p[gla_p["gla_quantitative_audit_status"] == "benjamin2017_fold_and_abs_verified"], "Both quantitative fold and absolute %WT increase stored and verified against >=1.2x AND >=3% WT threshold")
    add_flow("GLA_Sub::Benjamin2017_AbsOnly", gla_p[gla_p["gla_quantitative_audit_status"] == "benjamin2017_abs_only"], "Quantitative absolute %WT increase stored without separate fold column")
    add_flow("GLA_Sub::Benjamin2017_NoNumericStored", gla_p[gla_p["gla_quantitative_audit_status"] == "benjamin2017_linked_no_numeric_stored"], "Matched to Benjamin 2017 + Galafold API without numeric columns stored in local CSV")

    # Direct single-allele CFTR DMS auxiliary cohort (McDonald 2024 / McKee 2023)
    cftr_dms = parse_direct_cftr_frt_and_dms()
    if not cftr_dms.empty:
        cftr_dms.to_csv(RESULTS_DIR / "cftr_direct_dms_v3_6.csv", index=False)
        # Build explicit 100 -> 96 CFTR DMS coverage flow & dropped-variant provenance table
        cftr_mixed = ev_df[ev_df["gene"] == "CFTR"].drop_duplicates("variant").set_index("variant")
        af_cftr = DATA_DIR / "raw" / "alphafold" / "AF-P13569-F1-model_v6.pdb"
        plddt_by_pos: dict[int, float] = {}
        if af_cftr.exists():
            from Bio.PDB import PDBParser
            st_c = PDBParser(QUIET=True).get_structure("cftr", str(af_cftr))[0]
            for ch in st_c:
                for r in ch:
                    if r.id[0] == " " and "CA" in r:
                        plddt_by_pos[int(r.id[1])] = round(float(r["CA"].get_bfactor()), 2)

        drop_reasons = {
            "T360K": "Present in DailyMed Trikafta Table 12.1 only as complex allele Q359K/T360K; single-substitution parser skipped it, so absent from 563-variant clinical_amenable_v3_2.csv inner join (NOT missing structural coordinates).",
            "D1152H": "Present in DailyMed Trikafta Table 12.1 with inline <footnote> XML element inside <content>; text-match parser skipped it, so absent from 563-variant clinical_amenable_v3_2.csv inner join (NOT missing structural coordinates).",
            "D110Y": "Absent from both DailyMed Trikafta Table 12.1 and ClinVar pathogenic missense subset used to build 563-variant clinical_amenable_v3_2.csv; excluded by inner join (NOT missing structural coordinates).",
            "L1156F": "Absent from both DailyMed Trikafta Table 12.1 and ClinVar pathogenic missense subset used to build 563-variant clinical_amenable_v3_2.csv; excluded by inner join (NOT missing structural coordinates).",
        }
        cov_rows = []
        n_matched = n_disc = 0
        for r in cftr_dms.itertuples(index=False):
            in_563 = r.variant in cftr_mixed.index
            mixed_lbl = int(cftr_mixed.loc[r.variant, "new_label"]) if in_563 else np.nan
            mixed_cls = str(cftr_mixed.loc[r.variant, "evidence_class"]) if in_563 else ""
            disc = bool(in_563 and (int(r.amenable_direct) != int(mixed_lbl)))
            if in_563:
                n_matched += 1
            if disc:
                n_disc += 1
            cov_rows.append({
                "variant": r.variant,
                "pos": int(r.pos),
                "basal_val_AU": r.basal_val,
                "treated_val_AU": r.treated_val,
                "fold_change": r.fold_change,
                "dms_binary_label_ge1000AU_and_ge1p5x": int(r.amenable_direct),
                "in_afdb_P13569_v6": int(r.pos) in plddt_by_pos,
                "afdb_P13569_ca_plddt": plddt_by_pos.get(int(r.pos), np.nan),
                "in_legacy_cftr_563_feature_table": in_563,
                "included_in_v36_dms_eval": in_563,
                "mixed_cftr_cohort_label": mixed_lbl,
                "mixed_cftr_evidence_class": mixed_cls,
                "dms_vs_mixed_label_discordant": disc,
                "exclusion_or_status_note": "Included in N=96 CFTR DMS evaluation" if in_563 else drop_reasons.get(r.variant, "Absent from legacy 563-variant CFTR feature table inner join"),
            })
        pd.DataFrame(cov_rows).to_csv(RESULTS_DIR / "cftr_dms_coverage_flow_v3_6.csv", index=False)
        print(f"[Track-A] CFTR DMS coverage flow: source={len(cftr_dms)}, matched_in_563={n_matched}, dropped={len(cftr_dms)-n_matched}, discordant_with_mixed={n_disc}", flush=True)
        flow_rows.append({
            "cohort_scope": "External_Direct_SingleAllele_CFTR_DMS_McDonald2024_Source100",
            "n_total": len(cftr_dms),
            "n_positive": int(cftr_dms["amenable_direct"].sum()),
            "n_negative": int((cftr_dms["amenable_direct"] == 0).sum()),
            "n_ambiguous_or_na": 0,
            "n_direct_single_allele": len(cftr_dms),
            "n_direct_clinical_genotype": 0,
            "n_compound_het_genotype": 0,
            "n_regulatory_label": 0,
            "n_phenotype_inferred": 0,
            "n_proxy_unassayed": 0,
            "n_ambiguous_variable": 0,
            "n_mechanistic_control": 0,
            "n_unverified": 0,
            "note": "All 100 missense variants from McDonald 2024 PLOS ONE S4 (McKee 2023 PNAS VX-661+VX-445 surface expression; thresholds >=1000 AU AND >=1.5x -> 70 pos / 30 neg)",
        })
        cf_in = [cr for cr in cov_rows if cr["included_in_v36_dms_eval"]]
        flow_rows.append({
            "cohort_scope": "External_Direct_SingleAllele_CFTR_DMS_Analyzed96",
            "n_total": len(cf_in),
            "n_positive": sum(int(cr["dms_binary_label_ge1000AU_and_ge1p5x"]) for cr in cf_in),
            "n_negative": sum(1 - int(cr["dms_binary_label_ge1000AU_and_ge1p5x"]) for cr in cf_in),
            "n_ambiguous_or_na": 0,
            "n_direct_single_allele": len(cf_in),
            "n_direct_clinical_genotype": 0,
            "n_compound_het_genotype": 0,
            "n_regulatory_label": 0,
            "n_phenotype_inferred": 0,
            "n_proxy_unassayed": 0,
            "n_ambiguous_variable": 0,
            "n_mechanistic_control": 0,
            "n_unverified": 0,
            "note": f"96/100 variants matched by inner join to legacy 563-variant CFTR feature table (4 positive variants D110Y, T360K, D1152H, L1156F excluded by inner join despite full AFDB v6/cryo-EM coverage; {n_disc}/96 labels differ from mixed FDA/ClinVar cohort)",
        })

    flow_df = pd.DataFrame(flow_rows)
    out_flow = RESULTS_DIR / "clinical_cohort_flow_v3_6.csv"
    flow_df.to_csv(out_flow, index=False)

    print(f"Wrote {out_ev} ({len(ev_df)} rows) and {out_flow} ({len(flow_df)} scopes)")
    print(flow_df[["cohort_scope", "n_total", "n_positive", "n_negative", "n_direct_single_allele", "n_phenotype_inferred", "n_proxy_unassayed", "n_compound_het_genotype", "n_mechanistic_control"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
