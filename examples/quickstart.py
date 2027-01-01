"""30-second standalone quickstart demo for EvoChaperone (zero external data required)."""
from __future__ import annotations

import json
from pathlib import Path

from evochaperone.analyzer import analyze_structure, query_atlas, scan_class3_mutation

EXAMPLES_DIR = Path(__file__).resolve().parent


def main() -> None:
    print("=== 1. Query EvoChaperone Atlas (TP53 & TTR) ===")
    for gene in ("TTR", "TP53"):
        q = query_atlas(gene=gene)
        g = q["genes"][0]
        print(
            f"  {g['gene']} ({g['uniprot']}): tier={g['priority_tier']}, "
            f"CPDs={g['n_cpd']}/{g['n_variants']}, "
            f"Class I/II/III/IV={g['class_I']}/{g['class_II_full_domain']}/{g['class_III']}/{g['class_IV']}"
        )

    print("\n=== 2. Class II Biological-Interface Analysis on TTR 1F41 Dimer ===")
    ttr_report = analyze_structure(EXAMPLES_DIR / "TTR_1F41_dimer.pdb", use_p2rank=False)
    print(f"  Biological interfaces (BSA >= 400 A^2): {ttr_report['n_biological_interfaces']}")
    print(f"  Pocket classes detected: {ttr_report['class_counts']}")
    if ttr_report["interfaces"]:
        iface = ttr_report["interfaces"][0]
        print(f"  A-B BSA = {iface['bsa_A2']} A^2 (contacts={iface['n_ca_contacts_8A']})")

    print("\n=== 3. Class III Cavity Analysis on TP53 Y220C ===")
    c3 = scan_class3_mutation(EXAMPLES_DIR / "TP53_1TUP_wt.pdb", "Y220C", repack=False)
    print(" ", json.dumps(c3))


if __name__ == "__main__":
    main()
