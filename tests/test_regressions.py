import pytest

from evochaperone.config import PROCESSED_DIR, RESULTS_DIR
from evochaperone.epistasis.tree import leaf_keys, prune_to_keys


def test_prune_to_keys_exact():
    tree = {"children": [
        {"children": [{"_key": "a", "children": [], "branch_length": 0.1},
                      {"_key": "b", "children": [], "branch_length": 0.1}],
         "branch_length": 0.1},
        {"children": [], "_key": "c", "branch_length": 0.1},
    ], "branch_length": None}
    pruned = prune_to_keys(tree, {"a", "c"})
    assert set(leaf_keys(pruned)) == {"a", "c"}


def test_pair_key_uniqueness():
    import pandas as pd

    df = pd.DataFrame({
        "gene": ["TTR"] * 3, "cpd_pos": [10, 10, 10],
        "neighbor_pos": [12, 12, 13], "comp_res": ["A", "A", "G"],
    })
    dedup = df.drop_duplicates(subset=["cpd_pos", "neighbor_pos", "comp_res"])
    assert len(dedup) == 2


@pytest.mark.local_data
def test_ttr_contacts_unique():
    import pandas as pd

    path = PROCESSED_DIR / "contacts" / "TTR_pdb.parquet"
    if not path.exists():
        pytest.skip("TTR assembly contacts not present under EVOCHAP_ROOT")
    df = pd.read_parquet(path)
    assert not df.duplicated(subset=["i", "j"]).any(), "chain copies not collapsed"


def test_atlas_unique_variant_rows():
    import pandas as pd

    path = RESULTS_DIR / "evochaperone_atlas_v5.parquet"
    if not path.exists():
        pytest.skip("atlas parquet not built")
    df = pd.read_parquet(path)
    dup = df.duplicated(subset=["gene", "pos", "mut_aa"]).sum()
    assert dup == 0, f"{dup} duplicated variant rows in the atlas"


@pytest.mark.local_data
def test_tree_matrix_equality_real_gene():
    from evochaperone.epistasis.cpd import ALIGN_DIR, load_gene

    if not (ALIGN_DIR / "GLA.parquet").exists():
        pytest.skip("GLA alignment not present under EVOCHAP_ROOT")
    gd = load_gene("GLA")
    assert set(leaf_keys(gd.tree)) == set(gd.species), "tree/matrix species mismatch"
