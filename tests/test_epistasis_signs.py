"""Sign-convention tests for the Tsuboyama rescue benchmark (v4)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def test_observed_epistasis_sign_is_stabilising_when_positive():
    # Tsuboyama deltaG is unfolding free energy (larger = more stable).
    singles = {"A": -1.0, "B": -1.5}
    # A+B is less destabilised than the additive expectation: rescue > 0.
    double = -1.8
    obs = double - singles["A"] - singles["B"]
    assert obs == 0.7
    assert obs > 0.5  # positive = rescue, not negative


def test_thermompnn_rescue_score_uses_negative_ddG_epi():
    obs = np.array([-1.0, -0.5, 0.5, 1.0])
    ddG_epi = np.array([1.0, 0.5, -0.5, -1.0])  # negative = stabilising
    y = (obs > 0.5).astype(int)
    assert roc_auc_score(y, -ddG_epi) == 1.0
    assert roc_auc_score(y, ddG_epi) == 0.0


def test_esm_rescue_score_uses_positive_ddlogp():
    obs = np.array([-1.0, -0.5, 0.5, 1.0])
    ddlogp = np.array([-2.0, -1.0, 1.0, 2.0])
    y = (obs > 0.5).astype(int)
    assert roc_auc_score(y, ddlogp) == 1.0


def test_no_sign_cherry_picking_for_proteinmpnn_is_reported_explicitly():
    obs = np.array([-1.0, -0.5, 0.5, 1.0])
    mpnn = np.array([2.0, 1.0, -1.0, -2.0])
    y = (obs > 0.5).astype(int)
    plus = roc_auc_score(y, mpnn)
    minus = roc_auc_score(y, -mpnn)
    assert (plus, minus) == (0.0, 1.0)
    assert plus + minus == 1.0
