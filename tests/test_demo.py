from __future__ import annotations

import numpy as np

from criteo_uplift.demo import make_synthetic_predictions


def test_synthetic_data_is_reproducible_and_explicitly_synthetic():
    first = make_synthetic_predictions(500, random_state=13)
    second = make_synthetic_predictions(500, random_state=13)
    pd_testing = np.testing.assert_array_equal
    pd_testing(first["treatment"], second["treatment"])
    pd_testing(first["conversion"], second["conversion"])
    np.testing.assert_allclose(first["x_learner"], second["x_learner"])
    assert "true_effect" in first
    assert set(first["treatment"].unique()) == {0, 1}
    assert set(first["conversion"].unique()) == {0, 1}
