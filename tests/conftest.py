from __future__ import annotations

import pytest

from criteo_uplift.demo import make_synthetic_predictions, write_synthetic_prediction_files


@pytest.fixture
def synthetic_data():
    return make_synthetic_predictions(n_users=2_000, random_state=7)


@pytest.fixture
def prediction_files(tmp_path):
    directory = tmp_path / "predictions"
    data = write_synthetic_prediction_files(directory, n_users=2_000, random_state=7)
    return directory, data
