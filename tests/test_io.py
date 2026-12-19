from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from criteo_uplift.io import (
    PredictionValidationError,
    load_combined_predictions,
    load_prediction_bundle,
)


def test_load_aligned_prediction_bundle(prediction_files):
    directory, expected = prediction_files
    bundle = load_prediction_bundle(directory)
    assert bundle.row_count == len(expected)
    assert len(bundle.score_columns) == 9
    assert len(bundle.files) == 4
    assert all(len(item["sha256"]) == 64 for item in bundle.files)
    assert not bundle.data.columns.duplicated().any()
    np.testing.assert_array_equal(bundle.data["treatment"], expected["treatment"])
    np.testing.assert_array_equal(bundle.data["conversion"], expected["conversion"])
    np.testing.assert_allclose(bundle.data["dragonnet"], expected["dragonnet"])
    assert "cfdml_lower" in bundle.data
    assert "dragonnet_propensity" in bundle.data


def test_misaligned_treatment_is_rejected(prediction_files):
    directory, _ = prediction_files
    path = directory / "meta_learner_predictions.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "treatment"] = 1 - frame.loc[0, "treatment"]
    frame.to_parquet(path, index=False)
    with pytest.raises(PredictionValidationError, match="differs.*row 0"):
        load_prediction_bundle(directory)


def test_row_count_mismatch_is_rejected(prediction_files):
    directory, _ = prediction_files
    path = directory / "dragonnet_predictions.parquet"
    frame = pd.read_parquet(path).iloc[:-1]
    frame.to_parquet(path, index=False)
    with pytest.raises(PredictionValidationError, match="rows; expected"):
        load_prediction_bundle(directory)


def test_missing_file_is_rejected(prediction_files):
    directory, _ = prediction_files
    (directory / "econml_predictions.parquet").unlink()
    with pytest.raises(PredictionValidationError, match="missing"):
        load_prediction_bundle(directory)


def test_non_finite_score_is_rejected(prediction_files):
    directory, _ = prediction_files
    path = directory / "baseline_predictions.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "y_pred_proba"] = np.inf
    frame.to_parquet(path, index=False)
    with pytest.raises(PredictionValidationError, match="infinite"):
        load_prediction_bundle(directory)


def test_non_binary_outcome_is_rejected(prediction_files):
    directory, _ = prediction_files
    path = directory / "baseline_predictions.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "y_true"] = 2
    frame.to_parquet(path, index=False)
    with pytest.raises(PredictionValidationError, match="only 0 and 1"):
        load_prediction_bundle(directory)


def test_combined_file_validation(tmp_path):
    path = tmp_path / "combined.parquet"
    frame = pd.DataFrame(
        {
            "row_id": [0, 1, 2, 3],
            "treatment": [0, 1, 0, 1],
            "conversion": [0, 1, 0, 1],
            "x_learner": [0.1, 0.2, 0.3, 0.4],
        }
    )
    frame.to_parquet(path, index=False)
    assert len(load_combined_predictions(path)) == 4
    frame.loc[1, "row_id"] = 0
    frame.to_parquet(path, index=False)
    with pytest.raises(PredictionValidationError, match="duplicate row_id"):
        load_combined_predictions(path)
