"""Input validation and alignment for the four Kaggle prediction artifacts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MODEL_LABELS = {
    "xgboost_classifier": "XGBoost conversion probability",
    "s_learner": "S-Learner",
    "t_learner": "T-Learner",
    "x_learner": "X-Learner",
    "r_learner": "R-Learner",
    "causal_forest": "Causal Forest",
    "linear_dml": "Linear DML",
    "causal_forest_dml": "Causal Forest DML",
    "dragonnet": "DragonNet",
    "random": "Random ranking",
}

FILE_SPECS = {
    "baseline_predictions.parquet": {
        "outcome": "y_true",
        "scores": {"y_pred_proba": "xgboost_classifier"},
        "optional": {},
    },
    "meta_learner_predictions.parquet": {
        "outcome": "conversion",
        "scores": {
            "s_uplift": "s_learner",
            "t_uplift": "t_learner",
            "x_uplift": "x_learner",
            "r_uplift": "r_learner",
        },
        "optional": {},
    },
    "econml_predictions.parquet": {
        "outcome": "conversion",
        "scores": {
            "cf_uplift": "causal_forest",
            "ldml_uplift": "linear_dml",
            "cfdml_uplift": "causal_forest_dml",
        },
        "optional": {
            "cfdml_lower": "cfdml_lower",
            "cfdml_upper": "cfdml_upper",
        },
    },
    "dragonnet_predictions.parquet": {
        "outcome": "conversion",
        "scores": {"dn_uplift": "dragonnet"},
        "optional": {"dn_propensity": "dragonnet_propensity"},
    },
}


class PredictionValidationError(ValueError):
    """Raised when prediction artifacts are missing, invalid, or misaligned."""


@dataclass(frozen=True)
class PredictionBundle:
    """Validated, row-aligned model scores and outcomes."""

    data: pd.DataFrame
    score_columns: tuple[str, ...]
    files: tuple[dict[str, Any], ...]

    @property
    def row_count(self) -> int:
        return len(self.data)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_binary(column: pd.Series, name: str, source: str) -> np.ndarray:
    if column.isna().any():
        raise PredictionValidationError(f"{source}: {name} contains missing values")
    try:
        values = pd.to_numeric(column, errors="raise").to_numpy()
    except (TypeError, ValueError) as exc:
        raise PredictionValidationError(f"{source}: {name} must be numeric") from exc
    if not np.isin(values, [0, 1]).all():
        raise PredictionValidationError(f"{source}: {name} must contain only 0 and 1")
    return values.astype(np.int8)


def _validate_finite(column: pd.Series, name: str, source: str) -> np.ndarray:
    if column.isna().any():
        raise PredictionValidationError(f"{source}: {name} contains missing values")
    try:
        values = pd.to_numeric(column, errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise PredictionValidationError(f"{source}: {name} must be numeric") from exc
    if not np.isfinite(values).all():
        raise PredictionValidationError(f"{source}: {name} contains infinite values")
    return values


def _first_mismatch(reference: np.ndarray, candidate: np.ndarray) -> int | None:
    mismatches = np.flatnonzero(reference != candidate)
    return int(mismatches[0]) if len(mismatches) else None


def load_prediction_bundle(prediction_dir: str | Path) -> PredictionBundle:
    """Load and validate the four original Kaggle prediction files.

    The original files have no shared user identifier. Alignment therefore relies on their
    row order. This function refuses to combine files unless treatment and outcome values
    match exactly at every row.
    """

    directory = Path(prediction_dir)
    if not directory.exists() or not directory.is_dir():
        raise PredictionValidationError(f"Prediction directory does not exist: {directory}")

    frames: list[pd.DataFrame] = []
    metadata: list[dict[str, Any]] = []
    score_columns: list[str] = []
    reference_treatment: np.ndarray | None = None
    reference_outcome: np.ndarray | None = None
    reference_source: str | None = None

    for filename, spec in FILE_SPECS.items():
        path = directory / filename
        if not path.exists():
            raise PredictionValidationError(f"Required prediction file is missing: {path}")
        try:
            source = pd.read_parquet(path)
        except Exception as exc:
            raise PredictionValidationError(f"Could not read {path}: {exc}") from exc

        outcome_name = spec["outcome"]
        required = {"treatment", outcome_name, *spec["scores"]}
        missing = sorted(required - set(source.columns))
        if missing:
            raise PredictionValidationError(f"{filename}: missing columns {missing}")
        if source.empty:
            raise PredictionValidationError(f"{filename}: file contains no rows")

        treatment = _validate_binary(source["treatment"], "treatment", filename)
        outcome = _validate_binary(source[outcome_name], outcome_name, filename)

        if reference_treatment is None:
            reference_treatment = treatment
            reference_outcome = outcome
            reference_source = filename
        else:
            assert reference_outcome is not None and reference_source is not None
            if len(source) != len(reference_treatment):
                raise PredictionValidationError(
                    f"{filename}: {len(source):,} rows; expected {len(reference_treatment):,} "
                    f"to match {reference_source}"
                )
            for name, reference, candidate in (
                ("treatment", reference_treatment, treatment),
                ("outcome", reference_outcome, outcome),
            ):
                mismatch = _first_mismatch(reference, candidate)
                if mismatch is not None:
                    raise PredictionValidationError(
                        f"{filename}: {name} differs from {reference_source} at row {mismatch}. "
                        "The files cannot be aligned safely by row order."
                    )

        combined = pd.DataFrame(
            {
                "row_id": np.arange(len(source), dtype=np.int64),
                "treatment": treatment,
                "conversion": outcome,
            }
        )
        for original, canonical in spec["scores"].items():
            combined[canonical] = _validate_finite(source[original], original, filename)
            score_columns.append(canonical)
        for original, canonical in spec["optional"].items():
            if original in source:
                combined[canonical] = _validate_finite(source[original], original, filename)

        frames.append(combined)
        metadata.append(
            {
                "filename": filename,
                "rows": len(source),
                "columns": list(source.columns),
                "sha256": sha256_file(path),
            }
        )

    data = pd.concat(frames, axis=1)
    # row_id/treatment/conversion are repeated in each frame; keep only the first copy.
    data = data.loc[:, ~data.columns.duplicated()].copy()
    if len(score_columns) != len(set(score_columns)):
        raise PredictionValidationError("Duplicate canonical model-score columns detected")
    return PredictionBundle(
        data=data,
        score_columns=tuple(score_columns),
        files=tuple(metadata),
    )


def load_combined_predictions(path: str | Path) -> pd.DataFrame:
    """Load a combined file produced by the evaluation pipeline."""

    combined_path = Path(path)
    if not combined_path.exists():
        raise PredictionValidationError(f"Combined prediction file does not exist: {combined_path}")
    data = pd.read_parquet(combined_path)
    required = {"row_id", "treatment", "conversion", *MODEL_LABELS.keys()}
    if not {"row_id", "treatment", "conversion"}.issubset(data.columns):
        raise PredictionValidationError("Combined file lacks row_id, treatment, or conversion")
    if not any(column in data for column in MODEL_LABELS):
        raise PredictionValidationError("Combined file contains no recognized model scores")
    _validate_binary(data["treatment"], "treatment", combined_path.name)
    _validate_binary(data["conversion"], "conversion", combined_path.name)
    for column in set(data.columns) & set(MODEL_LABELS):
        _validate_finite(data[column], column, combined_path.name)
    if data["row_id"].duplicated().any():
        raise PredictionValidationError("Combined file contains duplicate row_id values")
    # Keep this local variable explicit: it documents the expected schema without requiring
    # every optional model to be present in demo or partial combined files.
    _ = required
    return data
