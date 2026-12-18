"""Combine prediction artifacts exported by notebooks 03–06.

The notebooks use a deterministic sample and deterministic train/test split.
This script checks row counts and treatment/outcome ordering before combining
scores, and stops rather than silently comparing misaligned predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _read(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label} artifact: {path}\n"
            "Run the corresponding notebook and copy its parquet output into "
            "the artifact directory. See README.md."
        )
    frame = pd.read_parquet(path)
    if frame.empty:
        raise ValueError(f"{label} artifact is empty: {path}")
    return frame.reset_index(drop=True)


def combine_prediction_files(input_dir="artifacts/kaggle", output_path="data/model_predictions.parquet"):
    root = Path(input_dir)
    baseline = _read(root / "baseline_predictions.parquet", "baseline")
    meta = _read(root / "meta_learner_predictions.parquet", "meta-learner")
    econml = _read(root / "econml_predictions.parquet", "EconML")
    dragonnet = _read(root / "dragonnet_predictions.parquet", "DragonNet")

    required = {
        "baseline": {"y_true", "treatment", "y_pred_proba"},
        "meta": {"conversion", "treatment", "s_uplift", "t_uplift", "x_uplift", "r_uplift"},
        "econml": {"conversion", "treatment", "cf_uplift", "ldml_uplift", "cfdml_uplift"},
        "dragonnet": {"conversion", "treatment", "dn_uplift"},
    }
    frames = {"baseline": baseline, "meta": meta, "econml": econml, "dragonnet": dragonnet}
    for label, columns in required.items():
        missing = columns.difference(frames[label].columns)
        if missing:
            raise ValueError(f"{label} artifact is missing columns: {sorted(missing)}")

    n_rows = {label: len(frame) for label, frame in frames.items()}
    if len(set(n_rows.values())) != 1:
        raise ValueError(f"Prediction artifacts have different row counts: {n_rows}")

    base_t = baseline["treatment"].to_numpy()
    base_y = baseline["y_true"].to_numpy()
    for label, frame in (("meta", meta), ("econml", econml), ("dragonnet", dragonnet)):
        if not np.array_equal(base_t, frame["treatment"].to_numpy()):
            raise ValueError(
                f"{label} treatment rows are not aligned with baseline. "
                "Rerun notebooks 03–06 from the same deterministic sample/split."
            )
        outcome_col = "y_true" if label == "baseline" else "conversion"
        if not np.array_equal(base_y, frame[outcome_col].to_numpy()):
            raise ValueError(
                f"{label} outcome rows are not aligned with baseline. "
                "Rerun notebooks 03–06 from the same deterministic sample/split."
            )

    combined = pd.DataFrame({
        "conversion": base_y.astype(int),
        "treatment": base_t.astype(int),
        "baseline_score": baseline["y_pred_proba"].to_numpy(),
        "s_learner": meta["s_uplift"].to_numpy(),
        "t_learner": meta["t_uplift"].to_numpy(),
        "x_learner": meta["x_uplift"].to_numpy(),
        "r_learner": meta["r_uplift"].to_numpy(),
        "causal_forest": econml["cf_uplift"].to_numpy(),
        "linear_dml": econml["ldml_uplift"].to_numpy(),
        "causal_forest_dml": econml["cfdml_uplift"].to_numpy(),
        "dragonnet": dragonnet["dn_uplift"].to_numpy(),
    })
    if not np.isfinite(combined.select_dtypes(include=[np.number]).to_numpy()).all():
        raise ValueError("Combined predictions contain non-finite values.")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(destination, index=False)
    return combined, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="artifacts/kaggle")
    parser.add_argument("--output", default="data/model_predictions.parquet")
    args = parser.parse_args()
    combined, destination = combine_prediction_files(args.input_dir, args.output)
    print(f"Saved {len(combined):,} aligned holdout rows to {destination}")


if __name__ == "__main__":
    main()
