from __future__ import annotations

from pathlib import Path

import pytest

from criteo_uplift.config import BusinessConfig, EvaluationConfig


def test_yaml_round_trip(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        """
prediction_dir: /tmp/predictions
output_dir: /tmp/report
validation_fraction: 0.4
bootstrap_samples: 5
top_fractions: [0.1, 0.25]
business:
  cost_per_target: 2.5
  value_per_incremental_conversion: 100
  currency: INR
  budget: 500
""",
        encoding="utf-8",
    )
    config = EvaluationConfig.from_yaml(path)
    assert config.prediction_dir == Path("/tmp/predictions")
    assert config.validation_fraction == 0.4
    assert config.top_fractions == (0.1, 0.25)
    assert config.business.currency == "INR"
    assert config.business.monetary_enabled
    assert config.to_dict()["output_dir"] == "/tmp/report"


def test_unknown_yaml_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("unknown_option: true", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown configuration keys"):
        EvaluationConfig.from_yaml(path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"validation_fraction": 0},
        {"bootstrap_samples": -1},
        {"confidence_level": 1},
        {"top_fractions": (0, 0.2)},
        {"top_fractions": (0.1, 0.1)},
        {"curve_points": 2},
    ],
)
def test_invalid_evaluation_config(kwargs):
    with pytest.raises(ValueError):
        EvaluationConfig(**kwargs)


def test_negative_business_assumption_is_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        BusinessConfig(cost_per_target=-1)
