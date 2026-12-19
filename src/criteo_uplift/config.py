"""Configuration objects for evaluation and business-policy analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BusinessConfig:
    """Optional monetary assumptions used in targeting-policy simulations.

    Monetary fields are deliberately optional. When they are omitted, the pipeline still
    reports observed uplift and estimated incremental conversions without inventing ROI.
    """

    cost_per_target: float | None = None
    value_per_incremental_conversion: float | None = None
    currency: str = "USD"
    budget: float | None = None

    def __post_init__(self) -> None:
        for name in ("cost_per_target", "value_per_incremental_conversion", "budget"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative or None")
        if not self.currency.strip():
            raise ValueError("currency must not be empty")

    @property
    def monetary_enabled(self) -> bool:
        """Whether a meaningful ROI ratio can be calculated."""

        return (
            self.cost_per_target is not None
            and self.cost_per_target > 0
            and self.value_per_incremental_conversion is not None
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationConfig:
    """Settings for the held-out evaluation pipeline."""

    prediction_dir: Path = Path("data/predictions")
    output_dir: Path = Path("reports/generated")
    validation_fraction: float = 0.5
    random_state: int = 42
    bootstrap_samples: int = 100
    confidence_level: float = 0.95
    top_fractions: tuple[float, ...] = (0.1, 0.2)
    curve_points: int = 1_000
    save_combined_predictions: bool = True
    business: BusinessConfig = field(default_factory=BusinessConfig)

    def __post_init__(self) -> None:
        object.__setattr__(self, "prediction_dir", Path(self.prediction_dir))
        object.__setattr__(self, "output_dir", Path(self.output_dir))
        object.__setattr__(
            self,
            "top_fractions",
            tuple(float(value) for value in self.top_fractions),
        )

        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")
        if self.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples must be non-negative")
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")
        if not self.top_fractions or any(not 0 < fraction <= 1 for fraction in self.top_fractions):
            raise ValueError("top_fractions must contain values in (0, 1]")
        if len(set(self.top_fractions)) != len(self.top_fractions):
            raise ValueError("top_fractions must not contain duplicates")
        if self.curve_points < 10:
            raise ValueError("curve_points must be at least 10")

    @classmethod
    def from_yaml(cls, path: str | Path) -> EvaluationConfig:
        """Load configuration from YAML, rejecting unknown keys."""

        config_path = Path(path)
        with config_path.open(encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError("The YAML root must be a mapping")

        raw = dict(raw)
        business_raw = raw.pop("business", {}) or {}
        if not isinstance(business_raw, dict):
            raise ValueError("business must be a mapping")

        valid_keys = {field.name for field in cls.__dataclass_fields__.values()}
        unknown = set(raw) - valid_keys
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        unknown_business = set(business_raw) - set(BusinessConfig.__dataclass_fields__)
        if unknown_business:
            raise ValueError(f"Unknown business keys: {sorted(unknown_business)}")

        if "prediction_dir" in raw:
            raw["prediction_dir"] = Path(raw["prediction_dir"])
        if "output_dir" in raw:
            raw["output_dir"] = Path(raw["output_dir"])
        if "top_fractions" in raw:
            raw["top_fractions"] = tuple(raw["top_fractions"])
        raw["business"] = BusinessConfig(**business_raw)
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["prediction_dir"] = str(self.prediction_dir)
        result["output_dir"] = str(self.output_dir)
        result["top_fractions"] = list(self.top_fractions)
        return result
