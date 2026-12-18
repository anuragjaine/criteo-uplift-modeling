"""Report serialization and plots for evaluation outputs."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def json_safe(value: Any) -> Any:
    """Convert numpy/pandas/dataclass values to strict JSON-compatible objects."""

    if is_dataclass(value):
        return json_safe(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: str | Path, payload: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")


def _save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_curves(
    curves: dict[str, pd.DataFrame],
    selected_model: str,
    output_dir: str | Path,
) -> None:
    output = Path(output_dir)
    models = [selected_model] + sorted(model for model in curves if model != selected_model)
    for column, random_column, filename, title, ylabel in (
        (
            "qini_per_user",
            "qini_random",
            "qini_curves.png",
            "Qini curves — exploratory holdout",
            "Cumulative Qini per user",
        ),
        (
            "uplift_per_user",
            "uplift_random",
            "uplift_curves.png",
            "Uplift curves — exploratory holdout",
            "Cumulative incremental conversion rate",
        ),
    ):
        fig, ax = plt.subplots(figsize=(11, 6))
        for model in models:
            frame = curves[model]
            selected = model == selected_model
            ax.plot(
                frame["fraction"],
                frame[column],
                label=model,
                linewidth=2.6 if selected else 1.2,
                alpha=1 if selected else 0.72,
            )
        reference = curves[selected_model]
        ax.plot(
            reference["fraction"],
            reference[random_column],
            "k--",
            linewidth=1.4,
            label="Random expectation",
        )
        ax.axhline(0, color="grey", linewidth=0.7)
        ax.set(title=title, xlabel="Fraction of users targeted", ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, ncol=2)
        _save_figure(fig, output / "figures" / filename)


def plot_deciles(selected_deciles: pd.DataFrame, output_dir: str | Path) -> None:
    output = Path(output_dir)
    frame = selected_deciles.sort_values("decile")
    values = frame["uplift_pp"].to_numpy(dtype=float)
    colors = [
        "#777777" if not np.isfinite(value) else "#2E8B57" if value >= 0 else "#C0392B"
        for value in values
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    yerr = None
    if {"uplift_pp_ci_lower", "uplift_pp_ci_upper"}.issubset(frame.columns):
        lower = frame["uplift_pp_ci_lower"].to_numpy(dtype=float)
        upper = frame["uplift_pp_ci_upper"].to_numpy(dtype=float)
        if np.isfinite(lower).any() and np.isfinite(upper).any():
            yerr = np.vstack([np.maximum(0, values - lower), np.maximum(0, upper - values)])
    ax.bar(frame["decile"].astype(str), values, color=colors, yerr=yerr, capsize=3)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(
        title="Observed uplift by score decile — decile 1 is highest scored",
        xlabel="Score decile",
        ylabel="Treatment − control conversion rate (pp)",
    )
    ax.grid(axis="y", alpha=0.2)
    _save_figure(fig, output / "figures" / "selected_model_deciles.png")


def plot_policy_curve(policy: pd.DataFrame, output_dir: str | Path, filename: str) -> None:
    output = Path(output_dir)
    frame = policy.sort_values("evaluated_fraction")
    monetary = "net_incremental_value" in frame and frame["net_incremental_value"].notna().any()
    fig, axes = plt.subplots(1, 2 if monetary else 1, figsize=(13 if monetary else 7, 5))
    axes = np.atleast_1d(axes)
    axes[0].plot(frame["evaluated_fraction"], frame["incremental_conversions"], marker="o")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set(
        title="Estimated incremental conversions",
        xlabel="Evaluated fraction targeted",
        ylabel="Incremental conversions",
    )
    axes[0].grid(alpha=0.2)
    if monetary:
        axes[1].plot(frame["evaluated_fraction"], frame["net_incremental_value"], marker="o")
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].set(
            title="Illustrative net value under supplied assumptions",
            xlabel="Evaluated fraction targeted",
            ylabel="Net incremental value",
        )
        axes[1].grid(alpha=0.2)
    fig.suptitle("Exploratory targeting-policy simulation — not realized campaign ROI")
    fig.tight_layout()
    _save_figure(fig, output / "figures" / filename)


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    headers = [column.replace("_", " ") for column in columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                values.append("NA")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.5g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_summary(
    path: str | Path,
    metadata: dict[str, Any],
    evaluation_metrics: pd.DataFrame,
    selected_model: str,
    policy_summary: pd.DataFrame,
) -> None:
    metric_columns = ["model", "qini_coefficient", "auuc", "ate_pp"]
    metric_columns += [
        column
        for column in evaluation_metrics
        if column.startswith("uplift_at_") and column.endswith("_pp")
    ]
    metric_columns += ["validation_rank", "selected_on_validation"]
    metric_columns = [column for column in metric_columns if column in evaluation_metrics]
    display = evaluation_metrics.sort_values("validation_rank", na_position="last")

    lines = [
        "# Criteo uplift evaluation summary",
        "",
        "> **Exploratory existing-holdout analysis.** This is not a pristine confirmatory",
        "> experiment and not realized campaign ROI. See `docs/methodology.md`.",
        "",
        f"- Total supplied rows: **{metadata['rows_total']:,}**",
        f"- Validation rows: **{metadata['rows_validation']:,}**",
        f"- Final evaluation rows: **{metadata['rows_evaluation']:,}**",
        f"- Model selected on validation Qini: **{selected_model}**",
        f"- Bootstrap replicates requested/successful: **{metadata['bootstrap']['requested']}/"
        f"{metadata['bootstrap']['successful']}**",
        f"- Business status: **{metadata['business_status']}**",
        "",
        "## Final evaluation metrics",
        "",
        _markdown_table(display, metric_columns),
        "",
        "Normalized Qini/AUUC can be unstable when the perfect-model denominator is near zero.",
        "Inspect raw areas, curves, decile counts, and intervals alongside the normalized scores.",
        "",
        "## Selected-model policy estimates",
        "",
    ]
    policy_columns = [
        column
        for column in (
            "requested_fraction",
            "targeted_users",
            "n_treated",
            "n_control",
            "uplift_pp",
            "incremental_conversions",
            "ad_cost",
            "incremental_value",
            "net_incremental_value",
            "roi_percent",
        )
        if column in policy_summary
    ]
    lines += [_markdown_table(policy_summary, policy_columns), ""]
    lines += [
        "Monetary values are calculated only from the supplied assumptions. Missing assumptions",
        "produce incremental-outcome estimates only; no ROI is inferred.",
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
