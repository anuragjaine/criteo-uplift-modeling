"""Streamlit dashboard for exploratory uplift and targeting-policy analysis."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from criteo_uplift.business import evaluate_policy, policy_curve  # noqa: E402
from criteo_uplift.config import BusinessConfig  # noqa: E402
from criteo_uplift.demo import make_synthetic_predictions  # noqa: E402
from criteo_uplift.evaluation import Ranking, UpliftMetricCalculator  # noqa: E402
from criteo_uplift.io import (  # noqa: E402
    MODEL_LABELS,
    load_combined_predictions,
)

st.set_page_config(page_title="Criteo Uplift Policy Lab", page_icon="🎯", layout="wide")


@st.cache_data(show_spinner=False)
def demo_data() -> pd.DataFrame:
    data = make_synthetic_predictions(n_users=20_000, random_state=42, base_logit=-2.5)
    data["split"] = "evaluation"
    return data


@st.cache_data(show_spinner=False)
def uploaded_data(content: bytes) -> pd.DataFrame:
    # Validate through the same schema checks used by the pipeline.
    with tempfile.NamedTemporaryFile(suffix=".parquet") as handle:
        handle.write(content)
        handle.flush()
        return load_combined_predictions(handle.name)


def local_data(path: Path) -> pd.DataFrame:
    return load_combined_predictions(path)


def optional_positive(value: float) -> float | None:
    return float(value) if value > 0 else None


def display_number(value: float | None, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "NA"
    return f"{value:,.{digits}f}"


def main() -> None:
    st.title("🎯 Criteo Uplift Policy Lab")
    st.caption(
        "Exploratory held-out analysis and targeting-policy simulation — "
        "not live ad serving, causal proof, or realized campaign ROI."
    )

    st.sidebar.header("Data source")
    default_path = ROOT / "reports/generated/evaluation_predictions.parquet"
    source_options = ["Synthetic demo", "Upload combined Parquet"]
    if default_path.exists():
        source_options.append("Local generated file")
    source = st.sidebar.radio("Source", source_options)
    is_demo = source == "Synthetic demo"

    try:
        if is_demo:
            data = demo_data()
            st.warning(
                "SYNTHETIC DEMO: these rows are generated for software testing. "
                "They are not Criteo data and must not be used as project results."
            )
        elif source == "Upload combined Parquet":
            uploaded = st.sidebar.file_uploader("evaluation_predictions.parquet", type=["parquet"])
            if uploaded is None:
                st.info(
                    "Upload the combined file produced by Notebook 07, or choose the "
                    "synthetic demo to explore the interface."
                )
                st.stop()
            data = uploaded_data(uploaded.getvalue())
        else:
            data = local_data(default_path)
    except Exception as exc:
        st.error(f"Could not load predictions: {exc}")
        st.stop()

    if "split" in data and (data["split"] == "evaluation").any():
        data = data.loc[data["split"] == "evaluation"].copy()
    models = [column for column in MODEL_LABELS if column in data.columns]
    if not models:
        st.error("No recognized model-score columns found.")
        st.stop()

    default_model = models[0]
    metadata_path = ROOT / "reports/generated/run_metadata.json"
    if metadata_path.exists() and not is_demo:
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("selected_model") in models:
                default_model = metadata["selected_model"]
        except (OSError, json.JSONDecodeError):
            pass

    st.sidebar.header("Policy settings")
    model = st.sidebar.selectbox(
        "Model score",
        models,
        index=models.index(default_model),
        format_func=lambda value: MODEL_LABELS[value],
    )
    fraction = st.sidebar.slider("Requested fraction targeted", 0.01, 1.0, 0.10, 0.01)
    st.sidebar.subheader("Optional business assumptions")
    st.sidebar.caption("Enter 0 when an assumption is unavailable; no ROI will be inferred.")
    cost = st.sidebar.number_input("Cost per targeted user", min_value=0.0, value=0.0, step=0.01)
    conversion_value = st.sidebar.number_input(
        "Value per incremental conversion", min_value=0.0, value=0.0, step=1.0
    )
    currency = st.sidebar.text_input("Currency", value="USD")
    budget = st.sidebar.number_input("Optional total budget (0 = none)", min_value=0.0, value=0.0)
    business = BusinessConfig(
        cost_per_target=optional_positive(cost),
        value_per_incremental_conversion=optional_positive(conversion_value),
        currency=currency,
        budget=optional_positive(budget),
    )

    try:
        ranking = Ranking(
            data["conversion"].to_numpy(),
            data["treatment"].to_numpy(),
            data[model].to_numpy(),
        )
        calculator = UpliftMetricCalculator(
            data["conversion"].to_numpy(), data["treatment"].to_numpy()
        )
        metrics = calculator.evaluate_ranking(ranking)
        result = evaluate_policy(ranking, fraction, business)
        curve = policy_curve(ranking, np.linspace(0.01, 1, 50), business)
        deciles = ranking.deciles()
        curves = calculator.curve_frame(ranking, max_points=1_000)
    except Exception as exc:
        st.error(f"Could not evaluate this data: {exc}")
        st.stop()

    st.subheader("Selected policy")
    columns = st.columns(4)
    columns[0].metric("Users targeted", f"{result.targeted_users:,}")
    columns[1].metric("Observed uplift (pp)", display_number(result.uplift_pp, 4))
    columns[2].metric("Incremental conversions", display_number(result.incremental_conversions, 2))
    columns[3].metric("Normalized Qini", display_number(metrics["qini_coefficient"], 4))
    columns = st.columns(4)
    columns[0].metric("Normalized AUUC", display_number(metrics["auuc"], 4))
    columns[1].metric(
        "Treatment rate in top-k", display_number(result.treatment_conversion_rate, 4)
    )
    columns[2].metric("Control rate in top-k", display_number(result.control_conversion_rate, 4))
    if result.budget_constrained:
        columns[3].warning("Budget cap applied")
    else:
        columns[3].metric("Budget cap applied", "No")

    if business.monetary_enabled:
        monetary_columns = st.columns(4)
        monetary_columns[0].metric(f"Ad cost ({currency})", display_number(result.ad_cost, 2))
        monetary_columns[1].metric(
            f"Incremental value ({currency})", display_number(result.incremental_value, 2)
        )
        monetary_columns[2].metric(
            f"Net value ({currency})", display_number(result.net_incremental_value, 2)
        )
        roi_text = display_number(result.roi_percent, 2)
        monetary_columns[3].metric("ROI", f"{roi_text}%" if roi_text != "NA" else "NA")
    else:
        st.info(
            "Monetary ROI is hidden because cost and conversion-value assumptions are incomplete."
        )

    policy_tab, decile_tab, curve_tab, data_tab = st.tabs(
        ["Policy curve", "Deciles", "Qini / uplift curves", "Data and limitations"]
    )
    with policy_tab:
        st.line_chart(
            curve.set_index("evaluated_fraction")[["incremental_conversions"]],
            x_label="Evaluated fraction targeted",
            y_label="Estimated incremental conversions",
        )
        if business.monetary_enabled:
            st.line_chart(
                curve.set_index("evaluated_fraction")[["net_incremental_value"]],
                x_label="Evaluated fraction targeted",
                y_label=f"Net incremental value ({currency})",
            )
        st.dataframe(pd.DataFrame([result.to_dict()]), width="stretch")
    with decile_tab:
        st.caption(
            "Decile 1 contains the highest scores. Inspect group counts before interpreting uplift."
        )
        st.bar_chart(deciles.set_index("decile")[["uplift_pp"]])
        st.dataframe(deciles, width="stretch")
    with curve_tab:
        st.line_chart(
            curves.set_index("fraction")[["qini_per_user", "qini_random"]],
            x_label="Fraction targeted",
            y_label="Qini per user",
        )
        st.line_chart(
            curves.set_index("fraction")[["uplift_per_user", "uplift_random"]],
            x_label="Fraction targeted",
            y_label="Incremental conversion rate",
        )
    with data_tab:
        summary = pd.DataFrame(
            {
                "metric": ["Rows", "Treatment rate", "Conversion rate", "Data type"],
                "value": [
                    f"{len(data):,}",
                    f"{data['treatment'].mean():.4%}",
                    f"{data['conversion'].mean():.4%}",
                    "Synthetic demonstration" if is_demo else "User-supplied holdout predictions",
                ],
            }
        )
        st.dataframe(summary, width="stretch")
        st.markdown(
            """
            **Limitations**
            - The original holdout was inspected during model development; results are exploratory.
            - Row-bootstrap intervals in Notebook 07 quantify sampling variability,
              not all causal uncertainty.
            - Normalized Qini/AUUC can be unstable when perfect-model denominators are near zero.
            - Predicted uplift sign alone does not prove a user is persuadable or do-not-disturb.
            - Monetary outputs are scenario calculations under the entered assumptions,
              not measured ROI.
            """
        )


if __name__ == "__main__":
    main()
