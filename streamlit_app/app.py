"""Streamlit dashboard for held-out uplift model evaluation.

This portfolio demonstration consumes precomputed out-of-sample scores. It does
not infer scores for raw customer records.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import qini_curve, uplift_at_k, decile_uplift_table
from src.business import estimate_policy_economics

st.set_page_config(page_title="Criteo Uplift Evaluation", page_icon="📈", layout="wide")
st.title("Criteo Uplift Modeling — Decision Support")
st.caption("Held-out randomized evaluation • ITT estimand • Scenario economics")
st.info(
    "This dashboard analyzes precomputed holdout scores. The Criteo treatment "
    "flag represents auction eligibility; exposure means an ad was actually "
    "shown. Results below use assignment (ITT), not actual exposure."
)

uploaded = st.file_uploader(
    "Upload model_predictions.parquet or its CSV equivalent",
    type=["parquet", "csv"],
)
default_path = ROOT / "data" / "model_predictions.parquet"

try:
    if uploaded is not None:
        data = (
            pd.read_parquet(uploaded)
            if uploaded.name.lower().endswith(".parquet")
            else pd.read_csv(uploaded)
        )
    elif default_path.exists():
        data = pd.read_parquet(default_path)
        st.caption(f"Loaded local file: {default_path.relative_to(ROOT)}")
    else:
        st.warning(
            "No prediction file found. Run notebooks 03–06, export their Kaggle "
            "prediction artifacts, run python -m src.export_predictions, then "
            "upload the resulting data/model_predictions.parquet here."
        )
        st.stop()

    required = {"conversion", "treatment"}
    missing = required.difference(data.columns)
    if missing:
        st.error(f"Missing required columns: {sorted(missing)}")
        st.stop()

    scores = {
        "Baseline XGBoost (conversion propensity)": "baseline_score",
        "S-Learner": "s_learner",
        "T-Learner": "t_learner",
        "X-Learner": "x_learner",
        "R-Learner": "r_learner",
        "Causal Forest": "causal_forest",
        "Linear DML": "linear_dml",
        "Causal Forest DML": "causal_forest_dml",
        "DragonNet": "dragonnet",
    }
    available = {name: col for name, col in scores.items() if col in data.columns}
    if not available:
        st.error("No recognized model score columns were found in this file.")
        st.stop()

    model_name = st.selectbox("Model to inspect", list(available))
    score_col = available[model_name]
    y = data["conversion"].to_numpy()
    t = data["treatment"].to_numpy()
    score = data[score_col].to_numpy()

    if not set(pd.Series(y).dropna().unique()).issubset({0, 1}):
        st.error("conversion must be binary (0/1).")
        st.stop()
    if not set(pd.Series(t).dropna().unique()).issubset({0, 1}):
        st.error("treatment must be binary (0/1).")
        st.stop()
    if data[["conversion", "treatment", score_col]].isna().any().any():
        st.error("The selected model columns contain missing values.")
        st.stop()

    curve = qini_curve(y, t, score, treatment_probability=float(pd.Series(t).mean()))
    top10 = uplift_at_k(y, t, score, 0.10)
    top20 = uplift_at_k(y, t, score, 0.20)
    auuc = float(np.trapz(curve["model_gain"], curve["fraction_targeted"]))
    qini = float(np.trapz(curve["qini_gap"], curve["fraction_targeted"]))

    a, b, c, d = st.columns(4)
    a.metric("Holdout users", f"{len(data):,}")
    b.metric("Treatment assignment", f"{pd.Series(t).mean():.1%}")
    c.metric("AUUC", f"{auuc:,.2f}")
    d.metric("Qini coefficient", f"{qini:,.2f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Cumulative incremental gain")
        qini_plot = px.line(
            curve, x="fraction_targeted", y=["model_gain", "random_gain"],
            labels={"fraction_targeted": "Population targeted",
                    "value": "Estimated incremental conversions", "variable": "Curve"},
        )
        st.plotly_chart(qini_plot, use_container_width=True)
    with right:
        st.subheader("Observed lift in selected groups")
        lift_frame = pd.DataFrame([
            {"Targeted share": "Top 10%", "Lift (pp)": top10["uplift_pp"],
             "95% CI lower": top10["ci_lower"] * 100, "95% CI upper": top10["ci_upper"] * 100},
            {"Targeted share": "Top 20%", "Lift (pp)": top20["uplift_pp"],
             "95% CI lower": top20["ci_lower"] * 100, "95% CI upper": top20["ci_upper"] * 100},
        ])
        st.dataframe(lift_frame, hide_index=True, use_container_width=True)

    st.subheader("Uplift by score decile")
    deciles = decile_uplift_table(y, t, score)
    decile_plot = px.bar(
        deciles, x="decile", y="observed_uplift_pp",
        labels={"decile": "Decile (D10 = highest score)",
                "observed_uplift_pp": "Observed ITT lift (pp)"},
    )
    decile_plot.add_hline(y=0, line_dash="dash")
    st.plotly_chart(decile_plot, use_container_width=True)
    st.dataframe(deciles, hide_index=True, use_container_width=True)

    st.subheader("Campaign economics — editable assumptions")
    col1, col2, col3 = st.columns(3)
    with col1:
        target_fraction = st.slider("Population to target", 0.05, 1.0, 0.20, 0.05)
    with col2:
        margin = st.number_input("Contribution margin per conversion", min_value=0.0, value=30.0, step=1.0)
    with col3:
        contact_cost = st.number_input("Average cost per selected user", min_value=0.0, value=0.01, step=0.01, format="%.3f")

    economics = estimate_policy_economics(
        y, t, score, target_fraction=target_fraction,
        contribution_margin_per_conversion=margin,
        average_ad_cost_per_targeted_user=contact_cost,
    )
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Estimated incremental conversions", f'{economics["estimated_incremental_conversions"]:,.1f}')
    e2.metric("Estimated media cost", f'{economics["estimated_media_cost"]:,.2f}')
    e3.metric("Estimated net contribution", f'{economics["estimated_net_incremental_profit"]:,.2f}')
    roi = economics["estimated_roi"]
    e4.metric("Scenario ROI", "N/A" if pd.isna(roi) else f"{roi:.1%}")

    st.caption(
        f'Observed selected-segment ITT lift: {economics["uplift_pp"]:+.4f} pp '
        f'(approx. 95% CI {economics["ci_lower"]*100:+.4f} to '
        f'{economics["ci_upper"]*100:+.4f} pp). '
        f'Break-even cost per selected user: '
        f'{economics["break_even_ad_cost_per_targeted_user"]:.4f}.'
    )
    st.warning(
        "Scenario output only. Monetary assumptions are not provided by Criteo. "
        "The subgroup estimate can be noisy for rare conversions. Validate with "
        "a new randomized campaign before using this for budget allocation."
    )
except Exception as exc:
    st.exception(exc)
