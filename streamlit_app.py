"""Streamlit dashboard for the London crime hotspot forecast.

Run from the project root:  streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import METRICS_PATH, MODEL_PATH, FORECASTS_PATH  # noqa: E402

st.set_page_config(
    page_title="Hotspot Forecast | London", page_icon="🚓", layout="wide"
)

FEATURE_HELP = {
    "lag_1": "Crimes in this cell last month — persistence and repeat victimisation.",
    "lag_2": "Crimes two months ago.",
    "lag_3": "Crimes three months ago.",
    "roll_3": "Average of the previous three months.",
    "roll_6": "Average of the previous six months — the cell's baseline level.",
    "roll_12": "Average of the previous twelve months — longer-term level.",
    "roll_std_6": "Volatility of recent counts; high values mean an unstable cell.",
    "trend": "Last month minus the six-month average: is the cell heating up?",
    "hist_mean": "Running mean of all earlier months.",
    "neighbour_lag_1": "Crime in the eight adjacent cells last month — near-repeat spillover.",
    "dist_to_centre_km": "Distance from Charing Cross, a proxy for city-centre activity.",
    "month_num": "Calendar time index, allowing long-run trends to be learned.",
    "sin_month": "Seasonality (sine component).",
    "cos_month": "Seasonality (cosine component).",
    "year": "Calendar year.",
    "lat": "Cell latitude.",
    "lon": "Cell longitude.",
    "grid_i": "Grid row.",
    "grid_j": "Grid column.",
}


@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_forecasts(path, modified):
    return pd.read_csv(path, dtype={"cell_id": str, "month": str})


@st.cache_data
def load_metrics(path, modified):
    return json.loads(Path(path).read_text())


artifact = load_artifact()
if artifact is None or not FORECASTS_PATH.exists():
    st.error(
        "Model artefacts are missing. From the project root run "
        "`python -m src.train` first."
    )
    st.stop()

forecasts = load_forecasts(FORECASTS_PATH, FORECASTS_PATH.stat().st_mtime)
metrics = load_metrics(METRICS_PATH, METRICS_PATH.stat().st_mtime)
holdout = metrics["holdout"]
naive = metrics["recent_hotspots_baseline"]

st.title("London Crime Hotspot Forecast")
st.caption(
    "Predicting which 250m grid cells will have the most street crime next month, "
    "using open data from data.police.uk. Built as a decision-support demonstrator — "
    "not a tool for targeting individuals."
)

overview = st.columns(4)
overview[0].metric("Model", metrics["model"])
overview[1].metric("Holdout PR-AUC", f"{holdout['pr_auc']:.3f}")
overview[2].metric(
    "Crime captured in top 20% of cells", f"{holdout['capture_top_20pct']:.1%}"
)
overview[3].metric(
    "Precision vs patrol rule",
    f"{holdout['precision']:.1%} vs {naive['precision']:.1%}",
    help="Higher precision means fewer wasted patrols for a similar share of crime captured.",
)

tab_map, tab_perf, tab_drivers, tab_ethics = st.tabs(
    ["🗺️ Forecast map", "📊 Model performance", "🔍 Risk drivers", "⚖️ Method & ethics"]
)

with tab_map:
    st.subheader("Where is crime likely to concentrate?")
    months = sorted(forecasts["month"].unique())
    selected_month = st.selectbox(
        "Forecast month", months, index=len(months) - 1,
        help="The final month is a genuine out-of-sample forecast: no crime counts "
             "for that month were used to build the features.",
    )
    month_data = forecasts[forecasts["month"] == selected_month].copy()
    risk_floor = st.slider(
        "Only show cells with predicted risk above", 0.0, 1.0, 0.0, 0.01
    )
    month_data = month_data[month_data["probability"] >= risk_floor]

    map_data = month_data.rename(columns={"lat": "latitude", "lon": "longitude"})
    map_data["size"] = 30 + 350 * map_data["probability"] ** 2
    map_data["color"] = np.where(
        map_data["predicted_hotspot"] == 1, "#d62728", "#2ca02c"
    )

    if map_data.empty:
        st.info("No cells above this risk threshold. Lower the slider to see more.")
    else:
        st.map(
            map_data[["latitude", "longitude", "size", "color"]], zoom=12
        )
        st.caption(
            "🔴 predicted hotspot (top-risk cells) · 🟢 lower-risk cell · "
            "circle size = predicted probability"
        )

    left, right = st.columns([1.1, 1])
    with left:
        st.markdown("#### Top 10 cells this month")
        display = month_data.head(10)[
            ["cell_id", "lat", "lon", "probability", "lag_1", "target_count"]
        ].rename(
            columns={
                "cell_id": "Cell", "lat": "Lat", "lon": "Lon",
                "probability": "Risk", "lag_1": "Last month",
                "target_count": "Actual crimes",
            }
        )
        st.dataframe(
            display.style.format(
                {"Lat": "{:.4f}", "Lon": "{:.4f}", "Risk": "{:.1%}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
    with right:
        st.markdown("#### Crime volume over time")
        observed = forecasts[~forecasts["is_future"]]
        monthly = observed.groupby("month")["target_count"].sum()
        st.line_chart(monthly, height=260)
        st.caption(
            f"Study area total. Hotspot = more than "
            f"{float(metrics['hotspot_definition'].split()[2]):.0f} crimes in a "
            "cell/month during the training period."
        )

with tab_perf:
    st.subheader("Does the forecast beat a simple patrol rule?")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("ROC-AUC", f"{holdout['roc_auc']:.3f}")
    col2.metric("F1", f"{holdout['f1']:.3f}")
    col3.metric("Precision", f"{holdout['precision']:.1%}")
    col4.metric("Recall", f"{holdout['recall']:.1%}")

    st.markdown(
        f"**Holdout:** {metrics['months']['test'][0]} to {metrics['months']['test'][-1]} "
        f"({len(metrics['months']['test'])} months). The model and decision threshold "
        f"were chosen using earlier months only; the holdout was never used for training "
        f"or tuning. Decision threshold: **{metrics['threshold']:.2f}**."
    )

    perf_left, perf_right = st.columns([1.2, 1])
    with perf_left:
        st.markdown("#### Model comparison (validation months)")
        st.dataframe(
            pd.DataFrame(metrics["validation_leaderboard"]).style.format(
                {
                    "roc_auc": "{:.3f}", "pr_auc": "{:.3f}", "f1@0.50": "{:.3f}",
                    "capture_top_20pct": "{:.1%}",
                },
                na_rep="—",
            ),
            hide_index=True,
            use_container_width=True,
        )
    with perf_right:
        st.markdown("#### Model vs simple patrol rule")
        comparison = pd.DataFrame(
            {
                "Strategy": ["Hotspot model", "Recent-hotspots rule"],
                "Precision": [holdout["precision"], naive["precision"]],
                "Recall": [holdout["recall"], naive["recall"]],
                "F1": [holdout["f1"], naive["f1"]],
                "Crime captured": [
                    holdout["capture_top_20pct"], naive["capture_top_20pct"]
                ],
            }
        ).set_index("Strategy")
        st.dataframe(
            comparison.style.format(
                {
                    "Precision": "{:.1%}",
                    "Recall": "{:.1%}",
                    "F1": "{:.3f}",
                    "Crime captured": "{:.1%}",
                }
            ),
            use_container_width=True,
        )
        st.caption(
            f"Hotspots are highly persistent places, so the simple rule captures "
            f"almost as much crime ({naive['capture_top_20pct']:.1%} vs "
            f"{holdout['capture_top_20pct']:.1%}). The model's advantage is "
            f"{holdout['precision_gain_vs_recent_hotspots']:.1%} higher precision — "
            f"fewer patrols sent to quiet cells. Top 10% of cells capture "
            f"{holdout['capture_top_10pct']:.1%} of crime."
        )

    cm = holdout["confusion_matrix"]
    st.markdown("#### Confusion matrix on the holdout")
    st.dataframe(
        pd.DataFrame(
            [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
            index=["Actual: not hotspot", "Actual: hotspot"],
            columns=["Predicted: not hotspot", "Predicted: hotspot"],
        ),
        use_container_width=True,
    )

with tab_drivers:
    st.subheader("What makes a cell high risk?")
    st.markdown(
        "Permutation importance measures how much holdout ROC-AUC drops when a "
        "feature is shuffled. It is model behaviour, not a causal claim about crime."
    )
    importance = pd.DataFrame(artifact["importance"]).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance["feature"], importance["importance"],
            xerr=importance["std"], color="#4c78a8", alpha=0.85)
    ax.set_xlabel("Drop in ROC-AUC when shuffled")
    ax.set_title("Permutation importance (holdout months)")
    fig.tight_layout()
    st.pyplot(fig)

    st.markdown("#### Feature glossary")
    glossary = pd.DataFrame(
        [
            {"Feature": name, "Meaning": FEATURE_HELP.get(name, "Crime history for "
             + name.replace("_", " ") + ".")}
            for name in artifact["features"]
        ]
    )
    st.dataframe(glossary, hide_index=True, use_container_width=True)

with tab_ethics:
    st.subheader("Method, limitations and responsible use")
    st.markdown(
        """
        **How this works**

        - **Data:** street-level recorded crime from the
          [Police API](https://data.police.uk/docs/method/crime-street/), aggregated
          to 250m cells and month/cell/category counts. Locations are deliberately
          approximated by the publisher; no individual crime records are stored here.
        - **Target:** a cell is a "hotspot" if it records more crimes in a month than
          the 80th percentile of the training period.
        - **Leakage control:** every feature uses only months *before* the month being
          forecast. Models and the decision threshold were selected on validation
          months, then evaluated once on a final chronological holdout.
        - **Baseline:** the obvious strategy — patrol last month's busiest cells — is
          included so the reported improvement is meaningful.

        **What this must not be used for**

        Recorded crime is not the same as crime. Reporting rates vary by neighbourhood
        and over time, so the model partly learns where police *record* crime. Hotspot
        policing can create feedback loops: more patrols produce more detected crime,
        which then produces higher risk scores. This dashboard is intended for
        *resource-allocation discussion*, never for stop-and-search decisions,
        individual suspicion, or enforcement against a person. It says nothing about
        why crime occurs there, and group-level patterns must not be applied to
        individuals (the ecological fallacy). Any real deployment would require
        fairness audits, community oversight and a process for measuring harm.
        """
    )
    st.info(
        "This is a portfolio demonstrator built to show ML, data engineering and "
        "crime-science domain awareness together — not an operational policing tool."
    )

st.caption(
    "Data: data.police.uk (Open Government Licence). "
    "Model, features and evaluation: see README.md for full methodology."
)
