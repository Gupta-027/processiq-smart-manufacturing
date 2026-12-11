"""Manual and CSV predictions reuse the saved preprocessing and model artifacts."""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import SENSOR_COLUMNS, SENSOR_LABELS, SENSOR_UNITS, SAMPLE_PATH
from src.contribution_analysis import sensor_contributions
from src.dashboard import context, page_header, kpis, show_status, display_deviations, chart
from src.io_utils import read_prediction_csv
from src.prediction import predict_cycles
from src.visualization import BLUE

data, history, bundle = context()
page_header("New prediction", "Check sensor readings from a single cycle or upload a batch. Predictions use the saved models.", "QUALITY WORKSPACE")
single, batch = st.tabs(["Single prediction", "Batch prediction"])


def show_result(frame):
    row = frame.iloc[0]
    show_status(row)
    kpis([
        ("Anomaly score", f"{row.anomaly_score:.4f}", f"Isolation Forest; higher = more unusual. Threshold {bundle['thresholds']['isolation_forest']:.4f}."),
        ("Defect probability", f"{row.defect_probability:.1%}", "Uncalibrated Random Forest probability estimate."),
        ("Defect prediction", "At risk" if row.defect_prediction else "No defect predicted", f"Validation-selected threshold {bundle['thresholds']['defect']:.3f}."),
    ])
    contributions = sensor_contributions(row, bundle["profile"])
    st.subheader("Individual parameter deviations")
    display_deviations(contributions)
    left, right = st.columns(2)
    with left, st.container(border=True, key="panel_prediction_contributions"):
        st.subheader("Potential contributing parameters")
        view = contributions.assign(Sensor=contributions.parameter.map(SENSOR_LABELS))
        fig = px.bar(view.sort_values("contribution_pct"),x="contribution_pct",y="Sensor",orientation="h",color_discrete_sequence=[BLUE])
        fig.update_layout(xaxis_title="Squared Z-score contribution (%)")
        chart(fig)
    with right, st.container(border=True, key="panel_prediction_inspection"):
        st.subheader("Suggested investigation")
        for _, item in contributions.loc[contributions.actual_value.notna()].head(3).iterrows():
            st.markdown(f"**{SENSOR_LABELS[item.parameter]}** · {item.status}")
            st.write(item.suggested_inspection)
    st.caption("These shares prioritize statistical deviations; they do not prove root causes or exactly explain Isolation Forest. Normal variation also produces nonzero shares.")


with single:
    st.subheader("Enter production readings")
    st.caption("Defaults use the median of verified normal training cycles. Sensor units appear in each label.")
    with st.form("single_prediction_form"):
        columns = st.columns(2)
        readings = {}
        for i, sensor in enumerate(SENSOR_COLUMNS):
            with columns[i % 2]:
                readings[sensor] = st.number_input(f"{SENSOR_LABELS[sensor]} ({SENSOR_UNITS[sensor]})",
                    min_value=0.0, value=float(bundle["profile"].loc[sensor,"median"]),
                    step=.001 if sensor == "material_moisture_pct" else .1,
                    format="%.3f" if sensor == "material_moisture_pct" else "%.2f", key=f"input_{sensor}")
        submit = st.form_submit_button("Analyze production cycle", type="primary")
    if submit:
        try:
            st.session_state["single_result"] = predict_cycles(pd.DataFrame([readings]), bundle)
        except ValueError as exc:
            st.error(str(exc))
    if "single_result" in st.session_state:
        show_result(st.session_state["single_result"])

with batch:
    st.subheader("Predict from a CSV")
    st.write("Include all 8 sensor columns. Metadata is optional. Blank individual readings use the saved training medians; rows with every sensor missing are rejected.")
    st.download_button("Download sample CSV", SAMPLE_PATH.read_bytes(), "sample_prediction.csv", "text/csv")
    with st.expander("Required columns"):
        st.code(",".join(SENSOR_COLUMNS), language="text")
    uploaded = st.file_uploader("Upload sensor readings", type=["csv"], key="batch_upload")
    try_sample = st.checkbox("Try the sample data", key="batch_sample", help="Use the included CSV when no file is uploaded.")
    source = uploaded.getvalue() if uploaded is not None else SAMPLE_PATH.read_bytes() if try_sample else None
    if source is not None:
        try:
            batch_data = read_prediction_csv(source)
            st.caption(f"Validated {len(batch_data):,} cycles · source: {'uploaded CSV' if uploaded is not None else 'included sample'}")
            st.dataframe(batch_data.head(10), hide_index=True, width="stretch")
            if st.button("Run batch prediction", type="primary"):
                with st.spinner("Analyzing cycles with saved models…"):
                    results = predict_cycles(batch_data, bundle)
                st.session_state["batch_result"] = results
                # Associate results with the exact source; another upload cannot display stale predictions.
                st.session_state["batch_source"] = source
            if st.session_state.get("batch_source") == source and "batch_result" in st.session_state:
                result = st.session_state["batch_result"]
                kpis([
                    ("Cycles analyzed",f"{len(result):,}","Every validated input row received a prediction."),
                    ("Detected anomalies",f"{result.anomaly_prediction.sum():,}","Isolation Forest classifications."),
                    ("Predicted defects",f"{result.defect_prediction.sum():,}","Separate Random Forest classifications."),
                ])
                st.dataframe(result, hide_index=True, width="stretch")
                st.download_button("Download prediction results", result.to_csv(index=False).encode("utf-8"),
                                   "processiq_predictions.csv", "text/csv", type="primary")
                st.caption("The download preserves input columns and includes anomaly status/score, defect status/probability, and the largest raw-sensor statistical deviation.")
        except ValueError as exc:
            st.error(f"Unable to analyze this CSV: {exc}")
    else:
        st.info("Upload a CSV or select Try the sample data to begin.")
