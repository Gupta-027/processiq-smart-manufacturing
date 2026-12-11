"""Compare independent detectors for one historical cycle."""
import pandas as pd
import plotly.express as px
import streamlit as st

from config import SENSOR_COLUMNS, SENSOR_LABELS
from src.contribution_analysis import sensor_contributions
from src.dashboard import (context, page_header, kpis, select_cycle, show_status,
                           display_deviations, chart, sensor_trend)
from src.visualization import normalized_comparison, GREEN, RED

data, history, bundle = context()
page_header("Anomaly detection", "Inspect a production cycle against the verified normal operating profile.")
row = select_cycle(data, "detection_cycle")
st.caption(f"{row.machine_id} · {row.timestamp:%d %b %Y, %H:%M:%S} · Simulated truth: {row.anomaly_type}")
show_status(row)
threshold = st.slider("Individual sensor |Z| warning threshold", min_value=1.0, max_value=5.0,
                      value=3.0, step=.1, help="Changes this statistical view only. Saved PCA, Isolation Forest and defect thresholds stay fixed.")
contributions = sensor_contributions(row, bundle["profile"], threshold=threshold)
kpis([
    ("Z-score baseline", "Abnormal" if row.z_score >= threshold else "Normal", f"Max |Z| = {row.z_score:.3f}; current view threshold {threshold:.1f}."),
    ("PCA reconstruction error", f"{row.pca_error:.4f}", f"{'Abnormal' if row.pca_prediction else 'Normal'}; threshold {bundle['thresholds']['pca']:.5f}."),
    ("Isolation Forest score", f"{row.anomaly_score:.4f}", f"{'Abnormal' if row.anomaly_prediction else 'Normal'}; threshold {bundle['thresholds']['isolation_forest']:.5f}. Higher = more unusual."),
    ("Defect probability", f"{row.defect_probability:.1%}", "Separate Random Forest output; not a calibrated probability guarantee."),
])
st.write("")
with st.container(border=True, key="panel_deviations"):
    st.subheader("Sensor readings and deviations")
    display_deviations(contributions)
    st.caption("Missing readings keep a Missing status. Saved ML pipelines impute them using their own training medians.")
left, right = st.columns([1.1, 1])
with left, st.container(border=True, key="panel_comparison"):
    st.subheader("Actual vs normal reference")
    chart(normalized_comparison(row, bundle["profile"], SENSOR_COLUMNS, SENSOR_LABELS))
    st.caption("Values are expressed as a percentage of each sensor’s historical normal mean; physical units differ.")
with right, st.container(border=True, key="panel_pca_errors"):
    st.subheader("PCA reconstruction errors")
    frame = data.assign(Ground_truth=data.is_anomaly.map({0:"Normal",1:"Abnormal"}))
    fig = px.histogram(frame, x="pca_error", color="Ground_truth", nbins=45,
                       barmode="overlay", opacity=.65, color_discrete_map={"Normal":GREEN,"Abnormal":RED},
                       labels={"pca_error":"Reconstruction MSE", "Ground_truth":"Simulated truth"})
    fig.add_vline(x=bundle["thresholds"]["pca"], line_color=RED, line_dash="dash")
    chart(fig)
    st.caption(f"Threshold: {bundle['thresholds']['pca']:.5f}, set from the 99th percentile of normal validation errors.")
with st.expander("Normal operating ranges and complete reference statistics"):
    st.caption(f"Built from {bundle['metadata']['normal_training_count']:,} verified normal training cycles. Percentile limits are the 1st and 99th percentiles, not certified engineering limits.")
    st.dataframe(bundle["profile"].rename(index=SENSOR_LABELS), width="stretch")
with st.container(border=True, key="panel_machine_history"):
    st.subheader("Machine sensor history")
    sensor = st.selectbox("Sensor trend", SENSOR_COLUMNS, format_func=lambda s:SENSOR_LABELS[s], key="detect_trend")
    machine_data = data.loc[data.machine_id == row.machine_id]
    sensor_trend(machine_data, sensor, row.timestamp)
st.info("Isolation Forest isolates unusual observations with random splits. Points isolated in fewer splits receive higher anomaly scores. Z-scores and PCA are separate statistical checks.")
