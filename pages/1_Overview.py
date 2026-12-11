"""Production overview; all figures reflect the current filters and saved models."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import SENSOR_COLUMNS, SENSOR_LABELS
from src.dashboard import context, page_header, kpis, chart
from src.statistical_analysis import z_scores
from src.visualization import BLUE, GREEN, RED

data, history, bundle = context()
page_header("Production overview", "A clear view of process health, unusual cycles and predicted quality risk.")
if data.empty:
    st.info("No production cycles match your filters. Choose another machine or date range.")
    st.stop()
anomalies = int(data.anomaly_prediction.sum())
defects = int(data.defect_prediction.sum())
kpis([
    ("Total production cycles", f"{len(data):,}", "Historical cycles in the selected machines and dates."),
    ("Normal production cycles", f"{len(data)-anomalies:,}", "Cycles classified normal by Isolation Forest."),
    ("Detected anomalies", f"{anomalies:,}", "Saved Isolation Forest threshold selected on validation data."),
    ("Predicted defects", f"{defects:,}", "Random Forest defect predictions; distinct from anomalies."),
])
st.write("")
left, right = st.columns([2.1, 1])
with left, st.container(border=True, key="panel_production"):
    st.subheader("Production activity")
    st.caption("Six-hour cycle volumes · Isolation Forest classifications")
    hourly = data.set_index("timestamp").resample("6h").agg(
        cycles=("cycle_id", "count"), abnormal=("anomaly_prediction", "sum"))
    fig = go.Figure()
    fig.add_bar(x=hourly.index, y=hourly.cycles-hourly.abnormal, name="Normal", marker_color=BLUE)
    fig.add_bar(x=hourly.index, y=hourly.abnormal, name="Abnormal", marker_color=RED)
    fig.update_layout(barmode="stack", yaxis_title="Production cycles", height=340)
    chart(fig)
with right, st.container(border=True, key="panel_health"):
    st.subheader("Process health")
    st.caption("Model predictions in the selected period")
    fig = go.Figure(go.Pie(labels=["Normal", "Abnormal"],
                          values=[len(data)-anomalies, anomalies], hole=.76,
                          marker_colors=[BLUE, RED], textinfo="none",
                          hovertemplate="%{label}: %{value:,}<extra></extra>"))
    fig.add_annotation(text=f"<b>{100*anomalies/len(data):.1f}%</b><br>anomaly rate",
                        x=.5, y=.5, showarrow=False, font_size=19)
    fig.update_layout(height=340, legend=dict(orientation="h"))
    chart(fig)

warning_counts = (z_scores(data, bundle["profile"]).abs() >= bundle["thresholds"]["z_score"]).sum()
top_sensor = SENSOR_LABELS[warning_counts.idxmax()] if warning_counts.max() else "No warnings"
a, b, c = st.columns([1, 1.25, 1.3])
with a, st.container(border=True, key="panel_rate"):
    st.subheader("Anomaly rate")
    st.markdown(f"### {anomalies / len(data):.1%}")
    st.caption("Isolation Forest · current filters")
with b, st.container(border=True, key="panel_top_sensor"):
    st.subheader("Most frequently abnormal sensor")
    st.markdown(f"**{top_sensor}**")
    st.caption(f"{int(warning_counts.max()):,} individual |Z| ≥ 3 warnings across selected cycles")
with c, st.container(border=True, key="panel_snapshot"):
    st.subheader("Historical snapshot")
    st.markdown(f"**{data.timestamp.min():%d %b %Y} – {data.timestamp.max():%d %b %Y}**")
    st.caption(f"{data.machine_id.nunique()} machines · saved models · no live sensor feed")

st.write("")
with st.container(border=True, key="panel_recent"):
    col1, col2 = st.columns([4, 1])
    col1.subheader("Recent anomalies")
    col1.caption("Latest cycles flagged by Isolation Forest. Defect probability comes from Random Forest.")
    col2.page_link("pages/3_Anomaly_Detection.py", label="Inspect a cycle", icon=":material/arrow_forward:")
    recent = data.loc[data.anomaly_prediction == 1].sort_values("timestamp", ascending=False).head(12)
    if recent.empty:
        st.success("No cycles were flagged in this period.")
    else:
        view = recent[["cycle_id", "timestamp", "machine_id", "anomaly_score", "defect_probability", "top_contributing_parameter"]].copy()
        view["top_contributing_parameter"] = view.top_contributing_parameter.map(SENSOR_LABELS)
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "cycle_id":"Cycle", "timestamp":st.column_config.DatetimeColumn("Time",format="DD MMM, HH:mm"),
            "machine_id":"Machine", "anomaly_score":st.column_config.NumberColumn("Anomaly score",format="%.3f"),
            "defect_probability":st.column_config.ProgressColumn("Defect probability",min_value=0,max_value=1,format="%.2f"),
            "top_contributing_parameter":"Largest statistical deviation"})
st.caption("Historical views include training, validation and test cycles. Use Model Performance for held-out evaluation.")
