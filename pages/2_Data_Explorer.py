"""Inspect source data with explicit simulated ground truth labels."""
import plotly.express as px
import streamlit as st

from config import SENSOR_COLUMNS, SENSOR_LABELS, SENSOR_UNITS
from src.dashboard import context, page_header, kpis, chart, sensor_trend
from src.visualization import BLUE, GREEN, RED

data, history, bundle = context()
page_header("Data explorer", "Explore distributions, missing readings and relationships in the simulated production history.")
if data.empty:
    st.info("No cycles match these filters. Adjust the machine or date selection.")
    st.stop()
source_columns = [c for c in history.columns if c in ["cycle_id", "timestamp", "machine_id", *SENSOR_COLUMNS,
                                                     "is_anomaly", "is_defective", "anomaly_type"]]
raw = data[source_columns]
kpis([
    ("Rows × columns", f"{len(raw):,} × {len(raw.columns)}", "Source dataset dimensions after filtering."),
    ("Missing sensor values", f"{raw[SENSOR_COLUMNS].isna().sum().sum():,}", "Preserved in the source; median-imputed inside saved model pipelines."),
    ("Duplicate cycles", f"{raw.cycle_id.duplicated().sum():,}", "Duplicate cycle IDs are rejected at training validation."),
    ("Verified normal labels", f"{(raw.is_anomaly == 0).sum():,}", "Simulated ground truth, not model predictions."),
])
st.write("")
browse, distribution, relationships = st.tabs(["Dataset & quality", "Distributions & comparisons", "Relationships & time"])
with browse:
    st.subheader("Dataset preview")
    st.dataframe(raw, hide_index=True, width="stretch", height=360)
    st.download_button("Download filtered source data", raw.to_csv(index=False).encode("utf-8"),
                       "processiq_filtered_data.csv", "text/csv")
    with st.expander("Column types and missing value analysis", expanded=True):
        quality = raw.dtypes.astype(str).rename("Data type").to_frame()
        quality["Missing"] = raw.isna().sum()
        quality["Missing (%)"] = (raw.isna().mean()*100).round(2)
        st.dataframe(quality, width="stretch")
    st.subheader("Descriptive statistics")
    stats = raw[SENSOR_COLUMNS].describe().T
    stats["median"] = raw[SENSOR_COLUMNS].median()
    stats["variance"] = raw[SENSOR_COLUMNS].var()
    st.dataframe(stats, width="stretch")
with distribution:
    sensor = st.selectbox("Sensor", SENSOR_COLUMNS, format_func=lambda s:f"{SENSOR_LABELS[s]} ({SENSOR_UNITS[s]})", key="explore_sensor")
    compare = st.radio("Compare by simulated ground truth", ["Anomaly label", "Defect label"], horizontal=True)
    target = "is_anomaly" if compare == "Anomaly label" else "is_defective"
    frame = raw.assign(group=raw[target].map({0:"Normal" if target == "is_anomaly" else "Non-defective",
                                               1:"Abnormal" if target == "is_anomaly" else "Defective"}))
    l, r = st.columns(2)
    with l, st.container(border=True, key="panel_distribution"):
        st.subheader("Sensor distribution")
        chart(px.histogram(frame, x=sensor, color="group", nbins=45, barmode="overlay", opacity=.65,
                           color_discrete_map={"Normal":GREEN,"Non-defective":GREEN,"Abnormal":RED,"Defective":RED}, labels={sensor:SENSOR_LABELS[sensor],"group":"Ground truth"}))
    with r, st.container(border=True, key="panel_boxplot"):
        st.subheader("Spread and outliers")
        chart(px.box(frame, x="group", y=sensor, color="group", color_discrete_map={"Normal":GREEN,"Non-defective":GREEN,"Abnormal":RED,"Defective":RED},
                     labels={sensor:SENSOR_LABELS[sensor], "group":"Ground truth"}))
    st.subheader("Class balance")
    counts = frame.groupby("group").size().rename("Cycles")
    st.dataframe(counts.to_frame().assign(percentage=(counts/len(frame)*100).round(2)), width="stretch")
    st.subheader("Mean sensor values by group")
    st.dataframe(frame.groupby("group")[SENSOR_COLUMNS].mean().round(3), width="stretch")
    st.caption("Injected anomaly labels and probabilistic defect labels describe different outcomes. The displayed groups are ground truth.")
with relationships:
    l, r = st.columns([1, 1.2])
    with l, st.container(border=True, key="panel_correlation"):
        st.subheader("Sensor correlation")
        corr = raw[SENSOR_COLUMNS].corr()
        corr.index = [SENSOR_LABELS[c] for c in corr.index]
        corr.columns = corr.index
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        text_auto=".2f", aspect="auto")
        fig.update_layout(height=470)
        chart(fig)
    with r, st.container(border=True, key="panel_sensor_history"):
        st.subheader("Sensor history")
        trend_sensor = st.selectbox("Time-series sensor", SENSOR_COLUMNS, format_func=lambda s:SENSOR_LABELS[s], key="explore_trend")
        sensor_trend(raw, trend_sensor)
        st.caption("Each line represents one machine. Missing source readings remain visible as gaps.")
    st.info("Feature engineering adds energy per cycle, cooling fraction and pressure-to-power ratio. Identifiers and labels never enter a model.")
