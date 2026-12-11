"""Shared local data, layout and cycle-selection helpers. No training on reruns."""
from html import escape
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import DATA_PATH, MODEL_PATH, SENSOR_COLUMNS, SENSOR_LABELS
from src.prediction import predict_cycles
from src.visualization import style_chart


@st.cache_resource(show_spinner=False)
def bootstrap(data_stamp, model_stamp):
    """File stamps invalidate this cache when local data/artifacts change."""
    from train import ensure_artifacts
    ensure_artifacts()
    return True


@st.cache_resource(show_spinner=False)
def load_bundle(model_stamp):
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_history(data_stamp, model_stamp):
    raw = pd.read_csv(DATA_PATH, parse_dates=["timestamp"])
    return predict_cycles(raw, load_bundle(model_stamp))


def context():
    return (st.session_state["_view_data"], st.session_state["_history"],
            st.session_state["_bundle"])


def inject_styles():
    st.markdown("""<style>
    .block-container {max-width:1500px; padding-top:2rem; padding-bottom:2rem;}
    h1 {font-size:1.85rem !important; font-weight:700 !important; letter-spacing:-.045rem;}
    h2 {font-size:1.15rem !important; font-weight:650 !important; letter-spacing:-.015rem;}
    h3 {font-size:1rem !important; font-weight:650 !important;}
    [data-testid="stSidebar"] {background:#fff; border-right:1px solid #E3E8F0;}
    [data-testid="stSidebar"] .block-container {padding-top:1.5rem;}
    [data-testid="stSidebarNavLink"] {border-radius:7px;}
    [data-testid="stMetric"] {background:#fff; padding:18px 20px; border:1px solid #E3E8F0;
      border-radius:10px; min-height:112px;}
    [data-testid="stMetricLabel"] {color:#536480; font-size:13px;}
    [data-testid="stMetricValue"] {font-size:1.8rem; font-weight:650; color:#172B4D;}
    [class*="st-key-panel_"] {background:#fff; border-color:#E3E8F0 !important; border-radius:10px;}
    [data-testid="stSidebarHeader"] {height:88px;}
    [data-testid="stSidebarLogo"] {height:56px; width:210px; max-width:100%; object-fit:contain;}
    .eyebrow {font-size:11px; font-weight:700; letter-spacing:.12em; color:#526682; margin-bottom:6px;}
    .brand {display:flex; align-items:center; gap:10px; margin-bottom:4px;}
    .brand-mark {background:#2563EB;color:white;padding:7px 9px;border-radius:8px;font-weight:750;font-size:18px;}
    .brand-name {font-size:24px;font-weight:750;letter-spacing:-.7px;color:#172B4D;}
    .subtitle {font-size:11px;color:#526682;margin:5px 0 25px;}
    .badge {display:inline-block;padding:4px 9px;border:1px solid #CAD8F1;border-radius:5px;
       color:#2451A5;background:#EFF5FF;font-size:11px;font-weight:650;}
    .app-note {border-left:3px solid #2563EB; padding:9px 14px; background:#EDF3FF;
       color:#385477;font-size:12px;line-height:1.6;margin:0 0 24px;border-radius:0 5px 5px 0;}
    .status {padding:16px 20px; border-radius:8px; margin:12px 0 18px;
       border:1px solid #C5E4DA; background:#EFF9F5; color:#11644E; font-weight:650;}
    .status.abnormal {border-color:#F0C9CC; background:#FFF1F2; color:#AE303B;}
    .micro {color:#526682;font-size:12px;line-height:1.65;}
    button:focus-visible, a:focus-visible {outline:2px solid #2563EB !important;outline-offset:3px;}
    @media(max-width:700px) {.block-container {padding:4rem 1rem 1rem;} h1 {font-size:1.5rem !important;}}
    </style>""", unsafe_allow_html=True)


def page_header(title, description, section="PROCESS INTELLIGENCE"):
    st.markdown(f'<div class="eyebrow">{escape(section)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(description)


def kpis(items):
    for col, (label, value, help_text) in zip(st.columns(len(items)), items):
        col.metric(label, value, help=help_text)


def chart(fig, key=None):
    st.plotly_chart(style_chart(fig, fig.layout.height or 320), width="stretch",
                    config={"displayModeBar": False}, key=key)


def select_cycle(data, key):
    if data.empty:
        st.info("No cycles match these filters. Select another machine or date range.")
        st.stop()
    ordered = data.sort_values("timestamp", ascending=False)
    selected = st.selectbox("Production cycle", ordered.cycle_id.tolist(), key=key,
                            help="Search a cycle ID. The list follows the machine and date filters.")
    return ordered.loc[ordered.cycle_id == selected].iloc[0]


def show_status(result):
    abnormal = bool(result["anomaly_prediction"])
    css = "status abnormal" if abnormal else "status"
    text = "Abnormal cycle · investigate sensor deviations" if abnormal else "Normal cycle · within model operating threshold"
    st.markdown(f'<div class="{css}" role="status">{text}</div>', unsafe_allow_html=True)
    st.caption("Overall status: Isolation Forest. Defect risk is a separate prediction.")
    st.caption(f"Supporting detectors at saved thresholds — Z-score: {'Abnormal' if result['z_prediction'] else 'Normal'} · PCA: {'Abnormal' if result['pca_prediction'] else 'Normal'}")
    if not abnormal and (result["z_prediction"] or result["pca_prediction"]):
        st.warning("The detectors disagree: Isolation Forest classified this cycle as normal, while a supporting detector flagged a deviation. Review the sensor warnings and PCA result before drawing conclusions.")


def display_deviations(contributions):
    cols = ["parameter", "actual_value", "reference_mean", "deviation_pct", "z_score", "status"]
    view = contributions[cols].copy()
    view["parameter"] = view.parameter.map(SENSOR_LABELS).fillna(view.parameter)
    st.dataframe(view.rename(columns={"parameter":"Sensor", "actual_value":"Actual",
        "reference_mean":"Normal mean", "deviation_pct":"Deviation (%)", "z_score":"Z-score",
        "status":"Status"}), hide_index=True, width="stretch",
        column_config={"Actual": st.column_config.NumberColumn(format="%.3f"),
                       "Normal mean":st.column_config.NumberColumn(format="%.3f"),
                       "Deviation (%)":st.column_config.NumberColumn(format="%.1f"),
                       "Z-score":st.column_config.NumberColumn(format="%.2f")})


def sensor_trend(data, sensor, selected_time=None):
    import plotly.express as px
    # Break lines between machines: interleaved machines are not one continuous sensor.
    fig = px.line(data.sort_values("timestamp"), x="timestamp", y=sensor,
                  color="machine_id", labels={sensor:SENSOR_LABELS[sensor], "timestamp":"Cycle time"})
    if selected_time is not None:
        fig.add_vline(x=pd.Timestamp(selected_time).timestamp() * 1000,
                      line_dash="dot", line_color="#D64550")
    chart(fig)
