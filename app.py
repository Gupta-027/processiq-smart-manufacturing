"""ProcessIQ entry point. Run with: streamlit run app.py"""
import pandas as pd
import streamlit as st

from config import DATA_PATH, MODEL_PATH, ROOT_DIR
from src.dashboard import bootstrap, inject_styles, load_bundle, load_history

st.set_page_config(page_title="ProcessIQ | Manufacturing Quality Intelligence",
                   page_icon=":material/precision_manufacturing:", layout="wide",
                   initial_sidebar_state="expanded")
inject_styles()
st.logo(str(ROOT_DIR / "assets" / "processiq_logo.svg"), size="large",
        icon_image=str(ROOT_DIR / "assets" / "processiq_icon.svg"))

pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Data_Explorer.py", title="Data Explorer", icon=":material/table_chart:"),
    st.Page("pages/3_Anomaly_Detection.py", title="Anomaly Detection", icon=":material/monitoring:"),
    st.Page("pages/4_Root_Cause_Investigation.py", title="Root Cause Investigation", icon=":material/troubleshoot:"),
    st.Page("pages/5_Model_Performance.py", title="Model Performance", icon=":material/query_stats:"),
    st.Page("pages/6_New_Prediction.py", title="New Prediction", icon=":material/add_chart:"),
]
navigation = st.navigation(pages)
with st.spinner("Preparing the local dataset and models. First launch takes a little longer…"):
    bootstrap(DATA_PATH.stat().st_mtime_ns if DATA_PATH.exists() else 0,
              MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else 0)
    model_stamp = MODEL_PATH.stat().st_mtime_ns
    bundle = load_bundle(model_stamp)
    history = load_history(DATA_PATH.stat().st_mtime_ns, model_stamp)

with st.sidebar:
    st.divider()
    st.caption("PRODUCTION FILTERS")
    machines = st.multiselect("Machines", sorted(history.machine_id.unique()),
                              default=sorted(history.machine_id.unique()), key="machine_filter")
    dates = st.date_input("Date range", (history.timestamp.min().date(), history.timestamp.max().date()),
                          min_value=history.timestamp.min().date(), max_value=history.timestamp.max().date(),
                          key="date_filter")
    st.divider()
    st.markdown('<span class="badge">SYNTHETIC DEMONSTRATION</span>', unsafe_allow_html=True)
    st.caption("Injection moulding · 8 sensors\n\nEducational data. No live production connection.")

filtered = history.loc[history.machine_id.isin(machines)].copy()
if len(dates) == 2:
    filtered = filtered.loc[(filtered.timestamp >= pd.Timestamp(dates[0])) &
                            (filtered.timestamp < pd.Timestamp(dates[1]) + pd.Timedelta(days=1))]
else:
    st.info("Select both a start and end date to apply the date filter.")

st.session_state["_view_data"] = filtered
st.session_state["_history"] = history
st.session_state["_bundle"] = bundle
st.markdown('<div class="app-note">SIMULATED PRODUCTION DATA &nbsp; · &nbsp; '
            'All readings, labels and predictions are an educational demonstration.</div>', unsafe_allow_html=True)
navigation.run()
