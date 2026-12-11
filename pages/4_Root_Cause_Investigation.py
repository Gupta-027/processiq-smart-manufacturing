"""Transparent statistical investigation priorities for a selected cycle."""
import plotly.express as px
import streamlit as st

from config import SENSOR_LABELS
from src.contribution_analysis import sensor_contributions, pca_feature_contributions
from src.dashboard import context, page_header, select_cycle, chart, show_status
from src.prediction import pca_diagnostics
from src.visualization import BLUE

data, history, bundle = context()
page_header("Root cause investigation", "Identify statistical deviations and decide which process measurements to inspect first.")
row = select_cycle(data, "investigation_cycle")
show_status(row)
st.info("These contributing factors are statistical indicators, not proof of causation. Z-score contributions do not exactly explain Isolation Forest predictions. Confirm findings with process knowledge and inspection.")
contributions = sensor_contributions(row, bundle["profile"])
st.subheader("Top three parameter deviations")
top = contributions.loc[contributions.actual_value.notna()].head(3)
for col, (_, item) in zip(st.columns(3), top.iterrows()):
    with col, st.container(border=True, key=f"panel_contribution_{item.parameter}"):
        st.markdown(f"**{SENSOR_LABELS[item.parameter]}**")
        st.markdown(f"### {item.contribution_pct:.1f}%")
        st.caption(f"{item.direction} · Z = {item.z_score:+.2f} · {item.status}")
        st.caption(f"Actual {item.actual_value:.3f} / normal mean {item.reference_mean:.3f}")
st.caption("The largest shares can occur within normal variation. A warning requires |Z| ≥ 3; shares alone do not mean a sensor is abnormal.")
left, right = st.columns([1.1, 1])
with left, st.container(border=True, key="panel_z_contributions"):
    st.subheader("Share of squared Z-score deviation")
    view = contributions.assign(Sensor=contributions.parameter.map(SENSOR_LABELS))
    fig = px.bar(view.sort_values("contribution_pct"), x="contribution_pct", y="Sensor", orientation="h",
                 labels={"contribution_pct":"Contribution (%)"}, color_discrete_sequence=[BLUE])
    fig.update_layout(height=390)
    chart(fig)
with right, st.container(border=True, key="panel_inspection"):
    st.subheader("Suggested inspection")
    for _, item in top.iterrows():
        st.markdown(f"**{SENSOR_LABELS[item.parameter]}** · {item.direction.lower()}")
        st.write(item.suggested_inspection)
    st.caption("Rule-based prompts for investigation. Check sensor calibration and historical context before changing a process.")
with st.expander("Complete sensor contribution table", expanded=True):
    table = contributions.copy()
    table["parameter"] = table.parameter.map(SENSOR_LABELS)
    st.dataframe(table, hide_index=True, width="stretch")

scaled, reconstructed = pca_diagnostics(row.to_frame().T, bundle)
pca = pca_feature_contributions(scaled[0], reconstructed[0], bundle["feature_columns"])
with st.container(border=True, key="panel_pca_contributions"):
    st.subheader("PCA reconstruction contributions")
    st.caption("Squared reconstruction residuals in standardized feature space, including engineered features. These shares differ from raw sensor Z-score shares.")
    pca_view = pca.assign(Feature=pca.feature.map(lambda f:SENSOR_LABELS.get(f, f.replace("_", " ").title())))
    fig = px.bar(pca_view.sort_values("contribution_pct"), x="contribution_pct", y="Feature", orientation="h",
                 labels={"contribution_pct":"Share of reconstruction error (%)"}, color_discrete_sequence=[BLUE])
    fig.update_layout(height=400)
    chart(fig)
    st.dataframe(pca, hide_index=True, width="stretch")
with st.expander("How these contributions are calculated"):
    st.latex(r"c_i=\frac{z_i^2}{\sum_j z_j^2}\times 100")
    st.write("Missing readings receive zero share and an explicit Missing status in the Z-score view. When all observed readings equal their reference means, every contribution is zero. PCA uses its training-fitted median imputer before calculating residuals.")
