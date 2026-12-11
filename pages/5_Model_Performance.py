"""Held-out results; filters cannot alter the evaluation or fitted thresholds."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import SENSOR_LABELS, REPORTS_DIR
from src.dashboard import context, page_header, kpis, chart
from src.evaluation import metrics_table
from src.visualization import BLUE, GREEN, RED, ORANGE, confusion_chart

data, history, bundle = context()
page_header("Model performance", "Calculated results on the final chronological test partition. Thresholds were fixed using validation data.", "MODEL VALIDATION")
meta = bundle["metadata"]
bounds = meta["split_boundaries"]["test"]
st.caption(f"Train / validation / test: {meta['split_sizes']['train']:,} / {meta['split_sizes']['validation']:,} / {meta['split_sizes']['test']:,} cycles · Test: {bounds['start']} to {bounds['end']}. Sidebar filters do not change this benchmark.")
names = {"z_score":"Z-score baseline", "pca":"PCA reconstruction", "isolation_forest":"Isolation Forest", "random_forest":"Random Forest · defects"}
anomaly_keys = ["z_score", "pca", "isolation_forest"]


def comparison(keys):
    frame = metrics_table({key:bundle["metrics"][key] for key in keys})
    frame["model"] = frame.model.map(names)
    st.dataframe(frame, hide_index=True, width="stretch",
        column_config={key:st.column_config.NumberColumn(key.replace("_", " ").title(),format="%.3f")
                       for key in ["accuracy","precision","recall","f1","roc_auc","average_precision","false_positive_rate","false_negative_rate","threshold"]})


def curves(keys, target):
    left, right = st.columns(2)
    roc, pr = go.Figure(), go.Figure()
    for color, key in zip([BLUE,GREEN,ORANGE], keys):
        metrics = bundle["metrics"][key]
        roc_values, pr_values = metrics["roc_curve"], metrics["precision_recall_curve"]
        auc = metrics["roc_auc"]
        roc.add_scatter(x=roc_values["fpr"], y=roc_values["tpr"], mode="lines",
                         name=f"{names[key]} · {auc:.3f}" if auc is not None else names[key], line_color=color)
        pr.add_scatter(x=pr_values["recall"], y=pr_values["precision"], mode="lines",
                       name=f"{names[key]} · AP {metrics['average_precision']:.3f}", line_color=color)
    roc.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(color="#ADB8CA",dash="dot"))
    prevalence = bundle["test_predictions"][target].mean()
    pr.add_hline(y=prevalence, line_color="#ADB8CA",line_dash="dot")
    roc.update_layout(xaxis_title="False positive rate",yaxis_title="True positive rate",height=340)
    pr.update_layout(xaxis_title="Recall",yaxis_title="Precision",height=340)
    with left, st.container(border=True, key=f"panel_roc_{target}"):
        st.subheader("ROC curves")
        chart(roc)
    with right, st.container(border=True, key=f"panel_pr_{target}"):
        st.subheader("Precision–recall curves")
        chart(pr)
        st.caption(f"Dotted line: positive-class prevalence ({prevalence:.1%}).")


def detail(key, target, prediction_column, score_column):
    metrics = bundle["metrics"][key]
    kpis([(label, f"{metrics[metric]:.1%}", help_text) for label,metric,help_text in [
        ("Precision","precision","Of predicted positives, the fraction actually positive."),
        ("Recall","recall","Of actual positives, the fraction detected."),
        ("F1-score","f1","Harmonic mean of precision and recall.")]])
    left, right = st.columns([1, 1.4])
    with left, st.container(border=True, key=f"panel_confusion_{key}"):
        st.subheader("Confusion matrix")
        st.caption(names[key])
        chart(confusion_chart(metrics["confusion_matrix"]))
    with right, st.container(border=True, key=f"panel_errors_{key}"):
        st.subheader("False positives and false negatives")
        st.write(f"False positive rate: **{metrics['false_positive_rate']:.1%}** · False negative rate: **{metrics['false_negative_rate']:.1%}**")
        test = bundle["test_predictions"]
        mistakes = test.loc[test[target] != test[prediction_column]].copy()
        mistakes["Error"] = np.where(mistakes[target] == 0, "False positive", "False negative")
        if mistakes.empty:
            st.success("No classification errors in this test partition.")
        else:
            category = st.selectbox("Inspect errors", ["All", "False positive", "False negative"], key=f"error_{key}")
            if category != "All":
                mistakes = mistakes.loc[mistakes.Error == category]
            st.dataframe(mistakes[["cycle_id","machine_id",target,prediction_column,score_column,"Error"]],
                          hide_index=True, width="stretch", height=230)
            st.caption("False positives are unnecessary flags; false negatives are missed events. Error rows are available in reports/test_predictions.csv.")


anomaly_tab, defect_tab = st.tabs(["Anomaly detection · is_anomaly", "Defect prediction · is_defective"])
with anomaly_tab:
    st.subheader("Anomaly detector comparison")
    comparison(anomaly_keys)
    selected = st.selectbox("Detailed anomaly model", anomaly_keys, index=2, format_func=lambda key:names[key])
    columns = {"z_score":("z_prediction","z_score"),"pca":("pca_prediction","pca_error"),"isolation_forest":("anomaly_prediction","anomaly_score")}
    detail(selected,"is_anomaly",*columns[selected])
    curves(anomaly_keys,"is_anomaly")
    with st.container(border=True, key="panel_variance"):
        st.subheader("PCA explained variance")
        variance = np.asarray(bundle["pca_explained_variance"])
        fig = go.Figure(go.Bar(x=np.arange(1,len(variance)+1), y=variance*100, name="Per component", marker_color=BLUE))
        fig.add_scatter(x=np.arange(1,len(variance)+1), y=np.cumsum(variance)*100, name="Cumulative", mode="lines+markers", line_color=GREEN)
        fig.add_hline(y=95,line_dash="dot",line_color=RED)
        fig.update_layout(xaxis_title="Retained principal component",yaxis_title="Explained variance (%)")
        chart(fig)
        st.caption(f"{len(variance)} components retain {variance.sum():.2%} of normal-training variance. The minimum retention target is 95%.")
with defect_tab:
    st.subheader("Defect classifier")
    comparison(["random_forest"])
    detail("random_forest","is_defective","defect_prediction","defect_probability")
    curves(["random_forest"],"is_defective")
    importance = bundle["feature_importance"].copy()
    importance["Feature"] = importance.feature.map(lambda f:SENSOR_LABELS.get(f,f.replace("_"," ").title()))
    with st.container(border=True, key="panel_importance"):
        st.subheader("Random Forest feature importance")
        fig = px.bar(importance.sort_values("importance"),x="importance",y="Feature",orientation="h",color_discrete_sequence=[BLUE])
        fig.update_layout(height=400,xaxis_title="Impurity-based importance")
        chart(fig)
        st.caption("Global training importances may favor correlated features. They do not establish causation or explain an individual prediction.")
    test = bundle["test_predictions"]
    baseline = 1-test.is_defective.mean()
    st.info(f"Predicting every test cycle as non-defective already gives {baseline:.1%} accuracy. Defects are rare and sampled probabilistically, so inspect precision, recall, F1 and average precision. Forest probabilities are uncalibrated estimates.")
st.warning("Accuracy alone hides missed events in imbalanced data. These metrics describe one synthetic split and do not establish performance on real manufacturing equipment.")
with st.expander("Training boundaries and threshold choices"):
    st.json(meta["split_boundaries"])
    for name, policy in meta["threshold_policy"].items():
        st.write(f"**{name}** — {policy}")
st.download_button("Download calculated evaluation results", (REPORTS_DIR/"evaluation.json").read_bytes(),
                   "processiq_evaluation.json", "application/json")
