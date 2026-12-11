"""Small Plotly helpers shared by the six Streamlit pages."""
import numpy as np
import plotly.graph_objects as go

BLUE = "#2563EB"
GREEN = "#16866A"
RED = "#D64550"
ORANGE = "#D68418"
NAVY = "#172B4D"
COLORS = [BLUE, GREEN, ORANGE, RED]


def style_chart(fig, height=320):
    fig.update_layout(
        template="plotly_white", height=height,
        font=dict(family="Arial, sans-serif", size=12, color=NAVY),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=12, t=20, b=16),
        colorway=COLORS,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_color=NAVY),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#E9EDF4", zeroline=False)
    return fig


def confusion_chart(matrix):
    return style_chart(go.Figure(go.Heatmap(
        z=matrix, x=["Predicted negative", "Predicted positive"],
        y=["Actual negative", "Actual positive"],
        text=np.asarray(matrix).astype(str), texttemplate="%{text}",
        colorscale=[[0, "#EDF3FF"], [1, BLUE]], showscale=False,
        hovertemplate="%{y}<br>%{x}<br>Cycles: %{z}<extra></extra>",
    )), 270)


def normalized_comparison(row, profile, sensors, labels):
    """Normalize to reference mean so unlike physical units are never mixed."""
    means = profile.loc[sensors, "mean"]
    values = row[sensors].astype(float).div(means.where(means.abs() > 1e-12)) * 100
    fig = go.Figure()
    fig.add_bar(name="Historical normal mean", x=[labels[s] for s in sensors],
                y=[100] * len(sensors), marker_color="#DDE6F5")
    fig.add_bar(name="Selected cycle", x=[labels[s] for s in sensors],
                y=values, marker_color=BLUE)
    fig.update_layout(barmode="group", yaxis_title="% of normal mean")
    return style_chart(fig, 340)
