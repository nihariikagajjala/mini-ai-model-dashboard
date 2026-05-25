import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", size=13, color="#374151"),
    margin=dict(l=16, r=16, t=48, b=16),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)

_AXIS = dict(showgrid=True, gridcolor="#f3f4f6", zeroline=False)


def accuracy_chart(history: list[dict]) -> go.Figure:
    df = pd.DataFrame(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["epoch"], y=df["accuracy"],
        mode="lines+markers",
        name="Accuracy",
        line=dict(color="#22c55e", width=3),
        marker=dict(size=5, color="#16a34a"),
        fill="tozeroy",
        fillcolor="rgba(34,197,94,0.08)",
    ))
    fig.update_layout(
        **_BASE,
        title=dict(text="Accuracy vs Epoch", font=dict(size=15, color="#111827")),
        xaxis=dict(**_AXIS, title="Epoch"),
        yaxis=dict(**_AXIS, range=[0, 1], tickformat=".0%", title="Accuracy"),
    )
    return fig


def loss_chart(history: list[dict]) -> go.Figure:
    df = pd.DataFrame(history)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["epoch"], y=df["loss"],
        mode="lines+markers",
        name="Loss",
        line=dict(color="#ef4444", width=3),
        marker=dict(size=5, color="#dc2626"),
        fill="tozeroy",
        fillcolor="rgba(239,68,68,0.08)",
    ))
    fig.update_layout(
        **_BASE,
        title=dict(text="Loss vs Epoch", font=dict(size=15, color="#111827")),
        xaxis=dict(**_AXIS, title="Epoch"),
        yaxis=dict(**_AXIS, title="Loss"),
    )
    return fig


def confusion_matrix_chart(cm: np.ndarray, class_labels: list[str]) -> go.Figure:
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=class_labels,
        y=class_labels,
        color_continuous_scale=[[0, "#ede9fe"], [0.5, "#8b5cf6"], [1, "#4c1d95"]],
        title="Confusion Matrix",
        text_auto=True,
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=13, color="#374151"),
        margin=dict(l=16, r=16, t=48, b=16),
        title=dict(font=dict(size=15, color="#111827")),
        coloraxis_showscale=False,
    )
    fig.update_traces(textfont=dict(size=14, color="white"))
    return fig
