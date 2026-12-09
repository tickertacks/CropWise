"""Read-only EDA visualizations based on the uploaded ML_EDA.ipynb.

This module NEVER trains a model, alters inference inputs, or creates features.
It reads the original 50,000-row data for descriptive visualizations only.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


EDA_FILENAME = "crop_recommendation_geo.csv"


def load_eda_data(root: Path, features: list[str], class_names: list[str]) -> pd.DataFrame:
    """Load the original EDA dataset and verify it matches the deployed feature schema."""
    path = Path(root) / "data" / EDA_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"The read-only EDA requires {path}. Copy the original dataset into data/. "
            "The frozen prediction model does not depend on this CSV."
        )
    data = pd.read_csv(path)
    expected_columns = ["id"] + list(features) + ["label"]
    if list(data.columns) != expected_columns:
        raise ValueError(
            "EDA dataset column order differs from ML_EDA.ipynb and the saved model: "
            f"expected {expected_columns}, got {list(data.columns)}."
        )
    if not data["id"].is_unique:
        raise ValueError("EDA dataset contains repeated row IDs.")
    if set(data["label"].unique()) != set(class_names):
        raise ValueError("EDA crop classes disagree with the saved label encoder.")
    if not data[features].notna().all().all():
        raise ValueError("EDA dataset contains missing predictor values.")
    if not np.isfinite(data[features].to_numpy(dtype=float)).all():
        raise ValueError("EDA dataset has non-finite predictor values.")
    return data


def crop_comparison_stats(data: pd.DataFrame, feature: str, crops: tuple[str, str]) -> pd.DataFrame:
    """Summaries calculated on the original rows for each selected crop."""
    if feature not in data.columns or feature in {"id", "label"}:
        raise ValueError(f"Unknown numeric EDA feature: {feature}")
    if len(crops) != 2 or crops[0] == crops[1]:
        raise ValueError("Please choose two different crop labels.")
    if not set(crops).issubset(data["label"].unique()):
        raise ValueError("One or more crop labels are unknown.")
    rows = []
    for crop in crops:
        x = data.loc[data["label"] == crop, feature]
        rows.append({
            "Crop": crop,
            "Observations": len(x),
            "Q1": float(x.quantile(.25)),
            "Median": float(x.median()),
            "Q3": float(x.quantile(.75)),
        })
    return pd.DataFrame(rows)


def crop_boxplot(data: pd.DataFrame, feature: str, crops: tuple[str, str],
                 feature_label: str, unit: str) -> go.Figure:
    """Side-by-side boxes, matching the EDA notebook's showfliers=False."""
    crop_comparison_stats(data, feature, crops)  # input validation
    figure = go.Figure()
    for crop, color in zip(crops, ("#347caa", "#e49a45")):
        x = data.loc[data["label"] == crop, feature]
        figure.add_trace(go.Box(
            y=x.to_numpy(), name=crop.title(), marker_color=color,
            boxpoints=False,  # matches ML_EDA.ipynb: showfliers=False
            line=dict(width=2), fillcolor=color, opacity=0.8,
            hovertemplate="%{y:.3f}<extra>" + crop.title() + "</extra>",
        ))
    ylabel = f"{feature_label} ({unit})" if unit else feature_label
    figure.update_layout(
        title=f"{feature_label} by crop · original dataset",
        yaxis_title=ylabel, xaxis_title="Observed crop", showlegend=False,
        height=410, margin=dict(l=12, r=20, t=60, b=55),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    figure.update_yaxes(showgrid=True, gridcolor="rgba(130,140,150,0.15)")
    return figure


def pearson_corr(data: pd.DataFrame, feature_x: str, feature_y: str) -> float:
    """Pearson r on all 50k observations, matching ML_EDA.ipynb .corr()."""
    if feature_x not in data.columns or feature_y not in data.columns:
        raise ValueError("Unknown feature for correlation.")
    return float(data[feature_x].corr(data[feature_y]))


def feature_scatterplot(data: pd.DataFrame, feature_x: str, feature_y: str,
                        label_x: str, label_y: str, unit_x: str, unit_y: str,
                        max_points: int = 3000) -> go.Figure:
    """Deterministic small plot sample; correlation uses ALL original rows."""
    if feature_x not in data.columns or feature_y not in data.columns:
        raise ValueError("Unknown feature for scatterplot.")
    # Balanced visual subsample: 300 per crop with ten balanced crop classes.
    crop_labels = sorted(data["label"].unique())
    n_each = max(1, max_points // len(crop_labels))
    plot_data = pd.concat([
        data.loc[data["label"] == crop].sample(
            n=min(n_each, int((data["label"] == crop).sum())), random_state=42
        )
        for crop in crop_labels
    ], ignore_index=True)

    colors = ["#238b74", "#d8873a", "#517cba", "#ad6e91", "#85964b",
              "#b16b4c", "#7a76a4", "#45a0a9", "#a17f50", "#76838b"]
    figure = go.Figure()
    for crop, color in zip(crop_labels, colors):
        rows = plot_data.loc[plot_data["label"] == crop]
        figure.add_trace(go.Scattergl(
            x=rows[feature_x], y=rows[feature_y],
            mode="markers", name=crop.title(),
            marker=dict(size=5, color=color, opacity=0.55),
            hovertemplate=(
                f"{crop.title()}<br>{label_x}: %{{x:.3f}} {unit_x}"
                f"<br>{label_y}: %{{y:.3f}} {unit_y}<extra></extra>"
            ),
        ))
    figure.update_layout(
        title="Relationship between the selected environmental features",
        xaxis_title=f"{label_x} ({unit_x})" if unit_x else label_x,
        yaxis_title=f"{label_y} ({unit_y})" if unit_y else label_y,
        height=490,
        legend=dict(title="Observed crop", orientation="h", y=-0.30),
        margin=dict(l=15, r=15, t=65, b=115),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    figure.update_xaxes(showgrid=True, gridcolor="rgba(130,140,150,0.12)")
    figure.update_yaxes(showgrid=True, gridcolor="rgba(130,140,150,0.12)")
    return figure


def correlation_heatmap(data: pd.DataFrame, features: list[str]) -> go.Figure:
    """Full 16x16 Pearson heatmap, exactly as ML_EDA.ipynb's correlation matrix."""
    corr = data[features].corr()
    figure = go.Figure(go.Heatmap(
        z=corr.to_numpy(), x=features, y=features,
        colorscale="RdBu", reversescale=True, zmin=-1, zmax=1,
        colorbar=dict(title="Pearson r"),
        hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>",
    ))
    figure.update_layout(
        title="Pearson correlation matrix · all 16 predictors",
        height=600, margin=dict(l=100, r=30, t=65, b=135),
    )
    figure.update_xaxes(tickangle=-55)
    figure.update_yaxes(autorange="reversed")
    return figure
