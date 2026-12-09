"""CropWise: crop candidate recommendation demo.

Run:  marimo run app.py
Edit: marimo edit app.py

The model is NEVER trained or tuned here. This app loads the model and exact
feature/label mappings exported from ML_Final_Evaluation.ipynb.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    from pathlib import Path
    import cropwise_core as core
    import cropwise_eda as eda

    return Path, core, eda, go, mo, pd


@app.cell
def _(Path, core, mo):
    # marimo provides notebook_dir() so files are independent of working directory.
    project_root = mo.notebook_dir() or Path(__file__).resolve().parent
    assets = core.load_assets(project_root)
    return assets, project_root


@app.cell
def _(mo):
    mo.md("""
    # CropWise
    **An intelligent crop candidate recommender, powered by tuned XGBoost**

    Explore ten crop categories using 16 soil, climate, and terrain measurements.
    Choose a held-out example or enter your own measurements, then see the
    **top three ranked crops** and their model scores.

    > **Decision-support prototype:** Predictions represent similarities to
    > real-world crop cultivation patterns, **not** proven agronomic suitability,
    > expected yield, profitability, or planting advice.
    """)


@app.cell
def _(assets, mo):
    if assets["metadata"].get("artifact_origin") == "included_reproduction":
        _notice = mo.callout(
            mo.md(
                "Be sure to run every Jupyter notebook first."
                "Then, run 'sync_your_exports.py'"
            ), kind="warn",
        )
    else:
        _notice = mo.md("")
    _notice


@app.cell
def _(assets, core, mo):
    # These widgets are defined once. marimo re-runs dependent cells when values change.
    input_mode = mo.ui.dropdown(
        options={"Held-out example": "example", "Enter my measurements": "manual"},
        value="Held-out example",
        label="Input method",
    )
    _demo_options = {
        f"{row['label'].title()} · Sample ID {int(row['id'])}": int(row["id"])
        for _, row in assets["examples"].iterrows()
    }
    example_choice = mo.ui.dropdown(
        options=_demo_options,
        value=next(iter(_demo_options)),
        searchable=True,
        label="Choose a held-out observation",
    )
    _schema = {s["feature"]: s for s in assets["schema"]}
    manual_inputs = mo.ui.dictionary({
        feature: mo.ui.number(
            value=round(_schema[feature]["default"], 3),
            start=0 if feature not in {"temperature", "temp_min_month", "temp_max_month", "elevation"} else None,
            stop=(14 if feature == "ph" else 100 if feature in {"humidity", "clay", "sand"} else None),
            step=1 if feature in {"rainfall", "elevation"} else 0.1,
            debounce=True,
            label=f"{core.FEATURE_LABELS.get(feature, feature)} ({_schema[feature]['unit']})",
            full_width=True,
        )
        for feature in assets["features"]
    })
    return example_choice, input_mode, manual_inputs


@app.cell
def _(assets, core, example_choice, input_mode, manual_inputs, mo, pd):
    _ui_parts = [mo.md("## 1. Choose an environment"), input_mode]
    if input_mode.value == "example":
        _example = assets["examples"].set_index("id").loc[int(example_choice.value)]
        _sample_features = pd.DataFrame([
            {"Measurement": core.FEATURE_LABELS.get(s["feature"], s["feature"]),
             "Value": f"{float(_example[s['feature']]):.3f}",
             "Unit": s["unit"]}
            for s in assets["schema"]
        ])
        _ui_parts.extend([
            example_choice,
            mo.md("*Examples come from geographically held-out test blocks. The observed crop is never passed to the predictor.*"),
            mo.accordion({"See all 16 environmental measurements": mo.ui.table(_sample_features, selection=None)}),
        ])
    else:
        _ui_parts.append(mo.md(
            "Enter the **same 16 features** used to train the model. Initial values are training-region medians. "
            "Each measurement is evaluated on its original scale, without additional normalization."
        ))
        for _section, _features in core.FEATURE_GROUPS.items():
            _ui_parts.append(mo.md(f"**{_section}**"))
            for _offset in range(0, len(_features), 2):
                _ui_parts.append(mo.hstack(
                    [manual_inputs[f] for f in _features[_offset:_offset + 2]],
                    widths="equal", gap=2,
                ))
    mo.vstack(_ui_parts, gap=2)


@app.cell
def _(assets, core, example_choice, input_mode, manual_inputs, pd):
    observed_crop = None
    example_info = None
    if input_mode.value == "example":
        _selected = assets["examples"].set_index("id").loc[int(example_choice.value)]
        measurements = {f: float(_selected[f]) for f in assets["features"]}
        observed_crop = str(_selected["label"])
        example_info = {"ID": int(example_choice.value)}
    else:
        measurements = dict(manual_inputs.value)

    if any(value is None for value in measurements.values()):
        ranking = pd.DataFrame(columns=["Rank", "Crop", "Model score"])
        warnings = ["Fill in all 16 measurements to see recommendations."]
    else:
        ranking = core.predict_ranked(assets["bundle"], measurements)
        warnings = core.input_warnings(measurements, assets["schema"])
    return example_info, observed_crop, ranking, warnings


@app.cell
def _(example_info, go, mo, observed_crop, ranking, warnings):
    _output = [mo.md("## 2. Crop recommendations")]
    if ranking.empty:
        _output.append(mo.md("Complete all measurements to get a recommendation."))
    else:
        _top = ranking.head(3).copy()
        _top["Model score"] = _top["Model score"].map(lambda p: f"{p:.1%}")
        _output.append(mo.hstack([
            mo.stat(value=str(ranking.iloc[0]["Crop"]).title(), label="1st ranked crop", bordered=True),
            mo.stat(value=str(ranking.iloc[1]["Crop"]).title(), label="2nd ranked crop", bordered=True),
            mo.stat(value=str(ranking.iloc[2]["Crop"]).title(), label="3rd ranked crop", bordered=True),
        ], widths="equal", gap=2))
        _output.append(mo.ui.table(_top, selection=None))

        _all = ranking.sort_values("Model score", ascending=True).copy()
        _colors = ["#17876e" if rank <= 3 else "#a9b9b4" for rank in _all["Rank"]]
        _figure = go.Figure(go.Bar(
            x=100 * _all["Model score"], y=_all["Crop"],
            orientation="h", marker_color=_colors,
            text=[f"{p:.1%}" for p in _all["Model score"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        ))
        _figure.update_layout(
            title="Model ranking across all ten crops",
            xaxis_title="Model score (%)", yaxis_title="",
            height=430, margin=dict(l=10, r=70, t=60, b=45),
            plot_bgcolor="rgba(0,0,0,0)",
        )
        _figure.update_xaxes(range=[0, max(40, 100 * float(ranking.iloc[0]["Model score"]) * 1.17)])
        _output.append(mo.ui.plotly(_figure, config={"displayModeBar": False}))
        _output.append(mo.md(
            "*Scores come from `predict_proba()` and are useful for ranking the ten observed-crop labels. "
            "They are **not calibrated probabilities of planting success**; the dataset was artificially class-balanced.*"
        ))

    if example_info is not None and observed_crop is not None and not ranking.empty:
        _hit = observed_crop in set(ranking.head(3)["Crop"])
        _output.append(mo.callout(
            mo.md(
                f"**Held-out example:** ID {example_info['ID']}. "
                f"Observed crop: **{observed_crop}**.  "
                f"Observed crop {'**appears in**' if _hit else '**does not appear in**'} the model's top three.  "
                "The label is shown for evaluation only, not used as a predictor."
            ), kind="success" if _hit else "warn",
        ))

    if warnings:
        _output.append(mo.callout(mo.md(
            "**Input checks: interpret these predictions cautiously:**\n\n"
            + "\n".join(f"- {w}" for w in warnings)
        ), kind="warn"))

    mo.vstack(_output, gap=2)


@app.cell
def _(assets, eda, project_root):
    # The original 50,000 observations are loaded ONLY for the EDA explorer.
    # These rows are never passed to model.fit(), predict(), or predict_proba().
    eda_data = eda.load_eda_data(
        project_root, assets["features"], assets["bundle"]["class_names"]
    )
    return (eda_data,)


@app.cell
def _(mo):
    mo.md("""
    ---
    ## 3. Environmental Data Explorer

    These are **descriptive charts from the original 50,000-row dataset**, based
    on `01_ML_EDA.ipynb`. Compare where crops are observed and how the original
    soil and climate variables relate to each other.

    The explorer is **read-only**: it does not retrain XGBoost, modify its
    inputs, or change the geographically held-out test results.
    """)


@app.cell
def _(assets, core, mo):
    _crop_options = {crop.title(): crop for crop in assets["bundle"]["class_names"]}
    _feature_options = {core.FEATURE_LABELS.get(f, f): f for f in assets["features"]}
    eda_crop_a = mo.ui.dropdown(
        options=_crop_options, value="Cotton", label="First crop", full_width=True
    )
    eda_crop_b = mo.ui.dropdown(
        options=_crop_options, value="Chickpea", label="Second crop", full_width=True
    )
    eda_feature = mo.ui.dropdown(
        options=_feature_options, value="Annual rainfall",
        label="Compare this environmental feature", full_width=True
    )
    eda_corr_x = mo.ui.dropdown(
        options=_feature_options, value="Mean annual temperature",
        label="Horizontal axis", full_width=True
    )
    eda_corr_y = mo.ui.dropdown(
        options=_feature_options, value="Coldest-month temperature",
        label="Vertical axis", full_width=True
    )
    return eda_corr_x, eda_corr_y, eda_crop_a, eda_crop_b, eda_feature


@app.cell
def _(assets, core, eda, eda_crop_a, eda_crop_b, eda_data, eda_feature, mo):
    _feature = eda_feature.value
    _crop_names = (eda_crop_a.value, eda_crop_b.value)
    _schema = {item["feature"]: item for item in assets["schema"]}
    _label = core.FEATURE_LABELS.get(_feature, _feature)
    _unit = _schema[_feature]["unit"]
    _controls = mo.hstack([eda_crop_a, eda_crop_b], widths="equal", gap=2)

    if _crop_names[0] == _crop_names[1]:
        _plot = mo.callout(
            mo.md("Choose **two different crops** to compare their distributions."),
            kind="info"
        )
    else:
        _figure = eda.crop_boxplot(eda_data, _feature, _crop_names, _label, _unit)
        _summary = eda.crop_comparison_stats(eda_data, _feature, _crop_names)
        _plot = mo.vstack([
            mo.ui.plotly(_figure, config={"displayModeBar": False}),
            mo.md("**Original-data quartiles:** Q1, median and Q3, with the same "
                  "outlier-hidden boxplot view as the EDA notebook."),
            mo.ui.table(_summary.round(3), selection=None),
            mo.md("*Overlapping distributions help explain why a location can have "
                  "environmental measurements associated with several crops. "
                  "These are observed conditions, not agronomic suitability ranges.*"),
        ], gap=1)
    mo.vstack([
        mo.md("### Compare observed crop environments"),
        _controls, eda_feature, _plot,
    ], gap=2)


@app.cell
def _(assets, core, eda, eda_corr_x, eda_corr_y, eda_data, mo):
    _x = eda_corr_x.value
    _y = eda_corr_y.value
    _schema = {entry["feature"]: entry for entry in assets["schema"]}
    _r = eda.pearson_corr(eda_data, _x, _y)
    _plot = eda.feature_scatterplot(
        eda_data, _x, _y,
        core.FEATURE_LABELS.get(_x, _x), core.FEATURE_LABELS.get(_y, _y),
        _schema[_x]["unit"], _schema[_y]["unit"],
    )
    _scatter = mo.vstack([
        mo.hstack([eda_corr_x, eda_corr_y], widths="equal", gap=2),
        mo.md(f"**Pearson correlation on all {len(eda_data):,} observations:** "
              f"'r = {_r:+.3f}'"),
        mo.ui.plotly(_plot, config={"displayModeBar": False}),
        mo.md("*The plotted points are a fixed, balanced 3,000-row sample "
              "for responsiveness. The reported Pearson correlation uses "
              "**all 50,000 rows**. Correlation is association, not causation.*"),
    ], gap=2)
    mo.vstack([
        mo.md("### Explore predictor correlations"),
        _scatter,
    ], gap=2)


@app.cell
def _(assets, eda, eda_data, mo):
    _heatmap = eda.correlation_heatmap(eda_data, assets["features"])
    mo.accordion({
        "See the original 16x16 Pearson correlation heatmap":
            mo.ui.plotly(_heatmap, config={"displayModeBar": False})
    })


@app.cell
def _(assets, go, mo):
    # These are READ-ONLY results of the already completed model evaluation.
    _metrics = assets["metrics"]
    _pc = assets["per_crop"].copy()
    _im = assets["importance"].copy()

    _metrics_view = mo.hstack([
        mo.stat(value=f"{_metrics['Top-3 accuracy']:.1%}", label="Held-out test · top-3", bordered=True),
        mo.stat(value=f"{_metrics['Top-1 accuracy']:.1%}", label="Held-out test · top-1", bordered=True),
        mo.stat(value=f"{_metrics['Macro-F1']:.3f}", label="Held-out test · macro F1", bordered=True),
        mo.stat(value=f"{_metrics['Macro Top-3 accuracy']:.1%}", label="Macro top-3", bordered=True),
    ], widths="equal", gap=2)

    _pc = _pc.sort_values("Top-3 accuracy", ascending=True)
    _fig_crop = go.Figure(go.Bar(
        x=100 * _pc["Top-3 accuracy"], y=_pc["Crop"], orientation="h",
        marker_color=["#ce8059" if c in {"apple", "chickpea", "kidneybeans"} else "#278b75" for c in _pc["Crop"]],
        text=[f"{v:.1%}" for v in _pc["Top-3 accuracy"]], textposition="outside",
    ))
    _fig_crop.update_layout(
        title="Top-3 hit rate by observed crop · final geographic test",
        xaxis_title="Top-3 hit rate (%)", yaxis_title="",
        height=430, margin=dict(l=10, r=70, t=60, b=45),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    _fig_crop.update_xaxes(range=[0, 110])

    _im = _im.sort_values("Importance", ascending=True)
    _fig_imp = go.Figure(go.Bar(
        x=_im["Importance"], y=_im["Feature"], orientation="h",
        marker_color="#267a70",
    ))
    _fig_imp.update_layout(
        title="XGBoost built-in feature importance (global)",
        xaxis_title="Relative importance (model-specific)", yaxis_title="",
        height=470, margin=dict(l=10, r=25, t=65, b=45),
        plot_bgcolor="rgba(0,0,0,0)",
    )

    _score_details = mo.vstack([
        mo.md("## 4. Model evaluation"),
        _metrics_view,
        mo.md("**Geographic holdout:** 10,372 observations from 100 unseen 5°x5° blocks. "
              "The final model was fitted on 39,628 train + validation observations."),
        mo.ui.plotly(_fig_crop, config={"displayModeBar": False}),
        mo.md("Top-3 hit rate is the share of observations for which the true observed crop "
              "is among the model's three highest-ranked crops."),
        mo.ui.table(_pc[["Crop", "Precision", "Recall", "F1", "Support", "Top-3 accuracy"]].round(3), selection=None),
    ], gap=2)

    _feature_details = mo.vstack([
        mo.md("## Global feature importance"),
        mo.ui.plotly(_fig_imp, config={"displayModeBar": False}),
        mo.md("Built-in XGBoost importance is **not a causal explanation** and can be split "
              "among strongly correlated variables such as annual and coldest-month temperature."),
    ], gap=2)

    _caveats = mo.md(
        """
        ## Where CropWise struggles

        - **Geographic generalization varies by crop.** The held-out chickpea and apple
          samples are challenging. A high overall top-3 score hides weak regional performance.
        - **Lentil test performance is geographically concentrated.** Most held-out
          lentil observations come from one Canadian Prairie block. Strong performance
          there should not be interpreted as global lentil reliability.
        - **Observed cultivation is not optimal suitability.** The label is the crop
          most represented among ten study crops in a sampled geographic cell,
          not the highest-yielding crop or a field trial's recommendation.
        - **Important missing variables:** irrigation, management, economics, local crop
          varieties and annual weather. Global soils are mapped estimates; climate
          variables are 1970-2000 long-term normals.
        - **'kidneybeans' means a broader dry-bean category.** The 'exch_bases'
          channel is total exchangeable bases, not a stand-alone potassium measurement.
        - **Sampled class frequencies are artificial.** Predicted scores do not imply
          real-world crop prevalence or calibrated success probabilities.

        **Evaluation:** same-block leakage was prevented using 5° geographic blocks,
        but **adjacent blocks can still share climate and soil characteristics**.
        More region-balanced and prospective evaluation would be needed before any
        real-world agricultural use.
        """
    )

    mo.vstack([
        mo.md("---"),
        mo.ui.tabs({
            "Held-out test results": _score_details,
            "Feature importance": _feature_details,
            "Limitations & interpretation": _caveats,
        }),
    ])


@app.cell
def _(assets, mo):
    _meta = assets["metadata"]
    mo.md(
        """
        ---
        ### About this demo

        CropWise uses the **frozen tuned XGBoost model** selected using geographic
        validation top-3 accuracy. The marimo app **does not retrain** the model.
        It reuses the **same 16-feature order and label encoder** exported by
        `05_ML_Final_Evaluation.ipynb`.

        *Data: Global Crop Recommendation (Geo-Grounded), derived from CROPGRIDS,
        WorldClim, SoilGrids, global Olsen P and HWSD. For a coursework demo only.*
        """
    )


if __name__ == "__main__":
    app.run()
