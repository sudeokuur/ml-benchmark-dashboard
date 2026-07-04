"""ML Benchmark Dashboard -- Streamlit app.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from benchmark.datasets import available_datasets, load_dataset
from benchmark.models import (
    MODEL_DISPLAY_NAMES,
    available_models,
    is_tree_based,
    unavailable_models,
)
from benchmark.runner import run_benchmark, run_single_with_predictions
from benchmark.viz import (
    confusion_matrix_heatmap,
    cv_boxplot,
    extract_feature_importance,
    feature_importance_chart,
    leaderboard_bar_chart,
)

st.set_page_config(page_title="ML Benchmark Dashboard", layout="wide")


@st.cache_data(show_spinner=False)
def _cached_run_benchmark(dataset_names: tuple[str, ...], model_names: tuple[str, ...], cv_folds: int):
    return run_benchmark(list(dataset_names), list(model_names), cv_folds=cv_folds)


@st.cache_data(show_spinner=False)
def _cached_drilldown(dataset_name: str, model_name: str, cv_folds: int):
    result = run_single_with_predictions(dataset_name, model_name, cv_folds=cv_folds)
    # Cache-friendly: strip out the live model object, return what we need for display.
    dataset = result["dataset"]
    importance = extract_feature_importance(result["model"], dataset.feature_names)
    return {
        "y_true": result["y_true"],
        "y_pred": result["y_pred"],
        "target_names": dataset.target_names,
        "importance": importance,
    }


st.title("ML Benchmark Dashboard")
st.caption(
    "Cross-validated comparison of classification algorithms across scikit-learn's built-in datasets. "
    "All models use `random_state=42`; CV uses stratified k-fold with a fixed seed, so results are reproducible."
)

missing = unavailable_models()
if missing:
    for name, reason in missing.items():
        st.info(f"**{MODEL_DISPLAY_NAMES.get(name, name)}** is unavailable and excluded from the model list: {reason}")

with st.sidebar:
    st.header("Benchmark settings")

    selected_datasets = st.multiselect(
        "Datasets",
        options=available_datasets(),
        default=available_datasets(),
    )
    selected_models = st.multiselect(
        "Models",
        options=available_models(),
        default=available_models(),
        format_func=lambda name: MODEL_DISPLAY_NAMES.get(name, name),
    )
    cv_folds = st.slider("CV folds", min_value=3, max_value=10, value=5)

    run_clicked = st.button("Run benchmark", type="primary", use_container_width=True)

if not selected_datasets or not selected_models:
    st.warning("Select at least one dataset and one model in the sidebar to run the benchmark.")
    st.stop()

if run_clicked or "summary_df" not in st.session_state:
    with st.spinner("Running cross-validation across the dataset x model matrix..."):
        summary_df, detailed_df = _cached_run_benchmark(tuple(selected_datasets), tuple(selected_models), cv_folds)
    st.session_state["summary_df"] = summary_df
    st.session_state["detailed_df"] = detailed_df
    st.session_state["last_params"] = (tuple(selected_datasets), tuple(selected_models), cv_folds)

summary_df: pd.DataFrame = st.session_state["summary_df"]
detailed_df: pd.DataFrame = st.session_state["detailed_df"]

st.header("Leaderboard")
leaderboard = summary_df.sort_values("accuracy_mean", ascending=False).reset_index(drop=True)
display_cols = [
    "dataset", "model_display_name", "accuracy_mean", "accuracy_std",
    "f1_macro_mean", "precision_macro_mean", "recall_macro_mean",
    "roc_auc_ovr_mean", "wall_time_seconds",
]
st.dataframe(
    leaderboard[display_cols].rename(columns={
        "model_display_name": "model",
        "accuracy_mean": "accuracy",
        "accuracy_std": "accuracy (std)",
        "f1_macro_mean": "f1 (macro)",
        "precision_macro_mean": "precision (macro)",
        "recall_macro_mean": "recall (macro)",
        "roc_auc_ovr_mean": "roc-auc (ovr)",
        "wall_time_seconds": "wall time (s)",
    }),
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    "Download full results as CSV",
    data=summary_df.to_csv(index=False).encode("utf-8"),
    file_name="ml_benchmark_results.csv",
    mime="text/csv",
)

st.header("Model comparison")
col1, col2 = st.columns(2)
with col1:
    metric_for_bar = st.selectbox(
        "Metric",
        options=["accuracy", "f1_macro", "precision_macro", "recall_macro", "roc_auc_ovr"],
        format_func=lambda m: m.replace("_", " ").title(),
        key="bar_metric",
    )
    st.plotly_chart(leaderboard_bar_chart(summary_df, metric=metric_for_bar), use_container_width=True)

with col2:
    metric_for_box = st.selectbox(
        "Metric",
        options=["accuracy", "f1_macro", "precision_macro", "recall_macro", "roc_auc_ovr"],
        format_func=lambda m: m.replace("_", " ").title(),
        key="box_metric",
    )
    dataset_for_box = st.selectbox("Dataset filter", options=["All"] + selected_datasets, key="box_dataset")
    st.plotly_chart(
        cv_boxplot(detailed_df, metric=metric_for_box, dataset=None if dataset_for_box == "All" else dataset_for_box),
        use_container_width=True,
    )

st.header("Drill down")
st.caption(
    "Confusion matrix uses out-of-fold cross-validation predictions (consistent with the leaderboard scores above). "
    "Feature importance is from a separate model fit on the full dataset, for interpretability only -- it is not part of CV scoring."
)
col3, col4 = st.columns(2)
with col3:
    drilldown_dataset = st.selectbox("Dataset", options=selected_datasets, key="drilldown_dataset")
with col4:
    drilldown_model = st.selectbox(
        "Model", options=selected_models, format_func=lambda m: MODEL_DISPLAY_NAMES.get(m, m), key="drilldown_model"
    )

drilldown = _cached_drilldown(drilldown_dataset, drilldown_model, cv_folds)

col5, col6 = st.columns(2)
with col5:
    st.plotly_chart(
        confusion_matrix_heatmap(drilldown["y_true"], drilldown["y_pred"], drilldown["target_names"]),
        use_container_width=True,
    )
with col6:
    if drilldown["importance"] is not None:
        names, importances = drilldown["importance"]
        st.plotly_chart(feature_importance_chart(names, importances), use_container_width=True)
    else:
        st.info(
            f"{MODEL_DISPLAY_NAMES.get(drilldown_model, drilldown_model)} doesn't expose feature "
            "importances or coefficients (e.g. a kernel SVM), so this view is skipped."
        )

st.divider()
st.caption(
    "Built with scikit-learn" + (" and XGBoost" if not missing else "") +
    ". Metrics: accuracy, macro-averaged F1/precision/recall, and one-vs-rest ROC-AUC."
)
