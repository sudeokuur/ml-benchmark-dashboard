"""Plotly figure builders shared by the Streamlit dashboard (and reusable in
notebooks/scripts). Every function returns a `plotly.graph_objects.Figure` --
none of them call `.show()` or otherwise assume a particular rendering
context, so they work the same in Streamlit (`st.plotly_chart`), a notebook,
or `fig.write_html(...)`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "f1_macro": "Macro F1",
    "precision_macro": "Macro Precision",
    "recall_macro": "Macro Recall",
    "roc_auc_ovr": "ROC-AUC (OvR)",
    "fit_time": "Fit Time (s)",
}


def leaderboard_bar_chart(summary_df: pd.DataFrame, metric: str = "accuracy"):
    """Grouped bar chart: one group per dataset, one bar per model, for a given metric."""
    import plotly.express as px

    mean_col, std_col = f"{metric}_mean", f"{metric}_std"
    if mean_col not in summary_df.columns:
        raise ValueError(f"Metric '{metric}' not found in summary_df (looked for column '{mean_col}').")

    df = summary_df.copy()
    label = METRIC_LABELS.get(metric, metric)

    fig = px.bar(
        df,
        x="dataset",
        y=mean_col,
        color="model_display_name",
        barmode="group",
        error_y=std_col if std_col in df.columns else None,
        labels={mean_col: label, "dataset": "Dataset", "model_display_name": "Model"},
        title=f"{label} by dataset and model",
    )
    fig.update_layout(legend_title_text="Model", yaxis_range=[0, max(1.0, float(df[mean_col].max()) * 1.15)])
    return fig


def cv_boxplot(detailed_df: pd.DataFrame, metric: str = "accuracy", dataset: str | None = None):
    """Box plot of per-fold scores for one metric, one box per model.

    If `dataset` is given, restricts to that dataset; otherwise pools folds
    across all selected datasets (useful for an overall stability comparison,
    though less directly interpretable than per-dataset).
    """
    import plotly.express as px

    df = detailed_df[detailed_df["metric"] == metric].dropna(subset=["value"])
    if dataset is not None:
        df = df[df["dataset"] == dataset]

    label = METRIC_LABELS.get(metric, metric)
    title = f"Per-fold {label} distribution" + (f" -- {dataset}" if dataset else " (all selected datasets)")

    fig = px.box(
        df,
        x="model_display_name",
        y="value",
        color="model_display_name",
        points="all",
        labels={"value": label, "model_display_name": "Model"},
        title=title,
    )
    fig.update_layout(showlegend=False)
    return fig


def confusion_matrix_heatmap(y_true, y_pred, class_names: list[str], normalize: bool = True):
    """Heatmap of a confusion matrix built from out-of-fold predictions."""
    import plotly.graph_objects as go
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    display_cm = cm.astype(float)
    text = cm.astype(str)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display_cm = np.divide(cm, row_sums, out=np.zeros_like(display_cm), where=row_sums != 0)

    fig = go.Figure(
        data=go.Heatmap(
            z=display_cm,
            x=class_names,
            y=class_names,
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            hovertemplate="True: %{y}<br>Predicted: %{x}<br>Count: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion matrix (out-of-fold CV predictions)" + (" -- row-normalized color scale" if normalize else ""),
        xaxis_title="Predicted label",
        yaxis_title="True label",
        yaxis_autorange="reversed",
    )
    return fig


def extract_feature_importance(model, feature_names: list[str]) -> tuple[list[str], list[float]] | None:
    """Best-effort extraction of feature importances/coefficients from a fitted model.

    Returns None if the model type doesn't expose either (e.g. a kernel SVM),
    rather than raising -- the dashboard should just skip this view for such
    models.
    """
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        # Multiclass linear models have shape (n_classes, n_features); reduce
        # to a single importance-like score per feature via mean absolute value.
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return None

    return list(feature_names), list(importances)


def feature_importance_chart(feature_names: list[str], importances: list[float], top_n: int = 15):
    """Horizontal bar chart of the top-N most important features."""
    import plotly.express as px

    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).head(top_n).sort_values("importance")

    fig = px.bar(
        df,
        x="importance",
        y="feature",
        orientation="h",
        labels={"importance": "Importance", "feature": "Feature"},
        title=f"Top {min(top_n, len(df))} feature importances",
    )
    return fig
