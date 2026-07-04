"""Orchestrates the dataset x model benchmark matrix and assembles results
into pandas DataFrames for the dashboard/CLI to consume.
"""

from __future__ import annotations

import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

from benchmark.datasets import load_dataset
from benchmark.evaluation import aggregate_fold_scores, cross_validate_model
from benchmark.models import MODEL_DISPLAY_NAMES, get_model


def run_benchmark(
    dataset_names: list[str],
    model_names: list[str],
    cv_folds: int = 5,
    random_state: int = 42,
    progress_callback: Optional[Any] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run cross-validation for every (dataset, model) pair.

    Returns:
        summary_df: one row per (dataset, model) with mean/std for every metric
            plus fit/score time and dataset shape info.
        detailed_df: long-form, one row per (dataset, model, fold, metric) --
            used for per-fold box plots.
    """
    summary_rows: list[dict] = []
    detailed_rows: list[dict] = []

    total = len(dataset_names) * len(model_names)
    completed = 0

    for dataset_name in dataset_names:
        dataset = load_dataset(dataset_name)

        for model_name in model_names:
            model = get_model(model_name)

            start = time.monotonic()
            cv_results = cross_validate_model(model, dataset.X, dataset.y, cv_folds=cv_folds, random_state=random_state)
            wall_time = time.monotonic() - start

            agg = aggregate_fold_scores(cv_results)

            row = {
                "dataset": dataset_name,
                "model": model_name,
                "model_display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
                "n_samples": dataset.n_samples,
                "n_features": dataset.n_features,
                "n_classes": dataset.n_classes,
                "cv_folds": cv_folds,
                "wall_time_seconds": round(wall_time, 3),
                **agg,
            }
            summary_rows.append(row)

            for metric_key, values in cv_results.items():
                metric_name = metric_key[len("test_") :] if metric_key.startswith("test_") else metric_key
                for fold_idx, value in enumerate(np.asarray(values, dtype=float)):
                    detailed_rows.append({
                        "dataset": dataset_name,
                        "model": model_name,
                        "model_display_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
                        "fold": fold_idx,
                        "metric": metric_name,
                        "value": None if np.isnan(value) else float(value),
                    })

            completed += 1
            if progress_callback:
                progress_callback(completed, total, dataset_name, model_name)
            else:
                print(f"[{completed}/{total}] {dataset_name} x {model_name}", file=sys.stderr)

    summary_df = pd.DataFrame(summary_rows)
    detailed_df = pd.DataFrame(detailed_rows)
    return summary_df, detailed_df


def run_single_with_predictions(dataset_name: str, model_name: str, cv_folds: int = 5, random_state: int = 42) -> dict:
    """Drill-down helper: out-of-fold predictions (for a confusion matrix) plus
    a model fit on the full dataset (for feature importance / coefficients).
    """
    from benchmark.evaluation import cross_val_predictions, fit_full_model

    dataset = load_dataset(dataset_name)
    model_for_cv = get_model(model_name)
    y_pred = cross_val_predictions(model_for_cv, dataset.X, dataset.y, cv_folds=cv_folds, random_state=random_state)

    full_model = fit_full_model(get_model(model_name), dataset.X, dataset.y)

    return {
        "dataset": dataset,
        "y_true": dataset.y,
        "y_pred": y_pred,
        "model": full_model,
    }
