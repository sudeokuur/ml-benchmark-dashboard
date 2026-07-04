"""Tests for pure metric-aggregation logic (no scikit-learn required --
`aggregate_fold_scores` operates on plain dict-of-arrays)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.evaluation import aggregate_fold_scores


def test_aggregate_computes_mean_and_std():
    cv_results = {
        "test_accuracy": [0.9, 0.8, 1.0, 0.9, 0.9],
        "fit_time": [0.01, 0.02, 0.015, 0.012, 0.018],
    }
    agg = aggregate_fold_scores(cv_results)
    assert agg["accuracy_mean"] == np.mean(cv_results["test_accuracy"])
    assert agg["accuracy_std"] == np.std(cv_results["test_accuracy"])
    assert "fit_time_mean" in agg and "fit_time_std" in agg


def test_aggregate_strips_test_prefix():
    cv_results = {"test_f1_macro": [0.5, 0.6]}
    agg = aggregate_fold_scores(cv_results)
    assert "f1_macro_mean" in agg
    assert "test_f1_macro_mean" not in agg


def test_aggregate_excludes_nans_from_mean():
    cv_results = {"test_roc_auc_ovr": [0.9, float("nan"), 0.95, float("nan"), 0.92]}
    agg = aggregate_fold_scores(cv_results)
    expected_mean = np.mean([0.9, 0.95, 0.92])
    assert abs(agg["roc_auc_ovr_mean"] - expected_mean) < 1e-9


def test_aggregate_all_nan_returns_nan_not_crash():
    cv_results = {"test_roc_auc_ovr": [float("nan")] * 5}
    agg = aggregate_fold_scores(cv_results)
    assert np.isnan(agg["roc_auc_ovr_mean"])
    assert np.isnan(agg["roc_auc_ovr_std"])
