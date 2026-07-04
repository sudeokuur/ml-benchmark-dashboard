"""Integration tests for the full benchmark runner. These require scikit-learn
(and, for the xgboost-specific case, xgboost) to be installed, since they
exercise real cross-validation end to end -- kept fast by using small
datasets/fold counts and skipping the heavier models where possible.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _has_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401

        return True
    except ImportError:
        return False


HAS_SKLEARN = _has_sklearn()
pytestmark = pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")


def test_run_benchmark_produces_expected_shape():
    from benchmark.runner import run_benchmark

    summary_df, detailed_df = run_benchmark(["iris"], ["logistic_regression", "random_forest"], cv_folds=3)

    assert len(summary_df) == 2  # 1 dataset x 2 models
    assert set(summary_df["model"]) == {"logistic_regression", "random_forest"}
    assert (summary_df["accuracy_mean"] > 0.5).all()  # iris is easy; sanity floor, not a tight bound
    assert "roc_auc_ovr_mean" in summary_df.columns

    # 2 models x 5 metrics x 3 folds = 30 detailed rows (fit_time/score_time excluded from SCORING but
    # cross_validate also returns those -- just check we have at least the 5 scored metrics x folds).
    assert len(detailed_df[(detailed_df["model"] == "logistic_regression")]) >= 3 * 4


def test_run_benchmark_multiple_datasets_and_models():
    from benchmark.runner import run_benchmark

    summary_df, _ = run_benchmark(["iris", "wine"], ["logistic_regression"], cv_folds=3)
    assert len(summary_df) == 2
    assert set(summary_df["dataset"]) == {"iris", "wine"}


def test_run_single_with_predictions_returns_full_length_predictions():
    from benchmark.datasets import load_dataset
    from benchmark.runner import run_single_with_predictions

    result = run_single_with_predictions("iris", "logistic_regression", cv_folds=3)
    dataset = load_dataset("iris")

    assert len(result["y_pred"]) == dataset.n_samples
    assert hasattr(result["model"], "predict")


def test_feature_importance_extraction_for_tree_model():
    from benchmark.datasets import load_dataset
    from benchmark.evaluation import fit_full_model
    from benchmark.models import get_model
    from benchmark.viz import extract_feature_importance

    dataset = load_dataset("iris")
    model = fit_full_model(get_model("random_forest"), dataset.X, dataset.y)
    result = extract_feature_importance(model, dataset.feature_names)

    assert result is not None
    names, importances = result
    assert len(names) == len(importances) == dataset.n_features


def test_feature_importance_none_for_svm():
    from benchmark.datasets import load_dataset
    from benchmark.evaluation import fit_full_model
    from benchmark.models import get_model
    from benchmark.viz import extract_feature_importance

    dataset = load_dataset("iris")
    model = fit_full_model(get_model("svm"), dataset.X, dataset.y)
    result = extract_feature_importance(model, dataset.feature_names)

    assert result is None
