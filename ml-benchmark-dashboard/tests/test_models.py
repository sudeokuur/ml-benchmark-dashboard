"""Tests for the model registry, including the xgboost-unavailable fallback path.

`available_models`, `unavailable_models`, and `resolve_model_names` don't
require scikit-learn or xgboost to be importable at the top level -- only
`get_model(...)` (which lazily imports the specific library) does.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.models import (
    MODEL_DISPLAY_NAMES,
    available_models,
    is_tree_based,
    resolve_model_names,
    unavailable_models,
)


def _has_xgboost() -> bool:
    try:
        import xgboost  # noqa: F401

        return True
    except ImportError:
        return False


HAS_XGBOOST = _has_xgboost()


def test_available_models_always_includes_core_sklearn_models():
    names = available_models()
    for expected in ("logistic_regression", "random_forest", "svm", "gradient_boosting"):
        assert expected in names


def test_xgboost_availability_is_reported_consistently():
    names = available_models()
    missing = unavailable_models()
    if HAS_XGBOOST:
        assert "xgboost" in names
        assert "xgboost" not in missing
    else:
        assert "xgboost" not in names
        assert "xgboost" in missing
        assert "not installed" in missing["xgboost"]


def test_every_available_model_has_a_display_name():
    for name in available_models():
        assert name in MODEL_DISPLAY_NAMES


def test_is_tree_based():
    assert is_tree_based("random_forest") is True
    assert is_tree_based("gradient_boosting") is True
    assert is_tree_based("xgboost") is True
    assert is_tree_based("logistic_regression") is False
    assert is_tree_based("svm") is False


def test_resolve_all_matches_available():
    assert resolve_model_names("all") == available_models()


def test_resolve_unknown_model_raises():
    with pytest.raises(ValueError):
        resolve_model_names("not_a_real_model")


@pytest.mark.skipif(HAS_XGBOOST, reason="only meaningful when xgboost is NOT installed")
def test_resolve_explicit_unavailable_model_raises_with_reason():
    with pytest.raises(ValueError, match="not available"):
        resolve_model_names("xgboost")
