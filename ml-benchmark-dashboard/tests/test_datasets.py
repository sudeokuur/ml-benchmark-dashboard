"""Tests for the dataset registry.

`resolve_dataset_names` and `available_datasets` don't touch scikit-learn at
all (only the individual `_load_*` functions do, lazily) so they're testable
even in environments without scikit-learn installed.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.datasets import DATASET_REGISTRY, available_datasets, resolve_dataset_names


def _has_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401

        return True
    except ImportError:
        return False


HAS_SKLEARN = _has_sklearn()


def test_available_datasets_matches_registry():
    assert available_datasets() == sorted(DATASET_REGISTRY)


def test_resolve_all_returns_every_dataset():
    assert resolve_dataset_names("all") == available_datasets()


def test_resolve_comma_separated_string():
    assert resolve_dataset_names("iris, wine") == ["iris", "wine"]


def test_resolve_list_passthrough():
    assert resolve_dataset_names(["digits"]) == ["digits"]


def test_resolve_unknown_dataset_raises():
    with pytest.raises(ValueError):
        resolve_dataset_names("not_a_real_dataset")


@pytest.mark.skipif(not HAS_SKLEARN, reason="scikit-learn not installed")
def test_load_each_dataset_shapes():
    from benchmark.datasets import load_dataset

    expectations = {
        "iris": (150, 4, 3),
        "wine": (178, 13, 3),
        "breast_cancer": (569, 30, 2),
        "digits": (1797, 64, 10),
    }
    for name, (n_samples, n_features, n_classes) in expectations.items():
        ds = load_dataset(name)
        assert ds.n_samples == n_samples
        assert ds.n_features == n_features
        assert ds.n_classes == n_classes
        assert ds.X.shape == (n_samples, n_features)
        assert ds.y.shape == (n_samples,)
