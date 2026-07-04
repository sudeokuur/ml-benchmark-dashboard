"""Built-in classification dataset registry.

All datasets ship with scikit-learn -- no downloads, no network access
required. Each loader returns a `Dataset` with the feature matrix, target
vector, and human-readable feature/target names, so the rest of the pipeline
never needs to know where the data came from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    target_names: list[str]
    description: str

    @property
    def n_samples(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    @property
    def n_classes(self) -> int:
        return len(self.target_names)


def _load_iris() -> Dataset:
    from sklearn.datasets import load_iris

    data = load_iris()
    return Dataset(
        name="iris",
        X=data.data,
        y=data.target,
        feature_names=list(data.feature_names),
        target_names=list(data.target_names),
        description="150 samples, 4 features, 3 classes -- classic small multiclass dataset.",
    )


def _load_wine() -> Dataset:
    from sklearn.datasets import load_wine

    data = load_wine()
    return Dataset(
        name="wine",
        X=data.data,
        y=data.target,
        feature_names=list(data.feature_names),
        target_names=list(data.target_names),
        description="178 samples, 13 features, 3 classes -- chemical analysis of wines.",
    )


def _load_breast_cancer() -> Dataset:
    from sklearn.datasets import load_breast_cancer

    data = load_breast_cancer()
    return Dataset(
        name="breast_cancer",
        X=data.data,
        y=data.target,
        feature_names=list(data.feature_names),
        target_names=list(data.target_names),
        description="569 samples, 30 features, 2 classes (binary) -- Wisconsin diagnostic dataset.",
    )


def _load_digits() -> Dataset:
    from sklearn.datasets import load_digits

    data = load_digits()
    return Dataset(
        name="digits",
        X=data.data,
        y=data.target,
        feature_names=[f"pixel_{i}" for i in range(data.data.shape[1])],
        target_names=[str(d) for d in data.target_names],
        description="1,797 samples, 64 features (8x8 images), 10 classes -- handwritten digit recognition.",
    )


DATASET_REGISTRY = {
    "iris": _load_iris,
    "wine": _load_wine,
    "breast_cancer": _load_breast_cancer,
    "digits": _load_digits,
}

_cache: dict[str, Dataset] = {}


def load_dataset(name: str) -> Dataset:
    """Load (and cache) a dataset by registry name."""
    if name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{name}'. Available: {sorted(DATASET_REGISTRY)}")
    if name not in _cache:
        _cache[name] = DATASET_REGISTRY[name]()
    return _cache[name]


def available_datasets() -> list[str]:
    return sorted(DATASET_REGISTRY)


def resolve_dataset_names(names: str | list[str]) -> list[str]:
    """Turn 'all' or a comma-separated string into a validated list of dataset names."""
    if isinstance(names, str):
        if names.strip().lower() == "all":
            return available_datasets()
        names = [n.strip() for n in names.split(",") if n.strip()]
    unknown = set(names) - set(DATASET_REGISTRY)
    if unknown:
        raise ValueError(f"Unknown dataset(s): {sorted(unknown)}. Available: {available_datasets()}")
    return list(names)
