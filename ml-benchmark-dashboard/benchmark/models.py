"""Model registry: a name -> constructor mapping for every algorithm the
benchmark can compare. Constructors (not instances) are stored so every run
gets a fresh, unfitted estimator -- important since the same model may be
benchmarked across several datasets in one session.

XGBoost is treated as optional: if it isn't installed, it's silently dropped
from the available model list (with a note) rather than crashing the whole
pipeline, since it's a heavier, non-scikit-learn dependency.
"""

from __future__ import annotations

from typing import Callable

try:
    from xgboost import XGBClassifier

    _XGBOOST_AVAILABLE = True
    _XGBOOST_IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover - exercised only when xgboost isn't installed
    _XGBOOST_AVAILABLE = False
    _XGBOOST_IMPORT_ERROR = str(exc)


def _build_logistic_regression():
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=2000, random_state=42)


def _build_random_forest():
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)


def _build_svm():
    from sklearn.svm import SVC

    # probability=True is required for ROC-AUC scoring (predict_proba) and
    # makes SVM noticeably slower to fit than the other models -- this is
    # expected and worth surfacing in the fit-time comparison.
    return SVC(probability=True, random_state=42)


def _build_gradient_boosting():
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier(random_state=42)


def _build_xgboost():
    if not _XGBOOST_AVAILABLE:
        raise RuntimeError(
            f"xgboost is not installed ({_XGBOOST_IMPORT_ERROR}). Install with `pip install xgboost`."
        )
    return XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1)


_ALL_MODEL_BUILDERS: dict[str, Callable] = {
    "logistic_regression": _build_logistic_regression,
    "random_forest": _build_random_forest,
    "svm": _build_svm,
    "gradient_boosting": _build_gradient_boosting,
    "xgboost": _build_xgboost,
}

MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "svm": "SVM (RBF kernel)",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
}


def available_models() -> list[str]:
    """Model names that are actually usable in this environment (excludes
    xgboost if it isn't installed)."""
    names = list(_ALL_MODEL_BUILDERS)
    if not _XGBOOST_AVAILABLE:
        names.remove("xgboost")
    return names


def unavailable_models() -> dict[str, str]:
    """Registered models that can't be used right now, mapped to why."""
    if _XGBOOST_AVAILABLE:
        return {}
    return {"xgboost": f"xgboost is not installed ({_XGBOOST_IMPORT_ERROR})"}


def get_model(name: str):
    """Construct a fresh instance of the named model."""
    if name not in _ALL_MODEL_BUILDERS:
        raise ValueError(f"Unknown model '{name}'. Available: {available_models()}")
    return _ALL_MODEL_BUILDERS[name]()


def is_tree_based(name: str) -> bool:
    return name in {"random_forest", "gradient_boosting", "xgboost"}


def resolve_model_names(names: str | list[str]) -> list[str]:
    """Turn 'all' or a comma-separated string into a validated list of model names.

    Silently drops unavailable models (e.g. xgboost) when 'all' is requested;
    raises if a specific unavailable/unknown model is explicitly named.
    """
    if isinstance(names, str):
        if names.strip().lower() == "all":
            return available_models()
        names = [n.strip() for n in names.split(",") if n.strip()]

    unknown = set(names) - set(_ALL_MODEL_BUILDERS)
    if unknown:
        raise ValueError(f"Unknown model(s): {sorted(unknown)}. Available: {available_models()}")

    unavailable = set(names) & set(unavailable_models())
    if unavailable:
        reasons = "; ".join(f"{m}: {unavailable_models()[m]}" for m in sorted(unavailable))
        raise ValueError(f"Requested model(s) are not available: {reasons}")

    return list(names)
