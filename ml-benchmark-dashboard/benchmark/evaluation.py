"""Cross-validation scoring and metric aggregation.

Deliberately split into two layers:
  - `cross_validate_model` / `cross_val_predictions` do the actual sklearn
    work (require scikit-learn installed).
  - `aggregate_fold_scores` is pure numpy over whatever dict-of-arrays it's
    given, so it can be unit tested with synthetic fold scores without
    scikit-learn installed or any model actually being fit.
"""

from __future__ import annotations

import numpy as np

SCORING = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "roc_auc_ovr": "roc_auc_ovr",
}


def cross_validate_model(model, X, y, cv_folds: int = 5, random_state: int = 42) -> dict[str, np.ndarray]:
    """Run stratified k-fold CV for one model, scoring every metric in `SCORING`.

    If ROC-AUC can't be computed (e.g. the model has no `predict_proba`, or a
    fold ends up with a degenerate class distribution), it's filled with NaN
    rather than aborting the whole run -- one metric failing shouldn't take
    down accuracy/F1/precision/recall too.
    """
    from sklearn.model_selection import StratifiedKFold, cross_validate

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    try:
        results = cross_validate(model, X, y, cv=cv, scoring=SCORING, return_train_score=False, error_score="raise")
    except Exception:  # noqa: BLE001 - most likely roc_auc_ovr failing; retry without it
        reduced_scoring = {k: v for k, v in SCORING.items() if k != "roc_auc_ovr"}
        results = cross_validate(model, X, y, cv=cv, scoring=reduced_scoring, return_train_score=False)
        results["test_roc_auc_ovr"] = np.full(cv_folds, np.nan)

    return results


def aggregate_fold_scores(cv_results: dict[str, "np.ndarray | list[float]"]) -> dict[str, float]:
    """Reduce raw per-fold scores (as returned by `cross_validate_model`, or any
    dict of `{"test_<metric>": [fold scores...]}` / `{"fit_time": [...]}`) to
    mean/std per metric. NaNs are excluded from the mean/std computation.

    Pure numpy -- no scikit-learn dependency, so this is unit-testable with
    hand-built fold-score dicts.
    """
    agg: dict[str, float] = {}
    for key, values in cv_results.items():
        values = np.asarray(values, dtype=float)
        clean = values[~np.isnan(values)]
        short_key = key[len("test_") :] if key.startswith("test_") else key
        agg[f"{short_key}_mean"] = float(np.mean(clean)) if len(clean) else float("nan")
        agg[f"{short_key}_std"] = float(np.std(clean)) if len(clean) else float("nan")
    return agg


def cross_val_predictions(model, X, y, cv_folds: int = 5, random_state: int = 42) -> np.ndarray:
    """Out-of-fold predictions for every sample, for confusion matrix display.

    Uses the same CV split scheme as `cross_validate_model` so results are
    consistent with the reported scores.
    """
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    return cross_val_predict(model, X, y, cv=cv)


def fit_full_model(model, X, y):
    """Fit a model on the entire dataset (not part of CV scoring) -- used only
    for interpretability views like feature importance, where we want a single
    concrete fitted model rather than 5 separate fold-models."""
    model.fit(X, y)
    return model
