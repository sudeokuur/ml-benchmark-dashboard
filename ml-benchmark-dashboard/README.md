# ML Benchmark Dashboard

An end-to-end ML experimentation pipeline that benchmarks multiple classification algorithms — Logistic Regression, Random Forest, SVM, Gradient Boosting, and XGBoost — across several classic datasets using cross-validation, with an interactive Streamlit dashboard on top.

## Features

- **Cross-validated benchmarking** — stratified k-fold CV for every dataset × model combination, scoring accuracy, macro F1, macro precision/recall, and ROC-AUC (one-vs-rest), plus fit/score time.
- **Interactive dashboard** (`app.py`) — pick datasets and models in the sidebar, see a sortable leaderboard, per-metric comparison bar charts, per-fold score distributions (box plots), and a drill-down confusion matrix + feature importance view for any dataset/model pair.
- **Headless CLI** (`scripts/run_benchmark_cli.py`) — runs the identical benchmark logic without Streamlit, for CI or scripted use; writes `results.csv` and a Markdown leaderboard.
- **Built-in datasets** — Iris, Wine, Breast Cancer, and Digits (all bundled with scikit-learn, no downloads required).
- **Graceful XGBoost handling** — if `xgboost` isn't installed, it's automatically excluded from the model list with a note, rather than crashing the app.

## Project layout

```
ml-benchmark-dashboard/
├── app.py                        # Streamlit dashboard entrypoint
├── benchmark/
│   ├── datasets.py               # built-in dataset loaders/registry
│   ├── models.py                 # algorithm registry (incl. XGBoost fallback)
│   ├── evaluation.py             # cross-validation + metric aggregation
│   ├── runner.py                 # orchestrates the dataset x model matrix
│   └── viz.py                    # Plotly figure builders shared by app.py
├── scripts/
│   └── run_benchmark_cli.py      # headless CLI benchmark runner
├── results/                      # CLI output lands here
├── tests/
└── requirements.txt
```

## Setup

```bash
git clone <this-repo>
cd ml-benchmark-dashboard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

XGBoost is optional — if you don't want it, remove it from `requirements.txt` and it'll be excluded from the model list automatically.

## Running the dashboard

```bash
streamlit run app.py
```

This opens a local dashboard where you can:

1. Select which datasets and models to include (sidebar).
2. Set the number of CV folds.
3. Click **Run benchmark** to score every dataset × model combination.
4. View the leaderboard, comparison charts, and per-fold score distributions.
5. Drill into any single dataset/model pair for a confusion matrix and (for tree-based models) a feature importance chart.
6. Download the full results table as CSV.

## Running headless (CLI)

```bash
python scripts/run_benchmark_cli.py --datasets iris,wine,breast_cancer,digits --models all --cv 5 --output results/
```

Options:

- `--datasets` — comma-separated dataset names, or `all` (default: `all`)
- `--models` — comma-separated model names, or `all` (default: `all`)
- `--cv` — number of cross-validation folds (default: 5)
- `--output` — output directory for `results.csv` and `leaderboard.md` (default: `results/`)

## Metrics

For each dataset/model pair, the pipeline reports (mean ± std across folds):

- **Accuracy**
- **Macro F1** — unweighted average of per-class F1, robust to class imbalance
- **Macro precision / recall**
- **ROC-AUC** (one-vs-rest, macro-averaged for multiclass) — requires the model to support `predict_proba`; SVM is configured with `probability=True` for this reason, which makes it noticeably slower to fit
- **Fit time** — mean seconds to fit per fold, useful for comparing accuracy against training cost

## Adding a dataset or model

- **New dataset**: add a loader function to `benchmark/datasets.py` and register it in `DATASET_REGISTRY`. It just needs to return `(X, y, feature_names, target_names)`.
- **New model**: add a constructor to `MODEL_REGISTRY` in `benchmark/models.py`. Any scikit-learn-compatible estimator (implements `fit`/`predict`, and ideally `predict_proba`) works.

## Notes on reproducibility

Every model is constructed with `random_state=42` where applicable, and cross-validation uses a fixed `StratifiedKFold(shuffle=True, random_state=42)`, so results are reproducible across runs. Absolute numbers will still vary by scikit-learn/XGBoost version.

## License

MIT — see `LICENSE`.
