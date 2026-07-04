#!/usr/bin/env python
"""Headless CLI: run the same benchmark as the Streamlit dashboard and write
results.csv + a Markdown leaderboard, without needing Streamlit at all.

Usage:
    python scripts/run_benchmark_cli.py --datasets all --models all --cv 5 --output results/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/run_benchmark_cli.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tabulate import tabulate

from benchmark.datasets import resolve_dataset_names
from benchmark.models import resolve_model_names, unavailable_models
from benchmark.runner import run_benchmark


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ML benchmark headlessly (no Streamlit).")
    parser.add_argument("--datasets", default="all", help="Comma-separated dataset names, or 'all'.")
    parser.add_argument("--models", default="all", help="Comma-separated model names, or 'all'.")
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument("--output", default="results/", help="Output directory for results.csv / leaderboard.md.")
    return parser.parse_args()


def write_leaderboard_md(summary_df, output_dir: Path) -> Path:
    path = output_dir / "leaderboard.md"
    leaderboard = summary_df.sort_values("accuracy_mean", ascending=False)
    cols = [
        "dataset", "model_display_name", "accuracy_mean", "f1_macro_mean",
        "precision_macro_mean", "recall_macro_mean", "roc_auc_ovr_mean", "wall_time_seconds",
    ]
    headers = ["Dataset", "Model", "Accuracy", "Macro F1", "Macro Precision", "Macro Recall", "ROC-AUC (OvR)", "Wall Time (s)"]
    table = tabulate(leaderboard[cols].values.tolist(), headers=headers, tablefmt="github", floatfmt=".4f")

    with open(path, "w", encoding="utf-8") as f:
        f.write("# ML Benchmark Leaderboard\n\n")
        f.write(table)
        f.write("\n")
    return path


def main() -> None:
    args = parse_args()

    missing = unavailable_models()
    for name, reason in missing.items():
        print(f"Note: '{name}' is unavailable and will be excluded: {reason}", file=sys.stderr)

    dataset_names = resolve_dataset_names(args.datasets)
    model_names = resolve_model_names(args.models)

    print(f"Running benchmark: {len(dataset_names)} dataset(s) x {len(model_names)} model(s), cv={args.cv}...", file=sys.stderr)

    summary_df, detailed_df = run_benchmark(dataset_names, model_names, cv_folds=args.cv)

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "results.csv"
    summary_df.to_csv(csv_path, index=False)

    detailed_path = output_dir / "results_detailed.csv"
    detailed_df.to_csv(detailed_path, index=False)

    md_path = write_leaderboard_md(summary_df, output_dir)

    print("\nDone. Wrote:", file=sys.stderr)
    print(f"  {csv_path}", file=sys.stderr)
    print(f"  {detailed_path}", file=sys.stderr)
    print(f"  {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
