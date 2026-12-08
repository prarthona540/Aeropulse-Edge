"""Train baseline classifiers under Stratified 5-Fold CV and Block-Wise Session CV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Allow running both as `python src/train.py` and `python -m src.train`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    DEFAULT_RAW_PATH,
    LABEL_COL,
    SESSION_COL,
    preprocess_dataset,
)

DEFAULT_REPORT_PATH: Path = Path("artifacts/reports/baseline_metrics.json")
RANDOM_STATE: int = 42


def build_models(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create baseline classification pipelines."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=2000, random_state=random_state)),
            ]
        ),
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute core classification metrics for a single prediction array."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def evaluate_model_cv(
    estimator: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    labels: list[int],
) -> dict[str, Any]:
    """Run cross-validation over precomputed splits and return fold and OOF metrics."""
    oof_preds = np.empty_like(y)
    fold_metrics: list[dict[str, Any]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y[train_idx])
        preds = model.predict(X.iloc[val_idx])
        oof_preds[val_idx] = preds

        scores = _compute_metrics(y[val_idx], preds)
        fold_metrics.append(
            {
                "fold": fold_idx,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                **scores,
            }
        )

    metric_keys = ("accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro")
    mean_scores = {k: float(np.mean([f[k] for f in fold_metrics])) for k in metric_keys}
    std_scores = {k: float(np.std([f[k] for f in fold_metrics])) for k in metric_keys}

    report_dict = classification_report(
        y, oof_preds, labels=labels, output_dict=True, zero_division=0
    )
    per_class = {
        str(lbl): {
            "precision": float(report_dict[str(lbl)]["precision"]),
            "recall": float(report_dict[str(lbl)]["recall"]),
            "f1": float(report_dict[str(lbl)]["f1-score"]),
            "support": int(report_dict[str(lbl)]["support"]),
        }
        for lbl in labels
    }

    return {
        "mean": mean_scores,
        "std": std_scores,
        "oof": {
            **_compute_metrics(y, oof_preds),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix(y, oof_preds, labels=labels).tolist(),
        },
        "folds": fold_metrics,
    }


def run_training(
    input_path: str | Path = DEFAULT_RAW_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Preprocess dataset, evaluate all models under both CV schemes, and save JSON report."""
    df, feature_cols, dataset_stats = preprocess_dataset(input_path=input_path)
    X = df[feature_cols]
    y = df[LABEL_COL].to_numpy()
    groups = df[SESSION_COL].to_numpy()
    labels = sorted(int(lbl) for lbl in np.unique(y))

    stratified_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    block_cv = StratifiedGroupKFold(n_splits=n_splits)

    cv_splits: dict[str, dict[str, Any]] = {
        "stratified_5fold": {
            "description": "Standard Stratified 5-Fold CV (row-level splits)",
            "splitter": f"StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={random_state})",
            "splits": list(stratified_cv.split(X, y)),
        },
        "block_wise_session_cv": {
            "description": "Block-Wise Session CV grouped by continuous session_id",
            "splitter": f"StratifiedGroupKFold(n_splits={n_splits})",
            "splits": list(block_cv.split(X, y, groups)),
        },
    }

    models = build_models(random_state=random_state)
    results: dict[str, dict[str, Any]] = {}

    for cv_name, cv_cfg in cv_splits.items():
        results[cv_name] = {}
        for model_name, estimator in models.items():
            results[cv_name][model_name] = evaluate_model_cv(
                estimator=estimator,
                X=X,
                y=y,
                splits=cv_cfg["splits"],
                labels=labels,
            )

    cv_gap_summary = {
        model_name: {
            "accuracy_drop": float(
                results["stratified_5fold"][model_name]["mean"]["accuracy"]
                - results["block_wise_session_cv"][model_name]["mean"]["accuracy"]
            ),
            "f1_macro_drop": float(
                results["stratified_5fold"][model_name]["mean"]["f1_macro"]
                - results["block_wise_session_cv"][model_name]["mean"]["f1_macro"]
            ),
        }
        for model_name in models
    }

    report: dict[str, Any] = {
        "dataset": {
            **dataset_stats,
            "labels": labels,
            "class_counts": {str(lbl): int((y == lbl).sum()) for lbl in labels},
            "feature_columns": feature_cols,
        },
        "cv_schemes": {
            name: {
                "description": cfg["description"],
                "splitter": cfg["splitter"],
                "n_splits": n_splits,
            }
            for name, cfg in cv_splits.items()
        },
        "models": list(models.keys()),
        "results": results,
        "cv_gap_summary": cv_gap_summary,
    }

    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline models and save CV metrics.")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH, help="Path to raw CSV.")
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Path to output metrics JSON.",
    )
    args = parser.parse_args()

    report = run_training(input_path=args.input, report_path=args.report)

    print(
        f"Dataset: {report['dataset']['processed_rows']} rows, "
        f"{report['dataset']['num_sessions']} sessions, "
        f"{report['dataset']['num_features']} features"
    )
    for cv_name, model_results in report["results"].items():
        print(f"\n[{cv_name}]")
        for model_name, metrics in model_results.items():
            m = metrics["mean"]
            s = metrics["std"]
            print(
                f"  {model_name:<20} "
                f"acc={m['accuracy']:.4f} +/- {s['accuracy']:.4f} | "
                f"f1_macro={m['f1_macro']:.4f} +/- {s['f1_macro']:.4f} | "
                f"f1_weighted={m['f1_weighted']:.4f}"
            )
    print(f"\nSaved metrics report to {args.report}")


if __name__ == "__main__":
    main()
