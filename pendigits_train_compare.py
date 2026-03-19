from __future__ import annotations

import argparse
import io
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import randint


UCI_TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/pendigits.tra"
UCI_TEST_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/pendigits/pendigits.tes"


@dataclass(frozen=True)
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]


def _read_uci_csv(url: str) -> Tuple[np.ndarray, np.ndarray]:
    with urllib.request.urlopen(url, timeout=20) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    df = pd.read_csv(io.StringIO(raw), header=None)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = df.iloc[:, -1].to_numpy(dtype=np.int64)
    return X, y


def load_pendigits(cache_dir: Path | None = None) -> Dataset:
    """
    Tries UCI official train/test first (fast + deterministic).
    Falls back to OpenML if UCI is unreachable.
    """
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("SCIKIT_LEARN_DATA", str(cache_dir))

    try:
        X_train, y_train = _read_uci_csv(UCI_TRAIN_URL)
        X_test, y_test = _read_uci_csv(UCI_TEST_URL)
        feature_names = [f"input{i}" for i in range(1, X_train.shape[1] + 1)]
        return Dataset(X_train, y_train, X_test, y_test, feature_names)
    except Exception:
        bunch = fetch_openml("pendigits", version=1, as_frame=False, parser="auto")
        X = bunch.data.astype(np.float32, copy=False)
        y = bunch.target.astype(np.int64, copy=False)
        feature_names = [f"input{i}" for i in range(1, X.shape[1] + 1)]

        # Standard split used widely for this dataset: use UCI test size if possible.
        # If OpenML doesn't provide official split, do our own stratified split by slicing:
        # We'll approximate UCI sizes by creating an 80/20 split stratified.
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        return Dataset(X_train, y_train, X_test, y_test, feature_names)


def _report(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, digits=4),
    }


def tune_decision_tree(
    X: np.ndarray, y: np.ndarray, cv: StratifiedKFold, n_iter: int
) -> RandomizedSearchCV:
    pipe = Pipeline(
        steps=[
            ("clf", DecisionTreeClassifier(random_state=42)),
        ]
    )
    param_dist = {
        "clf__criterion": ["gini", "entropy", "log_loss"],
        "clf__max_depth": [None, 5, 10, 15, 20, 30, 40],
        "clf__min_samples_split": randint(2, 31),
        "clf__min_samples_leaf": randint(1, 21),
        "clf__max_features": [None, "sqrt", "log2"],
        "clf__ccp_alpha": [0.0, 1e-4, 1e-3, 1e-2],
    }

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        n_iter=n_iter,
        random_state=42,
    )
    search.fit(X, y)
    return search


def tune_random_forest(
    X: np.ndarray, y: np.ndarray, cv: StratifiedKFold, n_iter: int
) -> RandomizedSearchCV:
    pipe = Pipeline(
        steps=[
            (
                "clf",
                RandomForestClassifier(
                    random_state=42,
                    n_jobs=-1,
                    oob_score=False,
                ),
            ),
        ]
    )
    param_dist = {
        "clf__n_estimators": randint(150, 501),
        "clf__criterion": ["gini", "entropy", "log_loss"],
        "clf__max_depth": [None, 15, 25, 35, 50],
        "clf__min_samples_split": randint(2, 21),
        "clf__min_samples_leaf": randint(1, 11),
        "clf__max_features": ["sqrt", "log2", None],
        "clf__bootstrap": [True, False],
        "clf__class_weight": [None, "balanced"],
    }

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        n_iter=n_iter,
        random_state=42,
    )
    search.fit(X, y)
    return search


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default=".cache", help="Cache dir for dataset")
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--dt-iter", type=int, default=40, help="RandomizedSearch iterations for DT")
    parser.add_argument("--rf-iter", type=int, default=30, help="RandomizedSearch iterations for RF")
    parser.add_argument("--out", type=str, default="results.txt")
    args = parser.parse_args()

    print("Loading dataset...", flush=True)
    data = load_pendigits(Path(args.cache_dir))
    print(
        f"Loaded: train={data.X_train.shape}, test={data.X_test.shape}",
        flush=True,
    )
    cv = StratifiedKFold(n_splits=args.cv_splits, shuffle=True, random_state=42)

    print(f"Tuning DecisionTree (n_iter={args.dt_iter})...", flush=True)
    dt_search = tune_decision_tree(data.X_train, data.y_train, cv=cv, n_iter=args.dt_iter)
    print("Tuning RandomForest...", flush=True)
    rf_search = tune_random_forest(data.X_train, data.y_train, cv=cv, n_iter=args.rf_iter)

    dt_pred = dt_search.best_estimator_.predict(data.X_test)
    rf_pred = rf_search.best_estimator_.predict(data.X_test)

    dt_rep = _report("DecisionTree(best)", data.y_test, dt_pred)
    rf_rep = _report("RandomForest(best)", data.y_test, rf_pred)

    lines: list[str] = []
    for rep, search in [(dt_rep, dt_search), (rf_rep, rf_search)]:
        lines.append("=" * 80)
        lines.append(rep["model"])
        lines.append(f"Best CV accuracy: {search.best_score_:.6f}")
        lines.append(f"Best params: {search.best_params_}")
        lines.append(f"Test accuracy: {rep['accuracy']:.6f}")
        lines.append(f"Test F1 macro: {rep['f1_macro']:.6f}")
        lines.append(f"Test F1 weighted: {rep['f1_weighted']:.6f}")
        lines.append("")
        lines.append("Classification report:")
        lines.append(rep["classification_report"])

    lines.append("=" * 80)
    lines.append("Confusion matrices (rows=true, cols=pred):")
    lines.append("DecisionTree:")
    lines.append(np.array2string(dt_rep["confusion_matrix"]))
    lines.append("RandomForest:")
    lines.append(np.array2string(rf_rep["confusion_matrix"]))
    lines.append("=" * 80)

    Path(args.out).write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nSaved to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

