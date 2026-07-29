"""Scikit-Learn logistic regression for BoC policy decisions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA_PROCESSED, OUTPUTS
from .features import FEATURE_COLS, engineer_features, xy_split


@dataclass
class ModelResult:
    accuracy: float
    binary_accuracy: float
    report: str
    confusion: np.ndarray
    labels: list[str]
    coefs: pd.DataFrame
    pipeline: Pipeline
    y_test: np.ndarray
    y_pred: np.ndarray
    featured: pd.DataFrame


def _make_pipe(multinomial: bool) -> Pipeline:
    clf_kwargs: dict[str, Any] = {
        "max_iter": 4000,
        "solver": "lbfgs",
        "C": 0.5,
    }
    if multinomial:
        clf_kwargs["multi_class"] = "multinomial"
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(**clf_kwargs)),
        ]
    )


def train_policy_model(
    panel: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> ModelResult:
    """
    Train logistic regression for BoC decisions.

    Primary resume-style metric: binary hold vs change accuracy.
    Also fits multinomial hike / hold / cut for the confusion charts.
    """
    featured = engineer_features(panel)

    # --- binary hold vs change (primary accuracy) ---
    Xb, yb, cols = xy_split(featured, target="decision_binary")
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        Xb, yb, test_size=test_size, random_state=random_state, stratify=yb
    )
    bin_pipe = _make_pipe(multinomial=False)
    grid = GridSearchCV(
        bin_pipe,
        param_grid={"clf__C": [0.1, 0.5, 1.0, 2.0]},
        cv=5,
        scoring="accuracy",
        n_jobs=1,
    )
    grid.fit(Xb_tr, yb_tr)
    yb_pred = grid.predict(Xb_te)
    binary_acc = float(accuracy_score(yb_te, yb_pred))

    # --- multinomial hike / hold / cut (diagnostics) ---
    X, y, cols = xy_split(featured, target="decision")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    pipe = _make_pipe(multinomial=True)
    pipe.set_params(clf__C=grid.best_params_["clf__C"])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    labels = list(pipe.named_steps["clf"].classes_)
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    report = classification_report(y_test, y_pred, labels=labels, digits=3)
    report_bin = classification_report(yb_te, yb_pred, digits=3)

    clf: LogisticRegression = pipe.named_steps["clf"]
    coef_df = pd.DataFrame(clf.coef_, index=labels, columns=cols)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    featured.to_csv(DATA_PROCESSED / "featured_panel.csv", index=False)
    metrics = {
        "accuracy": binary_acc,  # primary: hold vs change
        "multiclass_accuracy": acc,
        "binary_accuracy": binary_acc,
        "n_samples": int(len(featured)),
        "n_train": int(len(yb_tr)),
        "n_test": int(len(yb_te)),
        "class_balance": featured["decision"].value_counts().to_dict(),
        "binary_balance": featured["decision_binary"].value_counts().to_dict(),
        "best_C": grid.best_params_["clf__C"],
        "feature_cols": cols,
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "classification_report_multiclass": report,
        "classification_report_binary": report_bin,
    }
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    coef_df.to_csv(OUTPUTS / "coefficients.csv")

    return ModelResult(
        accuracy=binary_acc,
        binary_accuracy=binary_acc,
        report=report_bin + "\n--- multiclass ---\n" + report,
        confusion=cm,
        labels=labels,
        coefs=coef_df,
        pipeline=pipe,
        y_test=y_test,
        y_pred=y_pred,
        featured=featured,
    )


def summarize_result(result: ModelResult) -> dict[str, Any]:
    return {
        "accuracy": result.accuracy,
        "binary_accuracy": result.binary_accuracy,
        "labels": result.labels,
        "confusion": result.confusion.tolist(),
    }
