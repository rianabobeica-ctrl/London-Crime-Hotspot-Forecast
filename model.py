"""Models and crime-specific evaluation metrics."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE


def get_candidates() -> dict:
    """Interpretable models plus a 'no skill' classifier."""
    return {
        "Baseline (no skill)": DummyClassifier(strategy="prior"),
        "Logistic regression": Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            random_state=RANDOM_STATE,
        ),
    }


def flag_top_fraction(panel: pd.DataFrame, score: pd.Series, fraction: float = 0.20):
    """Operational rule: flag the riskiest `fraction` of cells in each month."""
    frame = panel[["month"]].copy()
    frame["score"] = np.asarray(score)
    frame["rank"] = frame.groupby("month")["score"].rank(
        ascending=False, method="first"
    )
    frame["size"] = frame.groupby("month")["score"].transform("size")
    return frame["rank"] <= fraction * frame["size"]


def score_predictions(panel, probabilities, threshold, fraction=0.20) -> dict:
    """Standard metrics plus the capture rate police would actually care about."""
    y_true = panel["hotspot"].to_numpy()
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()

    flagged = flag_top_fraction(panel, probabilities, fraction)
    crimes_in_flagged = panel.loc[flagged, "target_count"].sum()
    capture = float(crimes_in_flagged / panel["target_count"].sum())

    flagged_10 = flag_top_fraction(panel, probabilities, 0.10)
    capture_10 = float(
        panel.loc[flagged_10, "target_count"].sum() / panel["target_count"].sum()
    )

    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "capture_top_20pct": capture,
        "capture_top_10pct": capture_10,
        "cells_flagged": int(predicted.sum()),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
    }


def recent_hotspots_baseline(panel, fraction=0.20) -> dict:
    """Naive 'patrol last month's busiest cells' strategy, for comparison."""
    flagged = flag_top_fraction(panel, panel["lag_1"], fraction)
    y_true = panel["hotspot"].to_numpy()
    predicted = flagged.to_numpy()
    capture = float(
        panel.loc[flagged, "target_count"].sum() / panel["target_count"].sum()
    )
    return {
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "capture_top_20pct": capture,
    }


def compare_models(X_train, y_train, X_val, y_val, panel_val):
    """Fit candidates on train only and rank them on a later validation month set."""
    leaderboard, scores = [], {}
    for name, estimator in get_candidates().items():
        estimator.fit(X_train, y_train)
        probabilities = estimator.predict_proba(X_val)[:, 1]
        scores[name] = probabilities
        metrics = score_predictions(panel_val, probabilities, threshold=0.5)
        leaderboard.append(
            {
                "model": name,
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "f1@0.50": metrics["f1"],
                "capture_top_20pct": metrics["capture_top_20pct"],
            }
        )
    leaderboard.append(
        {"model": "Recent-hotspots rule", "roc_auc": None, "pr_auc": None,
         "f1@0.50": recent_hotspots_baseline(panel_val)["f1"],
         "capture_top_20pct": recent_hotspots_baseline(panel_val)["capture_top_20pct"]}
    )
    return (
        pd.DataFrame(leaderboard).sort_values("pr_auc", ascending=False,
                                              na_position="last").reset_index(drop=True),
        scores,
    )


def choose_threshold(y_true, probabilities, grid=np.arange(0.05, 0.86, 0.01)):
    """F1-optimal decision threshold, tuned on validation data only."""
    f1_values = [
        f1_score(y_true, probabilities >= t, zero_division=0) for t in grid
    ]
    return float(grid[int(np.argmax(f1_values))])


def feature_importance(model, X_test, y_test, feature_names) -> pd.DataFrame:
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": result.importances_mean,
                "std": result.importances_std,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
