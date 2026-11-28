"""Train the hotspot model and write artefacts consumed by the Streamlit app.

Run:  python -m src.train
"""

import json

import joblib
import pandas as pd

from .config import (
    CATEGORIES_OF_INTEREST,
    FORECASTS_PATH,
    HOTSPOT_QUANTILE,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
)
from .features import add_hotspot_labels, build_panel, load_counts, split_months
from .model import (
    choose_threshold,
    compare_models,
    feature_importance,
    get_candidates,
    recent_hotspots_baseline,
    score_predictions,
)

FORECAST_COLUMNS = [
    "month", "cell_id", "lat", "lon", "probability", "predicted_hotspot",
    "target_count", "lag_1", "roll_3", "hist_mean", "is_future",
]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    counts = load_counts()
    panel, features = build_panel(counts)
    months = split_months(panel)
    panel, hotspot_cutoff = add_hotspot_labels(
        panel, months["train"], HOTSPOT_QUANTILE
    )
    print(
        f"Cells: {panel['cell_id'].nunique()} | forecast months: "
        f"{len(set(months['train'] + months['validation'] + months['test']))}"
    )
    print(
        f"Train: {months['train'][0]}..{months['train'][-1]} | "
        f"validation: {months['validation'][0]}..{months['validation'][-1]} | "
        f"test: {months['test'][0]}..{months['test'][-1]}"
    )
    print(f"Hotspot cutoff: >{hotspot_cutoff:.0f} crimes in a cell/month\n")

    train = panel[panel["month"].isin(months["train"])]
    validation = panel[panel["month"].isin(months["validation"])]
    test = panel[panel["month"].isin(months["test"])]

    leaderboard, validation_scores = compare_models(
        train[features], train["hotspot"],
        validation[features], validation["hotspot"], validation,
    )
    print("Model selection on validation months:")
    print(leaderboard.to_string(index=False), "\n")

    best_name = leaderboard.loc[
        ~leaderboard["model"].str.contains("Baseline|Recent"), "model"
    ].iloc[0]
    threshold = choose_threshold(
        validation["hotspot"], validation_scores[best_name]
    )
    print(f"Selected: {best_name} | threshold: {threshold:.2f}")

    # The chosen model is refit on train + validation; the test months stay untouched.
    development = panel[panel["month"].isin(months["train"] + months["validation"])]
    final_model = get_candidates()[best_name]
    final_model.fit(development[features], development["hotspot"])

    test_probabilities = final_model.predict_proba(test[features])[:, 1]
    test_metrics = score_predictions(test, test_probabilities, threshold)
    naive_test = recent_hotspots_baseline(test)
    test_metrics["lift_vs_recent_hotspots"] = float(
        test_metrics["capture_top_20pct"]
        / naive_test["capture_top_20pct"]
    )
    test_metrics["precision_gain_vs_recent_hotspots"] = float(
        test_metrics["precision"] - naive_test["precision"]
    )
    test_metrics["f1_gain_vs_recent_hotspots"] = float(
        test_metrics["f1"] - naive_test["f1"]
    )

    importance = feature_importance(
        final_model, test[features], test["hotspot"], features
    )

    panel["probability"] = final_model.predict_proba(panel[features])[:, 1]
    panel["predicted_hotspot"] = (panel["probability"] >= threshold).astype(int)

    category_counts = (
        counts.pivot_table(
            index=["cell_id", "month"], columns="category", values="count",
            aggfunc="sum", fill_value=0,
        )
        .reset_index()
    )
    forecasts = panel[FORECAST_COLUMNS].merge(
        category_counts, on=["cell_id", "month"], how="left"
    )
    category_columns = [c for c in category_counts.columns if c not in ("cell_id", "month")]
    forecasts[category_columns] = forecasts[category_columns].fillna(0)
    forecasts = forecasts.sort_values(
        ["month", "probability"], ascending=[True, False]
    ).reset_index(drop=True)
    forecasts.to_csv(FORECASTS_PATH, index=False)

    artifact = {
        "model": final_model,
        "threshold": threshold,
        "best_model": best_name,
        "features": features,
        "months": months,
        "category_columns": category_columns,
        "hotspot_cutoff": hotspot_cutoff,
        "importance": importance.to_dict("records"),
        "top_categories": CATEGORIES_OF_INTEREST,
    }
    joblib.dump(artifact, MODEL_PATH)

    metrics_export = {
        "study_area": "Central London (250m grid)",
        "hotspot_definition": f"more than {hotspot_cutoff:.0f} crimes in a cell/month",
        "hotspot_quantile": HOTSPOT_QUANTILE,
        "months": months,
        "n_cells": int(panel["cell_id"].nunique()),
        "model": best_name,
        "threshold": threshold,
        "validation_leaderboard": leaderboard.to_dict("records"),
        "holdout": test_metrics,
        "recent_hotspots_baseline": naive_test,
        "top_features": importance.head(10).to_dict("records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics_export, indent=2))

    print(
        f"\nHoldout PR-AUC: {test_metrics['pr_auc']:.3f} | "
        f"ROC-AUC: {test_metrics['roc_auc']:.3f} | F1: {test_metrics['f1']:.3f}"
    )
    print(
        f"Top-20% cells capture {test_metrics['capture_top_20pct']:.1%} of crime "
        f"vs {naive_test['capture_top_20pct']:.1%} for the recent-hotspots rule "
        f"({test_metrics['lift_vs_recent_hotspots']:.2f}x lift)."
    )
    print(
        f"Precision: {test_metrics['precision']:.1%} vs {naive_test['precision']:.1%} "
        f"for the simple rule (+{test_metrics['precision_gain_vs_recent_hotspots']:.1%})."
    )
    print(f"Top drivers: {', '.join(importance.head(5)['feature'])}")
    print(f"Saved: {MODEL_PATH.name}, {METRICS_PATH.name}, {FORECASTS_PATH.name}")


if __name__ == "__main__":
    main()
