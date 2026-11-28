"""Turn cell/month crime counts into leakage-free forecasting features.

Every feature for a forecast month uses only earlier months. We deliberately
avoid random train/test splits: crime forecasting must be evaluated forward
in time.
"""

import numpy as np
import pandas as pd

from .config import (
    CATEGORIES_OF_INTEREST,
    CRIME_DATA,
    HOTSPOT_QUANTILE,
    MIN_HISTORY_MONTHS,
    N_LAT,
    N_LNG,
    TEST_MONTHS,
)
from .grid import cell_id, make_grid

CENTRE_LAT, CENTRE_LNG = 51.5074, -0.1278  # Charing Cross

BASE_FEATURES = [
    "lat",
    "lon",
    "grid_i",
    "grid_j",
    "dist_to_centre_km",
    "hist_mean",
    "lag_1",
    "lag_2",
    "lag_3",
    "roll_3",
    "roll_6",
    "roll_12",
    "roll_std_6",
    "trend",
    "neighbour_lag_1",
    "month_num",
    "sin_month",
    "cos_month",
    "year",
]


def month_number(month: str) -> int:
    """Zero-based month index, e.g. 2024-01 -> 24288."""
    year, num = map(int, month.split("-"))
    return year * 12 + num - 1


def next_month(month: str) -> str:
    year, zero_based = divmod(month_number(month) + 1, 12)
    return f"{year:04d}-{zero_based + 1:02d}"


def load_counts(path=CRIME_DATA) -> pd.DataFrame:
    return pd.read_csv(
        path, dtype={"cell_id": str, "month": str, "category": str}
    )


def _category_features(panel: pd.DataFrame, category_columns) -> list:
    names = []
    group = panel.groupby("cell_id", sort=False)
    for category in CATEGORIES_OF_INTEREST:
        if category not in category_columns:
            continue
        safe = category.replace("-", "_")
        lag_name, roll_name = f"{safe}_lag1", f"{safe}_roll3"
        panel[lag_name] = group[category].shift(1).fillna(0.0)
        panel[roll_name] = (
            group[category]
            .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
            .fillna(0.0)
        )
        names.extend([lag_name, roll_name])
    return names


def build_panel(counts: pd.DataFrame):
    """Return (panel, feature_columns).

    The panel has one row per cell and forecast month, including one extra
    future month with no target, which powers the app's live forecast.
    """
    grid = make_grid()
    months = sorted(counts["month"].unique())
    future_month = next_month(months[-1])
    all_months = months + [future_month]

    panel = grid[["cell_id", "lat", "lon", "grid_i", "grid_j"]].merge(
        pd.DataFrame({"month": all_months}), how="cross"
    )

    wide = (
        counts.pivot_table(
            index=["cell_id", "month"],
            columns="category",
            values="count",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    category_columns = [c for c in wide.columns if c not in ("cell_id", "month")]
    panel = panel.merge(wide, on=["cell_id", "month"], how="left")
    panel[category_columns] = panel[category_columns].fillna(0.0)
    panel["total_count"] = panel[category_columns].sum(axis=1)
    panel = panel.sort_values(["cell_id", "month"]).reset_index(drop=True)

    group = panel.groupby("cell_id", sort=False)
    history = group["total_count"].cumsum() - panel["total_count"]
    seen = group.cumcount()
    panel["history_months"] = seen
    panel["hist_mean"] = (history / seen.replace(0, np.nan)).fillna(0.0)

    for lag in (1, 2, 3):
        panel[f"lag_{lag}"] = group["total_count"].shift(lag).fillna(0.0)

    for window in (3, 6, 12):
        panel[f"roll_{window}"] = (
            group["total_count"]
            .transform(
                lambda s: s.shift(1).rolling(window, min_periods=1).mean()
            )
            .fillna(0.0)
        )
    panel["roll_std_6"] = (
        group["total_count"]
        .transform(lambda s: s.shift(1).rolling(6, min_periods=2).std())
        .fillna(0.0)
    )
    panel["trend"] = panel["lag_1"] - panel["roll_6"]

    category_features = _category_features(panel, category_columns)

    # Near-repeat proxy: crime in the eight neighbouring cells last month.
    adjacency = []
    for row in grid.itertuples(index=False):
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = row.grid_i + di, row.grid_j + dj
                if 0 <= ni < N_LAT and 0 <= nj < N_LNG:
                    adjacency.append((row.cell_id, cell_id(ni, nj)))
    neighbours = pd.DataFrame(adjacency, columns=["cell_id", "neighbour_id"])
    latest = panel[["cell_id", "month", "lag_1"]]
    joined = neighbours.merge(
        latest, left_on="neighbour_id", right_on="cell_id", suffixes=("", "_nb")
    )
    neighbour_counts = (
        joined.groupby(["cell_id", "month"])["lag_1"]
        .sum()
        .reset_index()
        .rename(columns={"lag_1": "neighbour_lag_1"})
    )
    panel = panel.merge(neighbour_counts, on=["cell_id", "month"], how="left")
    panel["neighbour_lag_1"] = panel["neighbour_lag_1"].fillna(0.0)

    panel["month_num"] = panel["month"].map(month_number)
    panel["month_of_year"] = panel["month"].str[5:].astype(int)
    panel["sin_month"] = np.sin(2 * np.pi * panel["month_of_year"] / 12)
    panel["cos_month"] = np.cos(2 * np.pi * panel["month_of_year"] / 12)
    panel["year"] = panel["month"].str[:4].astype(int)
    panel["dist_to_centre_km"] = np.sqrt(
        ((panel["lat"] - CENTRE_LAT) * 111.32) ** 2
        + ((panel["lon"] - CENTRE_LNG) * 69.29) ** 2
    )

    panel["target_count"] = panel["total_count"]
    panel = panel[panel["history_months"] >= MIN_HISTORY_MONTHS].copy()
    panel["is_future"] = panel["month"] == future_month

    features = BASE_FEATURES + category_features
    return panel.reset_index(drop=True), features


def split_months(panel: pd.DataFrame, validation_months: int = 6):
    """Chronological train / validation / test month boundaries."""
    months = sorted(panel.loc[~panel["is_future"], "month"].unique())
    test = months[-TEST_MONTHS:]
    validation = months[-TEST_MONTHS - validation_months : -TEST_MONTHS]
    train = months[: -TEST_MONTHS - validation_months]
    return {"train": train, "validation": validation, "test": test}


def add_hotspot_labels(panel: pd.DataFrame, train_months, quantile=HOTSPOT_QUANTILE):
    """Define hotspots using only the training period's count distribution."""
    train_counts = panel.loc[
        panel["month"].isin(train_months), "target_count"
    ]
    threshold = float(train_counts.quantile(quantile))
    panel["hotspot"] = (panel["target_count"] > threshold).astype(int)
    return panel, threshold
