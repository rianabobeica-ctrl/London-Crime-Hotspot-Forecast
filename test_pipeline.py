"""Fast sanity checks for the grid, feature engineering and model helpers."""

import numpy as np
import pandas as pd

from src.config import LAT_MIN, LAT_STEP, LNG_MIN, LNG_STEP
from src.features import add_hotspot_labels, build_panel, next_month, split_months
from src.grid import cell_id, cell_position, make_grid
from src.model import flag_top_fraction


def test_next_month_handles_year_boundary():
    assert next_month("2024-12") == "2025-01"
    assert next_month("2026-08") == "2026-09"


def test_grid_centroids_map_back_to_same_cell():
    grid = make_grid()
    assert len(grid) > 100
    for row in grid.head(10).itertuples(index=False):
        i, j = cell_position(row.lat, row.lon)
        assert cell_id(i, j) == row.cell_id
    assert abs(grid["lat"].iloc[0] - (LAT_MIN + LAT_STEP / 2)) < 1e-9
    assert abs(grid["lon"].iloc[0] - (LNG_MIN + LNG_STEP / 2)) < 1e-9


def test_lag_features_only_use_the_past():
    counts = pd.DataFrame(
        [
            {"cell_id": "00_00", "month": f"2024-{m:02d}", "lat": 51.4931,
             "lon": -0.1548, "category": "burglary", "count": m}
            for m in range(1, 9)
        ]
    )
    panel, features = build_panel(counts)
    august = panel[(panel["cell_id"] == "00_00") & (panel["month"] == "2024-08")]
    assert len(august) == 1
    assert august["lag_1"].iloc[0] == 7
    assert august["target_count"].iloc[0] == 8
    assert "target_count" not in features and "hotspot" not in features
    assert august["is_future"].iloc[0] == False  # noqa: E712


def test_future_month_has_no_target_information():
    counts = pd.DataFrame(
        [
            {"cell_id": "00_00", "month": f"2024-{m:02d}", "lat": 51.4931,
             "lon": -0.1548, "category": "burglary", "count": m}
            for m in range(1, 9)
        ]
    )
    panel, _ = build_panel(counts)
    future = panel[panel["is_future"]]
    assert set(future["month"]) == {"2024-09"}
    assert future["target_count"].eq(0).all()  # placeholder, never scored


def test_splits_are_chronological_and_labels_use_training_only():
    months = pd.date_range("2024-01", periods=20, freq="MS").strftime("%Y-%m")
    counts = pd.DataFrame(
        [
            {"cell_id": "00_00", "month": month, "lat": 51.4931,
             "lon": -0.1548, "category": "burglary", "count": n}
            for n, month in enumerate(months, start=1)
        ]
    )
    panel, _ = build_panel(counts)
    months = split_months(panel, validation_months=2)
    assert max(months["train"]) < min(months["validation"])
    assert max(months["validation"]) < min(months["test"])
    labelled, cutoff = add_hotspot_labels(panel, months["train"])
    assert cutoff >= 0
    assert set(labelled["hotspot"].unique()) <= {0, 1}


def test_flag_top_fraction_flags_same_number_each_month():
    frame = pd.DataFrame(
        {
            "month": ["a"] * 10 + ["b"] * 10,
            "score": np.arange(20),
        }
    )
    flagged = flag_top_fraction(frame, frame["score"], 0.2)
    assert flagged.sum() == 4
    assert flagged.groupby(frame["month"]).sum().eq(2).all()
