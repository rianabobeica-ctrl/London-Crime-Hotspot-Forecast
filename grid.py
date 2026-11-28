"""250m latitude/longitude grid helpers."""

import pandas as pd

from .config import (
    LAT_MIN,
    LAT_STEP,
    LNG_MIN,
    LNG_STEP,
    N_LAT,
    N_LNG,
)


def cell_position(lat: float, lng: float):
    """Map a coordinate to (row, column) indices, clipped to the grid."""
    i = int((lat - LAT_MIN) / LAT_STEP)
    j = int((lng - LNG_MIN) / LNG_STEP)
    return min(max(i, 0), N_LAT - 1), min(max(j, 0), N_LNG - 1)


def cell_id(i: int, j: int) -> str:
    return f"{i:02d}_{j:02d}"


def make_grid() -> pd.DataFrame:
    """One row per cell with its centroid and grid indices."""
    rows = []
    for i in range(N_LAT):
        for j in range(N_LNG):
            rows.append(
                {
                    "cell_id": cell_id(i, j),
                    "lat": LAT_MIN + (i + 0.5) * LAT_STEP,
                    "lon": LNG_MIN + (j + 0.5) * LNG_STEP,
                    "grid_i": i,
                    "grid_j": j,
                }
            )
    return pd.DataFrame(rows)


def assign_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Attach cell_id to a frame containing latitude/longitude columns."""
    out = df.copy()
    positions = [
        cell_id(*cell_position(lat, lng))
        for lat, lng in zip(out["latitude"], out["longitude"])
    ]
    out["cell_id"] = positions
    return out
