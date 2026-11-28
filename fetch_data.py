"""Fetch street-level crime from police.uk and aggregate it into grid cells.

Run:  python scripts/fetch_data.py

The Police API returns approximate street-level locations, not exact crime
addresses. We keep only cell/month/category counts, never individual crimes.
Refreshing the data simply re-runs this script.
"""

import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CRIME_DATA,
    END_MONTH,
    POLYGON,
    SOURCE_LOG,
    START_MONTH,
)
from src.grid import assign_cells, make_grid  # noqa: E402

API_URL = "https://data.police.uk/api/crimes-street/all-crime"
POLY_STRING = ":".join(f"{lat},{lng}" for lat, lng in POLYGON)


def month_range(start: str, end: str):
    year, month = map(int, start.split("-"))
    end_year, end_month = map(int, end.split("-"))
    while (year, month) <= (end_year, end_month):
        yield f"{year:04d}-{month:02d}"
        month += 1
        if month == 13:
            year, month = year + 1, 1


def fetch_month(month: str) -> list:
    url = f"{API_URL}?poly={POLY_STRING}&date={month}"
    request = urllib.request.Request(
        url, headers={"User-Agent": "london-crime-hotspots/1.0 (portfolio project)"}
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code == 503:
                raise RuntimeError(
                    f"{month}: more than 10,000 crimes in the polygon. "
                    "Shrink POLYGON in src/config.py and retry."
                ) from exc
            if exc.code < 500 and exc.code != 429:
                raise
            print(f"  HTTP {exc.code}, retrying ({attempt + 1}/4)...")
        except (TimeoutError, urllib.error.URLError) as exc:
            print(f"  Network error ({exc}), retrying ({attempt + 1}/4)...")
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not fetch {month} after four attempts")


def main() -> None:
    CRIME_DATA.parent.mkdir(parents=True, exist_ok=True)
    frames, total_crimes = [], 0

    for month in month_range(START_MONTH, END_MONTH):
        crimes = fetch_month(month)
        total_crimes += len(crimes)
        print(f"{month}: {len(crimes):,} crimes")

        if not crimes:
            continue
        raw = pd.DataFrame(
            [
                {
                    "latitude": float(c["location"]["latitude"]),
                    "longitude": float(c["location"]["longitude"]),
                    "category": c["category"],
                    "month": c["month"],
                }
                for c in crimes
            ]
        )
        binned = assign_cells(raw)
        frames.append(
            binned.groupby(["cell_id", "month", "category"], observed=True)
            .size()
            .reset_index(name="count")
        )
        time.sleep(0.3)  # be gentle with the public API

    if not frames:
        raise RuntimeError("No crime data returned — check the API and date range.")

    counts = (
        pd.concat(frames, ignore_index=True)
        .merge(make_grid()[["cell_id", "lat", "lon"]], on="cell_id", how="left")
        .sort_values(["month", "cell_id", "category"])
        .reset_index(drop=True)
    )
    counts.to_csv(CRIME_DATA, index=False)

    SOURCE_LOG.write_text(
        json.dumps(
            {
                "source": "data.police.uk street-level crimes API",
                "endpoint": API_URL,
                "polygon": POLYGON,
                "months": list(month_range(START_MONTH, END_MONTH)),
                "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_crimes": total_crimes,
                "aggregated_rows": int(len(counts)),
                "grid_cell_metres": 250,
                "note": "Locations are approximate street-level points, not addresses.",
            },
            indent=2,
        )
    )
    print(
        f"\nSaved {len(counts):,} cell/month/category rows to {CRIME_DATA.name} "
        f"({total_crimes:,} crimes in total)."
    )


if __name__ == "__main__":
    main()
