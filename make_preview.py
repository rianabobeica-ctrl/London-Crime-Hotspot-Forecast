"""Render a static preview of the latest forecast for the README."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FORECASTS_PATH, REPORT_FIGURE  # noqa: E402


def main() -> None:
    forecasts = pd.read_csv(FORECASTS_PATH, dtype={"cell_id": str, "month": str})
    month = forecasts["month"].max()
    latest = forecasts[forecasts["month"] == month]

    fig, ax = plt.subplots(figsize=(9, 8))
    scatter = ax.scatter(
        latest["lon"], latest["lat"],
        c=latest["probability"], cmap="YlOrRd", s=120,
        edgecolors="white", linewidths=0.5, vmin=0, vmax=1,
    )
    flagged = latest[latest["predicted_hotspot"] == 1]
    ax.scatter(
        flagged["lon"], flagged["lat"],
        facecolors="none", edgecolors="#b2182b", s=190, linewidths=1.6,
        label="Predicted hotspot",
    )
    ax.set_title(
        f"Predicted crime risk by 250m cell — {month}\n"
        "Central London (red outline = cells flagged for targeted patrol)",
        fontsize=13,
    )
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend(loc="lower right", frameon=True)
    fig.colorbar(scatter, ax=ax, label="Predicted probability of hotspot", shrink=0.8)
    ax.set_aspect(1 / 0.6225)
    fig.tight_layout()

    REPORT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORT_FIGURE, dpi=150)
    print(f"Saved {REPORT_FIGURE}")


if __name__ == "__main__":
    main()
