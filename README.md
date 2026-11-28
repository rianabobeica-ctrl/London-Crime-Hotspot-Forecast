# London Crime Hotspot Forecast

An end-to-end machine learning project that forecasts **which 250m grid cells in central London are likely to become crime hotspots next month**, and presents the results in an interactive map dashboard.

Built with live open data from `data.police.uk`, scikit-learn and Streamlit. Designed as a portfolio piece that combines machine learning with **Crime and Security Science** domain knowledge — including a serious treatment of predictive-policing ethics.

![Forecast map for the latest month](reports/figures/latest_forecast.png)

---

## What it does

- Pulls 32 months of street-level recorded crime from the Police API and aggregates it into **~240 grid cells × monthly counts** (no individual crime records are stored).
- Engineers leakage-free spatiotemporal features: lagged counts, rolling averages, volatility, near-repeat spillover from neighbouring cells, seasonality and category-specific history.
- Compares logistic regression, random forest and gradient boosting against a naive "patrol last month's busiest cells" rule.
- Selects models and the decision threshold on **validation months**, then evaluates once on a **final chronological holdout** — no random splits.
- Reports a crime-science metric: **the share of all crime captured by targeting the highest-risk 20% of cells**.
- Ships a Streamlit dashboard with a forecast map, hotspot ranking, performance comparison, feature explanations and an ethics panel.

> **Responsible-use note:** Recorded crime ≠ crime. This is a decision-support demonstrator for resource-allocation discussion. It is not for targeting individuals, stop-and-search decisions, or enforcement against a person. See [Limitations and ethics](#limitations-and-ethics).

---

## Results on the untouched holdout

| Metric | Hotspot model | Recent-hotspots rule |
| --- | --- | --- |
| ROC-AUC | 0.992 | — |
| PR-AUC | 0.968 | — |
| Precision | **91.2%** | 84.4% |
| Recall | 88.4% | 92.2% |
| F1 | **0.898** | 0.881 |
| Crime captured by targeting 20% of cells | 61.3% | 61.0% |
| Crime captured by targeting 10% of cells | 40.7% | — |

Selected model: **logistic regression**, threshold 0.80, hotspot cutoff >43 crimes in a cell/month. Holdout: March–August 2026 (1,428 cell-months).

**The honest finding:** recorded hotspots are extremely persistent places, so simply patrolling last month's busiest cells captures almost the same share of crime. The ML model's practical advantage is **+6.8 percentage points of precision** — roughly 7% fewer patrols sent to cells that turn out to be quiet — for a similar crime-capture rate. Building and reporting that baseline is part of the project, because a model that only beats a dummy classifier would be easy to fool yourself about. Full numbers are in [`models/metrics.json`](models/metrics.json).

---

## Method

### Data
Source: [Police API — street-level crimes](https://data.police.uk/docs/method/crime-street/) (Open Government Licence). The study area is a central-London polygon sized to stay below the API's 10,000-crimes-per-request limit. Crime locations are already approximated to street level by the publisher. [`scripts/fetch_data.py`](scripts/fetch_data.py) fetches each month and stores only `cell_id, month, category, count` rows in [`data/processed/crimes_by_cell_month.csv`](data/processed/crimes_by_cell_month.csv).

### Grid and target
Cells are ~250m × 250m. A cell-month is labelled a **hotspot** when its crime count exceeds the 80th percentile of counts in the *training period only*. The cutoff is therefore fixed before validation and test labels are used.

### Features
All features for month *t* are computed from months **before** *t*:

| Group | Examples |
| --- | --- |
| Persistence | `lag_1`, `lag_2`, `lag_3`, `hist_mean` |
| Trend | `roll_3`, `roll_6`, `roll_12`, `roll_std_6`, `trend` |
| Near-repeat | `neighbour_lag_1` (crime in the 8 adjacent cells last month) |
| Category history | e.g. `burglary_lag1`, `violent_crime_roll3` |
| Space/time | `lat`, `lon`, distance to Charing Cross, month sine/cosine, year |

Preprocessing (scaling, one-hot encoding) lives inside the scikit-learn pipeline, so it cannot leak across folds or into the holdout.

### Validation design
```
train months  →  validation months  →  test months (untouched)  →  live forecast
```
Models are fitted on train, ranked on validation by PR-AUC, the F1-optimal threshold is tuned on validation, then the winner is refit on train+validation and scored once on the test months. The final dashboard forecast for the month after the data ends uses the same fitted model.

### Evaluation beyond accuracy
Hotspots are an operational ranking problem, so the headline metric is **capture rate**: of all recorded crime in the holdout, how much occurred in the highest-risk 20% of cells? This is compared with the intuitive baseline of simply targeting last month's busiest cells.

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Rebuild artefacts from the committed aggregated data (seconds)
python -m src.train

# 2. Launch the dashboard
streamlit run app/streamlit_app.py
```

To refresh the data from the live Police API (~4 minutes, requires internet):

```bash
python scripts/fetch_data.py
python -m src.train
```

Regenerate the README preview figure with `python scripts/make_preview.py`. Run tests with `python -m pytest -q`.

> Aggregated data and trained artefacts are committed so the app works offline. Re-running training is deterministic (`RANDOM_STATE = 42`).

---

## Repository structure

```
london-crime-hotspots/
├── app/streamlit_app.py                 # 4-tab dashboard
├── src/
│   ├── config.py                        # study area, grid, paths
│   ├── grid.py                          # 250m cell assignment
│   ├── features.py                      # leakage-free panel features
│   ├── model.py                         # candidates + crime-specific metrics
│   └── train.py                         # trains and writes artefacts
├── scripts/
│   ├── fetch_data.py                    # Police API → aggregated CSV
│   └── make_preview.py                  # README forecast figure
├── data/processed/                      # aggregated counts + provenance log
├── models/                              # model bundle, metrics, forecasts
├── reports/figures/                     # static preview image
└── tests/                               # grid/feature/metric sanity checks
```

---

## Limitations and ethics

- **Measurement bias:** recorded crime depends on reporting and policing intensity. Areas with more patrols can appear more dangerous — a feedback loop that repeat prediction can amplify.
- **Approximate locations:** police.uk coordinates are intentionally blurred to street level, so 250m cells are near the resolution limit of the source.
- **No causality:** permutation importance explains model behaviour, not why crime happens. Correlations with deprivation, land use or transport are not modelled here.
- **Ecological fallacy:** a high-risk *area* says nothing about an *individual* who lives there. This project explicitly rejects individual-level targeting.
- **No fairness audit:** a real deployment would require demographic-impact assessment, community oversight and harm monitoring before any operational use.

---

## Talking points for interviews

- Framed a forecasting problem around an operational crime-science question rather than optimising accuracy in the abstract.
- Prevented temporal leakage with forward-in-time features, chronological validation and a train-only hotspot threshold.
- Compared against a realistic policing baseline and reported crime captured per share of cells patrolled.
- Found that hotspot persistence makes a simple patrol rule a strong competitor; the model's value was higher precision (fewer wasted patrols), not headline capture rate — and reported that openly.
- Handled public-sector open data responsibly (aggregation, provenance, no personal-level records) and articulated the ethical limits of predictive policing.

---

## Attribution

Crime data © Crown copyright and database right, provided by [data.police.uk](https://data.police.uk/) under the Open Government Licence. Contains OS data © Crown copyright (as credited by police.uk).
