# GridWatch Texas

**How well can weather predict Texas power demand?** GridWatch is a daily data pipeline that collects hourly
ERCOT grid demand and Houston weather, checks and stores it in a SQL database, forecasts the next 24 hours with
gradient boosting, and shows the results on a dashboard.

**Answer so far:** over a year of unseen data, the forecast is off by **2.74%** on average, against **4.16%** for
"same as yesterday". Without the temperature features the same model only manages 4.08%, so nearly all of the
improvement comes from weather.

![Dashboard accuracy page](docs/dashboard-accuracy.png)

## Results

Average error (MAPE, lower is better) on 8,767 hours from December 2025 to December 2026. The model is refitted
each month and only ever trained on data from before the hours it predicts.

| Forecast | Error |
|---|---|
| ERCOT's own forecast, as published by EIA | **1.77%** |
| **GridWatch** | **2.74%** |
| GridWatch without temperature | 4.08% |
| Same hour yesterday | 4.16% |
| Same hour last week | 7.69% |

ERCOT's operators still win, which is expected: this model sees one city's temperature for the whole state.

**With real weather forecasts.** The table above uses the temperature that was observed. In real use you only have
a forecast of it. Fed the weather forecasts actually issued each morning (October 8 to December 6, 2026, 1,416 hours):

| Forecast | Error |
|---|---|
| ERCOT's own forecast | 1.21% |
| GridWatch, observed temperature | 2.69% |
| **GridWatch, real weather forecast** | **2.84%** |
| GridWatch, real weather forecast, bias not corrected | 3.16% |
| Same hour yesterday | 3.92% |

The last correction matters: the GFS weather model reads about 2 °C warmer in Houston than the ERA5 history the
model learns from. The pipeline measures that gap over recent days and removes it.

**What Houston heat does to the grid.** On 2026 weekdays, when Houston averaged 18-21 °C, ERCOT demand peaked at
about 57,000 MW. At 27-30 °C it peaked at about 83,800 MW, 47% higher. Demand rises in the cold too: around
75,000 MW on the two weekdays averaging below 5 °C.

**Where it goes wrong.** Error is 3.5% on holidays against 2.7% on other days, and the worst days are ones where
demand changed sharply from the day before (8.4% on May 9 and 8.1% on January 24, 2026).

All of these numbers are written by `python backtest.py` to [reports/metrics.json](reports/metrics.json).

## How it works

```mermaid
flowchart LR
    EIA[EIA API<br>hourly demand] --> X[Extract]
    OM[Open-Meteo<br>temperature] --> X
    X --> V[Validate<br>5 quality checks]
    V --> L[Load<br>upserts]
    L --> DB[(DuckDB or<br>PostgreSQL)]
    DB --> F[Forecast<br>next 24 hours]
    F --> DB
    DB --> S[Streamlit<br>dashboard]
    G[GitHub Actions<br>daily, 11:15 UTC] -.runs.-> X
```

| File | What it does |
|---|---|
| `pipeline.py` | The daily job: extract, validate, load, forecast |
| `backtest.py` | Measures accuracy and writes `reports/` |
| `dashboard.py` | The Streamlit dashboard |
| `gridwatch/sources.py` | Downloads the data |
| `gridwatch/quality.py` | Data-quality checks and cleaning |
| `gridwatch/db.py`, `sql/schema.sql` | Tables and upserts, for DuckDB and PostgreSQL |
| `gridwatch/features.py`, `gridwatch/model.py` | Model inputs and the model |

## Run it

Needs Python 3.11 or newer. Real data is included, so this works with no key and no network:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python pipeline.py --source seed   # builds data/gridwatch.duckdb
streamlit run dashboard.py
pytest                             # tests
python backtest.py                 # recomputes every number above, about a minute
```

**For current data**, get a free [EIA API key](https://www.eia.gov/opendata/register.php), copy `.env.example` to
`.env`, put the key in it, and run `python pipeline.py`. Without a key, `python pipeline.py` downloads the newest
public copy of the same data instead, which runs a few weeks behind.

**To run it every day**, create a free PostgreSQL database (Neon or Supabase) and add two repository secrets under
Settings > Secrets and variables > Actions: `EIA_API_KEY` and `DATABASE_URL`. Then start the `daily-pipeline`
workflow once from the Actions tab. When it passes, add a repository variable `PIPELINE_ENABLED` set to `true` to
turn on the daily schedule.

**To publish the dashboard**, create an app on [Streamlit Community Cloud](https://share.streamlit.io) from this
repository with `dashboard.py` as the main file, and add `DATABASE_URL` to its secrets. Without a database it
shows the data included here.

## Limits

- Houston temperature stands in for all of Texas. Adding Dallas, San Antonio and Austin is the clearest next step.
- The real-weather test covers two months of mild autumn weather, not a summer peak or a winter storm.
- EIA has no reported demand for 48 hours in December 2025. For half of them it published ERCOT's own forecast as a
  stand-in. GridWatch leaves the gap empty rather than train on it.

## Data

Demand: U.S. Energy Information Administration, Form EIA-930. The included copy comes from Catalyst Cooperative's
[PUDL](https://github.com/catalyst-cooperative/pudl) (CC-BY-4.0). Weather: [Open-Meteo](https://open-meteo.com)
(CC-BY-4.0), containing Copernicus Climate Change Service ERA5 data and NOAA GFS forecasts.
