"""Rebuild data/seed from the public mirrors (real data, no key needed)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gridwatch import config, sources  # noqa: E402

FIRST_ARCHIVED_RUN = "2026-09-28"  # Open-Meteo keeps about three months of past runs

if __name__ == "__main__":
    raw = sources.fetch("mirror", pd.Timestamp(config.HISTORY_START, tz="UTC"))
    end = raw.demand["ts"].max() + pd.Timedelta(days=2)
    issued = sources.issued_weather_forecasts(
        pd.date_range(pd.Timestamp(FIRST_ARCHIVED_RUN, tz="UTC"), raw.demand["ts"].max().floor("D"), freq="D"))
    config.SEED_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in {"demand": raw.demand, "ercot": raw.ercot,
                     "weather": raw.weather[raw.weather["ts"] <= end],
                     "issued_weather": issued}.items():
        df.to_parquet(config.SEED_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows, {df['ts'].min()} to {df['ts'].max()}")
