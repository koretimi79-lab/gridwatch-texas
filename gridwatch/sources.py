"""Extract: where the raw data comes from.

live    EIA API (needs a free key) + Open-Meteo API. Use this for the daily job.
mirror  The same datasets from public S3 buckets, no key needed: EIA-930 demand
        republished by Catalyst Cooperative's PUDL project (it runs days to
        weeks behind) and Open-Meteo's own open-data bucket.
seed    A copy of the mirror data committed in data/seed. Works offline.

Every source returns the same three tables, with ts as tz-aware UTC:
    demand (ts, demand_mw)   ercot (ts, forecast_mw)   weather (ts, temp_c, source)
"""
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

from . import config

log = logging.getLogger("gridwatch")

EIA_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
EIA_PAGE = 5000
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PUDL_URL = ("https://s3.us-west-2.amazonaws.com/pudl.catalyst.coop/nightly/"
            "core_eia930__hourly_operations.parquet")
OM_BUCKET = "openmeteo"


@dataclass
class RawData:
    demand: pd.DataFrame
    ercot: pd.DataFrame
    weather: pd.DataFrame


def fetch(source: str, start: pd.Timestamp) -> RawData:
    """Get everything from `start` up to the newest hour available."""
    if source == "live":
        demand, ercot = demand_from_eia(start)
        return RawData(demand, ercot, weather_from_api(start))
    if source == "mirror":
        demand, ercot = demand_from_pudl(start)
        return RawData(demand, ercot, weather_from_s3(start))
    if source == "seed":
        tables = [pd.read_parquet(config.SEED_DIR / f"{name}.parquet")
                  for name in ("demand", "ercot", "weather")]
        return RawData(*[t[t["ts"] >= start].reset_index(drop=True) for t in tables])
    raise ValueError(f"unknown source: {source}")


# ---------------------------------------------------------------- live: APIs

def _get_json(url: str, params: dict, tries: int = 4) -> dict:
    """GET with retries. Errors never include the URL, because it holds the key."""
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=60)
        except requests.RequestException as e:
            problem = type(e).__name__
        else:
            if r.ok:
                return r.json()
            problem = f"HTTP {r.status_code}"
            if r.status_code < 500 and r.status_code != 429:
                break  # our mistake (bad key, bad parameter): retrying won't help
        if attempt < tries - 1:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"request to {url} failed: {problem}")


def demand_from_eia(start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = config.eia_key()
    if not key:
        raise RuntimeError("EIA_API_KEY is not set. See the README, or use --source mirror.")
    rows, offset = [], 0
    while True:
        page = _get_json(EIA_URL, {
            "api_key": key, "frequency": "hourly", "data[0]": "value",
            "facets[respondent][]": config.RESPONDENT,
            "facets[type][]": ["D", "DF"],  # demand, and day-ahead demand forecast
            "start": start.strftime("%Y-%m-%dT%H"),
            "sort[0][column]": "period", "sort[0][direction]": "asc",
            "sort[1][column]": "type", "sort[1][direction]": "asc",
            "offset": offset, "length": EIA_PAGE,
        })["response"]["data"]
        rows += page
        if len(page) < EIA_PAGE:
            break
        offset += EIA_PAGE
    if not rows:
        raise RuntimeError("EIA returned no rows")
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H", utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    demand = df[df["type"] == "D"][["ts", "value"]].rename(columns={"value": "demand_mw"})
    ercot = df[df["type"] == "DF"][["ts", "value"]].rename(columns={"value": "forecast_mw"})
    return demand.reset_index(drop=True), ercot.dropna().reset_index(drop=True)


def _om_frame(payload: dict, source: str) -> pd.DataFrame:
    h = payload["hourly"]
    return pd.DataFrame({"ts": pd.to_datetime(h["time"], utc=True),
                         "temp_c": pd.to_numeric(pd.Series(h["temperature_2m"]), errors="coerce"),
                         "source": source}).dropna(subset=["temp_c"])


def weather_from_api(start: pd.Timestamp) -> pd.DataFrame:
    """ERA5 observations, then the forecast for the days ERA5 hasn't reached."""
    where = {"latitude": config.HOUSTON[0], "longitude": config.HOUSTON[1],
             "hourly": "temperature_2m", "timezone": "UTC"}
    today = pd.Timestamp.now(tz="UTC")
    observed = _om_frame(_get_json(ARCHIVE_URL, {
        **where, "models": "era5", "start_date": start.strftime("%Y-%m-%d"),
        "end_date": today.strftime("%Y-%m-%d")}), "era5")
    recent = _om_frame(_get_json(FORECAST_URL, {
        **where, "models": "gfs_global", "past_days": 14, "forecast_days": 3}), "forecast")
    return _observed_then_forecast(observed, recent)


def forecast_bias(observed: pd.DataFrame, forecast: pd.DataFrame) -> float:
    """How much warmer the forecast model runs than ERA5, over the hours both cover."""
    both = observed.merge(forecast, on="ts", suffixes=("_obs", "_fc")).dropna()
    return float((both["temp_c_fc"] - both["temp_c_obs"]).mean()) if len(both) >= 48 else 0.0


def _observed_then_forecast(observed: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """ERA5 as far as it goes, then the forecast shifted onto ERA5's level.

    The demand model learns from ERA5, but GFS reads about 2 C warmer in
    Houston. Without this correction it would always see "hotter" weather.
    """
    if len(observed):
        bias = forecast_bias(observed, recent)
        log.info("weather: forecast runs %+.1f C against ERA5, corrected", bias)
        recent = recent[recent["ts"] > observed["ts"].max()].copy()
        recent["temp_c"] -= bias
    return pd.concat([observed, recent], ignore_index=True)


# ------------------------------------------------------- mirror: public S3

def demand_from_pudl(start: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = config.CACHE_DIR / "eia930_operations.parquet"
    if not path.exists() or time.time() - path.stat().st_mtime > 12 * 3600:
        log.info("downloading EIA-930 mirror (about 90 MB)")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with requests.get(PUDL_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(partial, "wb") as f:
                for block in r.iter_content(1 << 20):
                    f.write(block)
        partial.replace(path)
    df = pd.read_parquet(
        path, columns=["datetime_utc", "demand_reported_mwh", "demand_forecast_mwh"],
        filters=[("balancing_authority_code_eia", "==", config.RESPONDENT)])
    df["ts"] = pd.to_datetime(df["datetime_utc"], utc=True).astype("datetime64[us, UTC]")
    df = df[df["ts"] >= start].sort_values("ts")
    # Use REPORTED demand only. EIA also publishes "imputed" demand, but for the
    # December 2025 gap it is just ERCOT's forecast copied in, not a measurement.
    demand = df[["ts", "demand_reported_mwh"]].rename(columns={"demand_reported_mwh": "demand_mw"})
    demand = demand[demand["ts"] <= demand.dropna()["ts"].max()]
    ercot = df[["ts", "demand_forecast_mwh"]].rename(columns={"demand_forecast_mwh": "forecast_mw"})
    return demand.reset_index(drop=True), ercot.dropna().reset_index(drop=True)


# Each model's global grid: first latitude, latitude step, longitude step,
# columns per row, and how many hours one archive file holds.
GRIDS = {"copernicus_era5": (-90.0, 0.25, 0.25, 1440, 504),
         "ncep_gfs013": (-0.11714935 * 1535 / 2, 0.11714935, 360 / 3072, 3072, 481)}


def _read_point(key: str, model: str) -> np.ndarray | None:
    """Houston's temperature series from one global file, using range requests."""
    import fsspec
    from omfiles import OmFileReader

    lat0, dlat, dlon, n_cols, _ = GRIDS[model]
    row = round((config.HOUSTON[0] - lat0) / dlat)
    col = round((config.HOUSTON[1] + 180) / dlon)
    fs = fsspec.filesystem("s3", anon=True)
    try:
        with OmFileReader.from_fsspec(fs, f"{OM_BUCKET}/{key}") as reader:
            if len(reader.shape) == 2:  # some files store the grid as one long row
                return np.asarray(reader[row * n_cols + col, :], dtype=float).ravel()
            return np.asarray(reader[row, col, :], dtype=float).ravel()
    except FileNotFoundError:
        return None


def _s3_series(model: str, start: pd.Timestamp, end: pd.Timestamp, source: str) -> pd.DataFrame:
    file_hours = GRIDS[model][-1]
    first = int(start.timestamp() // 3600 // file_hours)
    last = int(end.timestamp() // 3600 // file_hours)

    def one(chunk):
        temps = _read_point(f"data/{model}/temperature_2m/chunk_{chunk}.om", model)
        if temps is None:
            return pd.DataFrame({"ts": pd.DatetimeIndex([], tz="UTC"), "temp_c": []})
        t0 = pd.Timestamp(chunk * file_hours * 3600, unit="s", tz="UTC")
        return pd.DataFrame({"ts": pd.date_range(t0, periods=len(temps), freq="h"), "temp_c": temps})

    with ThreadPoolExecutor(8) as pool:
        df = pd.concat(pool.map(one, range(first, last + 1)), ignore_index=True)
    df = df[df["ts"].between(start, end)].dropna()
    return df.assign(source=source).reset_index(drop=True)


def weather_from_s3(start: pd.Timestamp) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC").floor("h")
    observed = _s3_series("copernicus_era5", start, now, "era5")
    recent = _s3_series("ncep_gfs013", now - pd.Timedelta(days=14),
                        now + pd.Timedelta(days=3), "forecast")
    return _observed_then_forecast(observed, recent)


def issued_weather_forecasts(days: pd.DatetimeIndex) -> pd.DataFrame:
    """Temperatures exactly as forecast on each day, for an honest backtest.

    Uses the GFS run started at 00:00 UTC, which is published about 5.5 hours
    later, just before our 06:00 UTC cut-off. Returns (run_ts, ts, temp_c).
    """
    def one(day):
        temps = _read_point(f"data_run/ncep_gfs013/{day:%Y/%m/%d}/0000Z/temperature_2m.om",
                            "ncep_gfs013")
        if temps is None:
            return None
        # The first 120 steps are hourly, so the next-day hours sit at their lead time.
        return pd.DataFrame({"run_ts": day, "ts": day + pd.to_timedelta(np.arange(7, 31), unit="h"),
                             "temp_c": temps[7:31]})

    with ThreadPoolExecutor(8) as pool:
        frames = [f for f in pool.map(one, days) if f is not None]
    return pd.concat(frames, ignore_index=True)
