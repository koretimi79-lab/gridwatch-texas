"""Turn hourly demand and temperature into model inputs.

Leakage rule: a forecast covers the 24 hours after the last known demand, so
the newest demand any feature may use is 24 hours before the target hour.
"""
import holidays
import pandas as pd

from . import config

CALENDAR = ["hour", "day_of_week", "is_holiday"]
TEMPERATURE = ["temp_c", "temp_c_squared"]
LAGS = ["demand_lag_24h", "demand_lag_168h"]
GUIDE_FEATURES = CALENDAR + TEMPERATURE + LAGS
# How the target hour differs from the hour the 24h lag came from.
CHANGE = ["temp_change_24h", "temp_mean_24h", "day_of_year", "was_holiday_24h_ago"]
ALL_FEATURES = GUIDE_FEATURES + CHANGE


def build_features(demand: pd.DataFrame, weather: pd.DataFrame, hours: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per UTC hour in `hours`. Lags are looked up by timestamp, so a
    gap in the data gives a missing value, never a silently shifted one."""
    demand_at = demand.set_index("ts")["demand_mw"]
    temp_at = weather.set_index("ts")["temp_c"]
    X = pd.DataFrame(index=hours)

    # People follow local time, so calendar features use Texas time, not UTC.
    local = hours.tz_convert(config.LOCAL_TZ)
    days_off = holidays.US(years=range(local.year.min() - 1, local.year.max() + 2))
    X["hour"] = local.hour
    X["day_of_week"] = local.day_of_week
    X["is_holiday"] = [int(d in days_off) for d in local.date]

    X["temp_c"] = temp_at.reindex(hours).to_numpy()
    X["temp_c_squared"] = X["temp_c"] ** 2

    for lag in (24, 168):
        X[f"demand_lag_{lag}h"] = demand_at.reindex(hours - pd.Timedelta(hours=lag)).to_numpy()

    X["temp_change_24h"] = X["temp_c"] - temp_at.reindex(hours - pd.Timedelta(hours=24)).to_numpy()
    # A long hot spell warms buildings up, so the past day's average matters too.
    every_hour = temp_at.asfreq("h") if len(temp_at) else temp_at
    X["temp_mean_24h"] = every_hour.rolling(24, min_periods=18).mean().reindex(hours).to_numpy()
    X["day_of_year"] = local.day_of_year
    X["was_holiday_24h_ago"] = [int(d in days_off) for d in (local - pd.Timedelta(hours=24)).date]
    return X
