"""Validate and clean: check the raw data, then drop what can't be trusted."""
from dataclasses import dataclass

import pandas as pd

from . import config


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


def missing_hours(ts: pd.Series, start=None, end=None) -> pd.DatetimeIndex:
    """Hours that should exist between start and end but don't."""
    start = ts.min() if start is None else start
    end = ts.max() if end is None else end
    return pd.date_range(start, end, freq="h").difference(pd.DatetimeIndex(ts))


def run_checks(demand: pd.DataFrame, weather: pd.DataFrame, now: pd.Timestamp) -> list[Check]:
    """Run on RAW data, before clean() has hidden any problems."""
    good = demand.dropna(subset=["demand_mw"])
    checks = []

    dupes = int(demand["ts"].duplicated().sum())
    checks.append(Check("no duplicate timestamps", dupes == 0, f"{dupes} duplicates"))

    bad = good[~good["demand_mw"].between(config.MIN_DEMAND_MW, config.MAX_DEMAND_MW)]
    checks.append(Check("demand in realistic range", bad.empty,
                        f"{len(bad)} hours outside {config.MIN_DEMAND_MW:,}-{config.MAX_DEMAND_MW:,} MW"))

    if good.empty:
        return checks + [Check("demand is present", False, "no demand rows at all")]

    latest = good["ts"].max()
    gaps = missing_hours(good["ts"], start=latest - pd.Timedelta(days=7))
    checks.append(Check("no missing hours in last 7 days", len(gaps) == 0,
                        f"{len(gaps)} missing in the 7 days to {latest:%Y-%m-%d %H:%M} UTC"))

    age = (now - latest) / pd.Timedelta(hours=1)
    checks.append(Check("demand is fresh", age <= 48, f"newest hour is {age:.0f} hours old"))

    recent = good[good["ts"] > latest - pd.Timedelta(days=7)]
    no_temp = int((~recent["ts"].isin(weather.dropna(subset=["temp_c"])["ts"])).sum())
    checks.append(Check("weather covers recent demand", no_temp == 0,
                        f"{no_temp} of the last 7 days' hours have no temperature"))
    return checks


def clean(demand: pd.DataFrame) -> pd.DataFrame:
    """Drop empty and impossible values. Gaps stay gaps: we never invent demand."""
    ok = demand["demand_mw"].between(config.MIN_DEMAND_MW, config.MAX_DEMAND_MW)
    return (demand[ok].drop_duplicates("ts", keep="last")
            .sort_values("ts").reset_index(drop=True))
