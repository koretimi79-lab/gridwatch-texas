import pandas as pd

from gridwatch import config, quality


def failed(demand, weather, now=None):
    now = now or demand["ts"].max() + pd.Timedelta(hours=12)
    return {c.name for c in quality.run_checks(demand, weather, now) if not c.passed}


def test_good_data_passes(demand, weather):
    assert failed(demand, weather) == set()


def test_missing_hour_is_caught(demand, weather):
    assert failed(demand.drop(index=demand.index[-10]), weather) == {"no missing hours in last 7 days"}


def test_null_counts_as_missing(demand, weather):
    demand.loc[demand.index[-10], "demand_mw"] = None
    assert "no missing hours in last 7 days" in failed(demand, weather)


def test_duplicate_is_caught(demand, weather):
    assert failed(pd.concat([demand, demand.tail(1)]), weather) == {"no duplicate timestamps"}


def test_impossible_value_is_caught_and_removed(demand, weather):
    demand.loc[5, "demand_mw"] = 0
    assert failed(demand, weather) == {"demand in realistic range"}
    assert len(quality.clean(demand)) == len(demand) - 1


def test_stale_data_is_caught(demand, weather):
    assert failed(demand, weather, demand["ts"].max() + pd.Timedelta(days=5)) == {"demand is fresh"}


def test_empty_data_does_not_crash(demand, weather):
    assert "demand is present" in failed(demand.head(0), weather, pd.Timestamp("2026-01-01", tz="UTC"))


def test_clean_keeps_the_latest_revision(demand):
    revised = demand.tail(1).assign(demand_mw=55_555)
    out = quality.clean(pd.concat([demand, revised]))
    assert out["ts"].is_unique and out["demand_mw"].iloc[-1] == 55_555


def test_real_data_in_repo_is_complete():
    """The real data has one known gap: 48 hours EIA never got from ERCOT."""
    demand = pd.read_parquet(config.SEED_DIR / "demand.parquet")
    weather = pd.read_parquet(config.SEED_DIR / "weather.parquet")
    assert failed(demand, weather) == set()
    gaps = quality.missing_hours(quality.clean(demand)["ts"])
    assert len(gaps) == 48
    assert str(gaps[0]) == "2025-12-04 07:00:00+00:00" and str(gaps[-1]) == "2025-12-06 06:00:00+00:00"
