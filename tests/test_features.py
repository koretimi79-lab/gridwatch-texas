import numpy as np
import pandas as pd

from gridwatch.features import build_features


def test_lags_point_to_the_right_hours(demand, weather, hours):
    X = build_features(demand, weather, hours)
    by_hour = demand.set_index("ts")["demand_mw"]
    t = hours[500]
    assert X.loc[t, "demand_lag_24h"] == by_hour[t - pd.Timedelta(hours=24)]
    assert X.loc[t, "demand_lag_168h"] == by_hour[t - pd.Timedelta(hours=168)]


def test_gap_makes_a_missing_lag_not_a_shifted_one(demand, weather, hours):
    X = build_features(demand.drop(index=100), weather, hours)
    assert np.isnan(X.loc[hours[124], "demand_lag_24h"])
    assert X.loc[hours[125], "demand_lag_24h"] == demand["demand_mw"][101]


def test_no_leakage(demand, weather, hours):
    """Changing demand after the cut-off must not change the next day's inputs."""
    cutoff, next_day = hours[1000], hours[1001:1025]
    before = build_features(demand, weather, next_day)
    demand.loc[demand["ts"] > cutoff, "demand_mw"] = 1
    pd.testing.assert_frame_equal(before, build_features(demand, weather, next_day))


def test_calendar_uses_texas_time(demand, weather):
    # 03:00 UTC on July 5 is still 22:00 on July 4 in Texas.
    X = build_features(demand, weather, pd.DatetimeIndex(["2026-07-05 03:00"], tz="UTC"))
    assert (X["hour"].iloc[0], X["is_holiday"].iloc[0]) == (22, 1)


def test_calendar_follows_daylight_saving(demand, weather):
    # Noon UTC is 06:00 in winter and 07:00 in summer.
    X = build_features(demand, weather, pd.DatetimeIndex(["2026-01-15 12:00", "2026-07-15 12:00"], tz="UTC"))
    assert X["hour"].tolist() == [6, 7]
