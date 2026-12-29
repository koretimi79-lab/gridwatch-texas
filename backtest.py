"""Measure accuracy the way the model would really be used: train on the past,
predict the future, move forward a month, repeat.

    python backtest.py      takes a minute or two, writes to reports/

1. VALIDATION year: compare model designs and pick one.
2. TEST year: score only the chosen design, once, against the baselines.
3. REAL-WEATHER test: same model, but fed the temperature forecasts that were
   actually available each morning instead of the temperatures that happened.
"""
import json

import numpy as np
import pandas as pd

from gridwatch import config, quality
from gridwatch.features import ALL_FEATURES, CALENDAR, GUIDE_FEATURES, LAGS, build_features
from gridwatch.model import DemandModel, mape
from gridwatch.sources import forecast_bias

VALIDATION = ("2024-12-01", "2025-12-01")
TEST = ("2025-12-01", "2026-12-06 07:00")

CANDIDATES = {
    "guide features, predict MW": dict(features=GUIDE_FEATURES, relative=False),
    "guide features, predict change": dict(features=GUIDE_FEATURES, relative=True),
    "all features, predict MW": dict(features=ALL_FEATURES, relative=False),
    "all features, predict change": dict(features=ALL_FEATURES, relative=True),
}


def utc(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz="UTC")


def walk_forward(X, y, start, end, X_predict=None, **settings) -> pd.Series:
    """Refit at the start of each month on everything before it, then predict it."""
    X_predict = X if X_predict is None else X_predict
    edges = [*pd.date_range(utc(start), utc(end), freq="MS"), utc(end)]
    parts = []
    for lo, hi in zip(edges, edges[1:]):
        block = X_predict[(X_predict.index >= lo) & (X_predict.index < hi)]
        if len(block) == 0:
            continue
        past = X.index < lo
        model = DemandModel(**settings).fit(X[past], y[past])
        parts.append(pd.Series(model.predict(block), index=block.index))
    return pd.concat(parts)


def score(df: pd.DataFrame, columns: list[str]) -> dict:
    """MAPE per column on exactly the same hours, so the comparison is fair."""
    same = df.dropna(subset=["actual_mw", *columns])
    return {"hours": len(same), **{c: round(mape(same["actual_mw"], same[c]), 2) for c in columns}}


def as_forecast_weather(weather, issued, correct_bias: bool):
    """For each morning, the weather table as it looked at the time: ERA5 up to
    the 06:00 UTC cut-off, then that morning's own forecast for the next 24 hours."""
    for run_ts, fc in issued.groupby("run_ts"):
        cutoff = run_ts + pd.Timedelta(hours=6)
        bias = 0.0
        if correct_bias:
            # ERA5 is published about 6 days late, so only older overlap counts.
            old = issued[(issued["ts"] <= cutoff - pd.Timedelta(days=6))
                         & (issued["ts"] > cutoff - pd.Timedelta(days=20))]
            bias = forecast_bias(weather, old[["ts", "temp_c"]])
        known = weather[weather["ts"] <= cutoff]
        yield fc["ts"], pd.concat([known, fc[["ts", "temp_c"]].assign(temp_c=fc["temp_c"] - bias)])


def explain(test: pd.DataFrame, demand: pd.DataFrame, weather: pd.DataFrame) -> dict:
    """Where the model goes wrong, and how demand moves with Houston heat."""
    df = test.dropna(subset=["actual_mw", "gradient_boosting"]).copy()
    df["error"] = (df["gradient_boosting"] - df["actual_mw"]).abs() / df["actual_mw"] * 100
    local = df.index.tz_convert(config.LOCAL_TZ)
    df["date"], df["month"] = local.strftime("%Y-%m-%d"), local.strftime("%Y-%m")
    daily = df.groupby("date").agg(error=("error", "mean"), hours=("error", "size"))
    worst = daily[daily["hours"] == 24]["error"].nlargest(5)

    d = demand.merge(weather, on="ts")
    local = d["ts"].dt.tz_convert(config.LOCAL_TZ)
    d = d[(local.dt.year == 2026) & (local.dt.day_of_week < 5)].assign(date=local.dt.date)
    days = d.groupby("date").agg(temp=("temp_c", "mean"), peak=("demand_mw", "max"), hours=("ts", "size"))
    days = days[days["hours"] == 24]
    band = pd.cut(days["temp"], [-10, 5, 10, 15, 18, 21, 24, 27, 30, 33]).astype(str)
    peaks = days.groupby(band)["peak"].agg(["mean", "size"])
    return {
        "error_on_holidays": round(df[df["is_holiday"] == 1]["error"].mean(), 2),
        "error_on_other_days": round(df[df["is_holiday"] == 0]["error"].mean(), 2),
        "error_by_month": df.groupby("month")["error"].mean().round(2).to_dict(),
        "worst_days": worst.round(2).to_dict(),
        "weekday_peak_mw_by_daily_mean_temp_c_2026": {
            k: {"peak_mw": round(r["mean"]), "days": int(r["size"])} for k, r in peaks.iterrows()},
    }


def main():
    demand = quality.clean(pd.read_parquet(config.SEED_DIR / "demand.parquet"))
    ercot = pd.read_parquet(config.SEED_DIR / "ercot.parquet")
    weather = pd.read_parquet(config.SEED_DIR / "weather.parquet")[["ts", "temp_c"]]
    issued = pd.read_parquet(config.SEED_DIR / "issued_weather.parquet")

    hours = pd.date_range(demand["ts"].min(), demand["ts"].max(), freq="h")
    X = build_features(demand, weather, hours)
    y = demand.set_index("ts")["demand_mw"].reindex(hours)
    report = {"data": {"demand_hours": len(demand), "weather_hours": len(weather),
                       "from": str(hours[0]), "to": str(hours[-1])}}

    print("1. Validation year: choosing a design")
    val = pd.DataFrame({"actual_mw": y, "same_hour_yesterday": X["demand_lag_24h"]})
    for name, settings in CANDIDATES.items():
        val[name] = walk_forward(X, y, *VALIDATION, **settings)
    report["validation"] = score(val, ["same_hour_yesterday", *CANDIDATES])
    best = min(CANDIDATES, key=report["validation"].get)
    report["chosen"] = best
    print(json.dumps(report["validation"], indent=2), "\n   chosen:", best)

    print("2. Test year")
    chosen = CANDIDATES[best]
    test = pd.DataFrame({
        "actual_mw": y, "gradient_boosting": walk_forward(X, y, *TEST, **chosen),
        "same_hour_yesterday": X["demand_lag_24h"], "same_hour_last_week": X["demand_lag_168h"],
        "ercot_day_ahead": ercot.set_index("ts")["forecast_mw"].reindex(hours),
        "no_weather": walk_forward(X, y, *TEST, relative=chosen["relative"], features=[
            f for f in chosen["features"] if f in CALENDAR + LAGS + ["day_of_year", "was_holiday_24h_ago"]]),
        "temp_c": X["temp_c"], "is_holiday": X["is_holiday"]})
    test = test[(test.index >= utc(TEST[0])) & (test.index < utc(TEST[1]))]
    models = ["gradient_boosting", "no_weather", "same_hour_yesterday", "same_hour_last_week", "ercot_day_ahead"]
    report["test"] = score(test, models)
    print(json.dumps(report["test"], indent=2))

    print("3. Same model on real morning-of weather forecasts")
    real = test.copy()
    for column, correct in (("real_forecast_weather", True), ("real_forecast_uncorrected", False)):
        rows = pd.concat([build_features(demand, w, pd.DatetimeIndex(ts))
                          for ts, w in as_forecast_weather(weather, issued, correct)])
        # Skip the first 10 days, which have no earlier runs to measure the bias from.
        rows = rows[(rows.index >= issued["ts"].min() + pd.Timedelta(days=10)) & (rows.index <= hours[-1])]
        real[column] = walk_forward(X, y, f"{rows.index[0]:%Y-%m}-01", TEST[1], X_predict=rows, **chosen)
    report["real_weather_test"] = score(real, [
        "gradient_boosting", "real_forecast_weather", "real_forecast_uncorrected",
        "same_hour_yesterday", "ercot_day_ahead"])
    covered = real.dropna(subset=["real_forecast_weather"]).index
    report["real_weather_test"]["from"], report["real_weather_test"]["to"] = str(covered[0]), str(covered[-1])
    print(json.dumps(report["real_weather_test"], indent=2))

    report["analysis"] = explain(test, demand, weather)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    out = real.rename_axis("ts").reset_index()
    numbers = out.select_dtypes(np.number).columns
    out[numbers] = out[numbers].round(2)
    out.to_parquet(config.REPORTS_DIR / "backtest.parquet", index=False)


if __name__ == "__main__":
    main()
