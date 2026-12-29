import pandas as pd
import pytest

from gridwatch.model import forecast_next_day, mape


def test_mape():
    assert mape([100, 200], [110, 180]) == pytest.approx(10)


def test_forecast_covers_exactly_the_next_24_hours(demand, weather):
    out = forecast_next_day(demand, weather)
    ours = out[out["model"] == "gradient_boosting"]
    assert len(ours) == 24
    assert ours["ts"].min() == demand["ts"].max() + pd.Timedelta(hours=1)
    # The made-up demand repeats every day, so a working model gets very close.
    truth = demand["demand_mw"].tail(24).to_numpy()
    assert mape(truth, ours["predicted_mw"]) < 1


def test_missing_weather_forecast_is_an_error(demand, weather):
    with pytest.raises(RuntimeError, match="temperature"):
        forecast_next_day(demand, weather[weather["ts"] <= demand["ts"].max()])
