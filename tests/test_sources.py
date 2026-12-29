"""API code, tested against fake responses so no key or network is needed."""
import pandas as pd
import pytest

from gridwatch import sources

START = pd.Timestamp("2026-01-01", tz="UTC")


class Response:
    def __init__(self, body, status=200):
        self.body, self.status_code, self.ok = body, status, status < 400

    def json(self):
        return self.body


def test_eia_pages_and_parses(monkeypatch):
    rows = [{"period": f"2026-01-01T{h:02d}", "type": t, "value": v}  # EIA sends numbers as text
            for h in range(3) for t, v in (("D", str(50_000 + h)), ("DF", "49000"))]
    rows[2]["value"] = None
    asked = []

    def fake_get(url, params, timeout):
        asked.append(params["offset"])
        return Response({"response": {"data": rows[params["offset"]:params["offset"] + 4]}})

    monkeypatch.setenv("EIA_API_KEY", "test-key")
    monkeypatch.setattr(sources, "EIA_PAGE", 4)
    monkeypatch.setattr(sources.requests, "get", fake_get)
    demand, ercot = sources.demand_from_eia(START)
    assert asked == [0, 4]
    assert str(demand["ts"].dt.tz) == "UTC"
    assert demand["demand_mw"].isna().tolist() == [False, True, False]
    assert demand["demand_mw"].iloc[2] == 50_002 and len(ercot) == 3


def test_missing_key_gives_a_clear_error(monkeypatch):
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="EIA_API_KEY"):
        sources.demand_from_eia(START)


def test_errors_never_show_the_key(monkeypatch):
    monkeypatch.setenv("EIA_API_KEY", "super-secret")
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: Response({}, 403))
    with pytest.raises(RuntimeError) as e:
        sources.demand_from_eia(START)
    assert "403" in str(e.value) and "super-secret" not in str(e.value)


def test_temporary_errors_are_retried(monkeypatch):
    answers = [Response({}, 503), Response({"ok": True})]
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: answers.pop(0))
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    assert sources._get_json("https://example.com", {}) == {"ok": True}


def test_forecast_is_shifted_onto_the_observed_level():
    ts = pd.date_range(START, periods=96, freq="h")
    observed = pd.DataFrame({"ts": ts[:72], "temp_c": 10.0, "source": "era5"})
    forecast = pd.DataFrame({"ts": ts, "temp_c": 12.0, "source": "forecast"})
    out = sources._observed_then_forecast(observed, forecast)
    assert len(out) == 96 and out["ts"].is_unique
    assert (out["temp_c"] == 10).all()  # the 2 degree warm bias is gone
