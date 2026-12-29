"""End-to-end tests on DuckDB, and on PostgreSQL when TEST_DATABASE_URL is set.
The PostgreSQL tests DROP the project's tables, so only point it at a scratch database."""
import os

import pandas as pd
import pytest

import pipeline
from gridwatch import sources
from gridwatch.db import Database

TABLES = ["hourly_demand", "hourly_weather", "forecasts", "ercot_forecast", "quality_checks"]


@pytest.fixture(params=["duckdb", "postgres"])
def db(request, tmp_path):
    if request.param == "duckdb":
        with Database(path=tmp_path / "test.duckdb") as d:
            yield d
        return
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL is not set")
    with Database(url) as d:
        d.con.execute("DROP VIEW IF EXISTS demand_weather")
        for t in TABLES:
            d.con.execute(f"DROP TABLE IF EXISTS {t}")
        yield d


def count(db, table):
    return db.con.execute(f"SELECT count(*) FROM {table}").fetchall()[0][0]


def test_upsert_updates_instead_of_duplicating(db, demand):
    db.create_schema()
    db.upsert("hourly_demand", demand, ["ts"])
    db.upsert("hourly_demand", demand.assign(demand_mw=60_000.0), ["ts"])
    out = db.read("SELECT * FROM hourly_demand ORDER BY ts")
    assert len(out) == len(demand)
    assert (out["demand_mw"] == 60_000).all()
    assert (out["ts"] == demand["ts"]).all()


def test_pipeline_can_run_twice_safely(db, demand, weather, monkeypatch):
    ercot = demand.rename(columns={"demand_mw": "forecast_mw"})

    def fake_fetch(source, start):
        keep = lambda t: t[t["ts"] >= start].reset_index(drop=True)  # noqa: E731
        return sources.RawData(keep(demand), keep(ercot), keep(weather))

    monkeypatch.setattr(sources, "fetch", fake_fetch)
    monkeypatch.setattr(pipeline.config, "HISTORY_START", "2026-03-01")
    pipeline.run("fake", db)
    first = {t: count(db, t) for t in TABLES[:4]}
    pipeline.run("fake", db)
    assert {t: count(db, t) for t in TABLES[:4]} == first
    assert first["hourly_demand"] == len(demand) and first["forecasts"] == 48


def test_forecast_weather_is_replaced_by_observed(db):
    db.create_schema()
    ts = pd.DatetimeIndex(["2026-01-01"], tz="UTC")
    for temp, source in ((10.0, "forecast"), (12.0, "era5")):
        db.upsert("hourly_weather", pd.DataFrame({"ts": ts, "temp_c": temp, "source": source}), ["ts"])
    row = db.read("SELECT * FROM hourly_weather")
    assert len(row) == 1 and row["source"][0] == "era5" and row["temp_c"][0] == 12
