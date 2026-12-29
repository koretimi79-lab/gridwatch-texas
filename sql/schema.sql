-- Runs unchanged on DuckDB and PostgreSQL. All timestamps are UTC.
-- ts is the END of the hour (EIA's convention): 14:00 covers 13:00-14:00.

CREATE TABLE IF NOT EXISTS hourly_demand (
    ts        TIMESTAMPTZ PRIMARY KEY,
    demand_mw DOUBLE PRECISION NOT NULL
);

-- source is 'era5' (observed, reanalysis) or 'forecast' (not yet observed).
-- When ERA5 catches up, the upsert replaces the forecast row.
CREATE TABLE IF NOT EXISTS hourly_weather (
    ts     TIMESTAMPTZ PRIMARY KEY,
    temp_c DOUBLE PRECISION,
    source TEXT
);

-- made_at is the last demand hour the model had seen, NOT the wall clock.
-- Re-running the job on the same data therefore overwrites the same rows.
CREATE TABLE IF NOT EXISTS forecasts (
    made_at      TIMESTAMPTZ,
    ts           TIMESTAMPTZ,
    predicted_mw DOUBLE PRECISION,
    model        TEXT,
    PRIMARY KEY (made_at, ts, model)
);

-- ERCOT's own day-ahead forecast, as published by EIA. A tough benchmark.
CREATE TABLE IF NOT EXISTS ercot_forecast (
    ts          TIMESTAMPTZ PRIMARY KEY,
    forecast_mw DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS quality_checks (
    run_at TIMESTAMPTZ,
    name   TEXT,
    passed BOOLEAN,
    detail TEXT,
    PRIMARY KEY (run_at, name)
);

CREATE OR REPLACE VIEW demand_weather AS
    SELECT d.ts, d.demand_mw, w.temp_c
    FROM hourly_demand d
    LEFT JOIN hourly_weather w USING (ts);
