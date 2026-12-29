"""Daily job: extract -> validate -> load -> forecast. Safe to re-run any time.

    python pipeline.py                  live APIs if EIA_API_KEY is set, else the mirror
    python pipeline.py --source seed    offline, using the data in this repo
"""
import argparse
import logging

import pandas as pd

from gridwatch import config, quality, sources
from gridwatch.db import Database
from gridwatch.model import forecast_next_day

log = logging.getLogger("gridwatch")


def run(source: str, db: Database) -> None:
    now = pd.Timestamp.now(tz="UTC").floor("s")
    db.create_schema()

    # Extract: all history the first time, then only the last two weeks.
    latest = db.latest_demand_ts()
    start = pd.Timestamp(config.HISTORY_START, tz="UTC")
    if latest is not None:
        start = max(start, latest - pd.Timedelta(days=config.REFRESH_DAYS))
    log.info("extract: source=%s, from %s", source, start)
    raw = sources.fetch(source, start)

    # Validate: warn about problems, but keep going with the data that is good.
    checks = quality.run_checks(raw.demand, raw.weather, now)
    for c in checks:
        log.log(logging.INFO if c.passed else logging.WARNING, "check %s: %s (%s)",
                "passed" if c.passed else "FAILED", c.name, c.detail)
    demand = quality.clean(raw.demand)

    # Load
    db.upsert("hourly_demand", demand, ["ts"])
    db.upsert("hourly_weather", raw.weather, ["ts"])
    db.upsert("ercot_forecast", raw.ercot, ["ts"])
    db.upsert("quality_checks", pd.DataFrame([{"run_at": now, **vars(c)} for c in checks]),
              ["run_at", "name"])
    log.info("load: %d demand, %d weather rows upserted", len(demand), len(raw.weather))

    # Forecast, using the full history in the database
    forecast = forecast_next_day(db.read("SELECT ts, demand_mw FROM hourly_demand ORDER BY ts"),
                                 db.read("SELECT ts, temp_c FROM hourly_weather ORDER BY ts"))
    db.upsert("forecasts", forecast, ["made_at", "ts", "model"])
    ours = forecast[forecast["model"] == "gradient_boosting"]
    log.info("forecast: %s to %s UTC, peak %.0f MW", ours["ts"].min(), ours["ts"].max(),
             ours["predicted_mw"].max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["live", "mirror", "seed"],
                        default="live" if config.eia_key() else "mirror")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("aiobotocore").setLevel(logging.WARNING)
    with Database(config.database_url()) as db:
        run(args.source, db)


if __name__ == "__main__":
    main()
