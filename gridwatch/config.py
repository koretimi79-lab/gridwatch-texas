"""Settings used across the project."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

SCHEMA = ROOT / "sql" / "schema.sql"
SEED_DIR = ROOT / "data" / "seed"
CACHE_DIR = ROOT / "data" / "cache"
REPORTS_DIR = ROOT / "reports"
LOCAL_DB = ROOT / "data" / "gridwatch.duckdb"

RESPONDENT = "ERCO"  # EIA's code for the ERCOT balancing authority
HOUSTON = (29.76, -95.37)  # latitude, longitude
LOCAL_TZ = "America/Chicago"

# Starts after the February 2021 winter storm, when forced blackouts made
# measured demand much lower than what people wanted to use.
HISTORY_START = "2022-01-01"

# Each daily run re-reads this much history, to pick up late data and revisions.
REFRESH_DAYS = 14

# Demand has stayed between 31,949 and 91,075 MW since 2022. The limits
# leave room for growth but still catch zeros and unit mistakes.
MIN_DEMAND_MW = 20_000
MAX_DEMAND_MW = 110_000


def eia_key() -> str | None:
    return os.environ.get("EIA_API_KEY") or None


def database_url() -> str | None:
    return os.environ.get("DATABASE_URL") or None
