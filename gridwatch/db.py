"""Load: one small wrapper so the same code runs on DuckDB and PostgreSQL."""
import duckdb
import pandas as pd
import psycopg

from . import config


class Database:
    def __init__(self, url: str | None = None, path=None):
        """With a URL, connect to PostgreSQL. Otherwise open a local DuckDB file."""
        self.is_postgres = bool(url)
        if self.is_postgres:
            # prepare_threshold=None keeps this working behind Supabase/Neon poolers.
            self.con = psycopg.connect(url, prepare_threshold=None, autocommit=True)
        else:
            self.con = duckdb.connect(str(path or config.LOCAL_DB))
        self.con.execute("SET TIME ZONE 'UTC'")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.con.close()

    def create_schema(self):
        self.con.execute(config.SCHEMA.read_text())

    def read(self, sql: str) -> pd.DataFrame:
        cur = self.con.execute(sql)
        df = pd.DataFrame(cur.fetchall(), columns=[c[0] for c in cur.description])
        for col in {"ts", "made_at", "run_at"} & set(df.columns):
            df[col] = pd.to_datetime(df[col], utc=True)
        return df

    def latest_demand_ts(self) -> pd.Timestamp | None:
        [(ts,)] = self.con.execute("SELECT max(ts) FROM hourly_demand").fetchall()
        return None if ts is None else pd.Timestamp(ts).tz_convert("UTC")

    def upsert(self, table: str, df: pd.DataFrame, keys: list[str]) -> int:
        """Insert rows; where the key already exists, update it instead.

        This is what makes the pipeline safe to re-run: loading the same data
        twice leaves the same rows, never duplicates.
        """
        if df.empty:
            return 0
        cols = ", ".join(df.columns)
        updates = ", ".join(f"{c} = excluded.{c}" for c in df.columns if c not in keys)
        merge = (f"INSERT INTO {table} ({cols}) SELECT {cols} FROM incoming WHERE true "
                 f"ON CONFLICT ({', '.join(keys)}) DO UPDATE SET {updates}")
        if self.is_postgres:
            # COPY into a temp table, then merge: much faster than row-by-row inserts.
            with self.con.transaction(), self.con.cursor() as cur:
                cur.execute(f"CREATE TEMP TABLE incoming (LIKE {table}) ON COMMIT DROP")
                with cur.copy(f"COPY incoming ({cols}) FROM STDIN") as copy:
                    for row in df.itertuples(index=False):
                        copy.write_row([None if pd.isna(v) else v for v in row])
                cur.execute(merge)
        else:
            self.con.register("incoming", df)
            self.con.execute(merge)
            self.con.unregister("incoming")
        return len(df)
