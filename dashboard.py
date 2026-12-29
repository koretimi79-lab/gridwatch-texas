"""Streamlit dashboard. Run with:  streamlit run dashboard.py"""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import pipeline
from gridwatch import config
from gridwatch.db import Database
from gridwatch.model import mape

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# One colour per thing, the same on every chart.
STYLE = {"Actual demand": INK, "GridWatch forecast": "#257de0",
         "Same hour yesterday": "#f47230", "ERCOT's own forecast": "#00b894"}

st.set_page_config(page_title="GridWatch Texas", page_icon="⚡", layout="wide")


@st.cache_data(ttl=1800, show_spinner="Loading data...")
def load() -> dict[str, pd.DataFrame]:
    url = config.database_url()
    if not url and not config.LOCAL_DB.exists():
        # First run with no database at all: build one from the data in the repo.
        with Database() as db:
            pipeline.run("seed", db)
    with Database(url) as db:
        return {
            "history": db.read("SELECT * FROM demand_weather ORDER BY ts"),
            "forecasts": db.read("SELECT * FROM forecasts ORDER BY made_at, ts"),
            "ercot": db.read("SELECT * FROM ercot_forecast ORDER BY ts"),
            "checks": db.read("SELECT * FROM quality_checks WHERE run_at = "
                              "(SELECT max(run_at) FROM quality_checks) ORDER BY name"),
        }


@st.cache_data
def load_backtest():
    return (pd.read_parquet(config.REPORTS_DIR / "backtest.parquet"),
            json.loads((config.REPORTS_DIR / "metrics.json").read_text()))


def local(ts):
    """Texas time for display. Everything is stored in UTC."""
    return ts.dt.tz_convert(config.LOCAL_TZ).dt.tz_localize(None)


def tidy(fig, height, legend=True):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=36, b=8), hovermode="x unified",
                      plot_bgcolor="#ffffff", paper_bgcolor="#ffffff", showlegend=legend,
                      font=dict(color=INK), legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_xaxes(showgrid=False, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED)
    return fig


def lines(series: dict[str, tuple], unit: str, height=400, decimals=0):
    fig = go.Figure()
    for name, (x, y) in series.items():
        fig.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(width=2, color=STYLE[name]),
                        hovertemplate=f"%{{y:,.{decimals}f}} {unit}")
    return tidy(fig, height)


data = load()
backtest, metrics = load_backtest()
history = data["history"]
newest = history["ts"].max()
age_days = (pd.Timestamp.now(tz="UTC") - newest) / pd.Timedelta(days=1)

st.title("GridWatch Texas")
st.write("How well can weather predict Texas power demand? Hourly ERCOT demand, Houston "
         "temperature, and a forecast of the next 24 hours.")
if age_days > 3:
    st.info(f"Demand data ends on {newest.tz_convert(config.LOCAL_TZ):%B %d, %Y}, "
            f"{age_days:.0f} days ago. Run the pipeline with an EIA key for current data.")

tab_demand, tab_forecast, tab_accuracy, tab_quality = st.tabs(
    ["Demand and weather", "Forecast", "Accuracy", "Data quality"])

with tab_demand:
    days = st.segmented_control("Period", [7, 30, 90, 365], default=30, format_func=lambda d: f"{d} days") or 30
    view = history[history["ts"] > newest - pd.Timedelta(days=days)]
    # Put missing hours back as blanks, so gaps show as gaps and not as straight lines.
    view = view.set_index("ts").asfreq("h").rename_axis("ts").reset_index()
    peak = view.loc[view["demand_mw"].idxmax()]
    a, b, c = st.columns(3)
    a.metric("Peak demand", f"{peak['demand_mw']:,.0f} MW")
    b.metric("Average demand", f"{view['demand_mw'].mean():,.0f} MW")
    c.metric("Houston temperature range", f"{view['temp_c'].min():.0f} to {view['temp_c'].max():.0f} °C")
    # Two charts sharing a time axis: MW and °C on one chart would need two scales.
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12, row_heights=[0.6, 0.4],
                        subplot_titles=["ERCOT demand (MW)", "Houston temperature (°C)"])
    fig.add_scatter(x=local(view["ts"]), y=view["demand_mw"], name="Demand", mode="lines",
                    line=dict(width=2, color="#257de0"), hovertemplate="%{y:,.0f} MW", row=1, col=1)
    fig.add_scatter(x=local(view["ts"]), y=view["temp_c"], name="Temperature", mode="lines",
                    line=dict(width=2, color="#f47230"), hovertemplate="%{y:.1f} °C", row=2, col=1)
    fig.update_yaxes(tickformat=",", row=1, col=1)
    st.plotly_chart(tidy(fig, 520, legend=False), width="stretch")
    with st.expander("Show as a table"):
        st.dataframe(view.assign(ts=local(view["ts"])), hide_index=True, width="stretch")

with tab_forecast:
    made = sorted(data["forecasts"]["made_at"].unique(), reverse=True)
    mode = st.radio("Show", ["Pipeline forecasts", "Replay a day from the backtest"], horizontal=True)
    if mode == "Pipeline forecasts" and made:
        when = st.selectbox("Data known up to (Texas time)", made,
                            format_func=lambda t: f"{pd.Timestamp(t).tz_convert(config.LOCAL_TZ):%a %b %d, %Y %H:%M}")
        fc = data["forecasts"][data["forecasts"]["made_at"] == when]
        ours = fc[fc["model"] == "gradient_boosting"]
        naive = fc[fc["model"] == "same_hour_yesterday"].rename(columns={"predicted_mw": "naive"})
        begin, end = when - pd.Timedelta(days=2), ours["ts"].max()
        actual = history[history["ts"].between(begin, end)]
        ercot = data["ercot"][data["ercot"]["ts"].between(ours["ts"].min(), end)]
        series = {"Actual demand": (local(actual["ts"]), actual["demand_mw"]),
                  "GridWatch forecast": (local(ours["ts"]), ours["predicted_mw"]),
                  "Same hour yesterday": (local(naive["ts"]), naive["naive"]),
                  "ERCOT's own forecast": (local(ercot["ts"]), ercot["forecast_mw"])}
        top = ours.loc[ours["predicted_mw"].idxmax()]
        st.metric("Forecast peak", f"{top['predicted_mw']:,.0f} MW",
                  f"{top['ts'].tz_convert(config.LOCAL_TZ):%a %b %d, %H:%M} Texas time", delta_color="off",
                  delta_arrow="off")
        st.plotly_chart(lines(series, "MW").update_yaxes(tickformat=","), width="stretch")
        st.caption("The actual line fills in as new demand data arrives.")
    else:
        dates = local(backtest["ts"]).dt.date
        full = dates.value_counts().loc[lambda n: n >= 23].index
        day = st.date_input("Day", value=pd.Timestamp("2026-08-20").date(),
                            min_value=min(full), max_value=max(full))
        d = backtest[dates == day]
        series = {"Actual demand": (local(d["ts"]), d["actual_mw"]),
                  "GridWatch forecast": (local(d["ts"]), d["gradient_boosting"]),
                  "Same hour yesterday": (local(d["ts"]), d["same_hour_yesterday"]),
                  "ERCOT's own forecast": (local(d["ts"]), d["ercot_day_ahead"])}
        scored = d.dropna(subset=["actual_mw", "gradient_boosting", "same_hour_yesterday"])
        if scored.empty:
            st.warning("EIA has no demand data for this day.")
        else:
            a, b = st.columns(2)
            a.metric("GridWatch error that day", f"{mape(scored['actual_mw'], scored['gradient_boosting']):.1f}%")
            b.metric("Same hour yesterday", f"{mape(scored['actual_mw'], scored['same_hour_yesterday']):.1f}%")
        st.plotly_chart(lines(series, "MW").update_yaxes(tickformat=","), width="stretch")
        st.caption("Backtest: the model was trained only on earlier months, but used the "
                   "temperature that was observed, not a weather forecast.")

with tab_accuracy:
    test, real = metrics["test"], metrics["real_weather_test"]
    st.write(f"Average error (MAPE) over {test['hours']:,} hours the model had never seen, "
             "December 2025 to December 2026. Lower is better.")
    a, b, c = st.columns(3)
    a.metric("GridWatch", f"{test['gradient_boosting']}%")
    b.metric("Same hour yesterday", f"{test['same_hour_yesterday']}%")
    c.metric("ERCOT's own forecast", f"{test['ercot_day_ahead']}%")
    names = {"gradient_boosting": "GridWatch forecast", "same_hour_yesterday": "Same hour yesterday",
             "ercot_day_ahead": "ERCOT's own forecast"}
    scored = backtest.dropna(subset=["actual_mw", *names])
    # Start at December: the test begins at 00:00 UTC, which is still November 30 in Texas.
    scored = scored[local(scored["ts"]) >= "2025-12-01"]
    errors = pd.DataFrame({label: (scored[col] - scored["actual_mw"]).abs() / scored["actual_mw"] * 100
                           for col, label in names.items()})
    monthly = errors.groupby(local(scored["ts"]).dt.strftime("%Y-%m").rename("month")).mean()
    fig = lines({n: (monthly.index, monthly[n]) for n in monthly}, "%", decimals=1)
    fig.update_yaxes(rangemode="tozero", ticksuffix="%").update_xaxes(tickformat="%b %Y")
    fig.update_layout(title=dict(text="Average error by month", font_size=15, y=0.98), margin_t=72)
    st.plotly_chart(fig, width="stretch")
    st.write(f"These numbers use the temperature that was observed. Fed only the weather forecast available "
             f"each morning ({real['hours']:,} hours from October 8 to December 6, 2026), GridWatch's error is "
             f"**{real['real_forecast_weather']}%** against {real['same_hour_yesterday']}% for the baseline.")
    live = data["forecasts"].merge(history[["ts", "demand_mw"]], on="ts")
    if len(live):
        st.subheader("Pipeline forecasts scored so far")
        st.dataframe(pd.DataFrame([{"model": m, "hours": len(g), "error %": round(mape(g["demand_mw"], g["predicted_mw"]), 2)}
                                   for m, g in live.groupby("model")]), hide_index=True)
    with st.expander("Show as a table"):
        st.dataframe(monthly.round(2), width="stretch")

with tab_quality:
    checks = data["checks"]
    if len(checks):
        st.write(f"Checks from the latest pipeline run, {checks['run_at'].iloc[0].tz_convert(config.LOCAL_TZ):%B %d, %Y at %H:%M} Texas time.")
        for row in checks.itertuples():
            (st.success if row.passed else st.warning)(
                f"**{row.name.capitalize()}**: {row.detail}", icon="✅" if row.passed else "⚠️")
    expected = pd.date_range(history["ts"].min(), newest, freq="h")
    gaps = expected.difference(pd.DatetimeIndex(history["ts"]))
    st.write(f"Across the full history, **{len(gaps)}** of {len(expected):,} hours have no reported demand. "
             "Gaps are left empty and skipped in training, never filled in.")
    if len(gaps):
        st.dataframe(pd.DataFrame({"missing hour (UTC)": gaps.tz_localize(None)}), hide_index=True)
