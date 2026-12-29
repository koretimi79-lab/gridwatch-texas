"""Opens the real dashboard on the data in the repo and looks for errors."""
import pytest
from streamlit.testing.v1 import AppTest

from gridwatch import config


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(config, "LOCAL_DB", tmp_path / "dash.duckdb")
    return AppTest.from_file(str(config.ROOT / "dashboard.py"), default_timeout=90).run()


def test_dashboard_loads_and_replays_a_day(app):
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Demand and weather", "Forecast", "Accuracy", "Data quality"]
    app.radio[0].set_value("Replay a day from the backtest").run()
    assert not app.exception
