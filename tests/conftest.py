import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def hours():
    return pd.date_range("2026-03-01", periods=24 * 60, freq="h", tz="UTC")


@pytest.fixture
def demand(hours):
    """Made-up demand with a daily cycle: enough for testing the plumbing."""
    return pd.DataFrame({"ts": hours, "demand_mw": 50_000 + 8_000 * np.sin(np.arange(len(hours)) * 2 * np.pi / 24)})


@pytest.fixture
def weather(hours):
    longer = pd.date_range(hours[0], periods=len(hours) + 48, freq="h")
    return pd.DataFrame({"ts": longer, "temp_c": 20 + 5 * np.sin(np.arange(len(longer)) * 2 * np.pi / 24),
                         "source": "era5"})
