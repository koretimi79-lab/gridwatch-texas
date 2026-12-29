"""The forecasting model, the baselines, and the accuracy metric."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import ALL_FEATURES, build_features

HORIZON = 24


def mape(actual, predicted) -> float:
    """Mean absolute percentage error, in percent."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(predicted - actual) / actual) * 100)


class DemandModel:
    """Gradient boosting. With relative=True it learns the CHANGE from the same
    hour yesterday (as a ratio) instead of the level in MW. Trees can't predict
    above the highest value they were trained on, and Texas demand keeps growing.
    """

    def __init__(self, features=ALL_FEATURES, relative: bool = True):
        self.features, self.relative = list(features), relative
        self.trees = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=0)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        ok = y.notna() & X["demand_lag_24h"].notna()
        X, y = X[ok], y[ok]
        target = y / X["demand_lag_24h"] if self.relative else y
        self.trees.fit(X[self.features], target)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Hours with no 24h lag come back as NaN rather than a wild guess."""
        out = self.trees.predict(X[self.features])
        if self.relative:
            out = out * X["demand_lag_24h"].to_numpy()
        return np.where(X["demand_lag_24h"].isna(), np.nan, out)


def forecast_next_day(demand: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Train on everything known, then predict the 24 hours that follow."""
    made_at = demand["ts"].max()
    known = pd.DatetimeIndex(demand["ts"])
    future = pd.date_range(made_at, periods=HORIZON + 1, freq="h")[1:]
    model = DemandModel().fit(build_features(demand, weather, known),
                              pd.Series(demand["demand_mw"].to_numpy(), index=known))
    X = build_features(demand, weather, future)
    if X["temp_c"].isna().any():
        raise RuntimeError("no temperature forecast for some of the next 24 hours")
    out = pd.concat([
        pd.DataFrame({"ts": future, "predicted_mw": model.predict(X), "model": "gradient_boosting"}),
        pd.DataFrame({"ts": future, "predicted_mw": X["demand_lag_24h"].to_numpy(),
                      "model": "same_hour_yesterday"}),
    ])
    out.insert(0, "made_at", made_at)
    return out.dropna(subset=["predicted_mw"]).reset_index(drop=True)
