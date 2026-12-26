"""Day-ahead forecast. Every demand feature is at least 24 hours old."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = ["hour", "weekend", "temperature", "rain", "lag_24", "lag_48", "lag_168",
            "same_hour_week", "last_day_mean"]


def add_features(df):
    df = df.copy()
    for lag in (24, 48, 168):
        df[f"lag_{lag}"] = df["demand"].shift(lag)
    df["same_hour_week"] = sum(df["demand"].shift(24 * d) for d in range(1, 8)) / 7
    df["last_day_mean"] = df["demand"].shift(24).rolling(24).mean()
    return df.dropna()


def train_and_test(df, test_days=60):
    data = add_features(df)
    train, test = data.iloc[:-test_days * 24], data.iloc[-test_days * 24:].copy()
    model = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=0)
    model.fit(train[FEATURES], train["demand"])
    test["forecast"] = np.maximum(model.predict(test[FEATURES]), 0)
    return model, test


def metrics(actual, predicted):
    error = np.asarray(actual) - np.asarray(predicted)
    return {"MAE": np.abs(error).mean(), "RMSE": np.sqrt((error ** 2).mean()),
            "WAPE": np.abs(error).sum() / np.sum(actual)}
