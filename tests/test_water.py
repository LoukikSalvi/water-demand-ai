import numpy as np
import pytest

from water_ai.control import CAPACITY, simulate
from water_ai.data import expected_demand, make_household
from water_ai.forecast import add_features, metrics, train_and_test


@pytest.fixture(scope="module")
def test_set():
    return train_and_test(make_household())[1]


def test_demand_rises_faster_on_hotter_days():
    d = [expected_demand(7, 0, t, 0) for t in (25, 30, 35)]
    assert d[2] - d[1] > d[1] - d[0] > 0


def test_features_never_use_the_last_24_hours():
    df = make_household(days=30)
    changed = df.copy()
    changed.iloc[-24:, changed.columns.get_loc("demand")] = 9999
    cols = ["lag_24", "lag_48", "lag_168", "same_hour_week", "last_day_mean"]
    assert np.allclose(add_features(df)[cols].iloc[-24:], add_features(changed)[cols].iloc[-24:])


def test_model_beats_yesterday(test_set):
    model = metrics(test_set["demand"], test_set["forecast"])["MAE"]
    assert model < metrics(test_set["demand"], test_set["lag_24"])["MAE"]


@pytest.mark.parametrize("controller", ["timer", "level", "forecast"])
def test_water_balance(test_set, controller):
    r = simulate(test_set, controller)
    used = test_set["demand"].sum() - r["unmet_l"]
    assert 600 + r["pumped_l"] - r["overflow_l"] - used == pytest.approx(r["levels"][-1])
    assert r["levels"].min() >= 0 and r["levels"].max() <= CAPACITY
