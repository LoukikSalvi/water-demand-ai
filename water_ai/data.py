"""Synthetic hourly water use for one household. No real meter data is included."""
import numpy as np
import pandas as pd

# Share of daily use by hour: morning and evening peaks, very little at night.
HOURLY = np.array([1, 1, 1, 1, 2, 5, 9, 10, 8, 6, 5, 4, 4, 4, 3, 3, 4, 5, 7, 7, 5, 3, 2, 1], float)
HOURLY /= HOURLY.sum()


def expected_demand(hour, weekend, temperature, rain, people=4, litres_per_person=135):
    """Illustrative nonlinear demand in litres per hour.

    Larger homes share some use (power 0.85). Demand grows faster than linearly
    above 25 C, falls on rainy hours and rises at weekends.
    """
    daily = litres_per_person * people ** 0.85
    heat = 1 + 0.02 * np.maximum(np.asarray(temperature) - 25, 0) ** 1.3
    return daily * HOURLY[hour] * heat * (1 - 0.10 * rain) * (1 + 0.12 * weekend)


def make_household(days=240, seed=7):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    hour, day = index.hour.to_numpy(), np.arange(len(index)) // 24
    temperature = (27 + 5 * np.sin(2 * np.pi * (day - 45) / 240)
                   + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
                   + rng.normal(0, 1.2, days)[day])
    rain = (rng.random(days) < np.where(np.arange(days) > 150, 0.5, 0.05))[day].astype(int)
    weekend = (index.dayofweek >= 5).astype(int)
    noise = rng.normal(1, 0.10, days)[day] * rng.lognormal(0, 0.25, len(index))
    demand = expected_demand(hour, weekend, temperature, rain) * noise
    return pd.DataFrame({"demand": demand, "temperature": temperature, "rain": rain,
                         "hour": hour, "weekend": weekend}, index=index)
