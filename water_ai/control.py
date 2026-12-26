"""Simulate a rooftop tank under three pump controllers."""
import numpy as np

CAPACITY = 1000.0   # litres
PUMP = 350.0        # litres per hour
RESERVE = 250.0     # litres kept for safety
PEAK_HOURS = {6, 7, 8, 9, 10, 18, 19, 20, 21}  # example peak-tariff hours


def simulate(test, controller):
    demand, forecast = test["demand"].to_numpy(), test["forecast"].to_numpy()
    hours = test["hour"].to_numpy()
    level, filling = 600.0, False
    overflow = unmet = pumped = peak = 0.0
    levels = []
    for t, hour in enumerate(hours):
        if controller == "timer":             # two fixed hours a day, ignores the level
            volume = PUMP if hour in (5, 17) else 0.0
        elif controller == "level":           # float switch: start at 40%, stop when full
            filling = level < 0.4 * CAPACITY or (filling and level < CAPACITY)
            volume = min(PUMP, CAPACITY - level) if filling else 0.0
        elif controller == "forecast":        # fill off-peak for the next 12 hours of demand
            target = min(CAPACITY, RESERVE + forecast[t:t + 12].sum())
            if hour in PEAK_HOURS:
                target = RESERVE if level < RESERVE else 0.0
            volume = float(np.clip(target - level, 0, PUMP))
        else:
            raise ValueError(f"unknown controller: {controller}")
        pumped += volume
        peak += volume if hour in PEAK_HOURS else 0.0
        level += volume
        overflow += max(level - CAPACITY, 0)
        level = min(level, CAPACITY)
        used = min(level, demand[t])
        unmet += demand[t] - used
        level -= used
        levels.append(level)
    return {"pumped_l": pumped, "overflow_l": overflow, "unmet_l": unmet,
            "peak_share": peak / pumped, "levels": np.array(levels)}
