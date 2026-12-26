"""Run the whole demo: python -m water_ai"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .control import simulate
from .data import make_household
from .forecast import metrics, train_and_test

DOCS = Path(__file__).resolve().parent.parent / "docs"

_, test = train_and_test(make_household())
print("| Day-ahead forecast | MAE (L/h) | RMSE (L/h) | WAPE |\n| --- | --- | --- | --- |")
for name, column in (("Same hour yesterday", "lag_24"), ("Same hour, 7-day average", "same_hour_week"),
                     ("Gradient boosting", "forecast")):
    m = metrics(test["demand"], test[column])
    print(f"| {name} | {m['MAE']:.1f} | {m['RMSE']:.1f} | {m['WAPE']:.1%} |")

print("\n| Controller | Pumped (L) | Overflow (L) | Unmet demand (L) | Pumped at peak hours |"
      "\n| --- | --- | --- | --- | --- |")
for name, key in (("Fixed timer", "timer"), ("Level switch", "level"), ("Forecast", "forecast")):
    r = simulate(test, key)
    print(f"| {name} | {r['pumped_l']:,.0f} | {r['overflow_l']:,.0f} | {r['unmet_l']:,.0f} "
          f"| {r['peak_share']:.0%} |")

week = test.iloc[:7 * 24]
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(week.index, week["demand"], color="#9aa5b1", lw=1.6, label="Actual (synthetic)")
ax.plot(week.index, week["forecast"], color="#0b6e99", lw=2, label="Day-ahead forecast")
ax.set_ylabel("Litres per hour")
ax.set_title("One test week: forecast follows the daily pattern", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=2, loc="upper right")
ax.set_ylim(0, week["demand"].max() * 1.25)
fig.autofmt_xdate()
fig.tight_layout()
DOCS.mkdir(exist_ok=True)
fig.savefig(DOCS / "forecast.png", dpi=150)

runs = {n: simulate(test, k) for n, k in
        (("Fixed timer", "timer"), ("Level switch", "level"), ("Forecast", "forecast"))}
fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
panels = (("Water lost to overflow (litres)", "overflow_l", "{:,.0f}", 1),
          ("Pumped at peak hours (%)", "peak_share", "{:.0f}%", 100))
for ax, (title, key, style, scale) in zip(axes, panels):
    for y, (name, r) in enumerate(runs.items()):
        value = r[key] * scale
        ax.barh(y, value, height=0.5, color="#257de0" if name == "Forecast" else "#9aa5b1")
        ax.text(value, y, "  " + style.format(value), va="center", color="#191919")
    ax.set_title(title, loc="left", fontsize=11, color="#666666")
    ax.set_yticks(range(3), list(runs))
    ax.set_xticks([])
    ax.margins(x=0.2)
    ax.set_xlim(left=0)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
axes[0].invert_yaxis()
fig.suptitle("Only the forecast controller avoids both problems", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
fig.savefig(DOCS / "comparison.png", dpi=150)
