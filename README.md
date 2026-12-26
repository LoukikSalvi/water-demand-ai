# Water Demand AI

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![scikit-learn](https://img.shields.io/badge/Model-gradient%20boosting-orange) ![Licence: MIT](https://img.shields.io/badge/Licence-MIT-green)

Forecasts a home's water use one day ahead, then uses the forecast to decide **when to fill the rooftop tank**.

> This is a teaching demo inspired by my doctoral research on AI for residential water conservation. It uses synthetic data. The demand formula and results here are illustrative and are not those of the thesis or published papers.

**At a glance**

- Day-ahead forecast error of **22.5%**, against 31.8% when repeating yesterday
- **No peak-hour pumping, overflow or shortage** in a 60-day simulation
- Past water use in the model is always at least 24 hours old, and a test checks this

## How it works

```mermaid
flowchart LR
    S[Synthetic hourly demand] --> F[Past demand, weather and calendar]
    F --> M[Gradient boosting forecast]
    M --> C[Pump controller]
    C --> T[Tank simulation]
    T --> R[Overflow, shortage and peak-hour pumping]
```

The synthetic demand is nonlinear: use rises faster as days get hotter, and larger homes share some of it.

## Comparison of results

### Forecast

Tested on the last 60 days, which the model never saw in training.

| Day-ahead forecast | MAE (L/h) | RMSE (L/h) | WAPE |
| --- | --- | --- | --- |
| Same hour yesterday | 6.1 | 9.2 | 31.8% |
| Same hour, 7-day average | 4.6 | 6.8 | 24.0% |
| **Gradient boosting** | **4.3** | **6.6** | **22.5%** |

![Forecast against synthetic demand for one week](docs/forecast.png)

### Pump control

![Overflow and peak-hour pumping for three controllers](docs/comparison.png)

| Controller | Pumped (L) | Overflow (L) | Unmet demand (L) | Pumped at peak hours |
| --- | --- | --- | --- | --- |
| Fixed timer | 42,000 | 14,231 | 0 | 0% |
| Level switch | 27,886 | 0 | 0 | 62% |
| **Forecast** | 27,140 | 0 | 0 | **0%** |

**What this shows:** a simple level switch already prevents overflow. The forecast adds something different: it moves pumping out of peak hours without running short. The model beats a 7-day average only slightly, which is why that baseline is included.

## Run it

```bash
pip install -r requirements.txt
python -m water_ai
python -m pytest
```

## Project structure

```text
water_ai/
  data.py        synthetic household and nonlinear demand
  forecast.py    features, model and metrics
  control.py     tank simulation and three controllers
  __main__.py    runs everything and redraws the charts
docs/            charts
tests/           automated tests
```

## Limits

- One simulated household, not real meter data.
- The forecast assumes tomorrow's weather is known exactly.
- The timer is deliberately simple and set to 700 L a day, so its overflow depends on that setting.
- Peak hours, tank size and pump rate are examples. Change them in `water_ai/control.py`.

## Author

**Dr. Loukik Salvi**, AI engineer, researcher and trainer · [LinkedIn](https://www.linkedin.com/in/dr-loukik-salvi-589510164)

MIT License
