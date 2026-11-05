# Forecasting monthly energy demand: classical models, LightGBM and a foundation model

A comparison of six forecasting methods on 33 years of monthly gas, electricity and water consumption, each predicting the next 12 months. A pretrained foundation model, **Chronos-Bolt, used zero-shot, had the lowest test error on all three series**, cutting RMSE against a "same month last year" baseline by 14 to 38%.

![12-month-ahead electricity forecasts on the test period](figures/forecast_electricity.png)

## Overview

The project compares four kinds of model on the same footing:

- **baselines**: repeat last month (naive), or repeat the same month last year (seasonal naive)
- **classical statistical models**: Holt-Winters exponential smoothing and SARIMA
- **gradient-boosted trees**: LightGBM, predicting the change from the same month last year
- **a pretrained foundation model**: [Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting) (base size) from Amazon, which is not trained or tuned on this data at all

Each model is scored with a rolling origin: it is fitted on everything before a 12-month window, forecasts that window, and the window then moves on a year. All choices of settings (216 SARIMA models, 6 Holt-Winters versions, 6 LightGBM settings per series) are made on five **validation** windows (February 2013 to January 2018). The chosen models are then scored once on five **test** windows (February 2018 to January 2023).

This started as polytechnic coursework. I later rebuilt it to fix bugs in the original model search, replace selection on the test set with proper validation, and add baselines, LightGBM, Chronos-Bolt and prediction intervals.

## Results

Test-period RMSE (lower is better), with the change against the seasonal naive baseline:

| Model | Gas (tons) | Electricity (MWh) | Water (tons) |
|---|---|---|---|
| Naive | 3.57 (-21%) | 185.29 (+314%) | 159.58 (+6%) |
| Seasonal naive | 4.51 | 44.80 | 150.59 |
| Holt-Winters | 3.24 (-28%) | 42.74 (-5%) | 122.90 (-18%) |
| SARIMA | 4.42 (-2%) | 40.39 (-10%) | 101.21 (-33%) |
| LightGBM | 3.80 (-16%) | 42.66 (-5%) | 100.23 (-33%) |
| **Chronos-Bolt** | **3.05 (-32%)** | **38.41 (-14%)** | **93.46 (-38%)** |

Test MAPE for the best model is 9.2% for gas, 2.7% for electricity and 16.1% for water. The notebook also reports MAE and MASE, the validation scores of every model, and the chosen settings.

### What I found

- **A model that never saw this data won on every series.** Chronos-Bolt was not trained or tuned here, yet it beat every model that was.
- **The validation winner did not always hold up.** SARIMA won validation on all three series. For gas, the search picked the simplest possible model, a constant equal to the long-run average, because gas stayed near its average from 2013 to 2018. It then missed the rise after 2020 and only just beat the baseline on test. Five validation windows is a small sample to choose from.

  ![12-month-ahead gas forecasts on the test period](figures/forecast_gas.png)

- **Electricity is hard to improve on.** Its yearly pattern is very regular and its level has been roughly flat since about 2012, so "same month last year" is already within about 3%. The best model beats it by 14%.

  ![STL decomposition of electricity consumption](figures/decomposition_electricity.png)

- **Water gained the most from modelling.** The seasonal naive forecast copies last year's sudden one-month drops into this year. Every proper model beats it by 18 to 38%.

  ![12-month-ahead water forecasts on the test period](figures/forecast_water.png)

- **The prediction intervals were roughly calibrated.** SARIMA's and Chronos-Bolt's 80% intervals contained 77 to 90% of the actual test values.

The same method (rolling-origin backtests, a seasonal baseline, and calibrated intervals) applies directly to financial series such as transaction volumes, cash demand or revenue.

## Limitations

- Each period has only five 12-month windows, so small differences between models (such as SARIMA and LightGBM on water) are within the noise.
- The SARIMA search covers orders up to 2, and LightGBM has only six settings and a few lag features. A wider search might change the ranking.
- Chronos was pretrained on a large collection of public time series. This dataset is not known to be among them, but that cannot be ruled out.
- The dataset came with the coursework and does not state its location or original source, so the forecasts cannot be checked against outside events.

## Project structure

```
energy-forecasting/
├── data/energy_consumption.csv        # monthly data, Jan 1990 to Jan 2023
├── notebooks/energy_forecasting.ipynb # full analysis, with outputs
├── src/
│   ├── data.py                        # loading
│   ├── evaluation.py                  # rolling-origin backtests, metrics, parameter search
│   └── models.py                      # all six models behind one interface
├── figures/                           # plots used in this README
└── requirements.txt
```

## How to run

Requires Python 3.11.

```bash
python -m venv venv
venv\Scripts\activate            # on macOS/Linux: source venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd notebooks
jupyter notebook energy_forecasting.ipynb
```

The full notebook takes about 6 minutes on an 8-core laptop CPU, most of it the SARIMA search. The first run also downloads the Chronos-Bolt weights (about 800 MB) from Hugging Face.
