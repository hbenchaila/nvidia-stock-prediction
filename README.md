# NVIDIA (NVDA) Stock Direction Prediction

A machine learning project that predicts whether NVIDIA's stock will **close higher or lower the next trading day**, using a Random Forest classifier, engineered trend features, and a walk-forward backtest.

> **Disclaimer:** This project is for educational purposes only. It is not financial advice and should not be used to make real investment decisions.

---

## Overview

Instead of forecasting an exact price, the project frames the problem as **binary classification**:

- `Target = 1` if tomorrow's close is higher than today's close
- `Target = 0` otherwise

The workflow:

1. Download NVDA's full price history with `yfinance`
2. Build the target and keep data from 2000 onward
3. Train a baseline Random Forest on raw OHLCV features
4. Evaluate with a walk-forward backtest (train on the past, predict the next block)
5. Engineer rolling-average and trend features, and use a probability threshold to make predictions more selective

## Data

| Item | Details |
|---|---|
| Ticker | `NVDA` |
| Source | Yahoo Finance via `yfinance` (`period="max"`) |
| Frequency | Daily OHLCV |
| Period used | 2000-01-01 to present |

## Features

**Baseline features:** `Open`, `High`, `Low`, `Close`, `Volume`

**Engineered features** (for horizons of 2, 5, 60, 250 and 1000 trading days):

- `Close_Ratio_{h}`: today's close divided by its rolling mean over `h` days (how far price sits above or below its recent average)
- `Trend_{h}`: number of up days over the previous `h` days (uses the target shifted by one day, so no future information leaks in)

Rows with missing values created by the rolling windows are dropped.

## Model

`RandomForestClassifier` (scikit-learn)

| Stage | Parameters |
|---|---|
| Baseline | `n_estimators=100`, `min_samples_split=100`, `random_state=1` |
| Improved | `n_estimators=200`, `min_samples_split=50`, `random_state=1` |

In the improved version, the model outputs a probability and only predicts "up" when it is **at least 60% confident**. This reduces the number of trades/signals and favors precision.

## Evaluation

- **Metric:** precision (when the model says "up", how often is it right?)
- **Simple split:** last 100 days held out as a test set
- **Walk-forward backtest:** start with 2,500 days of training data, predict the next 250 days, then expand the training window by 250 days at each step

## Results

| Experiment | Precision | Notes |
|---|---|---|
| Simple split (last 100 days, baseline features) | 0.625 | Single small test window |
| Backtest, baseline features | 0.519 | Roughly equal to the share of up days (52.8%) |
| Backtest, engineered features + 0.6 threshold | 0.889 | Only 9 "up" predictions out of 250 days |

**How to read these numbers:** the baseline model performs about as well as always guessing "up", which is expected for raw price features. The engineered-feature model reaches high precision, but on very few predictions (9 signals) and a single test window, so the result is encouraging but **not statistically conclusive**. See [Limitations](#limitations).

## Project Structure

```
nvda-stock-prediction/
├── nvda_prediction.ipynb   # Full pipeline: data, features, model, backtest
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/<your-username>/nvda-stock-prediction.git
cd nvda-stock-prediction

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install yfinance pandas scikit-learn matplotlib jupyter
```

## Usage

```bash
jupyter notebook nvda_prediction.ipynb
```

Run the cells in order. Data is downloaded automatically from Yahoo Finance, so an internet connection is required.

## Limitations

- **Short backtest window:** the current backtest evaluates a single 250-day block rather than the full history, so results can vary a lot with a different period.
- **Few signals:** a 0.889 precision from 9 predictions has a very wide uncertainty range.
- **Precision only:** recall, accuracy and F1 are not yet reported, and a model that rarely predicts "up" can look precise while missing most opportunities.
- **No trading simulation:** there are no transaction costs, slippage, or comparison with buy-and-hold.
- **Market unpredictability:** short-term stock moves are noisy and are driven by news and macro events that price history cannot capture.

## Roadmap

- [ ] Run the walk-forward backtest over the full history and report results per period
- [ ] Add recall, F1, and a confusion matrix
- [ ] Tune the probability threshold on validation data
- [ ] Add technical indicators (RSI, MACD, Bollinger Bands) and market context (S&P 500, VIX, SOX)
- [ ] Compare with XGBoost/LightGBM and an LSTM
- [ ] Simulate a trading strategy against buy-and-hold

## License

MIT License. See `LICENSE` for details.
