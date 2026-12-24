# Forecasting: What Can Be Predicted, and What Cannot

[![Evidence checks](https://github.com/dbechrakis/aapl-forecasting-backtest/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/aapl-forecasting-backtest/actions/workflows/evidence.yml)

**When is a complex model worth it?** Two studies, one answer: it pays where the past repeats itself, and it loses where it does not.

| Study | Question | Answer |
|---|---|---|
| [**1. Stock prices**](#1-stock-prices) | Can a model beat "tomorrow is like today"? | No. But the **size** of the next move can be forecast |
| [**2. 53,000 other series**](#2-deep-learning-on-53000-series) | When does deep learning beat classic methods? | On hourly, weekly and monthly data. On daily data it loses |

[Full write-up](DETAILS.md) · [Live track record](#live-track-record) · [M4 study](m4/README.md) · [Validation](VALIDATION.md)

## 1. Stock prices

Apple over 2,705 trading days, then 20 large US stocks.

- **No model beats the random walk.** Four kinds were tested at 1, 5 and 21 days. The most flexible one, gradient boosting, is significantly **worse**.
- **The same holds on all 20 stocks,** chosen before the run.
- **The size of the next move can be forecast.** Intervals that adapt to volatility keep their promise in calm and in wild markets:

| 1-day interval, AAPL | Coverage at 95% | In high volatility | In low volatility |
|---|---:|---:|---:|
| Static normal | 93.6% | 90.7% | 97.0% |
| EWMA normal | 93.6% | 94.5% | 92.5% |
| **GARCH conformal** | **94.6%** | **94.7%** | **94.6%** |

![Trailing 252-day coverage of 1-day 95% intervals](outputs/backtest/rolling_coverage.png)

**No peeking at the future.** A test changes every price after day *t* and checks that no forecast up to *t* moves. Put a leak in on purpose and the test fails.

### Live track record

<!-- live-track-record:start -->
Live GARCH-conformal forecasts issued since 2026-10-08: 37 origins, 202 intervals scored so far (latest outcome 2026-12-23). Updated automatically before the next US open. 17 sessions in that time have no forecast, because the scheduled run came too late. They are not filled in afterwards.

| Horizon | Level | Scored | Live coverage (95% interval) | Backtest coverage |
|---:|---:|---:|---|---:|
| 1d | 80% | 36 | 80.6% (65% to 90%) | 80.3% |
| 1d | 95% | 36 | 97.2% (86% to 100%) | 94.6% |
| 5d | 80% | 35 | 91.4% (78% to 97%) | 79.5% |
| 5d | 95% | 35 | 100.0% (90% to 100%) | 94.7% |
| 21d | 80% | 30 | 96.7% (83% to 99%) | 78.9% |
| 21d | 95% | 30 | 100.0% (89% to 100%) | 94.7% |

Overlapping multi-day intervals are not independent, so the 5- and 21-day intervals are optimistic. A live coverage far outside its interval is a reason to look, not proof of a miscalibrated method.
<!-- live-track-record:end -->

## 2. Deep learning on 53,000 series

N-BEATS written from scratch in PyTorch and scored on the M4 competition against all eight of its statistical benchmarks. OWA is the official score. Lower is better, and below 1 beats the simple baseline.

| Frequency | Series | N-BEATS (OWA) | Best benchmark (OWA) | Verdict |
|---|---:|---:|---|---|
| **Hourly** | 414 | **0.442** | Seasonal naive (0.628) | **30% better** |
| **Weekly** | 359 | **0.777** | Damped (0.919) | **15% better** |
| **Monthly** | 48,000 | **0.874** | Theta (0.908) | **4% better** |
| Daily | 4,227 | 1.001 | Comb (0.985) | No gain |

Many daily series move almost at random, which is the lesson of the first study again. Prediction intervals and protocol are in [`m4/`](m4/README.md).

## Run it

```bash
python -m pip install -r requirements.txt
make check        # lint + evidence + tests (~10 s)
make data         # download and fingerprint the price snapshot
make backtest     # ~2 min
```

The M4 study needs PyTorch and runs from its own folder: `cd m4`, install its `requirements.txt`, then `make check`.

## Limits

- **Forecasts only.** No trading rules or transaction costs.
- **The 20 stocks move together and are survivors,** so they are not 20 independent tests.
- **Four of the six M4 frequencies.** Quarterly and yearly are not included.

**Go deeper:** [Every table](DETAILS.md) · [Design and leakage rules](DETAILS.md#design) · [20 stocks](DETAILS.md#does-it-hold-beyond-aapl) · [M4 write-up](m4/DETAILS.md) · [Original coursework](coursework/)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · MIT for code, see [LICENSING.md](LICENSING.md)
