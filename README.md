# Forecasting: What Can Be Predicted, and What Cannot

[![Evidence checks](https://github.com/dbechrakis/aapl-forecasting-backtest/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/aapl-forecasting-backtest/actions/workflows/evidence.yml)

**When is a complex model worth it?** Two studies, one answer: it pays where the past repeats itself, and it loses where it does not. Both are judged against simple benchmarks, and both publish what failed.

| Study | Question | Answer |
|---|---|---|
| **1. Stock prices** (this page) | Can a model beat the random walk on a stock? | No. But the **size** of the next move can be forecast. Live forecasts are issued before each US open and scored as they mature |
| **2. 53,000 business and economic series** ([`m4/`](m4/README.md)) | When does deep learning beat classic forecasting? | On hourly data by 30%, weekly by 15%, monthly by 4%. On daily data it loses |

[Stock results](#1-stock-prices) · [Live track record](#live-track-record) · [Deep learning on M4](#2-deep-learning-on-the-m4-competition) · [Full write-up](DETAILS.md) · [Validation](VALIDATION.md)

## 1. Stock prices

A leakage-tested backtest of Apple over 2,705 trading days, confirmed on 20 large US stocks.

- **No model beats the random walk on returns.** Ridge, gradient boosting, drift and smoothing models were tested at 1, 5 and 21 days with Diebold-Mariano tests. None is significantly better. Gradient boosting is significantly **worse**, the expected failure of a flexible model on a near-unpredictable target.
- **It holds beyond AAPL.** On 20 large stocks chosen before the run, no model beats the random walk on any ticker once p-values are corrected.
- **The size of the next move is forecastable.** A constant-width interval covers only 90.7% instead of 95% in volatile periods. GARCH-conformal intervals hold 94.7% in volatile periods and 94.6% in calm ones.
- **Conformal intervals keep their promise everywhere.** At one day they pass the coverage test on 20 of 20 tickers at 80%, where the static interval passes on 3.

![Trailing 252-day coverage of 1-day 95% intervals](outputs/backtest/rolling_coverage.png)

| 1-day interval, AAPL | Coverage at 95% | In high volatility | In low volatility |
|---|---:|---:|---:|
| Static normal | 93.6% | 90.7% | 97.0% |
| EWMA normal | 93.6% | 94.5% | 92.5% |
| **GARCH conformal** | **94.6%** | **94.7%** | **94.6%** |

### How it stays honest

- **Leakage is tested, not promised.** Changing every price after day *t* must leave every forecast up to *t* bit-identical. Reintroducing a leak on purpose makes the test fail.
- **Direction is judged against "always up",** not against 50%.
- **Live forecasts are append-only.** Over time they become an out-of-sample record no backtest can be tuned to.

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

## 2. Deep learning on the M4 competition

A from-scratch PyTorch implementation of N-BEATS (Oreshkin et al., ICLR 2020), trained as one global model per frequency and scored with the official metric against all eight M4 statistical benchmarks. OWA is that metric. Lower is better, and below 1 beats the Naive2 baseline.

| Frequency | Series | N-BEATS (OWA) | Best benchmark (OWA) | Verdict |
|---|---:|---:|---|---|
| **Hourly** | 414 | **0.442** | Seasonal naive (0.628) | **30% better** |
| **Weekly** | 359 | **0.777** | Damped (0.919) | **15% better** |
| **Monthly** | 48,000 | **0.874** | Theta (0.908) | **4% better** |
| Daily | 4,227 | 1.001 | Comb (0.985) | No gain |

Many daily series move close to a random walk, which is the lesson of the first study again. The 95% prediction intervals, the protocol and the limits are in [`m4/README.md`](m4/README.md).

## Run it

```bash
python -m pip install -r requirements.txt
make check        # lint + evidence + tests (~10 s)
make data         # download and fingerprint the price snapshot
make backtest     # ~2 min
```

The M4 study needs PyTorch and has its own requirements. Run it from its folder:

```bash
cd m4
python -m pip install -r requirements.txt
make check        # lint + tests + evidence
```

## Limits

- Forecast evaluation only. No trading rules or transaction costs.
- The 20 stocks share market moves and are survivors, so their tests are not independent.
- Learned models are refitted every 21 trading days to keep compute small.
- M4 covers four of its six frequencies. Quarterly and yearly are not included.

## Go deeper

[Full write-up with every table](DETAILS.md) · [Design and leakage rules](DETAILS.md#design) · [20-stock panel](DETAILS.md#does-it-hold-beyond-aapl) · [M4 write-up](m4/DETAILS.md) · [Original coursework](coursework/)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis), MSc Data Science, The American College of Greece · MIT for code, see [LICENSING.md](LICENSING.md)
