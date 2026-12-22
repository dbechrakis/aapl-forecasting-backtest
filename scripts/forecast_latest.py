"""Issue today's interval forecasts and score every earlier forecast that has matured.

Runs on a schedule (see .github/workflows/live-forecast.yml). The log stores bounds in
log-return space and scores them with close-to-close ratios from a fresh snapshot, so
later dividend re-adjustment of the price history cannot move past scores.

    python scripts/forecast_latest.py                      # download, forecast, score
    python scripts/forecast_latest.py --prices data/raw/aapl_daily.csv
"""

import argparse
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from aapl_forecast.backtest import HORIZONS
from aapl_forecast.data import MARKET_TZ, download_prices, load_prices
from aapl_forecast.features import target
from aapl_forecast.garch import garch_scale
from aapl_forecast.intervals import LEVELS, conformal_bounds

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "live" / "forecast_log.csv"
SUMMARY = ROOT / "outputs" / "live" / "track_record.csv"
MISSED = ROOT / "outputs" / "live" / "missed_sessions.csv"
METHOD = "garch_conformal"  # best interval score and balanced regime coverage in the backtest
BACKTEST_START = "2016-01-01"  # same refit schedule as the backtest, so live = backtest method
COLUMNS = [
    "issued_at_utc", "method", "origin", "origin_close", "horizon", "level",
    "lower_return", "upper_return", "lower_price", "upper_price",
    "target_date", "realized_return", "inside",
]


def issue(prices: pd.DataFrame, issued_at: str) -> pd.DataFrame:
    i = len(prices) - 1
    close = float(prices["Close"].iloc[i])
    first = min(int(prices.index.searchsorted(pd.Timestamp(BACKTEST_START))), i)
    scales, _ = garch_scale(prices, HORIZONS, first)
    rows = []
    for horizon in HORIZONS:
        scale = scales[horizon]
        with np.errstate(divide="ignore", invalid="ignore"):
            standardized = target(prices, horizon).to_numpy() / scale
        for level in LEVELS:
            lo, hi = conformal_bounds(standardized, scale, i, horizon, level)
            rows.append(
                {
                    "issued_at_utc": issued_at,
                    "method": METHOD,
                    "origin": prices.index[i].date().isoformat(),
                    "origin_close": round(close, 4),
                    "horizon": horizon,
                    "level": level,
                    "lower_return": lo,
                    "upper_return": hi,
                    "lower_price": round(close * np.exp(lo), 2),
                    "upper_price": round(close * np.exp(hi), 2),
                }
            )
    return pd.DataFrame(rows)


def score(log: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    log = log.copy()
    log["target_date"] = log["target_date"].astype(object)
    positions = {date.date().isoformat(): k for k, date in enumerate(prices.index)}
    close = prices["Close"].to_numpy()
    for idx, row in log[log["inside"].isna()].iterrows():
        k = positions.get(row["origin"])
        if k is None or k + int(row["horizon"]) >= len(prices):
            continue
        end = k + int(row["horizon"])
        realized = float(np.log(close[end] / close[k]))
        log.loc[idx, "target_date"] = prices.index[end].date().isoformat()
        log.loc[idx, "realized_return"] = realized
        log.loc[idx, "inside"] = float(row["lower_return"] <= realized <= row["upper_return"])
    return log


def issuable(origin: pd.Timestamp, now: datetime) -> bool:
    """Issue until the next session opens at 09:30 New York: from then on, prices after the origin are known.

    The next session is taken as the next weekday. Before a market holiday this closes the window early, never late.
    """
    next_open = (origin.normalize() + pd.offsets.BDay(1)).replace(hour=9, minute=30).tz_localize(MARKET_TZ)
    return pd.Timestamp(now) < next_open


def missed_sessions(log: pd.DataFrame, prices: pd.DataFrame, now: datetime) -> list[str]:
    """Settled sessions since the first live forecast that have no forecast and can no longer get one."""
    issued = set(log["origin"])
    if not issued:
        return []
    sessions = prices.index[prices.index >= pd.Timestamp(min(issued))]
    return [d.date().isoformat() for d in sessions if d.date().isoformat() not in issued and not issuable(d, now)]


def track_record(log: pd.DataFrame) -> pd.DataFrame:
    scored = log.dropna(subset=["inside"])
    if scored.empty:
        return pd.DataFrame(columns=["horizon", "level", "scored", "coverage"])
    return (
        scored.groupby(["horizon", "level"])["inside"]
        .agg(scored="size", coverage="mean")
        .reset_index()
    )


def report_missed(missed: list[str], origin: str) -> None:
    """Tell the workflow when the latest close was missed, so the run fails after the scores are committed."""
    print(f"{len(missed)} sessions without a forecast since the start")
    if origin in missed and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(f"missed={origin}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prices", type=Path, help="Use a local snapshot instead of downloading")
    args = parser.parse_args()
    if args.prices:
        prices = load_prices(args.prices)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            snapshot, source = download_prices("AAPL", Path(tmp) / "aapl.csv")
            prices = load_prices(snapshot.path)
        print(f"Downloaded {snapshot.rows} rows from {source}; last close {snapshot.last_date}")

    log = pd.read_csv(LOG, dtype={"origin": str}) if LOG.exists() else pd.DataFrame(columns=COLUMNS)
    origin = prices.index[-1].date().isoformat()
    now = datetime.now(UTC)
    if origin in set(log["origin"]):
        print(f"Forecasts for {origin} already issued; scoring only")
    elif not args.prices and not issuable(prices.index[-1], now):
        print(f"The session after {origin} has opened; scoring only")
    else:
        issued = issue(prices, datetime.now(UTC).isoformat(timespec="seconds"))
        log = pd.concat([log, issued], ignore_index=True) if len(log) else issued.reindex(columns=COLUMNS)
    log = score(log.reindex(columns=COLUMNS), prices)

    LOG.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(LOG, index=False, float_format="%.6f")
    summary = track_record(log)
    summary.to_csv(SUMMARY, index=False, float_format="%.6f")
    if not args.prices:
        missed = missed_sessions(log, prices, now)
        pd.DataFrame({"session": missed}).to_csv(MISSED, index=False)
        report_missed(missed, origin)
    latest = log[log["origin"] == origin][["horizon", "level", "lower_price", "upper_price"]]
    print(f"AAPL close {prices['Close'].iloc[-1]:.2f} on {origin}")
    print(latest.to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
