import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from synthetic import garch_prices

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from datetime import UTC, datetime

from forecast_latest import (  # noqa: E402
    COLUMNS,
    issuable,
    issue,
    missed_sessions,
    score,
    track_record,
)


class LiveForecastTests(unittest.TestCase):
    def test_issue_then_score_after_horizon(self):
        prices = garch_prices(n=1300)
        history = prices.iloc[:1250]
        log = issue(history, "2026-01-01T00:00:00+00:00").reindex(columns=COLUMNS)
        self.assertEqual(len(log), 6)
        self.assertTrue((log["lower_price"] < log["origin_close"]).all())
        self.assertTrue((log["upper_price"] > log["origin_close"]).all())
        # Ten more sessions mature the 1- and 5-day forecasts, not the 21-day one.
        scored = score(log, prices.iloc[:1261])
        matured = scored.dropna(subset=["inside"])
        self.assertEqual(set(matured["horizon"]), {1, 5})
        k = 1249
        expected = np.log(prices["Close"].iloc[k + 5] / prices["Close"].iloc[k])
        five = matured[matured.horizon == 5].iloc[0]
        self.assertAlmostEqual(five["realized_return"], expected)

    def test_scores_survive_dividend_rescaling(self):
        prices = garch_prices(n=1300)
        log = issue(prices.iloc[:1250], "t").reindex(columns=COLUMNS)
        rescaled = prices.copy()
        rescaled[["Open", "High", "Low", "Close"]] *= 0.97
        a = score(log, prices)
        b = score(log, rescaled)
        pd.testing.assert_series_equal(a["inside"], b["inside"])
        self.assertEqual(len(track_record(a)), 6)


class IssueTimingTests(unittest.TestCase):
    def test_issued_only_until_the_next_session_opens(self):
        wednesday = pd.Timestamp("2026-10-07")
        self.assertTrue(issuable(wednesday, datetime(2026, 10, 7, 23, 17, tzinfo=UTC)))
        # A run delayed past midnight in New York still sees no price after the origin.
        self.assertTrue(issuable(wednesday, datetime(2026, 10, 8, 8, 10, tzinfo=UTC)))
        self.assertTrue(issuable(wednesday, datetime(2026, 10, 8, 13, 29, tzinfo=UTC)))
        # 09:30 New York: the 10-08 session is partly known, so no new issue.
        self.assertFalse(issuable(wednesday, datetime(2026, 10, 8, 13, 30, tzinfo=UTC)))
        self.assertFalse(issuable(wednesday, datetime(2026, 10, 8, 16, 51, tzinfo=UTC)))

    def test_the_window_follows_winter_time_and_the_weekend(self):
        friday = pd.Timestamp("2026-12-11")
        self.assertTrue(issuable(friday, datetime(2026, 12, 12, 12, 18, tzinfo=UTC)))
        self.assertTrue(issuable(friday, datetime(2026, 12, 14, 14, 29, tzinfo=UTC)))
        self.assertFalse(issuable(friday, datetime(2026, 12, 14, 14, 30, tzinfo=UTC)))

    def test_missed_sessions_are_the_ones_that_can_no_longer_be_issued(self):
        days = pd.bdate_range("2026-12-07", "2026-12-11")
        prices = pd.DataFrame({"Close": range(5)}, index=days)
        log = pd.DataFrame({"origin": ["2026-12-08", "2026-12-08", "2026-12-10"]})
        evening = datetime(2026, 12, 11, 23, 17, tzinfo=UTC)
        self.assertEqual(missed_sessions(log, prices, evening), ["2026-12-09"])
        after_open = datetime(2026, 12, 14, 16, 0, tzinfo=UTC)
        self.assertEqual(missed_sessions(log, prices, after_open), ["2026-12-09", "2026-12-11"])
        self.assertEqual(missed_sessions(log.iloc[:0], prices, evening), [])


if __name__ == "__main__":
    unittest.main()
