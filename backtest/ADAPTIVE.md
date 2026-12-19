# Five-minute stock selection experiment

Run from the repository root with Python 3.12, pandas, numpy, yfinance and pytest.
The trading simulation is offline and never sends orders.

```sh
python -m backtest.adaptive --input five --out storage/v3 --split 2026-12-01
python -m pytest -q tests/test_adaptive.py
```

Use the five folder in the results archive for exact replay. To create a new
snapshot run python -m backtest.intraday_data five in a fresh directory.
The provider's 60-session window rolls. Choose a new split before evaluating
a later sample. Use --resume only for an interrupted download on the same
as-of date. The original snapshot used yfinance 1.9.0 adjusted local times.

## Design fixed before checking December results

Each market has 20 retrospectively chosen stocks. Use the prior completed
five-minute candles from the current session. From minute 20 through minute
120, scan every five minutes until one stock qualifies. Breadth is the
fraction of the basket trading above its opening price. Below 40% wait.
At 60% or more, select the highest open-to-close gain among stocks closing
above all earlier highs and up at least 0.3%. Otherwise select the strongest
one-bar rebound above the last high among stocks down less than 1.5% but
still below their open. Both rules require volume at least 1.2 times the
previous three bars' average. Reported zero volumes, including some opening
bars, can affect this comparison. Ties use symbol list order. The leader
comparison buys the biggest positive mover after 20 minutes or stays in cash.

Enter at the next bar open. Allow one trade per market. Exit on a 1% price
stop (plus costs and gap risk), net take-profit, or the open three hours
after the session starts. For a gap use the worse opening price on stops
and cap favorable fills at the target. If both thresholds are crossed within
a bar with no decisive opening gap, assume the stop first. Exact fills,
fractional units, no taxes, fixed FX and immediate execution are assumptions.
Commissions and slippage are modeled jointly as 0, 2, 5 or 10 basis points
per side. These are scenarios. Actual broker costs require account details.

## Files

* summary.csv gives results by sample, strategy, cost, target and market.
  Each period starts with 50% per market, without rebalancing. Combined
  dates include either market. Hits count trades, days_ge_2pct counts days.
* ledger.csv contains market-level trades, idle days and decimal net returns.
  Exit timestamps identify bars, not exact intrabar times.
* wealth.csv tracks normalized balances. Combined is the average of the
  two market balances. Max drawdown uses end-of-session values.
* excluded.csv lists incomplete market windows. No missing prices are
  interpolated. The excluded market stays in cash on shared dates.

Screening incomplete windows uses hindsight and may bias results. No model
was fit. The chronological check is a diagnostic on a short historical
sample with preselected stocks. It is not prospective validation. Keep the
rules fixed when testing new dates. Live news, real-time broker routing and
all-index constituent histories are outside this experiment.
