# Cross-check daily portfolio returns

Run from the repository root with Python 3.11+ and pandas, numpy and yfinance
from requirements.txt. No broker account or vectorbt needed. Use a new output
directory for each run. An interrupted run can leave partial files.

```sh
python -m backtest.daily --out storage/base
python -m backtest.verify_daily storage/base
python -m backtest.daily --input storage/base/prices --cost-bps 20 --out storage/stress
python -m pytest -q tests/test_daily.py tests/test_features.py
```

For the supplied archive, replace storage/base with the extracted baseline
directory. Use its prices directory as --input to reproduce the original run
without network access. Provider adjustments can change between downloads.
Defaults cover 2022-04-01 through 2026-12-18. Override --start and --end
(exclusive, YYYY-MM-DD). Supply at least 50 prior sessions per ticker as
adjusted date,open,close CSV rows. Omit --input to download from Yahoo Finance.
Check dates against exchange calendars before relying on a new dataset. Shared
missing sessions or missing holidays across all tickers may escape detection.

## What is being tested

This standalone runner uses the repository's fixed daily momentum rule.
At the close, require price above its 50-session average, positive 21-session
return and RSI(14) strictly between 25 and 75. Trade at the next session's
adjusted open. Positions may span multiple nights. No orders are sent.
The original vectorbt engine and broker configuration remain unchanged.

Start with 50% in each market and equal initial capital per stock within it.
Keep each stock's proceeds in its own account, with fractional units, no
leverage, no interest on idle cash and no subsequent rebalancing. The market
weights drift. Combined results assume constant FX. A closed market retains
its prior value. Both market calendars use their local session date.
The passive comparison buys the same stocks at the first open. Both strategies
include entry costs and mark open positions at the final close without selling.
The default cost per side is 5 bps commission plus 5 bps slippage. Taxes,
actual broker schedules, currency conversion and liquidity limits are excluded.

## Audit trail

* run.json records tickers, costs and interval. prices/ contains the input snapshot.
* Each ticker CSV includes adjusted prices, long status after the open, order
  (+1 buy, -1 sell, 0 hold or cash) and wealth per unit invested.
* Market daily CSVs record wealth, buy_hold, their daily percentage changes
  and drawdown from the highest closing wealth including starting capital.
* summary.csv includes all sessions, even zero-return days. The arithmetic
  mean averages daily percentage changes. Compounded daily return equals
  100 × ((ending wealth / starting wealth)^(1 / sessions) − 1). Year rows
  carry positions across year boundaries and retain the historical peak for
  drawdown. A combined session is any date either exchange traded.
* verify_daily independently reconstructs shares and cash from prior signals
  and checks orders, ticker wealth and compounded combined daily returns.
  It shares the signal function and price source with the simulation.

The ten stocks were selected retrospectively. This is a historical diagnostic
with selection bias, not a forecast or a test of broad indices. Freeze the
rules and universe before collecting a fresh forward paper-trading sample.
