# One trade per market per day

Run from the repository root with numpy, pandas and yfinance. Each run needs
a new output directory. This simulation never contacts a broker.

```sh
python -m backtest.targets --out storage/targets
python -m backtest.targets --input storage/targets/bars --cost-bps 2 --out storage/low_cost
python -m pytest -q tests/test_targets.py
```

For an exact replay, point --input at the extracted bars folder. Dates are
1 April 2022 through 18 December 2026 with prior bars for warm-up.
All prices are Yahoo Finance adjusted daily bars. Both baskets are retrospective
and subject to selection bias. The original basket uses five stocks per market.
The expanded basket adds five per market (see EXTRA). Both use the same new
selection and intraday exit rules, unlike the overnight strategy in daily.py.

1. At the prior close, filter by the existing momentum rule and rank by 21-session
   return. Break ties in basket order. Hold cash if no stock qualifies.
2. Start each market with half the capital, keep proceeds separate and allow
   weights to drift. Invest each market's entire balance in its top stock at
   the next open, allowing fractional shares. This concentrates risk.
3. For each independent scenario sell once at a net target of 2%, 3% or 4%.
   Required price = open × (1 + target) × (1 + cost) / (1 − cost), using
   decimal fractions. If the daily high falls short, sell at the close,
   even at a loss. Zero denotes a close-only comparison. No stop-loss.
4. Never re-enter that market on the same date. India and the US operate
   independently. A hit in India does not cancel the US trade. No overnight
   holdings, borrowing, FX changes or taxes. Default cost is 10 basis points
   per side including slippage, an assumption to stress-test.

In summary.csv, hits and miss_mean_pct refer to individual trades. Combined
daily returns use total wealth on dates either exchange trades. Closed markets
retain cash. The combined daily CSV contains normalized market balances and
total wealth starting from 1. Market CSVs include the selected stock, prior
momentum, prices, exit reason, net percentage change and cumulative wealth.

The fill model is optimistic. Daily highs cannot establish queue position,
liquidity or whether an order was active in time. Closing fills at the exact
close may be unavailable. A real implementation would need timestamped
quotes, actual costs, order reconciliation and broker-specific exit deadlines.
A portfolio-wide target would need synchronized prices and FX. Do not sum
separate intraday highs. The same history was used for exploration and
evaluation. Forward paper trading is needed before drawing conclusions.
