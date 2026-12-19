"""Reproducible, broker-free daily momentum portfolio. See backtest/DAILY.md."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import COMMISSION_PCT, SLIPPAGE_PCT, STORAGE_DIR, UNIVERSE
from features.technical import add_momentum_features
from models.rule_based_signal import momentum_signal

INDIA = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS"]


def prices(symbol, start, end, source, destination):
    if source:
        df = pd.read_csv(source / f"{symbol}.csv", index_col="date",
                         parse_dates=["date"], float_precision="round_trip")
    else:
        import yfinance as yf
        df = yf.Ticker(symbol).history(
            start=str((start - pd.Timedelta(days=110)).date()),
            end=str(end.date()), interval="1d", auto_adjust=True, actions=False)
        if df.empty:
            raise ValueError(f"{symbol}: no prices returned")
        df.index = df.index.tz_localize(None).normalize()
        df = df[["Open", "Close"]].rename(columns=str.lower)
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.hasnans:
        raise ValueError(f"{symbol}: invalid dates")
    df = df.loc[df.index < end, ["open", "close"]].astype(float)
    if (not df.index.is_unique or not df.index.is_monotonic_increasing
            or not np.isfinite(df.values).all() or (df <= 0).any().any()):
        raise ValueError(f"{symbol}: bad order, duplicate date or invalid price")
    if (df.index < start).sum() < 50 or not (df.index >= start).any():
        raise ValueError(f"{symbol}: need 50 prior sessions and in-period prices")
    if (df.index[-1] < end - pd.Timedelta(days=7)
            or df.index.to_series().diff().max() > pd.Timedelta(days=10)):
        raise ValueError(f"{symbol}: stale or incomplete history")
    df.to_csv(destination / f"{symbol}.csv", index_label="date")
    return df


def simulate(df, signal, start, cost):
    """One independent unit of initial wealth. Orders use yesterday's decision."""
    if not 0 <= cost < 1:
        raise ValueError("Invalid one-way trading cost")
    bars = df.loc[start:].copy()
    target = signal.shift(1).reindex(bars.index)
    if not target.isin([0, 1]).all():
        raise ValueError("Missing or nonbinary prior signal")
    bars["long"] = target.astype(int)
    bars["order"] = bars.long.diff().fillna(bars.long).astype(int)
    # Existing holders earn the gap even if they sell at this open.
    gap = (bars.open / bars.close.shift()).where(bars.long.shift() == 1, 1.)
    day = (bars.close / bars.open).where(bars.long == 1, 1.)
    # On entry, cash covers the notional plus fees. Exit pays fees on proceeds.
    factor = bars.order.map({1: 1 / (1 + cost), -1: 1 - cost, 0: 1.})
    bars["wealth"] = (gap * factor * day).cumprod()
    bars["buy_hold"] = bars.close / (bars.open.iloc[0] * (1 + cost))
    return bars


def portfolio(parts, cross_market=False):
    if not parts:
        raise ValueError("Empty portfolio")
    if not cross_market and any(not p.index.equals(parts[0].index) for p in parts):
        raise ValueError("Inconsistent session dates within market")
    series = [p[["wealth", "buy_hold"]] for p in parts]
    dates = pd.concat(series, axis=1).index.sort_values()
    # Closed markets retain last mark. Before first open, keep initial cash.
    return sum(s.reindex(dates).ffill().fillna(1.) for s in series) / len(parts)


def report(curve):
    prev = curve.shift().fillna(1.)
    daily = curve / prev - 1
    drawdown = curve.wealth / curve.wealth.cummax().clip(lower=1.) - 1
    ledger = curve.assign(return_pct=100 * daily.wealth,
                          buy_hold_pct=100 * daily.buy_hold,
                          drawdown_pct=100 * drawdown)
    groups = [("all", ledger), *ledger.groupby(ledger.index.year)]
    rows = []
    for period, block in groups:
        r = block.return_pct
        base = prev.loc[block.index[0]]
        growth = block.iloc[-1].wealth / base.wealth
        rows.append(dict(period=period, first=str(block.index[0].date()),
                         last=str(block.index[-1].date()), sessions=len(r),
                         mean_daily_pct=r.mean(),
                         compounded_daily_pct=100 * (growth ** (1 / len(r)) - 1),
                         total_pct=100 * (growth - 1),
                         hold_total_pct=100 * (block.buy_hold.iloc[-1] / base.buy_hold - 1),
                         worst_drawdown_pct=block.drawdown_pct.min(),
                         best_day_pct=r.max(), worst_day_pct=r.min(),
                         positive_days=int((r > 0).sum()),
                         days_ge_4pct=int((r >= 4).sum())))
    return ledger, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2022-04-01")
    parser.add_argument("--end", default="2026-12-19", help="exclusive")
    parser.add_argument("--input", type=Path, help="offline snapshot directory")
    parser.add_argument("--out", type=Path, default=STORAGE_DIR / "daily")
    parser.add_argument("--cost-bps", type=float,
                        default=10000 * (COMMISSION_PCT + SLIPPAGE_PCT))
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    if start >= end or not 0 <= args.cost_bps < 10000:
        parser.error("Require start < end and 0 <= cost-bps < 10000")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "prices"
    snapshot.mkdir()
    markets = {"India": INDIA, "US": UNIVERSE}
    curves, summary = {}, []
    for market, symbols in markets.items():
        parts = []
        for symbol in symbols:
            df = prices(symbol, start, end, args.input, snapshot)
            signal = momentum_signal(add_momentum_features(df))
            bars = simulate(df, signal, start, args.cost_bps / 10000)
            bars.to_csv(out / f"{symbol}.csv", index_label="date")
            parts.append(bars)
        curves[market] = portfolio(parts)
    curves["Combined"] = portfolio(list(curves.values()), cross_market=True)
    for market, curve in curves.items():
        ledger, rows = report(curve)
        ledger.to_csv(out / f"{market}_daily.csv", index_label="date")
        summary.extend(dict(market=market, **row) for row in rows)
    (out / "run.json").write_text(json.dumps(
        dict(markets=markets, start=args.start, end_exclusive=args.end,
             cost_bps=args.cost_bps, source=str(args.input or "yfinance")), indent=2))
    result = pd.DataFrame(summary)
    result.to_csv(out / "summary.csv", index=False)
    print(result[result.period == "all"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
