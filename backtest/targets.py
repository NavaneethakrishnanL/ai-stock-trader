"""Compare one round trip per market per session with net take-profit exits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.daily import INDIA, UNIVERSE, add_momentum_features, momentum_signal

BASE = {"India": INDIA, "US": UNIVERSE}
EXTRA = {"India": "SBIN.NS ITC.NS LT.NS BHARTIARTL.NS SUNPHARMA.NS".split(),
         "US": "MSFT GOOGL AMZN JPM XOM".split()}
START, END = "2022-04-01", "2026-12-19"


def load(symbol, source, out):
    if source:
        df = pd.read_csv(source / f"{symbol}.csv", index_col="date",
                         parse_dates=["date"], float_precision="round_trip")
    else:
        import yfinance as yf
        df = yf.Ticker(symbol).history(start="2021-12-12", end=END,
                                        interval="1d", auto_adjust=True, actions=False)
        if df.empty:
            raise ValueError(f"No data for {symbol}")
        df.index = df.index.tz_localize(None).normalize()
        df = df.rename(columns=str.lower)
    df = df.loc[df.index < END, ["open", "high", "close"]].astype(float)
    if (not df.index.is_unique or not df.index.is_monotonic_increasing
            or df.index.hasnans or (df.index < START).sum() < 50
            or df.index[-1] < pd.Timestamp("2026-12-18")
            or df.index.to_series().diff().max() > pd.Timedelta(days=10)
            or not np.isfinite(df.values).all() or (df <= 0).any().any()
            or (df.high < df[["open", "close"]].max(axis=1)).any()):
        raise ValueError(f"Invalid or incomplete bars for {symbol}")
    df.to_csv(out / f"{symbol}.csv", index_label="date")
    return df


def select(frames, start=START):
    """Rank eligible stocks using only information from the previous session."""
    scores = {}
    dates = next(iter(frames.values())).index
    for ticker, bars in frames.items():
        if not bars.index.equals(dates):
            raise ValueError("Mismatched calendars within market")
        f = add_momentum_features(bars)
        scores[ticker] = f.ret_21d.where(momentum_signal(f).eq(1)).shift()
    ranks = pd.DataFrame(scores).loc[start:]
    winner = ranks.fillna(-np.inf).idxmax(axis=1).where(ranks.notna().any(axis=1))
    result = pd.DataFrame({"ticker": winner, "prior_momentum": ranks.max(axis=1)})
    for col in ["open", "high", "close"]:
        result[col] = pd.concat([df[col].reindex(result.index).where(winner.eq(t))
                                 for t, df in frames.items()], axis=1).max(axis=1)
    return result


def trade(picks, target, cost):
    """Target in percent after proportional costs. Zero means close-only control."""
    if not 0 <= cost < 1 or not 0 <= target < np.inf:
        raise ValueError("Invalid cost or target")
    d = picks.copy()
    active = d.ticker.notna()
    d["limit"] = d.open * (1 + target / 100) * (1 + cost) / (1 - cost) if target else np.nan
    hit = active & d.high.ge(d.limit)
    d["reason"] = np.select([hit, active], ["target", "close"], default="cash")
    d["exit_price"] = d.close.where(~hit, d.limit)
    net = d.exit_price * (1 - cost) / (d.open * (1 + cost)) - 1
    d["return_pct"] = (100 * net).where(active, 0.)
    d["wealth"] = (1 + d.return_pct / 100).cumprod()
    return d


def combine(markets):
    # Fixed starting capital per market. Do not transfer funds between sessions.
    marks = pd.concat([d.wealth.rename(m) for m, d in markets.items()], axis=1)
    marks = marks.sort_index().ffill().fillna(1.)
    wealth = marks.mean(axis=1)
    return marks.assign(wealth=wealth, return_pct=100 * (wealth / wealth.shift(fill_value=1.) - 1))


def stats(d, books):
    trades = pd.concat(books)
    trades = trades[trades.reason != "cash"]
    hit = trades.reason.eq("target")
    dd = d.wealth / d.wealth.cummax().clip(lower=1.) - 1
    return dict(sessions=len(d), trades=len(trades), hits=hit.sum(),
                hit_pct=100 * hit.mean(), miss_mean_pct=trades.loc[~hit, "return_pct"].mean(),
                mean_daily_pct=d.return_pct.mean(),
                compounded_daily_pct=100 * (d.wealth.iloc[-1] ** (1 / len(d)) - 1),
                total_pct=100 * (d.wealth.iloc[-1] - 1), drawdown_pct=100 * dd.min(),
                worst_day_pct=d.return_pct.min(), days_ge_2pct=(d.return_pct >= 2-1e-10).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cost-bps", type=float, default=10.)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "bars").mkdir()
    full = {m: {s: load(s, args.input, out / "bars") for s in base + EXTRA[m]}
            for m, base in BASE.items()}
    rows = []
    for name in ["original", "expanded"]:
        picks = {m: select({s: df for s, df in frames.items()
                            if name == "expanded" or s in BASE[m]}) for m, frames in full.items()}
        for target in [0, 2, 3, 4]:
            books = {m: trade(df, target, args.cost_bps / 10000) for m, df in picks.items()}
            for m, df in {**books, "Combined": combine(books)}.items():
                df.to_csv(out / f"{name}_{target}_{m}.csv", index_label="date")
                parts = list(books.values()) if m == "Combined" else [df]
                rows.append(dict(universe=name, market=m, net_target_pct=target,
                                 cost_bps=args.cost_bps, **stats(df, parts)))
    result = pd.DataFrame(rows)
    result.to_csv(out / "summary.csv", index=False)
    print(result[result.market == "Combined"].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
