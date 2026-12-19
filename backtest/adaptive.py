"""Five-minute research only. Run via python -m backtest.adaptive."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.intraday_data import SYMBOLS

OPEN = {"India": "09:15", "US": "09:30"}
FIELDS = ["open", "high", "low", "close", "volume"]


def sessions(folder, market):
    frames = {}
    for t in SYMBOLS[market]:
        df = pd.read_csv(folder / f"{t}.csv", index_col="time", parse_dates=["time"],
                         float_precision="round_trip")[FIELDS]
        if not df.index.is_unique or not df.index.is_monotonic_increasing or df.index.hasnans:
            raise ValueError(f"Invalid timestamps for {t}")
        frames[t] = df
    panel = pd.concat(frames, axis=1).sort_index()
    for date in panel.index.normalize().unique():
        start = pd.Timestamp(f"{date.date()} {OPEN[market]}")
        grid = pd.date_range(start, periods=37, freq="5min")
        # Only use the first three hours and the following open.
        data = panel.reindex(grid).to_numpy(float).reshape(37, len(frames), 5)
        o, h, l, c, v = data[:-1].transpose(2, 0, 1)
        invalid = (not np.isfinite(data[:-1]).all() or not np.isfinite(data[-1,:,0]).all()
                   or (data[-1,:,0] <= 0).any() or (l <= 0).any() or (v < 0).any()
                   or (h < np.maximum(o, c)).any() or (l > np.minimum(o, c)).any())
        yield date, grid, None if invalid else data


def choose(data, control=False):
    """Observe completed candles only. A signal at i buys at i+1."""
    o, h, _, c, v = data.transpose(2, 0, 1)
    for i in range(3, 24):
        move = c[i] / o[0] - 1
        if control:
            j = int(move.argmax())
            return (i+1, j, "leader") if move[j] > 0 else None
        breadth = (move > 0).mean()
        prior = v[i-3:i].mean(axis=0)
        volume = v[i] / np.maximum(prior, 1)
        liquid = (prior > 0) & (volume >= 1.2)
        if breadth >= .6:
            rule = "breakout"
            ok = (move >= .003) & (c[i] > h[:i].max(axis=0))
            score = move
        elif breadth >= .4:
            rule = "rebound"
            ok = (move < 0) & (move > -.015) & (c[i] > h[i-1])
            score = c[i] / c[i-1] - 1
        else:
            continue
        eligible = ok & liquid
        if eligible.any():
            return i+1, int(np.where(eligible, score, -np.inf).argmax()), rule
    return None


def execute(bars, entry, target, cost, stop=.01):
    """Net target and 1% price stop. Adverse ordering for ambiguous candles."""
    price = bars[entry, 0]
    limit = price * (1 + target/100) * (1 + cost) / (1 - cost)
    floor = price * (1 - stop)
    for k in range(entry, 36):
        op, high, low = bars[k, :3]
        if op <= floor:
            return k, op, "gap_stop"
        if op >= limit:
            return k, limit, "target"
        if low <= floor:
            return k, floor, "stop_both" if high >= limit else "stop"
        if high >= limit:
            return k, limit, "target"
    return 36, bars[36, 0], "time"


def run(folder):
    rows, excluded = [], []
    for market, names in SYMBOLS.items():
        for date, times, data in sessions(folder, market):
            if data is None:
                excluded.append(dict(market=market, date=date))
                continue
            for mode in ["leader", "adaptive"]:
                pick = choose(data, mode == "leader")
                for bps in (0, 2, 5, 10):
                    cost = bps / 10000
                    for target in (2, 3, 4):
                        row = dict(date=date, market=market, mode=mode, bps=bps,
                                   target=target, reason="cash", net=0.)
                        if pick:
                            i, j, signal = pick
                            bars = data[:, j]
                            k, fill, reason = execute(bars, i, target, cost)
                            price = bars[i, 0]
                            row.update(symbol=names[j], signal=signal, entry=times[i],
                                       exit_bar=times[k], buy=price, sell=fill, reason=reason,
                                       net=fill*(1-cost)/(price*(1+cost))-1)
                        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(excluded, columns=["market", "date"])


def summarize(ledger, split):
    summaries, paths = [], []
    for sample, part in [("early", ledger[ledger.date < split]),
                         ("holdout", ledger[ledger.date >= split]), ("all", ledger)]:
        for (mode, bps, target), df in part.groupby(["mode", "bps", "target"]):
            key = dict(sample=sample, mode=mode, bps=bps, target=target)
            daily = df.pivot(index="date", columns="market", values="net").sort_index()
            if set(daily.columns) != set(OPEN):
                raise ValueError("Both markets required in each period")
            wealth = (1 + daily.fillna(0)).cumprod()
            wealth["Combined"] = wealth.mean(axis=1)
            paths.append(wealth.reset_index().assign(**key))
            for name, w in wealth.items():
                sub = df
                if name != "Combined":
                    w = w[daily[name].notna()]
                    sub = df[df.market == name]
                r = w / w.shift(fill_value=1.) - 1
                summaries.append(dict(**key, market=name, sessions=len(w),
                    trades=(sub.reason != "cash").sum(), hits=(sub.reason == "target").sum(),
                    days_ge_2pct=(r >= .02-1e-10).sum(), total_pct=100*(w.iloc[-1]-1),
                    compound_daily_pct=100*(w.iloc[-1]**(1/len(w))-1),
                    max_drawdown_pct=100*(w/w.cummax().clip(lower=1)-1).min()))
    return pd.DataFrame(summaries), pd.concat(paths)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", type=pd.Timestamp, default=pd.Timestamp("2026-12-01"))
    args = p.parse_args()
    ledger, exclusions = run(args.input)
    if not ledger.date.min() < args.split <= ledger.date.max():
        p.error("Choose a split within the data")
    summary, wealth = summarize(ledger, args.split)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, frame in dict(ledger=ledger, excluded=exclusions, summary=summary, wealth=wealth).items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    print(summary.query("sample == 'holdout' and bps == 10").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
