"""Offline V4 experiments. See V4.md for rules and interpretation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtest.adaptive import SYMBOLS, choose, sessions, summarize


def confirmed(data):
    """Buy only after a high-volume breakout holds for another completed bar."""
    o, h, _, c, v = data.transpose(2, 0, 1)
    for i in range(4, 24):
        prior = i - 1
        change = c[i] / o[0] - 1
        if (change > 0).mean() < .60:
            continue
        resistance = h[:prior].max(axis=0)
        volume = v[prior-3:prior].mean(axis=0)
        valid = ((c[prior] > resistance) & (c[i] > resistance)
                 & (change >= .003) & (volume > 0)
                 & (v[prior] >= 1.2 * volume) & (v[i] > 0))
        if valid.any():
            return i+1, int(np.where(valid, change, -np.inf).argmax()), "confirmed"
    return None


def exit_trade(bars, entry, target, cost, stop, trailing):
    """Adjust the stop only after a completed bar, effective next bar."""
    price = bars[entry, 0]
    limit = price * (1 + target / 100) * (1 + cost) / (1 - cost)
    floor = price * (1 - stop)
    active = False
    for k in range(entry, 36):
        op, high, low = bars[k, :3]
        if op <= floor:
            return k, op, "trail_gap" if active else "gap_stop"
        if op >= limit:
            return k, limit, "target"
        if low <= floor:
            reason = "trail" if active else "stop"
            return k, floor, reason + ("_both" if high >= limit else "")
        if high >= limit:
            return k, limit, "target"
        if trailing and high >= price * 1.006:
            active = True
            floor = max(floor, high * .997)
    return 36, bars[36, 0], "time"


def run(folder):
    rows, skipped = [], []
    for market, symbols in SYMBOLS.items():
        for date, times, data in sessions(folder, market):
            if data is None:
                skipped.append(dict(market=market, date=date))
                continue
            for name, pick in [("adaptive", choose(data)), ("confirmed", confirmed(data))]:
                for stop_bp, trail in [(100, False), (50, False), (40, False),
                                       (50, True), (40, True)]:
                    mode = f"{name}_{stop_bp}_{'trail' if trail else 'fixed'}"
                    for bps in (0, 2, 5, 10):
                        fee = bps / 10000
                        for target in (.75, 1., 1.5):
                            row = dict(date=date, market=market, mode=mode, bps=bps,
                                       target=target, net=0., reason="cash")
                            if pick is not None:
                                i, j, signal = pick
                                bars = data[:, j]
                                k, sell, reason = exit_trade(
                                    bars, i, target, fee, stop_bp / 10000, trail)
                                buy = bars[i, 0]
                                row.update(symbol=symbols[j], signal=signal, entry=times[i],
                                           exit_bar=times[k], buy=buy, sell=sell, reason=reason,
                                           net=sell*(1-fee)/(buy*(1+fee))-1)
                            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(skipped, columns=["market", "date"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", type=pd.Timestamp, default=pd.Timestamp("2026-12-01"))
    args = parser.parse_args()
    ledger, excluded = run(args.input)
    if ledger.empty or not ledger.date.min() < args.split <= ledger.date.max():
        parser.error("Need data on both sides of the split")
    stats, paths = summarize(ledger, args.split)
    args.out.mkdir(parents=True, exist_ok=False)
    for key, frame in dict(summary=stats, wealth=paths, ledger=ledger, excluded=excluded).items():
        frame = frame.replace({"sample": {"holdout": "late"}}) if "sample" in frame else frame
        frame.to_csv(args.out / f"{key}.csv", index=False)
    print(stats.query("sample=='all' and bps==10 and target==1 and market=='Combined'")
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
