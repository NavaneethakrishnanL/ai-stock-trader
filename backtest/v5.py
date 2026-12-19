"""Enumerate possible entries separately from causal stock selection."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backtest.adaptive import SYMBOLS, sessions
from backtest.v4 import exit_trade

GROUPS = {
    "finance": "HDFCBANK ICICIBANK SBIN AXISBANK BAJFINANCE JPM GS",
    "technology": "INFY TCS WIPRO HCLTECH NVDA AMD AAPL CRWD MU MSFT AVGO",
    "energy": "RELIANCE XOM", "utilities": "NTPC POWERGRID",
    "industrial": "LT CAT", "health": "SUNPHARMA UNH",
    "consumer": "ITC MARUTI M&M TITAN TSLA AMZN COST WMT KO",
    "materials": "ASIANPAINT", "communications": "BHARTIARTL GOOGL META NFLX",
}
GROUP = {s: g for g, symbols in GROUPS.items() for s in symbols.split()}
FEATURES = ["minutes", "move", "recent", "range", "volume_ratio", "breadth", "peer_move"]


def features(history, groups):
    """Only pass candles completed before the entry open."""
    o, h, l, c, v = history.transpose(2, 0, 1)
    move = c[-1] / o[0] - 1
    peers = np.array([move[groups == g].mean() for g in groups])
    return pd.DataFrame(dict(minutes=len(history)*5, move=move,
        recent=c[-1]/c[-4]-1, range=h.max(axis=0)/l.min(axis=0)-1,
        volume_ratio=np.minimum(10, v[-1]/np.maximum(v[:-1].mean(axis=0), 1)),
        breadth=(move > 0).mean(), peer_move=peers))


def enumerate_entries(folder):
    records, skipped = [], []
    for market, names in SYMBOLS.items():
        groups = np.array([GROUP[t.split(".")[0]] for t in names])
        for date, times, bars in sessions(folder, market):
            if bars is None:
                skipped.append(dict(market=market, date=date))
                continue
            for i in range(4, 25):
                block = features(bars[:i], groups)
                labels = [exit_trade(bars[:, j], i, .75, .001, .005, False)
                          for j in range(len(names))]
                k, sell, reason = zip(*labels)
                buy = bars[i, :, 0]
                records.append(block.assign(date=date, market=market, symbol=names,
                    group=groups, entry=times[i], exit_bar=times[list(k)], buy=buy,
                    sell=sell, reason=reason, hit=np.array(reason) == "target",
                    net=np.array(sell)*.999/(buy*1.001)-1))
    return pd.concat(records, ignore_index=True), pd.DataFrame(skipped, columns=["market","date"])


def predict(df, split):
    train = df[df.date < split]
    test = df[df.date >= split].copy()
    if test.empty or train.hit.nunique() != 2:
        raise ValueError("Require both outcomes before split and evaluation data after it")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(train[FEATURES], train.hit)
    test["probability"] = model.predict_proba(test[FEATURES])[:, 1]
    test["base_rate"] = train.hit.mean()
    return test


def select(day, mode):
    """Return the first eligible decision, never the best time in hindsight."""
    for _, scan in day.groupby("minutes", sort=True):
        if mode == "leader":
            row = scan.loc[scan.move.idxmax()]
            return row if row.move > 0 else None
        row = scan.loc[scan.probability.idxmax()]
        if mode == "first" or row.probability >= .5:
            return row
    return None


def evaluate(test):
    rows = []
    for (market, date), day in test.groupby(["market", "date"]):
        for mode in ("leader", "first", "threshold"):
            pick = select(day, mode)
            row = dict(mode=mode, date=date, market=market, net=0., reason="cash")
            if pick is not None:
                row.update(pick[["entry","symbol","probability","reason","net","buy","sell"]].to_dict())
            rows.append(row)
    ledger = pd.DataFrame(rows)
    summary = []
    for mode, frame in ledger.groupby("mode"):
        daily = frame.pivot(index="date", columns="market", values="net").sort_index()
        equity = (1+daily.fillna(0)).cumprod()
        equity["Combined"] = equity.mean(axis=1)
        for name, w in equity.items():
            sub = frame
            if name != "Combined":
                sub = frame[frame.market == name]
                w = w[daily[name].notna()]
            summary.append(dict(mode=mode, market=name, sessions=len(w),
                trades=(sub.reason != "cash").sum(), hits=(sub.reason == "target").sum(),
                total_pct=100*(w.iloc[-1]-1), daily_pct=100*(w.iloc[-1]**(1/len(w))-1),
                drawdown_pct=100*(w/w.cummax().clip(lower=1)-1).min()))
    return ledger, pd.DataFrame(summary)


def describe(df, keys):
    result = df.groupby(keys).agg(entries=("hit","size"), hits=("hit","sum"),
                                   hit_rate=("hit","mean"), mean_net=("net","mean"))
    counts = df.groupby(keys+["date"]).hit.any().groupby(level=keys)
    return result.assign(days=counts.size(), days_with_hit=counts.sum()).reset_index()


def walk_forward(df, split):
    """Earlier diagnostic. Refit every five sessions after 20 initial sessions."""
    parts = []
    for _, market in df[df.date < split].groupby("market"):
        dates = sorted(market.date.unique())
        for i in range(20, len(dates), 5):
            block = market[market.date <= dates[min(i+4, len(dates)-1)]]
            parts.append(predict(block, dates[i]))
    return pd.concat(parts) if parts else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", type=pd.Timestamp, default=pd.Timestamp("2026-12-01"))
    args = p.parse_args()
    df, skipped = enumerate_entries(args.input)
    test = pd.concat([predict(g, args.split) for _, g in df.groupby("market")])
    ledger, results = evaluate(test)
    accuracy = test.assign(model_error=(test.probability-test.hit)**2,
                           constant_error=(test.base_rate-test.hit)**2).groupby("market")[
                               ["model_error","constant_error"]].mean().reset_index()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, frame in dict(candidates=df, excluded=skipped, predictions=test,
                            ledger=ledger, performance=results, brier=accuracy).items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    for key in ([], ["minutes"], ["group"], ["symbol"]):
        table = pd.concat([describe(part, ["market"]+key).assign(period=period)
                           for period, part in [("all",df),("early",df[df.date<args.split]),("late",test)]])
        table.to_csv(args.out / f"{key[0] if key else 'opportunities'}.csv", index=False)
    earlier = walk_forward(df, args.split)
    if earlier is not None and earlier.market.nunique() == len(SYMBOLS):
        trades, stats = evaluate(earlier)
        trades.to_csv(args.out / "earlier_ledger.csv", index=False)
        stats.to_csv(args.out / "earlier_performance.csv", index=False)
    print(results.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
