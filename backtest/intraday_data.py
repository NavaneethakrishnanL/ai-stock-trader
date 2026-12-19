"""Snapshot regular five-minute bars for offline research."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from backtest.targets import BASE, EXTRA

MORE = {
    "India": "AXISBANK.NS MARUTI.NS WIPRO.NS HCLTECH.NS TITAN.NS ASIANPAINT.NS NTPC.NS POWERGRID.NS BAJFINANCE.NS M&M.NS".split(),
    "US": "META TSLA NFLX AVGO COST WMT GS CAT KO UNH".split(),
}
SYMBOLS = {k: v + EXTRA[k] + MORE[k] for k, v in BASE.items()}


def download(folder, resume=False):
    import yfinance as yf
    folder.mkdir(parents=True, exist_ok=resume)

    def fetch(t):
        if resume and (folder / f"{t}.csv").is_file():
            return
        df = yf.Ticker(t).history(period="60d", interval="5m", prepost=False,
                                  auto_adjust=True, actions=False)
        if df.empty:
            raise ValueError(f"Missing history for {t}")
        zone = "Asia/Kolkata" if t.endswith(".NS") else "America/New_York"
        df.index = df.index.tz_convert(zone).tz_localize(None)
        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
        df.to_csv(folder / f"{t}.csv", index_label="time")
        print(t, len(df), df.index.min(), df.index.max(), flush=True)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, sum(SYMBOLS.values(), [])))


if __name__ == "__main__":
    download(Path(sys.argv[1]), "--resume" in sys.argv)
