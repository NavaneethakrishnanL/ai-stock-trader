# AI Stock Trader — Project Scaffold

A momentum/sentiment-driven signal research project, structured so each
piece can be built and tested independently before wiring into a live
(paper) trading loop.

## Philosophy

- **Data quality > model complexity.** Point-in-time correctness first.
- **Backtest rigor > backtest results.** A too-good equity curve on the
  first try almost always means leakage.
- **Risk layer is not optional.** It ships before the "alpha" layer,
  not after.

## Structure

```
ai-stock-trader/
├── config/           # settings, tickers universe, API keys (via .env)
├── data/             # fetch + storage: prices, news, fundamentals
├── features/         # technical indicators, sentiment scoring
├── models/           # baseline (XGBoost) + later experiments
├── backtest/         # vectorbt-based engine + performance metrics
├── risk/             # position sizing, stop-loss / drawdown limits
├── paper/            # local simulated portfolio — no broker needed
├── brokers/          # INDstocks (IndMoney) API client
├── api/
│   ├── main_paper.py # NO broker connection — pure yfinance + local paper portfolio
│   └── main_live.py  # broker-connected — places real orders via INDstocks
├── storage/          # local parquet/sqlite data lake + paper portfolio (gitignored)
├── tests/            # unit tests for each module
└── notebooks/         # exploratory analysis
```

## Two ways to run this

**Paper mode (`api/main_paper.py`)** — no demat account, no API keys,
no broker at all. Uses only free yfinance price data and a local
JSON-backed simulated portfolio (`paper/portfolio.py`). Good for
running the full signal → order → portfolio loop safely, and for
anyone who doesn't have a demat account yet.

```bash
uvicorn api.main_paper:app --reload --port 8000
```

**Live mode (`api/main_live.py`)** — connects to a real INDstocks
(IndMoney) account and can place real orders. Requires a demat
account, an `INDSTOCKS_TOKEN`, and `SECURITY_ID_MAP` filled in. Still
defaults to `DRY_RUN = True` in `config/settings.py` even when
connected — see "Broker integration" below.

```bash
uvicorn api.main_live:app --reload --port 8001
```

Both share the exact same signal logic (`models/rule_based_signal.py`)
and price data (`data/fetch_prices.py`) — the only difference is what
happens when `/order` is called. This lets you validate the whole
pipeline in paper mode first, then switch to live mode with the same
codebase once you're ready and have a demat account set up.

## Broker integration (INDstocks / IndMoney) — only needed for live mode

`brokers/indstocks_client.py` wraps the INDstocks Trading API
(https://api-docs.indstocks.com/). To use it:

1. Open a free demat account at indstocks.com if you don't have one
2. Generate an access token at indstocks.com/app/api-trading
   (expires every 24h — no refresh flow, regenerate manually)
3. Put it in `.env` as `INDSTOCKS_TOKEN`
4. Look up `security_id` for tickers you'll trade via `GET
   /market/instruments`, and fill in `SECURITY_ID_MAP` in
   `config/settings.py`

**Safety**: `api/main_live.py`'s `/order` endpoint is gated by three
independent checks — `DRY_RUN` in `config/settings.py` (defaults
True), an explicit `confirm: true` in the request, and a portfolio
drawdown circuit breaker. All three must clear before a real order
reaches the broker.

## Build order (recommended)

1. `data/fetch_prices.py` — pull OHLCV for your universe, store point-in-time
2. `features/technical.py` — momentum/RSI/relative-strength features
3. `backtest/engine.py` — walk-forward backtest of a simple rule-based signal
4. `data/fetch_news.py` + `features/sentiment.py` — once (1)-(3) work end to end
5. `models/baseline_xgboost.py` — replace rule-based signal with learned one
6. `risk/position_sizing.py` + `risk/stop_loss.py`
7. `api/main_live.py` — wire it all into a FastAPI service

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in API keys
```

This installs everything needed to fetch data and run the API
(paper or live). Backtesting (`backtest/engine.py`,
`models/walk_forward_train.py`) needs one more install:

```bash
pip install -r requirements-backtest.txt
```

This is separate because it pulls in `vectorbt` → `numba` →
`llvmlite`, which needs a compiled toolchain and can fail to build on
some Python/OS combinations (this has bitten Python 3.12 on macOS
specifically). See the comments in `requirements-backtest.txt` for
fixes if it fails — none of it is needed just to run the API.

## Status

Scaffold only — stub functions with clear TODOs and interfaces. Next step
is filling in `data/fetch_prices.py` and running a first backtest.
