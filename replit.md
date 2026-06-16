# Financial Markets Analysis Dashboard

A Python/Streamlit dashboard for technical analysis of XAUUSD (Gold) and USTEC (Nasdaq 100), with candlestick charts, EMA/RSI/MACD/ATR indicators, key price levels, and PDF weekly report export.

## Run & Operate

- `streamlit run app.py` — run the Streamlit dashboard (port 8000)
- `pnpm --filter @workspace/api-server run dev` — run the API server (port 8080)
- `pnpm run typecheck` — full typecheck across all packages
- `pnpm run build` — typecheck + build all packages
- `pnpm --filter @workspace/api-spec run codegen` — regenerate API hooks and Zod schemas from the OpenAPI spec
- `pnpm --filter @workspace/db run push` — push DB schema changes (dev only)
- Required env: `DATABASE_URL` — Postgres connection string

## Stack

- **Dashboard**: Python 3.11, Streamlit 1.58, Plotly, yfinance, pandas, numpy, reportlab, kaleido
- **API**: Node.js 24, TypeScript 5.9, Express 5
- **DB**: PostgreSQL + Drizzle ORM
- pnpm workspaces, Zod, Orval codegen, esbuild

## Where things live

- `app.py` — Streamlit dashboard (main entry point)
- `.streamlit/config.toml` — Streamlit server config (port 8000)
- `artifacts/api-server/` — Express API server
- `lib/api-spec/openapi.yaml` — OpenAPI source of truth
- `lib/db/src/schema/` — Drizzle ORM schema

## Product

- Select XAUUSD (Gold Futures `GC=F`) or USTEC (Nasdaq 100 Futures `NQ=F`)
- Choose timeframe: 1W / 1M / 3M / 6M / 1Y with appropriate bar intervals
- Candlestick chart with EMA overlays (9, 21, 50, 200) and swing high/low key levels
- MACD, RSI, ATR indicator sub-charts
- Key Levels tab: resistance/support distances from current price
- Raw Data tab: full OHLCV + all indicators, downloadable as CSV
- Weekly Report tab: one-click PDF export with chart image, stats table, levels, and market bias

## Architecture decisions

- Streamlit chosen over React for Python-native data stack (yfinance, pandas, plotly).
- yfinance tickers: `GC=F` (Gold Futures) for XAUUSD, `NQ=F` (Nasdaq 100 Futures) for USTEC.
- PDF built with reportlab + kaleido (plotly → PNG → PDF); kaleido renders charts server-side.
- Data cached 30 min via `@st.cache_data(ttl=1800)` to avoid hammering Yahoo Finance.
- Port 8000 for Streamlit (API server occupies 8080).

## Gotchas

- Never run `streamlit run app.py --server.port 5000` — API server uses 8080, use 8000.
- yfinance intraday data (1h) is only available for the last 60 days; use daily bars for longer ranges.
- `kaleido` must be installed for chart-image PDF export; falls back to a warning if unavailable.

## User preferences

_Populate as you build — explicit user instructions worth remembering across sessions._

## Pointers

- See the `pnpm-workspace` skill for workspace structure, TypeScript setup, and package details
