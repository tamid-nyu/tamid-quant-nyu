# Kalshi data

Hourly quotes and contract metadata for the Kalshi "above $K" ladders used in this project, pulled from Kalshi's
public API. A copy of the pulled data; the code still reads from each strategy's own `output/` folders.

| Market | Series | Contracts | Hourly rows | First day | Last day |
|---|---|---|---|---|---|
| BTC | KXBTCD | 20,010 | 277,752 | 2024-07-05 | 2026-12-08 |
| SPX (S&P 500) | KXINXU | 10,411 | 122,870 | 2025-02-18 | 2026-12-08 |
| GOLD | KXGOLDD | 4,253 | 64,467 | 2026-03-24 | 2026-12-08 |
| WTI | KXWTI | 3,406 | 48,850 | 2026-05-18 | 2026-12-08 |
| NATGAS | KXNATGASD | 3,895 | 57,324 | 2026-04-15 | 2026-12-08 |

Rows with expiry on or before 2026-11-11 are unchanged from the original pull. Forward-test days (2026-11-12 to
2027-05-12) are being added as they settle: this copy covers expiries through 2026-12-08, pulled 2026-12-08/09 with a
40-day window and appended (only contracts expiring on or after 2026-11-12 were added). Forward results are scored
once, on or after 2027-05-12; nothing has been evaluated on these days.

## Files (one folder per market)
- `hourly.csv`: one row per contract per hour, `ticker, ts (UTC), bid, ask, close, volume, open_interest`, prices in dollars
- `markets.csv`: one row per contract with strike, expiry and settlement `result` (yes/no). BTC was pulled by an earlier
  script (`btc-kalshi-digital/btc_pm_data_pull.py`), so its columns differ slightly from the other four
  (`kalshi-multi-tail/multi_pull.py`)

- `BTC/spot_hourly_coinbase.csv`: hourly BTC-USD candles from Coinbase (`time, open, high, low, close`, UTC), 2024-03-17 to
  2026-12-09, 23,921 rows; used for the volatility model in the BTC digital backtest. Not Kalshi data

Not included: per-contract JSON caches (duplicates of these CSVs).
