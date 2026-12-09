# Investment Research

A Streamlit app for investment research tools. It was split out of the Stock Dashboards app so each app stays focused. Current tools:

## Sector Screener

Pick a market sector from a drop-down (Basic Materials, Communication Services, Consumer Cyclical, Consumer Defensive, Energy, Financial Services, Healthcare, Industrials, Real Estate, Technology, Utilities, or **All**) and a time period (**YTD**, **Last 1 year**, or **Last 2–4 years** — capped at 4 to match the ~4 years of annual statements Yahoo provides), then click **Run analysis**. The app takes the sector's largest companies by market weight (from Yahoo Finance's sector pages; 10–50 per sector, set with a slider), scores each one against the same 18 Key Metrics rules as the Stock Dashboards app's Key Metrics tab, and lists the **top 10**.

- **Ranking:** rules-passed rate (green ÷ green + red, so informational and N/A metrics don't count), then number of rules passed, then total return over the chosen period (dividend-adjusted). A company needs at least 8 pass/fail rules with data to be ranked.
- **Time period:** sets the return column (and annualized return for multi-year periods) and breaks ties. The fundamentals rules always use Yahoo's latest annual filings, since Yahoo only provides about 4 years of annual statements.
- Companies that listed partway through the period show their return since their first trading day; tick **Only include companies with price history covering the whole period** to exclude them.
- Each top-10 company has an expandable full scorecard, a list explains why any company wasn't ranked, and **Download all screened results (CSV)** exports every scored company with all 18 metric values.
- The first run of **All** screens up to 550 companies and can take several minutes; results are cached for 6 hours, so later runs are much faster. If Yahoo's sector pages can't be reached, a built-in list of large caps per sector is used and the app says so.
- Banks, insurers and REITs report differently (e.g. no gross margin), so they tend to score lower on these rules.

**The rules are a copy.** The 18 Key Metrics rules (and DCF settings) in this app's `app.py` are copied from Stock Dashboards. If you change a rule or threshold in one app, make the same change in the other so they score companies the same way.

## Option Wheel Strategy

Backtest the "wheel" on one ticker: sell cash-secured puts until you're assigned shares, then sell covered calls until the shares are called away, and repeat. You enter:

- the **ticker**, the **put period** and **call period** (drop-downs: 1 to 100 days to expiry; default 30), a **time period** (YTD, Last 1 year, … up to Last 10 years), and a **starting amount** (drop-down: $5,000–$100,000 in $5,000 steps, then up to $1,000,000; default $25,000 — it must cover 100 shares at the put strike);
- the **put strike distance** (% below the stock price) and **call strike distance** (% above), each a drop-down from 0% to 20% (default 5%);
- optionally, under **Pricing assumptions**: a volatility multiplier (default 1.1), the risk-free rate (default 4%), a fee per contract (default $0.65), and whether calls may be sold below your cost basis (default: no).

The results show the ending value, total and annualized return, the same numbers for simply buying and holding the stock, premium collected, how many puts/calls were sold, assigned or called away, dividends, worst drawdown, a portfolio-value chart against buy & hold, and a downloadable trade log.

**Premiums are estimates.** Free data sources don't have historical option prices, so each option is priced with the Black-Scholes model from the stock's trailing 30-day realized volatility (× the multiplier) on the day it's sold, with strikes rounded to typical listed spacing. Options are held to expiry and settled on that day's close (no early assignment, rolling or bid/ask spread), cash securing puts earns no interest, and dividends are credited while shares are held. Treat the result as a rough guide, not what real fills would have been.

## Setup

1. Install Python 3.9+ if you don't already have it.
2. In a terminal, navigate to this folder and install dependencies:

   ```
   pip install -r requirements.txt
   ```

## Run

```
streamlit run app.py
```

This opens the app in your browser at `http://localhost:8501`. If Stock Dashboards is already running on that port, Streamlit picks the next free one (e.g. `8502`).

## Adding more research tools

Each tool is a tab. Write a `render_<name>_tab()` function in `app.py` and add it to the `st.tabs([...])` list in `main()`. The shared helpers at the top (`get_yf_session()` for Yahoo Finance, `period_start()` for "YTD" / "Last N years" labels, and the `KEY_METRICS_CSS` tile styles) are there to reuse.

## Sharing with others

Free to share via [Streamlit Community Cloud](https://streamlit.io/cloud): push this folder to its own GitHub repository, sign in at share.streamlit.io, point it at `app.py`, and deploy.

## Notes on data sources

- **Yahoo Finance** data via `yfinance` is free but unofficial/rate-limited; if a ticker fails to load, wait a moment and retry.
- Option premiums are model estimates (Black-Scholes), not historical option quotes.
