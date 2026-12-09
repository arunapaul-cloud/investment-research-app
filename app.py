"""
Investment Research App
-----------------------
Research tools for individual investments. Current tabs:
  1. Option Wheel Strategy — backtest alternating cash-secured puts and covered calls on one ticker

Run locally with:
    streamlit run app.py

Data source (free, no API key required): Yahoo Finance via the `yfinance` package.
"""

from __future__ import annotations

import math
import datetime as dt

import pandas as pd
import streamlit as st
import yfinance as yf
from curl_cffi import requests as cffi_requests

# --------------------------------------------------------------------------------------
# Page setup
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="Investment Research", layout="wide", page_icon="🔬")


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_yf_session():
    """A browser-impersonating session for yfinance.

    Yahoo Finance aggressively rate-limits requests that look like they come
    from a script (especially from shared-IP hosts like Streamlit Cloud).
    Impersonating a real Chrome TLS fingerprint via curl_cffi avoids most of
    the 'Too Many Requests' errors.
    """
    return cffi_requests.Session(impersonate="chrome")


def period_start(label: str, today: dt.date | None = None) -> tuple[dt.date, float]:
    """(start date, length in years) for a period label like "YTD" or "Last 3 years"."""
    today = today or dt.date.today()
    if label == "YTD":
        start = dt.date(today.year, 1, 1)
        return start, max((today - start).days, 1) / 365.25
    years = 1 if label == "Last 1 year" else int(label.split()[1])
    try:
        start = today.replace(year=today.year - years)
    except ValueError:  # Feb 29
        start = today.replace(year=today.year - years, day=28)
    return start, float(years)


# Styling shared by all tabs (tiles, grids and section titles).
RESEARCH_CSS = """
<style>
.km-section-title{font-size:16px;font-weight:700;margin:18px 0 10px 0;}
.km-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px;margin-bottom:24px;}
.km-tile{border-radius:10px;padding:13px 15px;border:1px solid #99999944;border-left:4px solid #8892b0;background:#ffffff08;}
.km-tile-label{font-size:10.5px;text-transform:uppercase;letter-spacing:.5px;color:#8892b0;font-weight:700;margin-bottom:6px;}
.km-tile-value{font-size:19px;font-weight:800;line-height:1.2;}
.km-tile-detail{font-size:11px;color:#8892b0;margin-top:5px;line-height:1.4;}
</style>
"""

KM_GREEN = "#00c48c"
KM_AMBER = "#f5a623"
KM_RED = "#e05252"
KM_NEUTRAL = "#6c8fff"
KM_NA = "#8892b0"


# --------------------------------------------------------------------------------------
# Option Wheel Strategy tab: backtest selling cash-secured puts and covered calls in turn.
#
#   • Holding cash  → sell a cash-secured put (as many contracts as the cash covers).
#       At expiry: stock closes below the strike → assigned (buy 100 shares/contract at the
#       strike); otherwise keep the premium and sell another put.
#   • Holding shares → sell a covered call (one per 100 shares).
#       At expiry: stock closes above the strike → called away (sell at the strike, back to
#       cash); otherwise keep shares + premium and sell another call.
#
# Historical option prices aren't available from free sources, so every premium is
# ESTIMATED with Black-Scholes using the stock's trailing realized volatility on the day the
# option is sold (times an adjustable multiplier, since implied volatility usually runs a bit
# above realized). Prices are split-adjusted daily closes from Yahoo Finance; dividends are
# credited while shares are held. Options are held to expiry (no early assignment, no rolling).
# --------------------------------------------------------------------------------------
WHEEL_VOL_LOOKBACK = 30          # trading days of returns used for realized volatility
WHEEL_TRADING_DAYS = 252
WHEEL_MAX_YEARS = 10
WHEEL_DTE_CHOICES = list(range(1, 101))   # days to expiry offered for puts/calls: 1–100
WHEEL_CASH_CHOICES = ([5000 * i for i in range(1, 21)]                 # $5K–$100K in $5K steps
                      + [125000, 150000, 175000, 200000, 250000, 300000, 400000,
                         500000, 750000, 1000000])


def wheel_period_options() -> list[str]:
    return ["YTD", "Last 1 year"] + [f"Last {n} years" for n in range(2, WHEEL_MAX_YEARS + 1)]


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(kind: str, spot: float, strike: float, years: float, vol: float, rate: float,
             div_yield: float = 0.0) -> float:
    """Black-Scholes price of a European put or call (per share)."""
    if years <= 0 or vol <= 0:
        intrinsic = max(strike - spot, 0.0) if kind == "put" else max(spot - strike, 0.0)
        return intrinsic
    sqrt_t = math.sqrt(years)
    d1 = (math.log(spot / strike) + (rate - div_yield + 0.5 * vol ** 2) * years) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    if kind == "call":
        return spot * math.exp(-div_yield * years) * _norm_cdf(d1) - strike * math.exp(-rate * years) * _norm_cdf(d2)
    return strike * math.exp(-rate * years) * _norm_cdf(-d2) - spot * math.exp(-div_yield * years) * _norm_cdf(-d1)


def _strike_increment(price: float) -> float:
    """Typical listed strike spacing for U.S. equity options at this price level."""
    if price < 25:
        return 0.5
    if price < 200:
        return 1.0
    return 5.0


def _round_strike(raw: float, spot: float, direction: str) -> float:
    inc = _strike_increment(spot)
    return (math.floor(raw / inc) if direction == "down" else math.ceil(raw / inc)) * inc


@st.cache_data(ttl=3600, show_spinner=False)
def get_wheel_price_history(ticker: str, start: dt.date) -> pd.DataFrame:
    """Daily split-adjusted closes + dividends from (start − ~90 days, for the volatility
    lookback) to today. Columns: close, dividend. Raises with a readable message on failure."""
    t = yf.Ticker(ticker, session=get_yf_session())
    hist = t.history(start=(start - dt.timedelta(days=90)).isoformat(), auto_adjust=False, actions=True)
    if hist is None or hist.empty or "Close" not in hist.columns:
        raise ValueError(f"No price history found for {ticker}")
    df = pd.DataFrame({"close": hist["Close"].astype(float),
                       "dividend": hist["Dividends"].astype(float) if "Dividends" in hist.columns else 0.0})
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.dropna(subset=["close"])


def run_wheel_backtest(prices: pd.DataFrame, start: dt.date, put_days: int, call_days: int,
                       starting_cash: float, put_otm: float, call_otm: float, vol_multiplier: float,
                       rate: float, fee_per_contract: float, calls_above_cost: bool) -> dict:
    """Simulate the wheel over `prices` (from get_wheel_price_history) starting on the first
    trading day on/after `start`. Returns summary numbers, a daily equity curve and a trade log."""
    log_ret = (prices["close"] / prices["close"].shift(1)).apply(lambda x: math.log(x) if x and x > 0 else float("nan"))
    vol_series = log_ret.rolling(WHEEL_VOL_LOOKBACK, min_periods=10).std() * math.sqrt(WHEEL_TRADING_DAYS)

    days = prices.index[prices.index >= pd.Timestamp(start)]
    if len(days) < 2:
        raise ValueError("Not enough trading days in the selected period")
    first_px = float(prices.loc[days[0], "close"])
    first_strike = _round_strike(first_px * (1 - put_otm), first_px, "down")
    if starting_cash < first_strike * 100:
        raise ValueError(
            f"Starting amount is too small for one contract: a cash-secured put covers 100 shares, so at the "
            f"starting price of ${first_px:,.2f} (put strike ${first_strike:,.2f}) you need at least "
            f"${first_strike * 100:,.0f}.")

    cash, shares, cost_basis = float(starting_cash), 0, None
    position = None   # {"kind","strike","contracts","expiry","sold_on","premium","vol"}
    trades, equity = [], []
    stats = {"puts_sold": 0, "calls_sold": 0, "assigned": 0, "called_away": 0,
             "put_premium": 0.0, "call_premium": 0.0, "fees": 0.0, "dividends": 0.0}

    def _vol(day):
        v = vol_series.get(day)
        if v is None or pd.isna(v) or v <= 0:
            v = vol_series.loc[:day].dropna().iloc[-1] if not vol_series.loc[:day].dropna().empty else 0.30
        return float(v) * vol_multiplier

    def _expiry_for(day, n_days):
        target = day + pd.Timedelta(days=n_days)
        later = days[days >= target]
        return later[0] if len(later) else target  # may fall after the data ends (still open at the end)

    def _open(day, spot):
        nonlocal cash, position
        vol = _vol(day)
        if shares > 0:
            raw = spot * (1 + call_otm)
            if calls_above_cost and cost_basis:
                raw = max(raw, cost_basis)
            strike = _round_strike(raw, spot, "up")
            contracts = shares // 100
            kind = "call"
        else:
            strike = _round_strike(spot * (1 - put_otm), spot, "down")
            contracts = int(cash // (strike * 100))
            kind = "put"
            if contracts < 1:
                return
        expiry = _expiry_for(day, call_days if kind == "call" else put_days)
        years = max((expiry - day).days, 1) / 365.0
        prem_per_share = bs_price(kind, spot, strike, years, vol, rate)
        premium = prem_per_share * 100 * contracts
        fee = fee_per_contract * contracts
        cash += premium - fee
        stats["fees"] += fee
        stats[f"{kind}s_sold"] += 1
        stats[f"{kind}_premium"] += premium
        position = {"kind": kind, "strike": strike, "contracts": contracts, "expiry": expiry,
                    "sold_on": day, "premium": premium, "vol": vol}
        trades.append({"date": day.date(), "action": f"Sell {contracts} {kind}{'s' if contracts > 1 else ''}",
                       "stock price": round(spot, 2), "strike": strike, "expiry": expiry.date(),
                       "days": (expiry - day).days, "est. volatility": f"{vol * 100:.0f}%",
                       "premium": round(premium, 2), "cash after": round(cash, 2), "shares after": shares})

    for day in days:
        spot = float(prices.loc[day, "close"])
        div = float(prices.loc[day, "dividend"] or 0.0)
        if div and shares:
            cash += div * shares
            stats["dividends"] += div * shares

        # Settle an option that expires today.
        if position is not None and day >= position["expiry"]:
            p = position
            n_sh = p["contracts"] * 100
            if p["kind"] == "put" and spot < p["strike"]:
                cash -= p["strike"] * n_sh
                shares += n_sh
                cost_basis = p["strike"]
                stats["assigned"] += 1
                result = f"Put assigned: bought {n_sh} shares at ${p['strike']:,.2f}"
            elif p["kind"] == "call" and spot > p["strike"]:
                cash += p["strike"] * n_sh
                shares -= n_sh
                cost_basis = None if shares == 0 else cost_basis
                stats["called_away"] += 1
                result = f"Called away: sold {n_sh} shares at ${p['strike']:,.2f}"
            else:
                result = f"{p['kind'].capitalize()} expired worthless (kept premium)"
            trades.append({"date": day.date(), "action": result, "stock price": round(spot, 2),
                           "strike": p["strike"], "expiry": p["expiry"].date(), "days": None,
                           "est. volatility": None, "premium": None, "cash after": round(cash, 2),
                           "shares after": shares})
            position = None

        if position is None:
            _open(day, spot)

        # Mark to market: cash + shares − cost to buy back the open option today.
        liability = 0.0
        if position is not None:
            yrs = max((position["expiry"] - day).days, 0) / 365.0
            liability = bs_price(position["kind"], spot, position["strike"], yrs, _vol(day), rate) \
                * 100 * position["contracts"]
        equity.append((day, cash + shares * spot - liability))

    curve = pd.Series(dict(equity), name="Wheel strategy")
    final_value = float(curve.iloc[-1])
    years = max((days[-1] - days[0]).days, 1) / 365.25

    # Buy & hold comparison: same starting cash, whole shares bought on day 1, dividends kept as cash.
    bh_shares = int(starting_cash // first_px)
    bh_cash = starting_cash - bh_shares * first_px
    divs = prices.loc[days, "dividend"].fillna(0.0)
    bh_curve = bh_cash + (divs * bh_shares).cumsum() + prices.loc[days, "close"] * bh_shares
    bh_curve.name = "Buy & hold"

    def _ann(final):
        if years < 1 or final <= 0:
            return None
        return (final / starting_cash) ** (1 / years) - 1

    def _max_dd(series):
        peak = series.cummax()
        return float(((series - peak) / peak).min())

    open_note = None
    if position is not None:
        open_note = (f"An open {position['kind']} (strike ${position['strike']:,.2f}, expiring "
                     f"{position['expiry'].date()}) is valued at today's estimated buy-back cost.")

    return {
        "start": days[0].date(), "end": days[-1].date(), "years": years,
        "starting_cash": starting_cash, "final_value": final_value,
        "total_return": final_value / starting_cash - 1, "annualized": _ann(final_value),
        "max_drawdown": _max_dd(curve),
        "bh_final": float(bh_curve.iloc[-1]), "bh_total_return": float(bh_curve.iloc[-1]) / starting_cash - 1,
        "bh_annualized": _ann(float(bh_curve.iloc[-1])), "bh_max_drawdown": _max_dd(bh_curve),
        "end_shares": shares, "end_cash": cash, "open_note": open_note,
        "stats": stats, "curve": pd.concat([curve, bh_curve], axis=1),
        "trades": pd.DataFrame(trades).astype({"days": "Int64"}) if trades else pd.DataFrame(),
    }


def _wheel_stat_tile(label: str, value: str, detail: str = "", color: str = KM_NEUTRAL) -> str:
    return (f'<div class="km-tile" style="border-left-color:{color}">'
            f'<div class="km-tile-label">{label}</div>'
            f'<div class="km-tile-value" style="color:{color}">{value}</div>'
            f'<div class="km-tile-detail">{detail}</div></div>')


def render_wheel_tab():
    st.markdown(RESEARCH_CSS, unsafe_allow_html=True)
    st.markdown('<div class="km-section-title">🛞 Option Wheel Strategy Analysis</div>', unsafe_allow_html=True)
    st.caption("Backtest the wheel: sell cash-secured puts until assigned, then sell covered calls until the "
               "shares are called away, and repeat. Option premiums are estimated (see note below).")

    c1, c2, c3 = st.columns(3)
    with c1:
        ticker = st.text_input("Ticker", value="AAPL", key="wh_ticker").strip().upper()
        period_label = st.selectbox("Time period", wheel_period_options(), index=1, key="wh_period")
    with c2:
        put_days = st.selectbox("Put period (days to expiry)", WHEEL_DTE_CHOICES,
                                index=WHEEL_DTE_CHOICES.index(30), format_func=lambda d: f"{d} days",
                                key="wh_put_days")
        call_days = st.selectbox("Call period (days to expiry)", WHEEL_DTE_CHOICES,
                                 index=WHEEL_DTE_CHOICES.index(30), format_func=lambda d: f"{d} days",
                                 key="wh_call_days")
    with c3:
        starting_cash = st.selectbox("Starting amount ($)", WHEEL_CASH_CHOICES,
                                     index=WHEEL_CASH_CHOICES.index(25000), format_func=lambda x: f"${x:,}",
                                     key="wh_cash", help="Must cover 100 shares at the put strike.")

    strike_choices = list(range(0, 21))  # 0%–20% out of the money
    k1, k2, _ = st.columns(3)
    with k1:
        put_otm = st.selectbox("Put strike distance (% below stock price)", strike_choices, index=5,
                               format_func=lambda x: f"{x}%", key="wh_put_otm") / 100
    with k2:
        call_otm = st.selectbox("Call strike distance (% above stock price)", strike_choices, index=5,
                                format_func=lambda x: f"{x}%", key="wh_call_otm") / 100

    with st.expander("Pricing assumptions"):
        a2, a3 = st.columns(2)
        with a2:
            vol_mult = st.slider("Volatility multiplier", 0.8, 1.5, 1.1, step=0.05, key="wh_volmult",
                                 help="Premiums use the stock's trailing 30-day realized volatility × this. "
                                      "Implied volatility usually runs a little above realized, so 1.1 is a "
                                      "moderate default.")
            rate = st.slider("Risk-free rate (%)", 0.0, 6.0, 4.0, step=0.25, key="wh_rate") / 100
        with a3:
            fee = st.number_input("Fee per contract ($)", min_value=0.0, value=0.65, step=0.05, key="wh_fee")
            calls_above_cost = st.checkbox("Never sell calls below my cost basis", value=True, key="wh_cost",
                                           help="Common wheel rule: the call strike is at least the price "
                                                "you were assigned at, so being called away never locks in a loss.")

    if st.button("▶️ Run wheel backtest", type="primary", key="wh_run"):
        if not ticker:
            st.warning("Enter a ticker.")
        else:
            start, _ = period_start(period_label)
            with st.spinner(f"Backtesting the wheel on {ticker}…"):
                try:
                    prices = get_wheel_price_history(ticker, start)
                    res = run_wheel_backtest(prices, start, int(put_days), int(call_days), float(starting_cash),
                                             put_otm, call_otm, vol_mult, rate, fee, calls_above_cost)
                    res.update({"ticker": ticker, "period": period_label, "put_days": int(put_days),
                                "call_days": int(call_days)})
                    st.session_state["wh_result"] = res
                except Exception as e:
                    st.session_state.pop("wh_result", None)
                    st.error(f"Backtest failed: {e}")

    res = st.session_state.get("wh_result")
    if not res:
        st.info("Enter a ticker, choose put/call periods and a time period, then click **Run wheel backtest**.")
        return

    st.markdown(
        f"**{res['ticker']}** · {res['period']} ({res['start']} → {res['end']}) · puts {res['put_days']} days, "
        f"calls {res['call_days']} days · starting with ${res['starting_cash']:,.0f}")

    def _pct(x):
        return "N/A" if x is None else f"{x * 100:+.1f}%"

    def _clr(x):
        return KM_NA if x is None else (KM_GREEN if x >= 0 else KM_RED)

    s = res["stats"]
    beat = res["total_return"] - res["bh_total_return"]
    tiles = [
        _wheel_stat_tile("Wheel: ending value", f"${res['final_value']:,.0f}",
                         f"Total return {_pct(res['total_return'])}", _clr(res["total_return"])),
        _wheel_stat_tile("Wheel: annualized", _pct(res["annualized"]),
                         "Shown for periods of 1 year or more", _clr(res["annualized"])),
        _wheel_stat_tile("Buy & hold: ending value", f"${res['bh_final']:,.0f}",
                         f"Total return {_pct(res['bh_total_return'])} · annualized {_pct(res['bh_annualized'])}",
                         _clr(res["bh_total_return"])),
        _wheel_stat_tile("Wheel vs buy & hold", _pct(beat),
                         "Difference in total return", _clr(beat)),
        _wheel_stat_tile("Premium collected", f"${s['put_premium'] + s['call_premium']:,.0f}",
                         f"Puts ${s['put_premium']:,.0f} · calls ${s['call_premium']:,.0f} · fees ${s['fees']:,.0f}"),
        _wheel_stat_tile("Trades", f"{s['puts_sold']} puts · {s['calls_sold']} calls",
                         f"Assigned {s['assigned']}× · called away {s['called_away']}×"),
        _wheel_stat_tile("Dividends received", f"${s['dividends']:,.0f}", "While holding shares"),
        _wheel_stat_tile("Worst drop (max drawdown)", f"{res['max_drawdown'] * 100:.1f}%",
                         f"Buy & hold: {res['bh_max_drawdown'] * 100:.1f}%", KM_AMBER),
    ]
    st.markdown(f'<div class="km-grid">{"".join(tiles)}</div>', unsafe_allow_html=True)

    holding = (f"{res['end_shares']} shares + ${res['end_cash']:,.0f} cash" if res["end_shares"]
               else f"${res['end_cash']:,.0f} cash")
    st.caption(f"Holding at the end: {holding}." + (f" {res['open_note']}" if res["open_note"] else ""))

    st.markdown('<div class="km-section-title">📈 Portfolio value over time</div>', unsafe_allow_html=True)
    st.line_chart(res["curve"])

    st.markdown('<div class="km-section-title">🧾 Trade log</div>', unsafe_allow_html=True)
    st.dataframe(res["trades"], use_container_width=True, hide_index=True, height=320)
    st.download_button("⬇️ Download trade log (CSV)", data=res["trades"].to_csv(index=False),
                       file_name=f"wheel_{res['ticker']}_{res['period'].replace(' ', '_')}.csv",
                       mime="text/csv", key="wh_csv")

    st.caption(
        "⚠️ Premiums are estimates, not historical option quotes (free data sources don't have those). Each "
        f"option is priced with Black-Scholes using the stock's trailing {WHEEL_VOL_LOOKBACK}-day realized "
        "volatility × the multiplier above, the risk-free rate above, and a strike rounded to typical listed "
        "spacing. Real premiums can differ a lot, especially around earnings or market stress. Options are held "
        "to expiry and settled on that day's close (no early assignment, rolling or bid/ask spread); cash "
        "securing puts earns no interest; dividends are credited while shares are held. Buy & hold buys whole "
        "shares on day one and keeps dividends as cash."
    )


# --------------------------------------------------------------------------------------
# Main UI
# --------------------------------------------------------------------------------------
def main():
    header_col1, header_col2 = st.columns([3, 1])
    with header_col1:
        st.title("🔬 Investment Research")
        st.caption("Strategy backtests and research tools.")
    with header_col2:
        st.markdown(
            "<div style='text-align:right;padding-top:18px'>"
            "<div style='font-weight:700;color:#00c48c'>Prepared by the Pauls</div>"
            f"<div style='font-size:12px;color:#8892b0'>{dt.datetime.now().strftime('%Y-%m-%d')}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

    # Add new research tools as extra tabs here.
    (tab_wheel,) = st.tabs(["🛞 Option Wheel Strategy"])

    with tab_wheel:
        render_wheel_tab()

    st.divider()
    st.caption(
        "For informational purposes only. This app is not investment advice and should not be relied upon "
        "for making investment decisions. Price and dividend data come from Yahoo Finance and may be delayed, "
        "incomplete, or inaccurate; option premiums are model estimates, not historical quotes."
    )


if __name__ == "__main__":
    main()
