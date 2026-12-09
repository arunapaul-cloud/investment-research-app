"""
Investment Research App
-----------------------
Research tools for individual investments. Current tabs:
  1. Sector Screener — top 10 companies in a sector (or all) by Key Metrics rules passed
  2. Option Wheel Strategy — backtest alternating cash-secured puts and covered calls on one ticker

Run locally with:
    streamlit run app.py

Data source (free, no API key required): Yahoo Finance via the `yfinance` package.
"""

from __future__ import annotations

import math
import time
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


# --------------------------------------------------------------------------------------
# NOTE: the Key Metrics rules below are a COPY of the ones in the Stock Dashboards app
# (stock-dashboards/app.py). If you change a rule, threshold or the DCF settings, make the
# same change there so both apps score companies the same way.
# --------------------------------------------------------------------------------------
# Key Metrics tab: a fundamentals dashboard scored against rules supplied by the user.
# 13 of the 18 metrics get a binary green (rule met) / red (rule not met) verdict; one
# (Divergence from 52-Wk High) uses a green/amber/red band instead of a single threshold;
# four (Tax Margin, EPS, P/E Ratio, Fair Value) are shown as informational numbers in blue,
# with no pass/fail rule.
# --------------------------------------------------------------------------------------
KEY_METRICS_CSS = """
<style>
.km-section-title{font-size:16px;font-weight:700;margin:18px 0 10px 0;}
.km-header{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;
  padding:14px 20px;border-radius:10px;background:#6c8fff12;border:1px solid #6c8fff33;margin-bottom:16px;}
.km-header-name{font-size:18px;font-weight:800;}
.km-header-sub{font-size:12px;color:#8892b0;margin-top:2px;}
.km-score{font-size:13px;font-weight:700;padding:6px 14px;border-radius:20px;white-space:nowrap;}
.km-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px;margin-bottom:24px;}
.km-tile{border-radius:10px;padding:13px 15px;border:1px solid #99999944;border-left:4px solid #8892b0;background:#ffffff08;}
.km-tile-label{font-size:10.5px;text-transform:uppercase;letter-spacing:.5px;color:#8892b0;font-weight:700;margin-bottom:6px;}
.km-tile-value{font-size:19px;font-weight:800;line-height:1.2;}
.km-tile-detail{font-size:11px;color:#8892b0;margin-top:5px;line-height:1.4;}
.km-tile-status{display:inline-block;font-size:10px;font-weight:800;letter-spacing:.4px;margin-top:8px;
  padding:2px 8px;border-radius:10px;}
.km-scoreboard{width:100%;border-collapse:collapse;font-size:13px;margin-bottom:22px;}
.km-scoreboard th{font-size:11px;text-transform:uppercase;text-align:left;padding:8px 10px;
  border-bottom:1px solid #99999966;color:#8892b0;}
.km-scoreboard td{padding:8px 10px;border-bottom:1px solid #99999933;vertical-align:middle;}
.km-dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:3px;}
</style>
"""

KM_GREEN = "#00c48c"
KM_AMBER = "#f5a623"
KM_RED = "#e05252"
KM_NEUTRAL = "#6c8fff"
KM_NA = "#8892b0"
KM_STATUS_COLORS = {"green": KM_GREEN, "amber": KM_AMBER, "red": KM_RED, "neutral": KM_NEUTRAL, "na": KM_NA}
KM_STATUS_LABELS = {"green": "PASS", "amber": "WATCH", "red": "FAIL", "neutral": "INFO", "na": "N/A"}

# Divergence from 52-Wk High bands — not a single fixed rule like the other metrics, but a
# green/amber/red scale drawn from common industry reference points: CANSLIM/O'Neil-style
# growth screens favor stocks within ~15% of their 52-week high, while 10-20% and 20%+
# declines from a peak are the commonly used "correction" and "bear market" thresholds.
DIVERGENCE_52WK_GREEN_FLOOR = -15.0   # within 15% of the high
DIVERGENCE_52WK_AMBER_FLOOR = -20.0   # 15-20% off = correction territory

# Fair Value (DCF) assumptions — a simple two-stage discounted cash flow model:
#   stage 1: the latest annual free cash flow grows for DCF_YEARS years at the analysts'
#            long-term growth estimate (clamped to DCF_GROWTH_MIN..DCF_GROWTH_MAX so a hyped
#            or collapsing estimate can't dominate the result);
#   stage 2: after that, cash flow grows forever at DCF_TERMINAL_GROWTH.
# Every year's cash flow is discounted back to today at DCF_DISCOUNT_RATE (the annual return
# an investor requires — 10% is a common equity hurdle rate). Cash is added, debt subtracted,
# and the result is divided by shares outstanding. Informational only: small changes to
# these assumptions move the answer a lot, so the tile always shows the inputs it used.
DCF_DISCOUNT_RATE = 0.10
DCF_TERMINAL_GROWTH = 0.025
DCF_YEARS = 5
DCF_GROWTH_MIN = -0.05
DCF_GROWTH_MAX = 0.15
DCF_DEFAULT_GROWTH = 0.05   # used only when neither an analyst estimate nor FCF history exists
DCF_CAPTION = (
    f"Fair Value (DCF) is an estimate, not a price target: it grows the latest annual free cash flow "
    f"at the analysts' long-term growth estimate (or recent free-cash-flow growth if there is none; capped "
    f"between {DCF_GROWTH_MIN * 100:.0f}% and {DCF_GROWTH_MAX * 100:.0f}%) for {DCF_YEARS} years, then at "
    f"{DCF_TERMINAL_GROWTH * 100:.1f}% a year after that, discounts it back to today at "
    f"{DCF_DISCOUNT_RATE * 100:.0f}% a year, adds cash, subtracts debt, and divides by shares outstanding. "
    f"Small changes to these assumptions move the result a lot, and fast-growing companies often trade well "
    f"above a conservative DCF value. Shown as N/A when free cash flow is negative."
)


def _analyst_long_term_growth(t) -> tuple[float | None, str | None]:
    """Analysts' long-term (~5-year) annual EPS growth estimate from Yahoo, falling back to
    next-year growth. Returns (growth as a decimal, description) or (None, None). Yahoo's
    row labels have changed across yfinance versions, so several are tried."""
    try:
        ge = t.growth_estimates
    except Exception:
        return None, None
    if ge is None or getattr(ge, "empty", True):
        return None, None
    col = "stockTrend" if "stockTrend" in ge.columns else ge.columns[0]
    for label, desc in (("LTG", "analyst 5-yr estimate"), ("+5y", "analyst 5-yr estimate"),
                        ("+1y", "analyst next-year estimate")):
        if label in ge.index:
            try:
                val = ge.loc[label, col]
                if val is not None and not pd.isna(val):
                    return float(val), desc
            except Exception:
                continue
    return None, None


def compute_dcf_fair_value(data: dict) -> dict:
    """Two-stage DCF fair value per share from the fields get_key_metrics_data collects.
    Returns {"fair_value", "growth", "growth_source", "fcf", "error"}; fair_value is None
    (with an explanatory error) whenever the model can't give a meaningful number."""
    out = {"fair_value": None, "growth": None, "growth_source": None, "fcf": None, "error": None}
    fcf = data.get("free_cash_flow")
    shares = data.get("shares_outstanding")
    out["fcf"] = fcf
    if fcf is None:
        out["error"] = "Free cash flow unavailable"
        return out
    if fcf <= 0:
        out["error"] = f"Negative free cash flow ({_fmt_money(fcf)}) — DCF not meaningful"
        return out
    if not shares:
        out["error"] = "Shares outstanding unavailable"
        return out

    growth, source = data.get("analyst_growth"), data.get("analyst_growth_source")
    if growth is None:
        prior = data.get("free_cash_flow_prior")
        years = data.get("free_cash_flow_prior_years") or 0
        if prior and prior > 0 and years:
            growth, source = (fcf / prior) ** (1 / years) - 1, f"{years}-yr historical FCF growth"
        else:
            growth, source = DCF_DEFAULT_GROWTH, "default; no estimate available"
    clamped = min(max(growth, DCF_GROWTH_MIN), DCF_GROWTH_MAX)
    if clamped != growth:
        source += f", capped from {growth * 100:.1f}%"
    growth = clamped

    r, tg = DCF_DISCOUNT_RATE, DCF_TERMINAL_GROWTH
    pv, cf = 0.0, fcf
    for year in range(1, DCF_YEARS + 1):
        cf *= 1 + growth
        pv += cf / (1 + r) ** year
    terminal = cf * (1 + tg) / (r - tg)
    pv += terminal / (1 + r) ** DCF_YEARS

    cash = data.get("total_cash_info") if data.get("total_cash_info") is not None else data.get("bs_cash")
    debt = data.get("total_debt_info") if data.get("total_debt_info") is not None else data.get("bs_debt")
    equity_value = pv + (cash or 0) - (debt or 0)

    out["growth"], out["growth_source"] = growth, source
    if equity_value <= 0:
        out["error"] = "Debt exceeds estimated value of future cash flows"
        return out
    out["fair_value"] = equity_value / shares
    return out


def _row_first_match(df, *labels):
    """First matching row (by label) from a yfinance financial-statement DataFrame, trying
    each label in order since Yahoo's line-item names vary by ticker/statement version."""
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            return df.loc[label]
    return None


def _series_val(series, idx: int = 0):
    """Value at position idx (0 = most recent period) from a financial-statement row, or
    None if missing/out of range/NaN."""
    if series is None:
        return None
    try:
        if len(series) <= idx:
            return None
        val = series.iloc[idx]
        return None if pd.isna(val) else float(val)
    except Exception:
        return None


def _fmt_money(x) -> str:
    if x is None:
        return "N/A"
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e9:
        return f"{sign}${x/1e9:.2f}B"
    if x >= 1e6:
        return f"{sign}${x/1e6:.1f}M"
    if x >= 1e3:
        return f"{sign}${x/1e3:.1f}K"
    return f"{sign}${x:,.0f}"


def _fmt_pct(x, decimals: int = 1, signed: bool = False) -> str:
    if x is None:
        return "N/A"
    return f"{x:+.{decimals}f}%" if signed else f"{x:.{decimals}f}%"


@st.cache_data(ttl=1800, show_spinner=False)
def get_key_metrics_data(ticker: str) -> dict:
    """Cached fundamentals for the Key Metrics tab (see _fetch_key_metrics_data)."""
    return _fetch_key_metrics_data(ticker)


def _fetch_key_metrics_data(ticker: str) -> dict:
    """Fetch the balance sheet / income statement / cash flow fundamentals the Key Metrics
    tab needs. Annual (not quarterly) statements are used throughout, since several rules
    compare the two most recent fiscal years. Uncached, so the Sector Screener can retry
    rate-limited tickers without a cached failure sticking around."""
    result = {"ticker": ticker, "error": None}
    try:
        t = yf.Ticker(ticker, session=get_yf_session())
        info = t.info or {}
        result["short_name"] = info.get("shortName") or ticker
        result["sector"] = info.get("sector")
        result["industry"] = info.get("industry")
        result["market_cap"] = info.get("marketCap")
        result["current_price"] = info.get("currentPrice") or info.get("regularMarketPrice")
        result["trailing_eps"] = info.get("trailingEps")
        result["trailing_pe"] = info.get("trailingPE")
        result["total_cash_info"] = info.get("totalCash")
        result["total_debt_info"] = info.get("totalDebt")
        result["debt_to_equity_info"] = info.get("debtToEquity")
        result["gross_margins_info"] = info.get("grossMargins")
        result["profit_margins_info"] = info.get("profitMargins")
        result["fifty_two_wk_high"] = info.get("fiftyTwoWeekHigh")
        result["shares_outstanding"] = info.get("sharesOutstanding") or info.get("impliedSharesOutstanding")
        result["analyst_growth"], result["analyst_growth_source"] = _analyst_long_term_growth(t)

        bs = t.balance_sheet
        inc = getattr(t, "income_stmt", None)
        if inc is None or inc.empty:
            inc = t.financials
        cf = t.cashflow

        # --- Balance sheet (annual) ---
        result["bs_cash"] = _series_val(_row_first_match(
            bs, "Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments", "Cash Financial"))
        result["bs_debt"] = _series_val(_row_first_match(bs, "Total Debt"))
        result["bs_equity"] = _series_val(_row_first_match(bs, "Stockholders Equity", "Common Stock Equity"))

        preferred_row = _row_first_match(
            bs, "Preferred Stock", "Preferred Stock Equity", "Preferred Securities Outstanding")
        result["preferred_stock_row_present"] = preferred_row is not None
        result["preferred_stock_value"] = _series_val(preferred_row)

        treasury_row = _row_first_match(bs, "Treasury Stock", "Treasury Shares Number")
        result["treasury_row_present"] = treasury_row is not None
        result["treasury_stock_value"] = _series_val(treasury_row)

        retained_row = _row_first_match(bs, "Retained Earnings")
        result["retained_earnings_y2"] = _series_val(retained_row, 0)  # most recent fiscal year
        result["retained_earnings_y1"] = _series_val(retained_row, 1)  # prior fiscal year

        # --- Income statement (annual) ---
        result["revenue"] = _series_val(_row_first_match(inc, "Total Revenue"))
        result["gross_profit"] = _series_val(_row_first_match(inc, "Gross Profit"))
        result["sga"] = _series_val(_row_first_match(inc, "Selling General And Administrative"))
        result["rd"] = _series_val(_row_first_match(inc, "Research And Development"))
        result["operating_income"] = _series_val(_row_first_match(inc, "Operating Income"))
        result["interest_expense"] = _series_val(_row_first_match(inc, "Interest Expense"))
        result["pretax_income"] = _series_val(_row_first_match(inc, "Pretax Income"))
        result["tax_provision"] = _series_val(_row_first_match(inc, "Tax Provision"))
        result["net_income"] = _series_val(_row_first_match(inc, "Net Income"))

        eps_row = _row_first_match(inc, "Diluted EPS")
        result["eps_y2"] = _series_val(eps_row, 0)  # most recent fiscal year
        result["eps_y1"] = _series_val(eps_row, 1)  # prior fiscal year

        # --- Cash flow (annual) ---
        result["depreciation"] = _series_val(_row_first_match(
            cf, "Depreciation And Amortization", "Depreciation Amortization Depletion", "Depreciation"))
        capex_raw = _series_val(_row_first_match(cf, "Capital Expenditure", "Purchase Of PPE"))
        result["capex"] = abs(capex_raw) if capex_raw is not None else None

        # Free cash flow (for the Fair Value DCF): Yahoo's reported line, else operating
        # cash flow minus capex. The oldest available year is kept too, as a fallback
        # growth rate when analysts publish no estimate.
        fcf_row = _row_first_match(cf, "Free Cash Flow")
        ocf_row = _row_first_match(cf, "Operating Cash Flow", "Cash Flow From Continuing Operating Activities")
        capex_row = _row_first_match(cf, "Capital Expenditure", "Purchase Of PPE")

        def _fcf_at(i):
            v = _series_val(fcf_row, i)
            if v is None:
                ocf, cx = _series_val(ocf_row, i), _series_val(capex_row, i)
                if ocf is not None and cx is not None:
                    v = ocf - abs(cx)
            return v

        result["free_cash_flow"] = _fcf_at(0)
        result["free_cash_flow_prior"], result["free_cash_flow_prior_years"] = None, None
        for i in (3, 2, 1):
            v = _fcf_at(i)
            if v is not None:
                result["free_cash_flow_prior"], result["free_cash_flow_prior_years"] = v, i
                break

    except Exception as e:
        result["error"] = str(e)

    return result


def _margin_metric(key, icon, label, numerator, denominator, threshold, direction, rule_text):
    """Shared shape for the SG&A / R&D / Depreciation / Interest 'X / Y < threshold' rules."""
    if numerator is not None and denominator:
        ratio = numerator / denominator
        status = "green" if (ratio < threshold if direction == "below" else ratio > threshold) else "red"
        value = _fmt_pct(ratio * 100)
        detail = rule_text
    else:
        status, value, detail = "na", "N/A", "Required figures unavailable"
    return (key, icon, label, value, status, detail)


def compute_key_metrics(data: dict) -> list[dict]:
    """Evaluate all 18 fundamentals rules for one ticker's data. Returns an ordered list of
    {key, icon, label, value, status, detail} dicts; status is green/red/neutral/na."""
    metrics: list[dict] = []

    def add(key, icon, label, value, status, detail=""):
        metrics.append({"key": key, "icon": icon, "label": label, "value": value, "status": status, "detail": detail})

    # 1. Cash vs Debt — green if cash > debt
    cash = data.get("total_cash_info") if data.get("total_cash_info") is not None else data.get("bs_cash")
    debt = data.get("total_debt_info") if data.get("total_debt_info") is not None else data.get("bs_debt")
    if cash is not None and debt is not None:
        status = "green" if cash > debt else "red"
        add("cash_vs_debt", "💰", "Cash vs. Debt", _fmt_money(cash), status,
            f"Total debt: {_fmt_money(debt)} · Rule: cash > debt")
    else:
        add("cash_vs_debt", "💰", "Cash vs. Debt", "N/A", "na", "Cash/debt figures unavailable")

    # 2. Debt to Equity — green if < 0.80
    de_ratio = None
    if data.get("debt_to_equity_info") is not None:
        de_ratio = data["debt_to_equity_info"] / 100.0  # Yahoo reports this as a percentage-style number
    elif data.get("bs_debt") is not None and data.get("bs_equity"):
        de_ratio = data["bs_debt"] / data["bs_equity"]
    if de_ratio is not None:
        status = "green" if de_ratio < 0.80 else "red"
        add("debt_to_equity", "⚖️", "Debt to Equity", f"{de_ratio:.2f}", status, "Rule: D/E < 0.80")
    else:
        add("debt_to_equity", "⚖️", "Debt to Equity", "N/A", "na", "Debt/equity figures unavailable")

    # 3. Preferred Stock — green if none
    has_preferred = bool(data.get("preferred_stock_row_present")) and abs(data.get("preferred_stock_value") or 0) > 0
    add("preferred_stock", "🏷️", "Preferred Stock", "Yes" if has_preferred else "No",
        "red" if has_preferred else "green", "Rule: no preferred stock is good")

    # 4. Retained Earnings Growth — shows Y2/Y1 growth, green if Y2 > Y1
    re_y1, re_y2 = data.get("retained_earnings_y1"), data.get("retained_earnings_y2")
    if re_y1 is not None and re_y2 is not None:
        status = "green" if re_y2 > re_y1 else "red"
        value = _fmt_pct((re_y2 - re_y1) / abs(re_y1) * 100, signed=True) if re_y1 != 0 else "N/A (prior year = 0)"
        add("retained_earnings_growth", "📈", "Retained Earnings Growth", value, status,
            f"Y2 {_fmt_money(re_y2)} vs Y1 {_fmt_money(re_y1)}")
    else:
        add("retained_earnings_growth", "📈", "Retained Earnings Growth", "N/A", "na", "Retained earnings unavailable")

    # 5. Treasury Stock — green if present (buybacks)
    has_treasury = bool(data.get("treasury_row_present")) and abs(data.get("treasury_stock_value") or 0) > 1
    treasury_detail = _fmt_money(data.get("treasury_stock_value")) if data.get("treasury_row_present") else "Not reported"
    add("treasury_stock", "🔁", "Treasury Stock", "Yes" if has_treasury else "No",
        "green" if has_treasury else "red", f"{treasury_detail} · Rule: buybacks present is good")

    # 6. Gross Margin — green if > 40%
    gm = data.get("gross_margins_info")
    if gm is None and data.get("gross_profit") is not None and data.get("revenue"):
        gm = data["gross_profit"] / data["revenue"]
    if gm is not None:
        status = "green" if gm > 0.40 else "red"
        add("gross_margin", "🧮", "Gross Margin", _fmt_pct(gm * 100), status, "Rule: gross profit / revenue > 40%")
    else:
        add("gross_margin", "🧮", "Gross Margin", "N/A", "na", "Revenue/gross profit unavailable")

    # 7-9. SG&A / R&D / Depreciation margins (all "X / gross profit < threshold")
    add(*_margin_metric("sga_margin", "🏢", "SG&A Margin", data.get("sga"), data.get("gross_profit"),
                         0.30, "below", "Rule: SG&A / gross profit < 30%"))
    add(*_margin_metric("rd_margin", "🔬", "R&D Margin", data.get("rd"), data.get("gross_profit"),
                         0.30, "below", "Rule: R&D / gross profit < 30%"))
    add(*_margin_metric("depreciation_margin", "🏭", "Depreciation Margin", data.get("depreciation"),
                         data.get("gross_profit"), 0.10, "below", "Rule: depreciation / gross profit < 10%"))

    # 10. Interest Margin — green if interest expense / operating income < 15%
    interest_exp = abs(data["interest_expense"]) if data.get("interest_expense") is not None else None
    add(*_margin_metric("interest_margin", "🏦", "Interest Margin", interest_exp, data.get("operating_income"),
                         0.15, "below", "Rule: interest expense / operating income < 15%"))

    # 11. Tax Margin — informational only, no rule set yet
    tax, pretax = data.get("tax_provision"), data.get("pretax_income")
    if tax is not None and pretax:
        add("tax_margin", "🧾", "Tax Margin", _fmt_pct(tax / pretax * 100), "neutral",
            "Effective tax rate vs. ~25.6% blended U.S. corporate benchmark (21% federal + avg. state) — no rule set yet")
    else:
        add("tax_margin", "🧾", "Tax Margin", "N/A", "na", "Tax provision/pretax income unavailable")

    # 12. Net Income Margin — green if > 20%
    nim = data.get("profit_margins_info")
    if nim is None and data.get("net_income") is not None and data.get("revenue"):
        nim = data["net_income"] / data["revenue"]
    if nim is not None:
        status = "green" if nim > 0.20 else "red"
        add("net_income_margin", "💵", "Net Income Margin", _fmt_pct(nim * 100), status,
            "Rule: net income / revenue > 20%")
    else:
        add("net_income_margin", "💵", "Net Income Margin", "N/A", "na", "Net income/revenue unavailable")

    # 13. EPS Growth — shows Y2/Y1 growth, green if positive and growing (Y2 > Y1 > 0)
    eps_y1, eps_y2 = data.get("eps_y1"), data.get("eps_y2")
    if eps_y1 is not None and eps_y2 is not None:
        status = "green" if (eps_y2 > eps_y1 > 0) else "red"
        value = _fmt_pct((eps_y2 - eps_y1) / abs(eps_y1) * 100, signed=True) if eps_y1 != 0 else "N/A (prior year = 0)"
        add("eps_growth", "📊", "EPS Growth", value, status, f"Y2 ${eps_y2:.2f} vs Y1 ${eps_y1:.2f}")
    else:
        add("eps_growth", "📊", "EPS Growth", "N/A", "na", "EPS history unavailable")

    # 14. CapEx Margin — green if < 25%
    capex, net_income = data.get("capex"), data.get("net_income")
    if capex is not None and net_income:
        ratio = capex / net_income
        status = "green" if 0 <= ratio < 0.25 else "red"
        add("capex_margin", "🏗️", "CapEx Margin", _fmt_pct(ratio * 100), status, "Rule: capex / net income < 25%")
    else:
        add("capex_margin", "🏗️", "CapEx Margin", "N/A", "na", "CapEx/net income unavailable")

    # 15. EPS — informational only
    eps = data.get("trailing_eps")
    add("eps", "🔢", "Earnings Per Share", f"${eps:.2f}" if eps is not None else "N/A", "neutral", "Trailing 12 months")

    # 16. P/E Ratio — informational only
    pe = data.get("trailing_pe")
    add("pe_ratio", "📐", "P/E Ratio", f"{pe:.1f}x" if pe is not None else "N/A", "neutral", "Trailing 12 months")

    # 17. Fair Value (DCF) — informational only (see DCF_* constants for the model)
    dcf = compute_dcf_fair_value(data)
    fv, price_now = dcf["fair_value"], data.get("current_price")
    if fv is not None:
        if price_now:
            gap = (price_now - fv) / fv * 100
            if abs(gap) < 0.5:
                vs = f"Price ${price_now:,.2f} ≈ fair value"
            else:
                vs = f"Price ${price_now:,.2f} is {abs(gap):.0f}% {'above' if gap > 0 else 'below'} fair value"
        else:
            vs = "Current price unavailable"
        add("fair_value_dcf", "🎯", "Fair Value (DCF)", f"${fv:,.2f}", "neutral",
            f"{vs} · FCF {_fmt_money(dcf['fcf'])}, growth {dcf['growth'] * 100:.1f}% "
            f"({dcf['growth_source']}) for {DCF_YEARS} yrs, then {DCF_TERMINAL_GROWTH * 100:.1f}%; "
            f"{DCF_DISCOUNT_RATE * 100:.0f}% discount rate")
    else:
        add("fair_value_dcf", "🎯", "Fair Value (DCF)", "N/A", "na", dcf["error"])

    # 18. Divergence from 52-Week High — green/amber/red band (see DIVERGENCE_52WK_* constants)
    price, wk_high = data.get("current_price"), data.get("fifty_two_wk_high")
    if price is not None and wk_high:
        divergence = (price - wk_high) / wk_high * 100
        if divergence >= DIVERGENCE_52WK_GREEN_FLOOR:
            status, band = "green", "within 15% of high"
        elif divergence >= DIVERGENCE_52WK_AMBER_FLOOR:
            status, band = "amber", "15-20% off high (correction zone)"
        else:
            status, band = "red", "20%+ off high (bear-market-level decline)"
        add("divergence_52wk_high", "📉", "Divergence from 52-Wk High", _fmt_pct(divergence, signed=True), status,
            f"Price ${price:,.2f} vs 52-wk high ${wk_high:,.2f} · {band}")
    else:
        add("divergence_52wk_high", "📉", "Divergence from 52-Wk High", "N/A", "na", "Price/52-week high unavailable")

    return metrics


def key_metric_tile_html(metric: dict) -> str:
    color = KM_STATUS_COLORS[metric["status"]]
    status_label = KM_STATUS_LABELS[metric["status"]]
    return (
        f'<div class="km-tile" style="border-left-color:{color}">'
        f'<div class="km-tile-label">{metric["icon"]} {metric["label"]}</div>'
        f'<div class="km-tile-value" style="color:{color}">{metric["value"]}</div>'
        f'<div class="km-tile-detail">{metric["detail"]}</div>'
        f'<div class="km-tile-status" style="background:{color}22;color:{color}">{status_label}</div>'
        "</div>"
    )


def key_metrics_score(metrics: list[dict]) -> tuple[int, int]:
    """(green_count, scored_count) — scored_count excludes neutral/N-A metrics from the denominator."""
    green = sum(1 for m in metrics if m["status"] == "green")
    red = sum(1 for m in metrics if m["status"] == "red")
    return green, green + red


def key_metrics_ticker_block_html(ticker: str, data: dict, metrics: list[dict]) -> str:
    short_name = data.get("short_name", ticker)
    price = data.get("current_price")
    price_html = f"${price:,.2f}" if isinstance(price, (int, float)) else "N/A"
    green, scored = key_metrics_score(metrics)
    score_html = ""
    if scored:
        score_pct = green / scored
        score_color = KM_GREEN if score_pct >= 0.7 else (KM_RED if score_pct < 0.4 else "#f5a623")
        score_html = (f'<span class="km-score" style="background:{score_color}22;color:{score_color};'
                       f'border:1px solid {score_color}44">{green}/{scored} rules passed</span>')

    header = (
        '<div class="km-header">'
        f'<div><div class="km-header-name">{ticker} '
        f'<span style="font-weight:500;color:#8892b0;font-size:13px">{short_name}</span></div>'
        f'<div class="km-header-sub">Price: {price_html}</div></div>'
        f"{score_html}"
        "</div>"
    )
    tiles_html = "".join(key_metric_tile_html(m) for m in metrics)
    return header + f'<div class="km-grid">{tiles_html}</div>'


# --------------------------------------------------------------------------------------
# Sector Screener tab: pick a market sector (or All) and a time period, then rank the
# sector's largest companies by how many of the Key Metrics rules (same rules as Stock Dashboards' Key Metrics tab) they pass.
#
# How the ranking works:
#   1. Candidates = the sector's largest companies by market weight, from Yahoo Finance's
#      sector pages (yfinance `Sector(...).top_companies`, topped up from its industries when
#      the sector list is shorter than requested). If Yahoo's sector pages can't be reached,
#      a built-in list of large caps per sector is used instead (and the app says so).
#   2. Each candidate is scored with exactly the same 18-metric rules as the Key Metrics tab:
#      score = green / (green + red), so N/A and informational metrics don't count against it.
#   3. Ranked by pass rate, then number of rules passed, then total return over the chosen
#      period (dividends included). The period also sets the return column shown.
#
# The fundamentals rules use Yahoo's latest annual filings (Yahoo only provides ~4 years of
# annual statements), so the time period drives the price-performance side of the ranking,
# not the fundamentals themselves.
# --------------------------------------------------------------------------------------
SCREENER_SECTORS = {
    "Basic Materials": "basic-materials",
    "Communication Services": "communication-services",
    "Consumer Cyclical": "consumer-cyclical",
    "Consumer Defensive": "consumer-defensive",
    "Energy": "energy",
    "Financial Services": "financial-services",
    "Healthcare": "healthcare",
    "Industrials": "industrials",
    "Real Estate": "real-estate",
    "Technology": "technology",
    "Utilities": "utilities",
}
SCREENER_ALL = "All"
SCREENER_TOP_N = 10
SCREENER_MAX_YEARS = 4       # longest period offered (Yahoo has ~4 years of annual statements)
SCREENER_MIN_SCORED = 8      # need at least this many pass/fail rules with data to be ranked
SCREENER_MAX_WORKERS = 4     # parallel Yahoo requests — higher trips Yahoo's rate limit

# Used only when Yahoo's sector pages can't be reached. Each company's actual sector is
# still confirmed from its own Yahoo profile when it's scored.
SCREENER_FALLBACK_UNIVERSE = {
    "technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "CSCO", "ACN",
                   "IBM", "QCOM", "TXN", "INTU", "NOW", "AMAT", "MU", "LRCX", "KLAC", "ADI"],
    "communication-services": ["GOOGL", "META", "NFLX", "TMUS", "DIS", "VZ", "T", "CMCSA", "EA",
                               "TTWO", "CHTR", "WBD", "OMC", "LYV"],
    "consumer-cyclical": ["AMZN", "TSLA", "HD", "MCD", "LOW", "BKNG", "TJX", "NKE", "SBUX", "CMG",
                          "ORLY", "AZO", "MAR", "GM", "F", "ROST"],
    "consumer-defensive": ["WMT", "COST", "PG", "KO", "PEP", "PM", "MO", "MDLZ", "CL", "KMB",
                           "GIS", "KR", "TGT", "HSY", "KDP"],
    "energy": ["XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "OXY", "WMB", "KMI", "VLO", "OKE",
               "BKR", "FANG"],
    "financial-services": ["BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "AXP", "SCHW",
                           "BLK", "SPGI", "C", "PGR", "CB", "MMC"],
    "healthcare": ["LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "ISRG", "AMGN", "PFE", "DHR",
                   "BSX", "VRTX", "GILD", "SYK", "MDT"],
    "industrials": ["GE", "CAT", "RTX", "UNP", "HON", "BA", "DE", "LMT", "ETN", "UPS", "ADP", "WM",
                    "GD", "NOC", "ITW", "EMR"],
    "real-estate": ["PLD", "AMT", "EQIX", "WELL", "SPG", "PSA", "O", "DLR", "CCI", "CBRE", "VICI",
                    "EXR", "AVB"],
    "utilities": ["NEE", "SO", "DUK", "CEG", "SRE", "AEP", "D", "EXC", "XEL", "PCG", "ED", "PEG", "VST"],
    "basic-materials": ["LIN", "SHW", "APD", "ECL", "FCX", "NEM", "DD", "NUE", "DOW", "PPG", "VMC",
                        "MLM", "CTVA", "IFF"],
}

SCREENER_CSS = """
<style>
.sc-summary{display:flex;flex-wrap:wrap;gap:10px;margin:6px 0 16px 0;}
.sc-chip{font-size:12px;font-weight:700;padding:5px 12px;border-radius:16px;background:#6c8fff18;
  border:1px solid #6c8fff44;}
.sc-rank{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:50%;
  font-weight:800;font-size:12px;background:#00c48c22;color:#00c48c;border:1px solid #00c48c55;}
.sc-sub{font-size:11px;color:#8892b0;}
.sc-pos{color:#00c48c;font-weight:700;}
.sc-neg{color:#e05252;font-weight:700;}
</style>
"""


def screener_period_options() -> list[str]:
    # Capped at 4 years to match the ~4 years of annual statements Yahoo provides for the rules.
    return ["YTD", "Last 1 year"] + [f"Last {n} years" for n in range(2, SCREENER_MAX_YEARS + 1)]


@st.cache_data(ttl=86400, show_spinner=False)
def get_sector_universe(sector_key: str, limit: int) -> dict:
    """Largest companies in a Yahoo Finance sector, by market weight.
    Returns {"symbols": [...], "names": {symbol: name}, "source": "yahoo"|"fallback", "error": str|None}."""
    names: dict[str, str] = {}
    weights: dict[str, float] = {}
    error = None
    try:
        sector = yf.Sector(sector_key, session=get_yf_session())
        top = sector.top_companies
        if top is not None and not top.empty:
            for sym, row in top.iterrows():
                names[sym] = row.get("name") or sym
                weights[sym] = row.get("market weight") or 0.0
        # Sector pages list a limited number of names; top up from the industries when needed.
        if len(names) < limit:
            industries = sector.industries
            if industries is not None and len(industries.index):
                for ind_key in industries.index:
                    if len(names) >= limit * 2:
                        break
                    try:
                        ind_top = yf.Industry(ind_key, session=get_yf_session()).top_companies
                    except Exception:
                        continue
                    if ind_top is None or ind_top.empty:
                        continue
                    for sym, row in ind_top.iterrows():
                        if sym not in names:
                            names[sym] = row.get("name") or sym
                            weights[sym] = row.get("market weight") or 0.0
    except Exception as e:
        error = str(e)

    if names:
        symbols = sorted(names, key=lambda s: weights.get(s) or 0.0, reverse=True)
        # Yahoo uses '.' in some share-class tickers on these pages; yfinance quotes use '-'.
        symbols = [s.replace(".", "-") for s in symbols if s and "^" not in s][:limit]
        names = {s.replace(".", "-"): n for s, n in names.items()}
        return {"symbols": symbols, "names": names, "source": "yahoo", "error": None}

    fallback = SCREENER_FALLBACK_UNIVERSE.get(sector_key, [])[:limit]
    return {"symbols": fallback, "names": {}, "source": "fallback",
            "error": error or "Yahoo sector page returned no companies"}


@st.cache_data(ttl=21600, show_spinner=False)
def get_screener_metrics(ticker: str) -> dict:
    """Fundamentals for one screener candidate, retrying Yahoo rate limits with backoff.
    Raises if still rate-limited so the failure isn't cached (a later run can retry it)."""
    for attempt in range(3):
        data = _fetch_key_metrics_data(ticker)
        err = (data.get("error") or "").lower()
        if not ("rate limit" in err or "too many requests" in err):
            return data
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Yahoo Finance rate-limited {ticker}; try again in a few minutes")


@st.cache_data(ttl=3600, show_spinner=False)
def get_period_returns(tickers: tuple[str, ...], start: dt.date) -> dict:
    """Total return (dividend-adjusted closes) for each ticker from `start` to the latest close.
    Returns {ticker: {"return": decimal, "first_date": date, "last_price": float}} for tickers
    with data; tickers with no price history in the window are omitted."""
    out: dict[str, dict] = {}
    if not tickers:
        return out
    try:
        df = yf.download(list(tickers), start=start.isoformat(), auto_adjust=True, progress=False,
                         threads=True, session=get_yf_session(), group_by="column")
    except Exception:
        return out
    if df is None or df.empty:
        return out
    close = df["Close"] if "Close" in df.columns.get_level_values(0) else df
    if isinstance(close, pd.Series):
        close = close.to_frame(name=tickers[0])
    for t in tickers:
        if t not in close.columns:
            continue
        s = close[t].dropna()
        if len(s) < 2 or not s.iloc[0]:
            continue
        out[t] = {"return": float(s.iloc[-1] / s.iloc[0] - 1),
                  "first_date": s.index[0].date(),
                  "last_price": float(s.iloc[-1])}
    return out


def _annualized(total_return: float | None, years: float) -> float | None:
    if total_return is None or years < 1 or total_return <= -1:
        return None
    return (1 + total_return) ** (1 / years) - 1


def _fetch_screener_batch(tickers: list[str], progress_cb=None) -> dict:
    """Fetch fundamentals for many tickers in parallel. Returns {ticker: data-or-Exception}."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
        ctx = get_script_run_ctx()
    except Exception:  # older/newer Streamlit layouts — threads still work, just with log warnings
        add_script_run_ctx, ctx = None, None

    def _task(t):
        if add_script_run_ctx and ctx:
            import threading
            add_script_run_ctx(threading.current_thread(), ctx)
        return get_screener_metrics(t)

    results: dict = {}
    with ThreadPoolExecutor(max_workers=SCREENER_MAX_WORKERS) as pool:
        futures = {pool.submit(_task, t): t for t in tickers}
        for i, fut in enumerate(as_completed(futures), start=1):
            t = futures[fut]
            try:
                results[t] = fut.result()
            except Exception as e:
                results[t] = e
            if progress_cb:
                progress_cb(i, len(tickers), t)
    return results


def run_sector_screen(sector_label: str, period_label: str, per_sector: int,
                      require_full_history: bool, progress_cb=None) -> dict:
    """Run the full screen. Returns a dict the render function (and CSV export) consume."""
    sector_labels = list(SCREENER_SECTORS) if sector_label == SCREENER_ALL else [sector_label]
    candidates: dict[str, dict] = {}   # ticker -> {"sector": label, "name": str}
    universe_notes = []
    for label in sector_labels:
        uni = get_sector_universe(SCREENER_SECTORS[label], per_sector)
        if uni["source"] == "fallback":
            universe_notes.append(label)
        for sym in uni["symbols"]:
            candidates.setdefault(sym, {"sector": label, "name": uni["names"].get(sym, sym)})

    tickers = list(candidates)
    fetched = _fetch_screener_batch(tickers, progress_cb)
    start, years = period_start(period_label)
    returns = get_period_returns(tuple(sorted(tickers)), start)
    full_history_cutoff = start + dt.timedelta(days=10)

    rows, skipped = [], []
    for t in tickers:
        data = fetched.get(t)
        if isinstance(data, Exception) or data is None:
            skipped.append((t, str(data) if data is not None else "no data"))
            continue
        if data.get("error"):
            skipped.append((t, data["error"]))
            continue
        metrics = compute_key_metrics(data)
        green, scored = key_metrics_score(metrics)
        if scored < SCREENER_MIN_SCORED:
            skipped.append((t, f"only {scored} rules had data (need {SCREENER_MIN_SCORED})"))
            continue
        ret = returns.get(t, {})
        total = ret.get("return")
        first_date = ret.get("first_date")
        full_history = bool(first_date and first_date <= full_history_cutoff)
        if require_full_history and not full_history:
            skipped.append((t, f"price history doesn't cover the full {period_label.lower()}"))
            continue
        hist_years = ((dt.date.today() - first_date).days / 365.25) if first_date else years
        rows.append({
            "ticker": t,
            "name": data.get("short_name") or candidates[t]["name"],
            "sector": data.get("sector") or candidates[t]["sector"],
            "industry": data.get("industry") or "",
            "market_cap": data.get("market_cap"),
            "price": data.get("current_price") or ret.get("last_price"),
            "green": green,
            "scored": scored,
            "pass_rate": green / scored,
            "period_return": total,
            "annualized": _annualized(total, min(years, hist_years)) if years >= 1 else None,
            "full_history": full_history,
            "first_date": first_date,
            "metrics": metrics,
            "data": data,
        })

    rows.sort(key=lambda r: (r["pass_rate"], r["green"],
                             r["period_return"] if r["period_return"] is not None else float("-inf")),
              reverse=True)
    return {
        "sector": sector_label, "period": period_label, "start": start, "years": years,
        "per_sector": per_sector, "screened": len(tickers), "rows": rows, "skipped": skipped,
        "fallback_sectors": universe_notes, "run_at": dt.datetime.now(),
    }


def _fmt_signed_pct_html(x: float | None) -> str:
    if x is None:
        return '<span class="sc-sub">N/A</span>'
    cls = "sc-pos" if x >= 0 else "sc-neg"
    return f'<span class="{cls}">{x * 100:+.1f}%</span>'


def screener_results_table_html(result: dict) -> str:
    multi_year = result["years"] >= 1 and result["period"] != "YTD"
    head = ("<tr><th>#</th><th>Company</th><th>Sector</th><th>Rules passed</th>"
            "<th>All 18 metrics at a glance</th>"
            f"<th>Return ({result['period']})</th>"
            + ("<th>Annualized</th>" if multi_year else "")
            + "<th>Price</th><th>Market cap</th></tr>")
    body = []
    for i, r in enumerate(result["rows"][:SCREENER_TOP_N], start=1):
        dots = "".join(
            f'<span class="km-dot" style="background:{KM_STATUS_COLORS[m["status"]]}" '
            f'title="{m["label"]}: {m["value"]}"></span>' for m in r["metrics"])
        pct = r["pass_rate"]
        color = KM_GREEN if pct >= 0.7 else (KM_RED if pct < 0.4 else KM_AMBER)
        score = (f'<span class="km-score" style="background:{color}22;color:{color};border:1px solid {color}44">'
                 f'{r["green"]}/{r["scored"]} · {pct * 100:.0f}%</span>')
        ret_note = ""
        if r["period_return"] is not None and not r["full_history"] and r["first_date"]:
            ret_note = f'<div class="sc-sub">since {r["first_date"].isoformat()}</div>'
        price = f'${r["price"]:,.2f}' if isinstance(r["price"], (int, float)) else "N/A"
        body.append(
            f'<tr><td><span class="sc-rank">{i}</span></td>'
            f'<td><strong>{r["ticker"]}</strong><div class="sc-sub">{r["name"]}</div></td>'
            f'<td>{r["sector"]}<div class="sc-sub">{r["industry"]}</div></td>'
            f"<td>{score}</td><td>{dots}</td>"
            f'<td>{_fmt_signed_pct_html(r["period_return"])}{ret_note}</td>'
            + (f'<td>{_fmt_signed_pct_html(r["annualized"])}</td>' if multi_year else "")
            + f'<td>{price}</td><td>{_fmt_money(r["market_cap"])}</td></tr>'
        )
    return f'<table class="km-scoreboard"><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'


def screener_results_csv(result: dict) -> str:
    recs = []
    for i, r in enumerate(result["rows"], start=1):
        rec = {"rank": i, "ticker": r["ticker"], "name": r["name"], "sector": r["sector"],
               "industry": r["industry"], "rules_passed": r["green"], "rules_scored": r["scored"],
               "pass_rate_pct": round(r["pass_rate"] * 100, 1),
               f"return_{result['period'].lower().replace(' ', '_')}_pct":
                   round(r["period_return"] * 100, 2) if r["period_return"] is not None else None,
               "annualized_return_pct": round(r["annualized"] * 100, 2) if r["annualized"] is not None else None,
               "price_history_start": r["first_date"].isoformat() if r["first_date"] else None,
               "price": r["price"], "market_cap": r["market_cap"]}
        for m in r["metrics"]:
            rec[m["label"]] = f'{m["value"]} ({KM_STATUS_LABELS[m["status"]]})'
        recs.append(rec)
    return pd.DataFrame(recs).to_csv(index=False)


def render_sector_screener_tab():
    st.markdown(KEY_METRICS_CSS + SCREENER_CSS, unsafe_allow_html=True)
    st.markdown('<div class="km-section-title">🔎 Sector Screener — top 10 by Key Metrics</div>',
                unsafe_allow_html=True)
    st.caption("Pick a sector and a time period, then run the screen. Each company is scored against the "
               "same 18 Key Metrics rules as the first tab and the top 10 are listed.")

    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        sector_label = st.selectbox("Sector", [SCREENER_ALL] + list(SCREENER_SECTORS), key="sc_sector")
    with c2:
        period_label = st.selectbox("Time period", screener_period_options(), index=1, key="sc_period")
    with c3:
        per_sector = st.slider("Companies to screen per sector", 10, 50, 25, step=5, key="sc_per_sector",
                               help="The sector's largest companies by market weight are screened. "
                                    "'All' screens this many from each of the 11 sectors, so it takes longer.")
    require_full = st.checkbox(
        "Only include companies with price history covering the whole period", value=False, key="sc_full",
        help="Leave off to include companies that listed partway through the period "
             "(their return is then measured from their first trading day).")

    n_sectors = len(SCREENER_SECTORS) if sector_label == SCREENER_ALL else 1
    est_minutes = max(1, round(n_sectors * per_sector * 1.0 / 60))
    run = st.button(f"▶️ Run analysis ({n_sectors * per_sector} companies, ~{est_minutes} min first run)",
                    type="primary", key="sc_run")

    if run:
        bar = st.progress(0.0, text="Finding the sector's largest companies…")

        def _progress(i, n, t):
            bar.progress(i / n, text=f"Scoring {t} ({i}/{n})…")

        try:
            st.session_state["sc_result"] = run_sector_screen(
                sector_label, period_label, per_sector, require_full, _progress)
        except Exception as e:
            st.error(f"Screen failed: {e}")
        bar.empty()

    result = st.session_state.get("sc_result")
    if not result:
        st.info("Choose a sector and time period above, then click **Run analysis**.")
        return

    if (result["sector"], result["period"], result["per_sector"]) != (sector_label, period_label, per_sector):
        st.warning("These results are from your previous selections — click **Run analysis** to update.")

    st.markdown(
        '<div class="sc-summary">'
        f'<span class="sc-chip">Sector: {result["sector"]}</span>'
        f'<span class="sc-chip">Period: {result["period"]} (from {result["start"].isoformat()})</span>'
        f'<span class="sc-chip">{result["screened"]} screened · {len(result["rows"])} ranked</span>'
        f'<span class="sc-chip">Run {result["run_at"].strftime("%Y-%m-%d %H:%M")}</span>'
        "</div>", unsafe_allow_html=True)

    if result["fallback_sectors"]:
        st.warning("Yahoo's sector pages couldn't be reached for: " + ", ".join(result["fallback_sectors"])
                   + ". A built-in list of large-cap companies was used for those sectors instead.")
    if not result["rows"]:
        st.error("No companies could be scored. Yahoo Finance may be rate-limiting — wait a few minutes and retry.")
        return

    st.markdown(screener_results_table_html(result), unsafe_allow_html=True)

    st.download_button("⬇️ Download all screened results (CSV)", data=screener_results_csv(result),
                       file_name=f"sector_screen_{result['sector'].replace(' ', '_')}_"
                                 f"{result['period'].replace(' ', '_')}_{result['run_at']:%Y%m%d_%H%M}.csv",
                       mime="text/csv", key="sc_csv")

    st.markdown('<div class="km-section-title">🧮 Full scorecards for the top 10</div>', unsafe_allow_html=True)
    for i, r in enumerate(result["rows"][:SCREENER_TOP_N], start=1):
        with st.expander(f"#{i}  {r['ticker']} — {r['name']}  ·  {r['green']}/{r['scored']} rules passed"):
            st.markdown(key_metrics_ticker_block_html(r["ticker"], r["data"], r["metrics"]), unsafe_allow_html=True)

    if result["skipped"]:
        with st.expander(f"{len(result['skipped'])} companies not ranked (why)"):
            st.markdown("\n".join(f"- **{t}** — {why}" for t, why in result["skipped"]))

    st.caption(
        f"Ranking: rules-passed rate (green ÷ green+red, same rules as the Key Metrics tab; informational and "
        f"N/A metrics don't count), then number of rules passed, then total return over the chosen period "
        f"(dividend-adjusted). Companies need at least {SCREENER_MIN_SCORED} pass/fail rules with data to be ranked. "
        "The fundamentals rules use Yahoo's most recent annual filings regardless of period — Yahoo only provides "
        "about 4 years of annual statements — so the period drives the return columns and the tiebreak. "
        "Banks, insurers and REITs report differently (e.g. no gross margin), so they tend to score lower on these rules."
    )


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
    st.markdown(KEY_METRICS_CSS, unsafe_allow_html=True)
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
    tab_screener, tab_wheel = st.tabs(["🔎 Sector Screener", "🛞 Option Wheel Strategy"])

    with tab_screener:
        render_sector_screener_tab()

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
