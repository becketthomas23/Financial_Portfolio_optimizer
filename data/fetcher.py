"""
data/fetcher.py
---------------
Centralised yfinance data layer. All financial data fetching happens here.
Results are cached via Streamlit's cache so repeated calls don't hammer Yahoo Finance.
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict, Any


# ─── Helpers ────────────────────────────────────────────────────────────────

def _safe_val(series_or_df, key: str, col_index: int = 0, default: float = 0.0) -> float:
    """Safely extract a scalar value from a yfinance DataFrame."""
    try:
        if isinstance(series_or_df, pd.DataFrame):
            if key in series_or_df.index:
                val = series_or_df.loc[key].iloc[col_index]
                if pd.isna(val):
                    return default
                return float(val)
        return default
    except Exception:
        return default


def _calc_growth(df: pd.DataFrame, key: str, periods: int = 4) -> float:
    """Calculate average YoY growth rate for a line item over `periods` columns."""
    try:
        if key not in df.index:
            return 0.0
        vals = df.loc[key].dropna().astype(float).values
        if len(vals) < 2:
            return 0.0
        rates = []
        for i in range(min(len(vals) - 1, periods)):
            if vals[i + 1] != 0:
                rates.append((vals[i] - vals[i + 1]) / abs(vals[i + 1]))
        if not rates:
            return 0.0
        avg = float(np.mean(rates))
        return max(-0.50, min(0.60, avg))   # cap at ±50/60 %
    except Exception:
        return 0.0


# ─── Main fetcher ────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_data(ticker: str) -> Dict[str, Any]:
    """
    Fetch all financial data needed for DCF analysis.
    Returns a rich dict; on failure, fields default to 0 so the UI can still show.
    """
    result: Dict[str, Any] = {
        "ticker": ticker.upper(),
        "name": ticker.upper(),
        "sector": "Unknown",
        "industry": "Unknown",
        "currency": "USD",
        "country": "United States",
        # Income statement
        "revenue": 0.0,
        "cogs": 0.0,
        "sgna": 0.0,
        "rnd": 0.0,
        "ebit": 0.0,
        "interest_expense": 0.0,
        "tax_rate": 0.21,
        # Balance sheet
        "cash": 0.0,
        "total_debt": 0.0,
        "current_assets": 0.0,
        "current_liabilities": 0.0,
        # Cash flow
        "da": 0.0,
        "capex": 0.0,
        # Market data
        "shares_outstanding": 0.0,
        "market_cap": 0.0,
        "current_price": 0.0,
        "dividend_yield": 0.0,
        "beta": 1.0,
        "pe_ratio": 0.0,
        # Historical growth rates (auto-calculated)
        "revenue_growth": 0.05,
        "cogs_growth": 0.05,
        "sgna_growth": 0.03,
        "rnd_growth": 0.05,
        "capex_growth": 0.03,
        "da_growth": 0.02,
        # Error tracking
        "fetch_success": False,
        "fetch_errors": [],
    }

    errors = []

    try:
        stock = yf.Ticker(ticker)
        info = stock.info or {}

        # ── Basic info ──
        result["name"] = info.get("longName") or info.get("shortName") or ticker
        result["sector"] = info.get("sector", "Unknown")
        result["industry"] = info.get("industry", "Unknown")
        result["currency"] = info.get("currency", "USD")
        result["country"] = info.get("country", "United States")
        result["market_cap"] = float(info.get("marketCap") or 0)
        result["current_price"] = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0)
        result["shares_outstanding"] = float(info.get("sharesOutstanding") or info.get("impliedSharesOutstanding") or 0)
        
        # ── Deterministic Dividend Math ──
        # Fixes yfinance API glitch where dividendYield is unpredictably shifted by factors of 100
        div_rate = float(info.get("dividendRate") or info.get("trailingAnnualDividendRate") or 0.0)
        curr_price = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0.0)
        if curr_price > 0 and div_rate > 0:
            result["dividend_yield"] = div_rate / curr_price
        else:
            result["dividend_yield"] = 0.0
        
        # Flag dangerously low beta values for removal/warning rather than altering them
        raw_beta = float(info.get("beta") or 1.0)
        result["beta_floored"] = bool(raw_beta < 0.20)
        result["beta"] = raw_beta
        
        result["pe_ratio"] = float(info.get("trailingPE") or info.get("forwardPE") or 0)
        result["tax_rate"] = float(info.get("effectiveTaxRate") or 0.21)

        # ── Financials ──
        try:
            fin = stock.financials          # income statement (annual, most recent = col 0)
            if fin is not None and not fin.empty:
                result["revenue"] = _safe_val(fin, "Total Revenue")
                result["cogs"] = _safe_val(fin, "Cost Of Revenue")
                result["sgna"] = _safe_val(fin, "Selling General And Administration")
                result["rnd"] = _safe_val(fin, "Research And Development")
                result["ebit"] = _safe_val(fin, "EBIT")
                result["interest_expense"] = abs(_safe_val(fin, "Interest Expense"))

                # Historical growth rates
                result["revenue_growth"] = _calc_growth(fin, "Total Revenue") or 0.05
                result["cogs_growth"] = _calc_growth(fin, "Cost Of Revenue") or 0.05
                result["sgna_growth"] = _calc_growth(fin, "Selling General And Administration") or 0.03
                result["rnd_growth"] = _calc_growth(fin, "Research And Development") or 0.05
            else:
                errors.append("Income statement unavailable — using defaults")
        except Exception as e:
            errors.append(f"Financials error: {str(e)}")

        try:
            bs = stock.balance_sheet
            if bs is not None and not bs.empty:
                result["cash"] = _safe_val(bs, "Cash And Cash Equivalents")
                if result["cash"] == 0:
                    result["cash"] = _safe_val(bs, "Cash Cash Equivalents And Short Term Investments")
                result["total_debt"] = _safe_val(bs, "Total Debt")
                result["current_assets"] = _safe_val(bs, "Current Assets")
                result["current_liabilities"] = _safe_val(bs, "Current Liabilities")
            else:
                errors.append("Balance sheet unavailable — using defaults")
        except Exception as e:
            errors.append(f"Balance sheet error: {str(e)}")

        try:
            cf = stock.cashflow
            if cf is not None and not cf.empty:
                result["da"] = abs(_safe_val(cf, "Depreciation And Amortization") or
                                   _safe_val(cf, "Reconciled Depreciation"))
                result["capex"] = abs(_safe_val(cf, "Capital Expenditure"))
                result["capex_growth"] = _calc_growth(cf, "Capital Expenditure") or 0.03
                result["da_growth"] = _calc_growth(cf, "Depreciation And Amortization") or 0.02
            else:
                errors.append("Cash flow statement unavailable — using defaults")
        except Exception as e:
            errors.append(f"Cash flow error: {str(e)}")

        result["fetch_success"] = True

    except Exception as e:
        errors.append(f"Critical fetch error: {str(e)}")

    result["fetch_errors"] = errors
    return result


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_beta_from_returns(ticker: str, market_index: str = "^GSPC", years: int = 5) -> float:
    """
    Calculate beta via linear regression of weekly returns vs the market index.
    Falls back to yfinance's reported beta if regression fails.
    """
    try:
        from sklearn.linear_model import LinearRegression

        end = datetime.now()
        start = end - timedelta(days=years * 365)

        stock_hist = yf.download(ticker, start=start, end=end, interval="1wk", progress=False, auto_adjust=True)
        mkt_hist = yf.download(market_index, start=start, end=end, interval="1wk", progress=False, auto_adjust=True)

        if stock_hist.empty or mkt_hist.empty:
            return 1.0

        s_ret = stock_hist["Close"].pct_change().dropna()
        m_ret = mkt_hist["Close"].pct_change().dropna()

        aligned = pd.DataFrame({"s": s_ret.squeeze(), "m": m_ret.squeeze()}).dropna()
        if len(aligned) < 30:
            return 1.0

        model = LinearRegression()
        model.fit(aligned[["m"]], aligned["s"])
        beta = float(model.coef_[0])
        return max(0.1, min(3.5, beta))

    except Exception:
        return 1.0


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_risk_free_rate() -> float:
    """Get current 10Y US Treasury yield as the risk-free rate."""
    try:
        tnx = yf.Ticker("^TNX")
        hist = tnx.history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1]) / 100.0
        return 0.043   # fallback ~4.3%
    except Exception:
        return 0.043


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Fetch adjusted closing price history for charting."""
    try:
        hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
        return hist[["Close"]].rename(columns={"Close": ticker})
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_dividend_history(ticker: str) -> pd.DataFrame:
    """Fetch dividend history."""
    try:
        divs = yf.Ticker(ticker).dividends
        return divs.to_frame(name="Dividend") if not divs.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def batch_fetch_metrics(tickers: list) -> pd.DataFrame:
    """
    Lightweight batch fetch for watchlist — only grabs price, yield, and market cap.
    Not cached (called infrequently).
    """
    rows = []
    for t in tickers:
        try:
            info = yf.Ticker(t).info or {}
            rows.append({
                "Ticker": t,
                "Name": info.get("shortName", t),
                "Price": info.get("currentPrice") or info.get("regularMarketPrice") or 0,
                "Market Cap ($B)": round((info.get("marketCap") or 0) / 1e9, 2),
                "Div Yield %": round((info.get("dividendYield") or 0) * 100, 2),
                "P/E": round(info.get("trailingPE") or 0, 1),
                "Beta": round(info.get("beta") or 1.0, 2),
                "Sector": info.get("sector", "—"),
            })
        except Exception:
            rows.append({"Ticker": t, "Name": t, "Price": 0,
                         "Market Cap ($B)": 0, "Div Yield %": 0,
                         "P/E": 0, "Beta": 1.0, "Sector": "—"})
    return pd.DataFrame(rows)


# ─── Universe Auto-Scanner ───────────────────────────────────────────────────

def _score_stock(
    info: dict,
    dcf_upside: float,
    sector_gap_pct: float,
    already_owned: bool,
) -> tuple:
    """
    Composite Value Score (0–100) for a single stock.
    Components:
      30 pts  — DCF upside (capped at +60% = full score; 0% = 15pts; below 0 = scales down)
      25 pts  — Dividend yield (3%+ = full; 0% = 0)
      20 pts  — Sector gap (how underweight this sector is in the portfolio)
      15 pts  — P/E value (trailing PE < 15 = full; > 35 = 0)
      10 pts  — 52-week proximity (price near 52w low = buy opportunity)
    """
    score = 0.0
    rationale_parts = []

    # 1. DCF upside (30 pts)
    if dcf_upside != 0:
        dcf_score = max(0.0, min(30.0, (dcf_upside + 10) / 70 * 30))
        score += dcf_score
        rationale_parts.append(f"DCF {dcf_upside:+.1f}%")
    else:
        # No DCF run — award 15 pts neutral
        score += 15
        rationale_parts.append("DCF not run (neutral)")

    # 2. Dividend yield (25 pts)
    div_yield = (info.get("dividendYield") or 0) * 100
    div_pts = min(25.0, div_yield / 3.0 * 25.0)
    score += div_pts
    if div_yield > 0:
        rationale_parts.append(f"{div_yield:.1f}% yield")

    # 3. Sector gap (20 pts)
    gap_pts = min(20.0, sector_gap_pct * 200)
    score += gap_pts
    if sector_gap_pct > 0.03:
        rationale_parts.append(f"{sector_gap_pct:.0%} sector gap")

    # 4. P/E value (15 pts)
    pe = info.get("trailingPE") or info.get("forwardPE") or 0
    if 0 < pe <= 15:
        pe_pts = 15.0
    elif 0 < pe <= 25:
        pe_pts = 10.0
    elif 0 < pe <= 35:
        pe_pts = 5.0
    else:
        pe_pts = 0.0
    score += pe_pts
    if pe > 0:
        rationale_parts.append(f"P/E {pe:.1f}")

    # 5. 52w proximity (10 pts) — closer to 52w low = better
    low_52 = info.get("fiftyTwoWeekLow") or 0
    high_52 = info.get("fiftyTwoWeekHigh") or 0
    price = info.get("currentPrice") or info.get("regularMarketPrice") or 0
    if high_52 > low_52 > 0 and price > 0:
        position_in_range = (price - low_52) / (high_52 - low_52)
        prox_pts = max(0.0, (1 - position_in_range) * 10)
        score += prox_pts
        pct_from_high = (high_52 - price) / high_52 * 100
        if pct_from_high > 15:
            rationale_parts.append(f"{pct_from_high:.0f}% off 52w high")

    score = round(min(100.0, score), 1)

    # Rating tier
    if already_owned:
        rating = "✅ Held"
    elif score >= 70:
        rating = "🟢 Strong Buy"
    elif score >= 50:
        rating = "🔵 Buy"
    elif score >= 35:
        rating = "🟡 Watch"
    else:
        rating = "⚪ Hold Off"

    rationale = " · ".join(rationale_parts) if rationale_parts else "Insufficient data"
    return score, rating, rationale


def auto_scan_universe(
    universe: dict,
    owned_tickers: set,
    sector_actual: dict,
    sector_targets: dict,
    dcf_cache: dict,
    total_portfolio_value: float,
) -> pd.DataFrame:
    """
    Scans the entire Buffett universe, fetches live data for each ticker,
    computes a composite value score, and returns a ranked DataFrame.

    Called from the UI with a spinner — NOT cached (always live data).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    future_portfolio = total_portfolio_value  # approximate

    # Pre-compute sector gaps
    sector_gap: dict = {}
    for sector, target in sector_targets.items():
        act_pct = sector_actual.get(sector, 0.0)
        gap = max(0.0, target - act_pct)
        sector_gap[sector] = gap

    def _fetch_one(ticker: str, sector: str, stock_meta: dict) -> dict:
        try:
            info = yf.Ticker(ticker).info or {}
            price = float(info.get("currentPrice") or info.get("regularMarketPrice") or 0)
            div_yield = float(info.get("dividendYield") or 0)
            pe = float(info.get("trailingPE") or info.get("forwardPE") or 0)
            mkt_cap = float(info.get("marketCap") or 0) / 1e9
            beta = float(info.get("beta") or 1.0)
            low_52 = float(info.get("fiftyTwoWeekLow") or 0)
            high_52 = float(info.get("fiftyTwoWeekHigh") or 0)
            pct_from_high = ((high_52 - price) / high_52 * 100) if high_52 > 0 else 0
            fwd_pe = float(info.get("forwardPE") or 0)
            peg = float(info.get("pegRatio") or 0)
            eps_growth = float(info.get("earningsGrowth") or info.get("revenueGrowth") or 0)

            dcf_info = dcf_cache.get(ticker, {})
            dcf_upside = dcf_info.get("upside_pct", 0.0)
            dcf_intrinsic = dcf_info.get("intrinsic", 0.0)
            gap_pct = sector_gap.get(sector, 0.0)
            already_owned = ticker in owned_tickers

            if beta < 0.20:
                score = 0.0
                rating = "🛑 Omitted (Low Beta)"
                rationale = "Excluded due to dangerously low beta (< 0.20)"
            else:
                score, rating, rationale = _score_stock(info, dcf_upside, gap_pct, already_owned)

            return {
                "Ticker":        ticker,
                "Name":          info.get("longName") or info.get("shortName") or ticker,
                "Sector":        sector,
                "Score":         score,
                "Rating":        rating,
                "Price":         price,
                "Mkt Cap ($B)":  round(mkt_cap, 1),
                "P/E":           round(pe, 1) if pe else "—",
                "Fwd P/E":       round(fwd_pe, 1) if fwd_pe else "—",
                "PEG":           round(peg, 2) if peg else "—",
                "Div Yield %":   round(div_yield * 100, 2),
                "Beta":          round(beta, 2),
                "52w Low":       round(low_52, 2),
                "52w High":      round(high_52, 2),
                "% Off High":    round(pct_from_high, 1),
                "EPS Growth %":  round(eps_growth * 100, 1),
                "DCF Upside %":  round(dcf_upside, 1) if dcf_upside != 0 else None,
                "DCF Intrinsic": round(dcf_intrinsic, 2) if dcf_intrinsic != 0 else None,
                "Owned":         already_owned,
                "Div Focused":   stock_meta.get("div_focused", False),
                "Note":          stock_meta.get("note", ""),
                "Rationale":     rationale,
            }
        except Exception as e:
            return {
                "Ticker": ticker, "Name": ticker, "Sector": sector,
                "Score": 0.0, "Rating": "⚪ Hold Off", "Price": 0,
                "Mkt Cap ($B)": 0, "P/E": "—", "Fwd P/E": "—", "PEG": "—",
                "Div Yield %": 0, "Beta": 1.0, "52w Low": 0, "52w High": 0,
                "% Off High": 0, "EPS Growth %": 0,
                "DCF Upside %": None, "DCF Intrinsic": None,
                "Owned": ticker in owned_tickers, "Div Focused": False,
                "Note": "", "Rationale": f"Fetch error: {e}",
            }

    # Build task list
    tasks = []
    for sector, stocks in universe.items():
        for s in stocks:
            tasks.append((s["ticker"], sector, s))

    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_fetch_one, t, sec, meta): t for t, sec, meta in tasks}
        for future in as_completed(futures):
            results.append(future.result())

    df = pd.DataFrame(results)
    if df.empty:
        return df

    df = df.sort_values("Score", ascending=False).reset_index(drop=True)
    return df
