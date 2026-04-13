"""
app.py
------
Generational Wealth Portfolio Builder
Main Streamlit application — 4-tab layout.

Tab 1: Portfolio Setup & Wealth Projections
Tab 2: Stock Analysis (Forward DCF + Reverse DCF)
Tab 3: Portfolio Builder & Diversification
Tab 4: Watchlist & Client Report
"""

import sys
import subprocess
import os

# --- Direct Run Bootstrapper ---
if __name__ == "__main__":
    # Check if we are already inside a Streamlit process
    _inside_streamlit = False
    try:
        from streamlit.runtime import exists as _st_exists
        _inside_streamlit = _st_exists()
    except ImportError:
        pass

    if not _inside_streamlit:
        import shutil

        # 1. Notify new users to set up their secrets file
        if not os.path.exists("secrets.json"):
            if os.path.exists("secrets.json.example"):
                print("\n⚠️  No secrets.json found.")
                print("   Copy secrets.json.example → secrets.json and fill in your API key.")
                print("   The app will still launch — AI features will be disabled until configured.\n")

        # 2. Install / sync dependencies
        print("📦 Checking / updating dependencies...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "-q"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            print("❌  Dependency installation failed. See error below:")
            print(result.stderr)
            sys.exit(1)

        # 3. Launch Streamlit — forward any extra CLI arguments (e.g. --server.port)
        print("🚀 Launching Generational Wealth Portfolio Builder...")
        extra_args = sys.argv[1:]  # pass-through any user-supplied flags
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", sys.argv[0]] + extra_args
        )
        sys.exit()
# ------------------------------

import streamlit as st
import pandas as pd
import numpy as np

# ── Page config (must be first) ───────────────────────────────────────────────
st.set_page_config(
    page_title="Generational Wealth Builder",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Imports ───────────────────────────────────────────────────────────────────
from data.fetcher import (
    fetch_stock_data, fetch_risk_free_rate, fetch_beta_from_returns,
    fetch_price_history, batch_fetch_metrics, auto_scan_universe
)
from data.sec_edgar import fetch_latest_10k_url, extract_10k_text
from data.mpt_engine import calculate_mpt, calculate_portfolio_historical_metrics
from models.ai_analyst import analyze_10k_risks
from models.dcf import ForwardDCF, DCFInputs, dcf_inputs_from_fetch
from models.reverse_dcf import ReverseDCF
from models.projections import WealthProjection, format_currency
from models.portfolio import (
    BUFFETT_UNIVERSE, SECTOR_TARGETS, ALL_BUFFETT_TICKERS,
    Portfolio, Position, ticker_to_sector, generate_suggestions
)
from ui.components import (
    inject_css, page_header, section_header, metric_card,
    valuation_badge, info_box, score_ring, app_header
)
from ui.charts import (
    projection_area_chart, projection_bar_chart,
    fcff_waterfall_chart, sensitivity_heatmap, valuation_gauge,
    sector_donut, sector_deviation_bar, price_history_chart,
    portfolio_projection_chart, per_position_projection_chart,
    dividend_income_chart, holdings_treemap,
    portfolio_stacked_projection, milestone_bar_chart,
    efficient_frontier_chart
)

# ── CSS ───────────────────────────────────────────────────────────────────────
inject_css()
app_header()

# ── Session state init ────────────────────────────────────────────────────────
if "portfolio" not in st.session_state:
    st.session_state.portfolio = Portfolio(risk_profile="Balanced (Buffett-Style)")
    
# Legacy Data Scrubber: Guarantee absolute strict mathematical dividends by querying deterministic fetcher
if hasattr(st.session_state, "portfolio"):
    from data.fetcher import fetch_stock_data
    for p in st.session_state.portfolio.positions:
        # Re-sync memory position directly from the hardened API pipeline
        try:
            live = fetch_stock_data(p.ticker)
            if live and "dividend_yield" in live:
                p.dividend_yield = live["dividend_yield"]
        except Exception:
            pass

if "watchlist" not in st.session_state:
    st.session_state.watchlist: list = []

import json
import os

SECRETS_FILE = "secrets.json"

def load_secrets():
    if os.path.exists(SECRETS_FILE):
        try:
            with open(SECRETS_FILE, "r") as f:
                return json.load(f)
        except:
            pass
    return {}

def save_secrets(secrets):
    with open(SECRETS_FILE, "w") as f:
        json.dump(secrets, f, indent=4)

loaded_secrets = load_secrets()

# AI Settings Persistence
if "llm_api_key" not in st.session_state:
    st.session_state.llm_api_key = loaded_secrets.get("llm_api_key", "")
if "llm_base_url" not in st.session_state:
    st.session_state.llm_base_url = loaded_secrets.get("llm_base_url", "")
if "llm_model" not in st.session_state:
    st.session_state.llm_model = loaded_secrets.get("llm_model", "")
if "dcf_results_cache" not in st.session_state:
    st.session_state.dcf_results_cache: dict = {}

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊  Portfolio Projections",
    "🔬  Stock Analysis (DCF)",
    "🏗️  Portfolio Builder",
    "📋  Watchlist & Reports",
    "⚙️  API Settings"
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PORTFOLIO PROJECTIONS (portfolio-driven)
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    page_header(
        "Portfolio Projections",
        "Stock-level compounding · DRIP reinvestment · 30-year wealth forecast for your actual holdings."
    )

    _port = st.session_state.portfolio
    _has_positions = bool(_port.positions)

    # ── Shared assumptions sidebar-style panel ──
    st.markdown("")
    
    # ── Growth Assumption Switcher ──
    t1_growth_mode = st.radio(
        "Growth Assumption Mode", 
        ["Dynamic Portfolio Return (Historical & Sharpe)", "Manual Assumption"],
        horizontal=True,
        help="Dynamic calculates your current portfolio's specific historical return and trims it based on the Portfolio Sharpe Ratio."
    )
    
    pp_col1, pp_col2, pp_col3, pp_col4 = st.columns(4)
    with pp_col1:
        if t1_growth_mode == "Manual Assumption":
            manual_price_return = st.slider(
                "Price Return (% / yr)",
                min_value=3.0, max_value=20.0, value=9.0, step=0.5,
                key="t1_price_return",
                help="Expected annual capital appreciation. DRIP yield is added PER STOCK from live data."
            ) / 100.0
            t1_price_return = manual_price_return
        else:
            t1_price_return = 0.09 # Will be overwritten if portfolio exists
            st.info("Using Dynamic Return (Calculated Below)")
            
    with pp_col2:
        t1_horizon = st.slider(
            "Horizon (years)", min_value=5, max_value=50, value=30, step=5,
            key="t1_horizon"
        )
    with pp_col3:
        t1_contrib = st.number_input(
            "Annual Contribution ($)",
            min_value=0, value=25_000, step=1_000, key="t1_contrib",
            help="Invested each year, distributed across your holdings by portfolio weight."
        )
    with pp_col4:
        t1_contrib_growth = st.slider(
            "Contribution Growth (% / yr)",
            min_value=0.0, max_value=10.0, value=3.0, step=0.5,
            key="t1_contrib_growth"
        ) / 100.0

    st.divider()

    if _has_positions:
        # ──────────────────────────────────────────────────
        # MODE A: Actual portfolio projections
        # ──────────────────────────────────────────────────
        section_header("📈 Your Portfolio — Stock-by-Stock Projections")
        
        # ── Dynamic Return Calculation ──
        if t1_growth_mode == "Dynamic Portfolio Return (Historical & Sharpe)":
            tickers = [p.ticker for p in _port.positions]
            tv = _port.total_value
            weights = {p.ticker: p.current_value / tv for p in _port.positions} if tv > 0 else {t: 1.0/len(tickers) for t in tickers}
            
            with st.spinner("Analyzing historical returns & Sharpe ratio..."):
                metrics = calculate_portfolio_historical_metrics(tickers, weights)
            
            p_hist_ret = metrics["return"]
            p_sharpe = metrics["sharpe"]
            
            # Apply our exact math rule
            t1_price_return = p_hist_ret * min(1.0, max(0.5, p_sharpe))
            
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric("Portfolio Historical Return", f"{p_hist_ret*100:.2f}%")
            with c2:
                st.metric("Portfolio Sharpe Ratio", f"{p_sharpe:.2f}")
            with c3:
                st.metric("Risk-Adjusted Expected Return", f"{t1_price_return*100:.2f}%")
                
            info_box(
                f"Projecting **{len(_port.positions)} positions** using your portfolio's exact historical return ("
                f"{p_hist_ret*100:.2f}%) dynamically scaled by a confidence penalty derived from its Sharpe Ratio "
                f"({p_sharpe:.2f}), resulting in a final assumed rate of **{t1_price_return*100:.2f}%**. "
                "Each stock's individual DRIP yield is still added on top.",
                icon="📊", accent="#8b5cf6"
            )
        else:
            info_box(
                f"Projecting **{len(_port.positions)} positions** ({', '.join(p.ticker for p in _port.positions[:6])}"
                f"{', ...' if len(_port.positions) > 6 else ''}). "
                "Each stock compounds at the manual price return above PLUS **its own actual dividend yield** (DRIP). "
                "Annual contributions are allocated proportionally.",
                icon="📀", accent="#10b981"
            )

        # ── Portfolio-level summary ──
        _tv   = _port.total_value
        _cost = _port.total_cost_basis
        _pnl  = _port.total_unrealized_pnl
        _div  = _port.annual_dividend_income

        # Project to key milestones using portfolio stacked model
        def _proj_total(yrs):
            total = _tv
            c = float(t1_contrib)
            tv_copy = _tv
            weights = {p.ticker: p.current_value / _tv for p in _port.positions}
            running = {p.ticker: p.current_value for p in _port.positions}
            for yr in range(1, yrs + 1):
                for p in _port.positions:
                    running[p.ticker] += c * weights[p.ticker]
                    running[p.ticker] *= (1 + t1_price_return + p.dividend_yield)
                c *= (1 + t1_contrib_growth)
            return sum(running.values())

        ms5  = _proj_total(5)
        ms10 = _proj_total(10)
        ms20 = _proj_total(20)
        ms_h = _proj_total(t1_horizon)

        hm1, hm2, hm3, hm4, hm5 = st.columns(5)
        with hm1:
            st.metric("Current Value",    f"${_tv:,.0f}")
        with hm2:
            st.metric("5yr Projection",   f"${ms5:,.0f}",
                      delta=f"+{ms5/_tv-1:.0%}" if _tv > 0 else None)
        with hm3:
            st.metric("10yr Projection",  f"${ms10:,.0f}",
                      delta=f"+{ms10/_tv-1:.0%}" if _tv > 0 else None)
        with hm4:
            st.metric("20yr Projection",  f"${ms20:,.0f}",
                      delta=f"+{ms20/_tv-1:.0%}" if _tv > 0 else None)
        with hm5:
            st.metric(f"{t1_horizon}yr Projection", f"${ms_h:,.0f}",
                      delta=f"+{ms_h/_tv-1:.0%}" if _tv > 0 else None)

        # ── Stacked area (each stock over time) ──
        st.plotly_chart(
            portfolio_stacked_projection(
                _port.positions,
                years=t1_horizon,
                price_return=t1_price_return,
                annual_contribution=float(t1_contrib),
                contribution_growth=t1_contrib_growth,
            ),
            use_container_width=True
        )

        # ── Milestone stacked bars ──
        st.plotly_chart(
            milestone_bar_chart(_port.positions, [5, 10, 20, t1_horizon],
                                price_return=t1_price_return),
            use_container_width=True
        )

        # ── Per-position projection table ──
        st.divider()
        section_header("📊 Per-Stock Projection Detail")
        proj_rows = []
        for p in _port.positions:
            total_ret = t1_price_return + p.dividend_yield
            proj_rows.append({
                "Ticker":           p.ticker,
                "Name":             p.name,
                "Sector":           p.sector.split(' ',1)[1] if ' ' in p.sector else p.sector,
                "Current Value":    f"${p.current_value:,.0f}",
                "DRIP Yield":       f"{p.dividend_yield*100:.2f}%",
                "Total Return/yr":  f"{total_ret*100:.1f}%",
                "5yr Value":        f"${p.projected_value(5,  total_ret):,.0f}",
                "10yr Value":       f"${p.projected_value(10, total_ret):,.0f}",
                "20yr Value":       f"${p.projected_value(20, total_ret):,.0f}",
                f"{t1_horizon}yr Value": f"${p.projected_value(t1_horizon, total_ret):,.0f}",
                "Cumul. Div 30yr":  f"${p.projected_dividends_cumulative(30, t1_price_return):,.0f}",
                "DCF Upside":       f"{p.dcf_upside_pct:+.1f}%" if p.dcf_upside_pct else "—",
            })
        st.dataframe(pd.DataFrame(proj_rows), use_container_width=True, hide_index=True)

        info_box(
            "💡 **Tip:** Run a DCF on any stock in the **Stock Analysis** tab to get a more accurate "
            "intrinsic value. The result automatically upgrades the DCF Upside column above and "
            "improves the **Portfolio Builder** suggestion scores.",
            icon="🔗", accent="#8b5cf6"
        )

        # ── Dividend income breakdown ──
        st.divider()
        section_header("💰 Dividend Income Breakdown")
        dc1, dc2, dc3 = st.columns(3)
        with dc1:
            st.metric("Annual Dividend Income", f"${_div:,.0f}")
        with dc2:
            blended_yield = _div / _tv * 100 if _tv > 0 else 0
            st.metric("Blended Yield", f"{blended_yield:.2f}%")
        with dc3:
            div_30yr = sum(p.projected_dividends_cumulative(30, t1_price_return)
                           for p in _port.positions)
            st.metric("Cumul. Dividends (30yr)", f"${div_30yr:,.0f}")
        st.plotly_chart(dividend_income_chart(_port.positions), use_container_width=True)

    else:
        # ──────────────────────────────────────────────────
        # MODE B: No portfolio yet — generic wealth planner
        # ──────────────────────────────────────────────────
        info_box(
            "👆 **Add stocks in the Portfolio Builder tab first** to see projections for your actual holdings. "
            "Until then, use the planning tool below to model a generic wealth scenario.",
            icon="🔗", accent="#f59e0b"
        )
        st.markdown("➡️ **Click the `🏗️ Portfolio Builder` tab above to add your first stock.**")

        section_header("📅 Wealth Planning Scenario (Generic)")
        gen_col, _, res_col = st.columns([1, 0.05, 2])
        with gen_col:
            initial_capital = st.number_input(
                "Initial Investment ($)", min_value=0, value=100_000, step=5_000
            )
            gen_contrib = st.number_input(
                "Annual Contribution ($)", min_value=0, value=25_000, step=1_000
            )
            gen_div = st.slider("Portfolio Dividend Yield (% / yr)",
                                0.0, 8.0, 2.0, 0.25) / 100.0

        proj = WealthProjection(
            initial_capital=initial_capital,
            annual_contribution=gen_contrib,
            contribution_growth_rate=t1_contrib_growth,
            expected_return_rate=t1_price_return,
            dividend_yield=gen_div,
            years=t1_horizon,
        )
        result = proj.project()

        with res_col:
            section_header("📊 Projection Results")
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.metric("Final Value", format_currency(result.final_portfolio_value))
            with m2:
                st.metric("Total Invested", format_currency(result.total_invested))
            with m3:
                st.metric("Wealth Created", format_currency(result.total_gain))
            with m4:
                st.metric("CAGR", f"{result.cagr:.1%}")
            if result.drip_contribution > 0:
                info_box(
                    f"💧 DRIP adds **{format_currency(result.drip_contribution)}** over {t1_horizon} years.",
                    icon="", accent="#10b981"
                )
            st.plotly_chart(projection_area_chart(result.df), use_container_width=True)
            st.plotly_chart(projection_bar_chart(result.df), use_container_width=True)

        st.divider()
        section_header("📅 Year-by-Year Breakdown")
        display_df = result.df.copy()
        display_df["Annual Contribution"] = display_df["Annual Contribution"].apply(lambda x: f"${x:,.0f}")
        display_df["Cumulative Invested"] = display_df["Cumulative Invested"].apply(lambda x: f"${x:,.0f}")
        display_df["Portfolio Value"]     = display_df["Portfolio Value"].apply(lambda x: f"${x:,.0f}")
        display_df["Total Gain"]          = display_df["Total Gain"].apply(lambda x: f"${x:,.0f}")
        display_df["Gain %"]              = display_df["Gain %"].apply(lambda x: f"{x:.1f}%")
        st.dataframe(display_df[["Year", "Calendar Year", "Annual Contribution",
                                  "Cumulative Invested", "Portfolio Value",
                                  "Total Gain", "Gain %"]],
                     use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — STOCK ANALYSIS (DCF)
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    page_header(
        "Stock Analysis — DCF Valuation",
        "Forward DCF (intrinsic value) + Reverse DCF (what growth the market is pricing in)."
    )

    # ── Ticker selection ──
    col_ticker, col_preset = st.columns([2, 2])
    with col_ticker:
        ticker_input = st.text_input("Enter Ticker Symbol", value="", placeholder="e.g. AAPL, KO, BRK-B")
    with col_preset:
        preset_options = ["— Select from Buffett Universe —"] + [
            f"{s['ticker']} — {s['name']}"
            for stocks in BUFFETT_UNIVERSE.values()
            for s in stocks
        ]
        preset = st.selectbox("Or pick from Buffett Universe", preset_options)
        if preset != "— Select from Buffett Universe —":
            ticker_input = preset.split(" — ")[0]

    run_dcf = st.button("🔍  Run DCF Analysis", type="primary")

    if run_dcf and ticker_input:
        ticker = ticker_input.strip().upper()

        with st.spinner(f"Fetching financial data for {ticker}…"):
            raw = fetch_stock_data(ticker)
            rfr = fetch_risk_free_rate()
            computed_beta = fetch_beta_from_returns(ticker)
            price_hist = fetch_price_history(ticker)

        if not raw["fetch_success"] or raw["current_price"] == 0:
            st.error(f"Could not retrieve data for **{ticker}**. Check the ticker symbol and try again.")
        else:
            st.success(f"✅ Data loaded for **{raw['name']}** ({ticker}) | {raw['sector']}")

            if raw["fetch_errors"]:
                with st.expander("⚠️ Data warnings (some fields may use defaults)"):
                    for err in raw["fetch_errors"]:
                        st.warning(err)

            # ── Price history ──
            if not price_hist.empty:
                st.plotly_chart(price_history_chart(price_hist, ticker), use_container_width=True)

            # ── Analyst Override Panel ──
            st.divider()
            section_header("🎛️  Analyst Input — Financial Data (Override As Needed)")

            info_box(
                "All values are auto-populated from Yahoo Finance. "
                "Override any field with your own estimates before running the DCF.",
                icon="✏️", accent="#f59e0b"
            )

            with st.expander("📜 Income Statement & Cash Flow", expanded=True):
                oc1, oc2, oc3 = st.columns(3)
                with oc1:
                    rev_o = st.number_input("Revenue ($B)", value=round(raw["revenue"]/1e9, 2), step=0.5)
                    cogs_o = st.number_input("COGS ($B)", value=round(raw["cogs"]/1e9, 2), step=0.5)
                    sgna_o = st.number_input("SG&A ($B)", value=round(raw["sgna"]/1e9, 2), step=0.1)
                with oc2:
                    rnd_o = st.number_input("R&D ($B)", value=round(raw["rnd"]/1e9, 2), step=0.1)
                    ebit_o = st.number_input("EBIT ($B)", value=round(raw["ebit"]/1e9, 2), step=0.1)
                    int_exp_o = st.number_input("Interest Expense ($B)", value=round(raw["interest_expense"]/1e9, 3), step=0.05)
                with oc3:
                    da_o = st.number_input("D&A ($B)", value=round(raw["da"]/1e9, 2), step=0.1)
                    capex_o = st.number_input("CapEx ($B)", value=round(raw["capex"]/1e9, 2), step=0.1)
                    tax_o = st.number_input("Tax Rate (%)", value=round(raw["tax_rate"]*100, 1), step=0.5) / 100

            with st.expander("🏦 Balance Sheet"):
                bc1, bc2 = st.columns(2)
                with bc1:
                    cash_o = st.number_input("Cash ($B)", value=round(raw["cash"]/1e9, 2), step=0.5)
                    debt_o = st.number_input("Total Debt ($B)", value=round(raw["total_debt"]/1e9, 2), step=0.5)
                with bc2:
                    ca_o = st.number_input("Current Assets ($B)", value=round(raw["current_assets"]/1e9, 2), step=0.5)
                    cl_o = st.number_input("Current Liabilities ($B)", value=round(raw["current_liabilities"]/1e9, 2), step=0.5)

            with st.expander("📐 Growth Rate Assumptions"):
                gr1, gr2, gr3 = st.columns(3)
                with gr1:
                    rev_g = st.number_input("Revenue Growth (%)", value=round(raw["revenue_growth"]*100, 1), step=0.5) / 100
                    cogs_g = st.number_input("COGS Growth (%)", value=round(raw["cogs_growth"]*100, 1), step=0.5) / 100
                with gr2:
                    sgna_g = st.number_input("SG&A Growth (%)", value=round(raw["sgna_growth"]*100, 1), step=0.5) / 100
                    rnd_g = st.number_input("R&D Growth (%)", value=round(raw["rnd_growth"]*100, 1), step=0.5) / 100
                with gr3:
                    capex_g = st.number_input("CapEx Growth (%)", value=round(raw["capex_growth"]*100, 1), step=0.5) / 100
                    da_g = st.number_input("D&A Growth (%)", value=round(raw["da_growth"]*100, 1), step=0.5) / 100

            with st.expander("⚖️ WACC & Valuation Parameters"):
                wp1, wp2, wp3 = st.columns(3)
                with wp1:
                    beta_o = st.number_input("Beta", value=round(computed_beta, 2), step=0.05,
                                             help="Calculated via 5-yr weekly regression vs S&P 500.")
                    rfr_o = st.number_input("Risk-Free Rate (%)", value=round(rfr*100, 2), step=0.1,
                                            help="10Y US Treasury yield (auto-fetched).") / 100
                with wp2:
                    erp_o = st.number_input("Equity Risk Premium (%)", value=4.5, step=0.1,
                                            help="Damodaran's implied ERP for US market.") / 100
                    tg_o = st.number_input("Terminal Growth Rate (%)", value=2.5, min_value=0.0, max_value=5.0, step=0.1) / 100
                with wp3:
                    proj_years = st.number_input("Projection Years", value=10, min_value=5, max_value=20, step=1)
                    mve_o = st.number_input("Market Value Equity ($B)",
                                            value=round(raw["market_cap"]/1e9, 1), step=1.0)
                    mvd_o = st.number_input("Market Value Debt ($B)",
                                            value=round(raw["total_debt"]/1e9, 1), step=0.5)

            # ── Build DCF inputs ──
            dcf_inp = DCFInputs(
                ticker=ticker,
                revenue=rev_o*1e9, cogs=cogs_o*1e9, sgna=sgna_o*1e9,
                rnd=rnd_o*1e9, ebit=ebit_o*1e9, interest_expense=int_exp_o*1e9,
                tax_rate=tax_o,
                cash=cash_o*1e9, total_debt=debt_o*1e9,
                current_assets=ca_o*1e9, current_liabilities=cl_o*1e9,
                da=da_o*1e9, capex=capex_o*1e9,
                revenue_growth=rev_g, cogs_growth=cogs_g,
                sgna_growth=sgna_g, rnd_growth=rnd_g,
                capex_growth=capex_g, da_growth=da_g,
                beta=beta_o, risk_free_rate=rfr_o,
                equity_risk_premium=erp_o,
                market_value_equity=mve_o*1e9, market_value_debt=mvd_o*1e9,
                terminal_growth_rate=tg_o,
                projection_years=int(proj_years),
                shares_outstanding=raw["shares_outstanding"],
                current_price=raw["current_price"],
            )

            # ── Run Forward DCF ──
            st.divider()
            section_header("🎯 Forward DCF Results")

            with st.spinner("Running DCF model…"):
                dcf_calc = ForwardDCF(dcf_inp)
                dcf_res = dcf_calc.calculate()

            # Save to session for portfolio tab
            st.session_state.dcf_results_cache[ticker] = {
                "name": raw["name"],
                "sector": raw["sector"],
                "upside_pct": dcf_res.upside_pct,
                "intrinsic": dcf_res.intrinsic_value_per_share,
                "price": dcf_res.current_price,
                "wacc": dcf_res.wacc,
                "div_yield": raw["dividend_yield"],
                "beta": beta_o,
            }

            # ── Metric row ──
            r1, r2, r3, r4, r5 = st.columns(5)
            with r1:
                st.metric("Current Price", f"${dcf_res.current_price:.2f}")
            with r2:
                st.metric("Intrinsic Value", f"${dcf_res.intrinsic_value_per_share:.2f}")
            with r3:
                color = "normal" if dcf_res.upside_pct > 0 else "inverse"
                st.metric("Upside / Downside", f"{dcf_res.upside_pct:+.1f}%")
            with r4:
                st.metric("WACC", f"{dcf_res.wacc:.2%}")
            with r5:
                st.metric("Margin of Safety", f"{dcf_res.margin_of_safety:.1f}%")
                
            # ── Safety Floor Warnings ──
            if getattr(dcf_inp, "beta_floored", False):
                st.warning("⚠️ **Algorithmic Safety Flag**: The raw API Beta for this asset is dangerously low (< 0.20). This indicates a data anomaly or highly unusual instrument. It will be excluded from automated recommendations.", icon="🛑")
            if getattr(dcf_res, "wacc_floored", False):
                st.warning("⚠️ **WACC Constraint Engaged**: The required risk hurdle rate was mathematically floored to a 6.5% minimum to prevent terminal denominator crashes.", icon="🛑")

            val_col, gauge_col = st.columns([1, 1])
            with val_col:
                st.markdown("**Valuation Assessment**")
                valuation_badge(dcf_res.valuation_label)
                st.markdown(f"""
                | Metric | Value |
                |--------|-------|
                | Beta | {dcf_res.beta:.2f} |
                | Cost of Equity | {dcf_res.cost_of_equity:.2%} |
                | Cost of Debt | {dcf_res.cost_of_debt:.2%} |
                | Credit Rating | {dcf_res.company_rating} |
                | Enterprise Value | {format_currency(dcf_res.enterprise_value)} |
                | Equity Value | {format_currency(dcf_res.equity_value)} |
                | PV of FCFFs | {format_currency(dcf_res.pv_fcff)} |
                | PV of Terminal | {format_currency(dcf_res.pv_terminal)} |
                """)
            with gauge_col:
                st.plotly_chart(valuation_gauge(dcf_res.upside_pct, ticker), use_container_width=True)

            # ── FCF projections chart ──
            st.plotly_chart(fcff_waterfall_chart(
                dcf_res.fcff_projections, dcf_res.current_price,
                dcf_res.intrinsic_value_per_share, ticker
            ), use_container_width=True)

            # ── Sensitivity heatmap ──
            if dcf_res.sensitivity_table is not None:
                st.plotly_chart(
                    sensitivity_heatmap(dcf_res.sensitivity_table, dcf_res.current_price),
                    use_container_width=True
                )

            # ── Reverse DCF ──
            st.divider()
            section_header("🔄 Reverse DCF — What Is the Market Pricing In?")

            info_box(
                "Reverse DCF solves backwards: given today's stock price, what revenue growth "
                "rate must the company sustain over the next 10 years to justify this valuation? "
                "Compare this to historical growth — if it's unrealistic, the stock may be overvalued.",
                icon="🔍", accent="#8b5cf6"
            )

            rev_col1, rev_col2 = st.columns(2)

            rdcf = ReverseDCF(dcf_inp, wacc=dcf_res.wacc)

            with rev_col1:
                st.markdown("#### Simple (Single-Stage)")
                with st.spinner("Solving…"):
                    simple_result = rdcf.solve_simple(n_years=int(proj_years))

                if simple_result.converged:
                    st.metric("Implied Growth Rate", f"{simple_result.implied_growth_rate:.2%}")
                    st.metric("Historical Growth Rate", f"{dcf_inp.revenue_growth:.2%}")
                    st.info(simple_result.realism_flag)
                    info_box(simple_result.interpretation, icon="📖", accent="#8b5cf6")
                else:
                    st.warning(simple_result.interpretation)

            with rev_col2:
                st.markdown("#### Two-Stage (High Growth → Terminal)")
                ts_terminal = st.number_input(
                    "Terminal Growth Rate for 2-Stage (%)",
                    value=2.5, min_value=0.0, max_value=5.0, step=0.25,
                    key="ts_tg"
                ) / 100
                ts_years = st.number_input(
                    "High-Growth Phase (years)",
                    value=10, min_value=3, max_value=20, step=1,
                    key="ts_years"
                )
                with st.spinner("Solving…"):
                    two_stage_result = rdcf.solve_two_stage(
                        terminal_growth=ts_terminal,
                        high_growth_years=int(ts_years)
                    )
                if two_stage_result.converged:
                    st.metric("Implied Stage-1 Growth", f"{two_stage_result.implied_growth_rate:.2%}")
                    st.metric("Historical Growth Rate", f"{dcf_inp.revenue_growth:.2%}")
                    st.info(two_stage_result.realism_flag)
                    info_box(two_stage_result.interpretation, icon="📖", accent="#8b5cf6")
                else:
                    st.warning(two_stage_result.interpretation)

            # ── Add to watchlist ──
            st.divider()
            if st.button(f"+ Add {ticker} to Watchlist"):
                if ticker not in st.session_state.watchlist:
                    st.session_state.watchlist.append(ticker)
                    st.success(f"✅ {ticker} added to watchlist")
                else:
                    st.info(f"{ticker} is already in your watchlist.")

            # ── 🤖 SEC 10-K AI Analyst ──
            st.divider()
            section_header("🤖 SEC 10-K AI Analyst")
            st.markdown(
                "Cross-reference your quantitative DCF valuation logically against the latest "
                "legally mandated **Risk Factors** pulled directly from the SEC EDGAR government database. "
                "*(Update your AI Provider in the **⚙️ API Settings** tab).* "
            )

            if st.session_state.llm_api_key:
                with st.spinner("1/3 Querying SEC Data..."):
                    sec_url = fetch_latest_10k_url(ticker)
                
                if not sec_url:
                    st.error(f"Could not locate a recent 10-K for {ticker} on SEC EDGAR.")
                else:
                    with st.spinner("2/3 Scraping 200+ page HTML document..."):
                        raw_text = extract_10k_text(sec_url)
                    
                    if not raw_text:
                        st.warning("Located 10-K, but struggled to extract readable text.")
                    else:
                        with st.spinner(f"3/3 Translating 10-K narrative using {st.session_state.llm_model}..."):
                            final_analysis = analyze_10k_risks(
                                raw_text,
                                api_key=st.session_state.llm_api_key,
                                base_url=st.session_state.llm_base_url,
                                model_name=st.session_state.llm_model
                            )
                        
                        st.success(f"Successfully processed [Official 10-K Source Document]({sec_url})")
                        st.markdown("### Executive Risk Summary")
                        info_box(final_analysis, icon="⚠️", accent="#ef4444")
            else:
                st.info("💡 **Pro-Tip:** Setup your Llama 4 API key located in the **⚙️ API Settings** tab to automatically generate SEC 10-K Qualitative Risk Reports alongside your DCF calculations!")

    elif run_dcf and not ticker_input:
        st.warning("Please enter a ticker symbol or select from the Buffett Universe.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PORTFOLIO BUILDER v2 (shares-based, smart suggestions)
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    page_header(
        "Portfolio Builder",
        "Shares-based holdings · Smart capital deployment · Tiered rebalancing intelligence."
    )

    port: Portfolio = st.session_state.portfolio
    YFINANCE_SECTOR_MAP = {
        "Financial Services": "🏦 Financial & Banking",
        "Consumer Defensive": "🛒 Consumer Staples",
        "Technology":         "💻 Technology",
        "Energy":             "⚡ Energy & Utilities",
        "Utilities":          "⚡ Energy & Utilities",
        "Industrials":        "🏭 Industrials & Infra",
        "Healthcare":         "💊 Healthcare",
        "Financial":          "💳 Payments & Finance",
        "Real Estate":        "🏠 Real Estate (REITs)",
    }

    # ── Risk profile & available cash ──
    rp_col, cash_col, contrib_col = st.columns(3)
    with rp_col:
        profiles = list(SECTOR_TARGETS.keys())
        new_profile = st.selectbox("Risk Profile", profiles,
                                    index=profiles.index(port.risk_profile))
        if new_profile != port.risk_profile:
            port.risk_profile = new_profile
    with cash_col:
        
        # Override UI input cleanly on reruns triggered by deploy actions
        if "_cash_override" in st.session_state:
            st.session_state["cash_input_ui"] = st.session_state.pop("_cash_override")
        
        # Sync backend to UI if initialization is needed
        if "cash_input_ui" not in st.session_state:
            st.session_state["cash_input_ui"] = int(port.available_cash)
            
        def _sync_cash():
            port.available_cash = float(st.session_state["cash_input_ui"])

        st.number_input(
            "Available Cash to Deploy ($)",
            min_value=0, step=1000,
            key="cash_input_ui",
            on_change=_sync_cash,
            help="Lump-sum capital ready to invest right now."
        )
        
        # Ensure programmatic backend changes persist if not driven by UI
        port.available_cash = float(st.session_state["cash_input_ui"])
    with contrib_col:
        port_annual_contrib = st.number_input(
            "Annual Contribution ($)",
            min_value=0, value=25_000, step=1_000,
            help="Annual additions — used in projections and suggestion sizing."
        )

    # ── Auto-Deploy Cash (Diversification Magic Button) ──
    if port.available_cash >= 10:
        st.markdown("")
        info_box(
            f"**Action Required:** You have **${port.available_cash:,.0f}** in available cash! "
            "You can manually add positions below, or let the engine automatically deploy it to the highest-rated "
            "stocks in the sectors where you are currently most underweight (whole shares only).",
            icon="💵", accent="#10b981"
        )
        auto_col1, auto_col2 = st.columns([1, 4])
        with auto_col1:
            if st.button("🪄 Auto-Deploy Cash to Targets", type="primary", use_container_width=True):
                with st.spinner("Analyzing sector gaps & deploying cash to top value picks..."):
                    # Use existing suggestion engine
                    suggs = generate_suggestions(
                        portfolio=port,
                        available_cash=port.available_cash,
                        annual_contribution=0.0,
                        dcf_cache=st.session_state.dcf_results_cache,
                        n=15
                    )
                    
                    added_count = 0
                    for s in suggs:
                        deploy_amt = min(s.suggested_dollars, port.available_cash)
                        if deploy_amt >= 5.0:
                            # Fetch full live details (price, yield, beta)
                            d_live = fetch_stock_data(s.ticker)
                            
                            if d_live.get("beta_floored", False):
                                continue # Auto-skip dangerously low beta stocks
                                
                            live_price = d_live.get("current_price") or s.current_price
                            
                            if live_price > 0:
                                sector = ticker_to_sector(s.ticker)
                                if sector == "🌍 Diversified / BRK" and d_live.get("sector"):
                                    sector = YFINANCE_SECTOR_MAP.get(d_live["sector"], "🌍 Diversified / BRK")
                                    
                                actual_shares = int(deploy_amt // live_price)
                                if actual_shares > 0:
                                    new_pos = Position(
                                        ticker=s.ticker,
                                        name=s.name,
                                        sector=sector,
                                        shares=actual_shares,
                                        avg_cost_per_share=live_price,
                                        current_price=live_price,
                                        dividend_yield=d_live.get("dividend_yield", 0.0),
                                        beta=fetch_beta_from_returns(s.ticker) or 1.0,
                                        dcf_upside_pct=s.dcf_upside_pct,
                                        dcf_intrinsic=s.dcf_intrinsic,
                                    )
                                    port.add_position(new_pos)
                                    port.available_cash = max(0.0, port.available_cash - (actual_shares * live_price))
                                    added_count += 1
                                    if port.available_cash < 5.0:
                                        break

                    if added_count > 0:
                        st.session_state["_cash_override"] = int(port.available_cash)
                        st.balloons()
                        st.success(f"✅ Auto-deployed cash across {added_count} new optimal positions (using whole shares)! Your portfolio is now significantly better balanced.")
                        st.rerun()
                    else:
                        st.warning("Could not auto-deploy. Cash may be too low even for whole share allocations.")

    st.divider()

    # ────────────────────────────────────────────────────────────────────
    # ⭐ UNIVERSE SCANNER — One-click live recommendations
    # ────────────────────────────────────────────────────────────────────
    section_header("🔍 Universe Auto-Scanner — Live Recommendations")
    st.markdown(
        "Fetches **live market data** for all Buffett Universe stocks in parallel, "
        "scores each on DCF upside, dividend yield, sector need, P/E value, and "
        "52-week positioning. One click — full ranked table — instant portfolio add."
    )

    scan_col1, scan_col2, scan_col3 = st.columns([2, 2, 2])
    with scan_col1:
        scan_budget = st.number_input(
            "Budget to Deploy per Recommendation ($)",
            min_value=100, value=max(1000, int(port.available_cash or 10000)),
            step=500, key="scan_budget",
            help="Used to auto-calculate suggested share count for each pick."
        )
    with scan_col2:
        scan_filter = st.selectbox(
            "Filter by Rating",
            ["All", "🟢 Strong Buy", "🔵 Buy", "🟡 Watch", "✅ Held"],
            key="scan_filter"
        )
    with scan_col3:
        show_owned = st.checkbox("Show already-owned stocks", value=False, key="show_owned")

    scan_btn = st.button(
        "🔍  Scan All Universe Stocks (Live Data)",
        type="primary", key="scan_btn",
        help="Fetches live price, P/E, yield, 52w range for all ~23 Buffett universe stocks in parallel."
    )

    if scan_btn or "scan_results" in st.session_state:
        if scan_btn:
            with st.spinner("📡 Scanning universe… fetching live data for all stocks (30–60 sec)…"):
                scan_df = auto_scan_universe(
                    universe=BUFFETT_UNIVERSE,
                    owned_tickers={p.ticker for p in port.positions},
                    sector_actual=port.actual_sector_allocation,
                    sector_targets=port.targets,
                    dcf_cache=st.session_state.dcf_results_cache,
                    total_portfolio_value=port.total_value,
                )
            st.session_state["scan_results"] = scan_df
            st.session_state["scan_budget_used"] = scan_budget

        scan_df = st.session_state.get("scan_results", pd.DataFrame())
        budget_used = st.session_state.get("scan_budget_used", scan_budget)

        if not scan_df.empty:
            st.success(f"✅ Scanned **{len(scan_df)} stocks** — ranked by composite value score")

            # ── Summary metrics row ──
            not_owned = scan_df[~scan_df["Owned"]]
            strong_buys = not_owned[not_owned["Rating"] == "🟢 Strong Buy"]
            buys = not_owned[not_owned["Rating"] == "🔵 Buy"]
            avg_yield = not_owned["Div Yield %"].mean()

            sm1, sm2, sm3, sm4 = st.columns(4)
            with sm1:
                st.metric("🟢 Strong Buys", len(strong_buys))
            with sm2:
                st.metric("🔵 Buys", len(buys))
            with sm3:
                st.metric("💰 Avg Div Yield", f"{avg_yield:.2f}%")
            with sm4:
                top_pick = not_owned.iloc[0]["Ticker"] if not not_owned.empty else "—"
                st.metric("💡 Top Pick", top_pick)

            # ── Filter ──
            filtered = scan_df.copy()
            if not show_owned:
                filtered = filtered[~filtered["Owned"]]
            if scan_filter == "🟢 Strong Buy":
                filtered = filtered[filtered["Rating"] == "🟢 Strong Buy"]
            elif scan_filter == "🔵 Buy":
                filtered = filtered[filtered["Rating"] == "🔵 Buy"]
            elif scan_filter == "🟡 Watch":
                filtered = filtered[filtered["Rating"] == "🟡 Watch"]
            elif scan_filter == "✅ Held":
                filtered = filtered[filtered["Owned"] == True]

            # ── Recommendation cards ──
            st.markdown("---")
            st.markdown("### 🎯 Ranked Recommendations")

            for idx, row in filtered.iterrows():
                ticker   = row["Ticker"]
                price    = row["Price"]
                score    = row["Score"]
                rating   = row["Rating"]
                owned    = row["Owned"]
                suggested_shares = int(budget_used // price) if price > 0 else 0
                suggested_cost   = suggested_shares * price

                # Card color by rating
                if "🟢" in rating:
                    border_color = "#10b981"
                elif "🔵" in rating:
                    border_color = "#3b82f6"
                elif "🟡" in rating:
                    border_color = "#f59e0b"
                elif "✅" in rating:
                    border_color = "#6b7280"
                else:
                    border_color = "#374151"

                with st.expander(
                    f"{rating}  **{ticker}** — {row['Name']}  ·  "
                    f"Score: {score:.0f}/100  ·  "
                    f"${price:.2f}  ·  "
                    f"{row['Div Yield %']:.1f}% yield  ·  "
                    f"{'+' if (row['DCF Upside %'] or 0) > 0 else ''}{row['DCF Upside %']:.1f}% DCF" if row['DCF Upside %'] is not None
                    else f"{rating}  **{ticker}** — {row['Name']}  ·  Score: {score:.0f}/100  ·  ${price:.2f}",
                    expanded=(idx < 3 and not owned)
                ):
                    # Metrics row
                    c1, c2, c3, c4, c5, c6 = st.columns(6)
                    with c1:
                        st.metric("Price", f"${price:.2f}")
                    with c2:
                        st.metric("Div Yield", f"{row['Div Yield %']:.2f}%")
                    with c3:
                        pe_val = row['P/E']
                        st.metric("P/E", f"{pe_val}")
                    with c4:
                        st.metric("Beta", f"{row['Beta']:.2f}")
                    with c5:
                        st.metric("% Off 52w High", f"{row['% Off High']:.1f}%")
                    with c6:
                        if row["DCF Upside %"] is not None:
                            st.metric("DCF Upside", f"{row['DCF Upside %']:+.1f}%")
                        else:
                            st.metric("DCF Upside", "Not run")

                    # Rationale & note
                    st.markdown(f"💡 **Why:** {row['Rationale']}")
                    st.caption(f"📌 {row['Note']}  ·  Sector: {row['Sector']}  ·  "
                               f"Mkt Cap: ${row['Mkt Cap ($B)']:.1f}B  ·  "
                               f"52w: ${row['52w Low']:.2f} – ${row['52w High']:.2f}")

                    # Add to portfolio action
                    if not owned:
                        add_col_a, add_col_b, add_col_c = st.columns([2, 2, 2])
                        with add_col_a:
                            custom_shares = st.number_input(
                                f"Shares to buy ({ticker})",
                                min_value=0, value=int(suggested_shares),
                                step=1, key=f"shares_scan_{ticker}"
                            )
                        with add_col_b:
                            custom_cost = st.number_input(
                                f"Avg cost/share ({ticker})",
                                min_value=0.01,
                                value=round(price, 2),
                                step=0.01, key=f"cost_scan_{ticker}",
                                help="Pre-filled with live price. Adjust if buying at limit."
                            )
                        with add_col_c:
                            st.markdown("<br>", unsafe_allow_html=True)
                            if st.button(
                                f"➕ Add {custom_shares:.4f} shares — ${custom_shares * price:,.0f}",
                                key=f"add_scan_{ticker}", type="primary"
                            ):
                                d_live = fetch_stock_data(ticker)
                                sector = ticker_to_sector(ticker)
                                if sector == "🌍 Diversified / BRK" and d_live.get("sector"):
                                    sector = YFINANCE_SECTOR_MAP.get(d_live["sector"], "🌍 Diversified / BRK")
                                cache_e = st.session_state.dcf_results_cache.get(ticker, {})
                                new_pos = Position(
                                    ticker=ticker,
                                    name=row["Name"],
                                    sector=sector,
                                    shares=float(custom_shares),
                                    avg_cost_per_share=custom_cost,
                                    current_price=price,
                                    dividend_yield=row["Div Yield %"] / 100,
                                    beta=row["Beta"],
                                    dcf_upside_pct=row["DCF Upside %"] or 0.0,
                                    dcf_intrinsic=cache_e.get("intrinsic", 0.0),
                                )
                                port.add_position(new_pos)
                                port.available_cash = max(0, port.available_cash - custom_shares * custom_cost)
                                st.session_state["_cash_override"] = int(port.available_cash)
                                st.success(f"✅ Added {custom_shares} shares of {ticker} @ ${custom_cost:.2f}")
                                # Refresh scan to update Owned status
                                if "scan_results" in st.session_state:
                                    st.session_state["scan_results"].loc[
                                        st.session_state["scan_results"]["Ticker"] == ticker, "Owned"
                                    ] = True
                                    st.session_state["scan_results"].loc[
                                        st.session_state["scan_results"]["Ticker"] == ticker, "Rating"
                                    ] = "✅ Held"
                                st.rerun()
                    else:
                        st.info(f"✅ **{ticker}** is already in your portfolio.")

            # ── Full data table ──
            st.markdown("---")
            with st.expander("📊 Full Universe Data Table"):
                display_scan = filtered[[
                    "Ticker", "Name", "Score", "Rating", "Price",
                    "Div Yield %", "P/E", "Fwd P/E", "Beta",
                    "% Off High", "DCF Upside %", "Mkt Cap ($B)", "Owned"
                ]].copy()
                display_scan["Score"] = display_scan["Score"].apply(lambda x: f"{x:.0f}/100")
                display_scan["Price"] = display_scan["Price"].apply(lambda x: f"${x:.2f}")
                display_scan["DCF Upside %"] = display_scan["DCF Upside %"].apply(
                    lambda x: f"{x:+.1f}%" if x is not None else "—")
                st.dataframe(display_scan, use_container_width=True, hide_index=True)

    st.divider()

    # ── ADD POSITION ───────────────────────────────────────────────────────────
    section_header("➕ Add Position")
    info_box(
        "Enter a ticker and the number of shares you own (or plan to buy). "
        "The avg cost per share sets your cost basis — current price auto-fills from Yahoo Finance.",
        icon="📝", accent="#f59e0b"
    )

    ac1, ac2, ac3, ac4, ac5 = st.columns([2, 2, 1.5, 1.5, 1])
    with ac1:
        add_ticker = st.text_input("Ticker", placeholder="e.g. AAPL", key="add_ticker_v2")
    with ac2:
        preset_add = st.selectbox(
            "Or pick from Buffett Universe",
            ["— Select —"] + [
                f"{s['ticker']} — {s['name']}"
                for stocks_list in BUFFETT_UNIVERSE.values()
                for s in stocks_list
            ],
            key="preset_add_v2"
        )
        if preset_add != "— Select —":
            add_ticker = preset_add.split(" — ")[0]
    with ac3:
        add_shares = st.number_input("Shares Owned", min_value=0, value=10,
                                      step=1, key="add_shares")
    with ac4:
        add_cost = st.number_input("Avg Cost / Share ($)", min_value=0.0,
                                    value=0.0, step=1.0, key="add_cost",
                                    help="Your purchase price per share (cost basis). Leave 0 to use current price.")
    with ac5:
        st.markdown("<br>", unsafe_allow_html=True)
        add_btn = st.button("Add", type="primary", key="add_btn_v2")

    if add_btn and add_ticker and add_shares > 0:
        t = add_ticker.strip().upper()
        with st.spinner(f"Fetching {t}…"):
            d = fetch_stock_data(t)

        current_px = d.get("current_price", 0.0)
        cost_basis_px = add_cost if add_cost > 0 else current_px
        sector = ticker_to_sector(t)
        if sector == "🌍 Diversified / BRK" and d.get("sector"):
            sector = YFINANCE_SECTOR_MAP.get(d["sector"], "🌍 Diversified / BRK")

        cache_entry = st.session_state.dcf_results_cache.get(t, {})
        pos = Position(
            ticker=t,
            name=d.get("name", t),
            sector=sector,
            shares=add_shares,
            avg_cost_per_share=cost_basis_px,
            current_price=current_px,
            dividend_yield=d.get("dividend_yield", 0.0),
            beta=d.get("beta", 1.0),
            dcf_upside_pct=cache_entry.get("upside_pct", 0.0),
            dcf_intrinsic=cache_entry.get("intrinsic", 0.0),
            revenue_growth=d.get("revenue_growth", 0.05),
        )
        port.add_position(pos)
        st.session_state["_cash_override"] = int(port.available_cash)
        st.success(
            f"✅ Added **{add_shares:,.0f} shares** of **{t}** "
            f"@ ${cost_basis_px:.2f}/share · Current value: ${pos.current_value:,.0f}"
        )
        st.rerun()

    st.divider()

    # ── HOLDINGS DASHBOARD ─────────────────────────────────────────────────────
    if port.positions:
        section_header("📁 Holdings Dashboard")

        # ── Portfolio-level summary metrics ──
        tv = port.total_value
        pnl = port.total_unrealized_pnl
        pnl_pct = port.total_unrealized_pnl_pct
        ann_div = port.annual_dividend_income

        sm1, sm2, sm3, sm4, sm5 = st.columns(5)
        with sm1:
            st.metric("Portfolio Value", f"${tv:,.0f}")
        with sm2:
            st.metric("Cost Basis", f"${port.total_cost_basis:,.0f}")
        with sm3:
            pnl_delta = f"{pnl_pct:+.1f}%"
            st.metric("Unrealized P&L", f"${pnl:+,.0f}", delta=pnl_delta)
        with sm4:
            st.metric("Annual Dividends", f"${ann_div:,.0f}")
        with sm5:
            st.metric("Positions", len(port.positions))

        # ── Holdings table ──
        hold_df = port.to_dataframe()
        # Format for display
        display_hold = pd.DataFrame({
            "Ticker":        hold_df["Ticker"],
            "Name":          hold_df["Name"],
            "Sector":        hold_df["Sector"],
            "Shares":        hold_df["Shares"].apply(lambda x: f"{x:,.2f}"),
            "Avg Cost":      hold_df["Avg Cost"].apply(lambda x: f"${x:.2f}"),
            "Price":         hold_df["Current Price"].apply(lambda x: f"${x:.2f}"),
            "Value":         hold_df["Current Value"].apply(lambda x: f"${x:,.0f}"),
            "Weight %":      hold_df["Weight %"].apply(lambda x: f"{x:.1f}%"),
            "P&L":           hold_df["Unrealized P&L"].apply(lambda x: f"${x:+,.0f}"),
            "P&L %":         hold_df["P&L %"].apply(lambda x: f"{x:+.1f}%"),
            "Ann. Div":      hold_df["Ann. Dividend"].apply(lambda x: f"${x:,.0f}"),
            "Div Yield":     hold_df["Div Yield %"].apply(lambda x: f"{x:.2f}%"),
            "Beta":          hold_df["Beta"].apply(lambda x: f"{x:.2f}"),
            "DCF Upside":    hold_df["DCF Upside %"].apply(
                                 lambda x: f"{x:+.1f}%" if x != 0 else "—"),
        })
        st.dataframe(display_hold, use_container_width=True, hide_index=True)

        # Remove position
        rem_col, _ = st.columns([2, 4])
        with rem_col:
            remove_ticker = st.selectbox(
                "Remove position", ["—"] + [p.ticker for p in port.positions],
                key="remove_v2"
            )
        if remove_ticker != "—":
            if st.button(f"🗑️ Remove {remove_ticker}", key="remove_btn_v2"):
                port.remove_position(remove_ticker)
                st.rerun()

        # ── Treemap ──
        st.plotly_chart(holdings_treemap(port.positions), use_container_width=True)

        # ── Sector analytics ──
        st.divider()
        section_header("🥧 Sector Diversification")

        div_score, div_alerts = port.diversification_score()
        sc1, sc2 = st.columns([1, 3])
        with sc1:
            score_ring(div_score)
            wm1, wm2 = st.columns(2)
            with wm1:
                st.metric("Wtd Beta", f"{port.weighted_beta:.2f}")
            with wm2:
                st.metric("Blended Yield", f"{port.annual_dividend_income / max(tv,1) * 100:.2f}%")
        with sc2:
            st.plotly_chart(sector_deviation_bar(
                port.actual_sector_allocation, port.targets), use_container_width=True)

        st.plotly_chart(sector_donut(
            port.actual_sector_allocation, port.targets), use_container_width=True)

        # ── Modern Portfolio Theory (MVO) ──
        st.divider()
        section_header("📈 Mean-Variance Optimization (MPT)")
        st.markdown(
            "Uses **Modern Portfolio Theory (Markowitz)** to find the mathematically optimal "
            "portfolio weights based on your holdings' historical covariance and forward-looking DCF expected returns."
        )
        
        if len(port.positions) < 2:
            st.info("You need at least 2 stocks in your portfolio to run Mean-Variance Optimization.")
        else:
            mpt_btn = st.button("🧮 Calculate Efficient Frontier & Optimal Weights", type="primary", use_container_width=True)
            if mpt_btn or "mpt_results" in st.session_state:
                if mpt_btn:
                    with st.spinner("Calculating Covariance Matrix and Maximum Sharpe ratio..."):
                        mpt_tickers = [p.ticker for p in port.positions]
                        dcf_returns = {p.ticker: p.dcf_upside_pct / 100 for p in port.positions if p.dcf_upside_pct != 0}
                        risk_free = fetch_risk_free_rate()
                        
                        from data.mpt_engine import calculate_mpt
                        res = calculate_mpt(mpt_tickers, dcf_returns, risk_free_rate=risk_free)
                        st.session_state["mpt_results"] = res
                
                mpt_result = st.session_state.get("mpt_results", {})
                if not mpt_result:
                    st.error("Could not calculate MPT. Ensure you have valid historical data available.")
                else:
                    st.plotly_chart(efficient_frontier_chart(mpt_result), use_container_width=True)
                    
                    mpt_c1, mpt_c2 = st.columns(2)
                    with mpt_c1:
                        info_box("### Tangency Portfolio\nYields the highest theoretical risk-adjusted return (Sharpe Ratio).", icon="🏅", accent="#10b981")
                        for t, w in zip(mpt_result["tickers"], mpt_result["w_tan"]):
                            if w > 0.01:
                                st.write(f"**{t}**: {w*100:.1f}%")
                                
                    with mpt_c2:
                        info_box("### Minimum Variance Portfolio\nMathematically lowest possible volatility.", icon="🛡️", accent="#3b82f6")
                        for t, w in zip(mpt_result["tickers"], mpt_result["w_mvp"]):
                            if w > 0.01:
                                st.write(f"**{t}**: {w*100:.1f}%")
                    
                    # ── REBALANCE BUTTONS ──
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("##### ⚖️ Rebalance Portfolio to Optimal Weights")
                    info_box(
                        "Redistribute your **existing portfolio value** so each position matches the computed optimal weights. "
                        "Share counts will be adjusted (whole shares only). No new cash is required — this rebalances what you already own.",
                        icon="🔄", accent="#f59e0b"
                    )
                    
                    rebal_col1, rebal_col2 = st.columns(2)
                    with rebal_col1:
                        apply_tan = st.button("🏅 Apply Tangency Weights", type="primary", use_container_width=True, key="apply_tan_weights")
                    with rebal_col2:
                        apply_mvp = st.button("🛡️ Apply Minimum Variance Weights", type="secondary", use_container_width=True, key="apply_mvp_weights")
                    
                    def _rebalance_to_weights(target_weights):
                        """Rebalance portfolio by adjusting shares to match target weight array."""
                        total_value = port.total_value + port.available_cash
                        changes_made = 0
                        
                        for t, w in zip(mpt_result["tickers"], target_weights):
                            pos = next((p for p in port.positions if p.ticker == t), None)
                            if pos is None or pos.current_price <= 0:
                                continue
                            
                            target_dollars = total_value * w
                            target_shares = int(target_dollars // pos.current_price)
                            
                            if target_shares != pos.shares:
                                # Cash impact: selling shares returns cash, buying consumes cash
                                delta_shares = target_shares - pos.shares
                                cash_delta = -delta_shares * pos.current_price  # negative = buying (costs cash), positive = selling (returns cash)
                                
                                pos.shares = max(0, target_shares)
                                port.available_cash = max(0.0, port.available_cash + cash_delta)
                                changes_made += 1
                        
                        return changes_made
                    
                    if apply_tan:
                        changes = _rebalance_to_weights(mpt_result["w_tan"])
                        if changes > 0:
                            st.session_state["_cash_override"] = int(port.available_cash)
                            st.balloons()
                            st.success(f"✅ Portfolio rebalanced to **Tangency (Max Sharpe)** weights! {changes} positions adjusted.")
                            st.rerun()
                        else:
                            st.info("Portfolio already matches tangency weights — no changes needed.")
                    
                    if apply_mvp:
                        changes = _rebalance_to_weights(mpt_result["w_mvp"])
                        if changes > 0:
                            st.session_state["_cash_override"] = int(port.available_cash)
                            st.balloons()
                            st.success(f"✅ Portfolio rebalanced to **Minimum Variance** weights! {changes} positions adjusted.")
                            st.rerun()
                        else:
                            st.info("Portfolio already matches minimum variance weights — no changes needed.")

                    # ── Deploy remaining cash proportionally ──
                    if port.available_cash >= 5.0:
                        st.markdown("<br>", unsafe_allow_html=True)
                        if st.button(f"🪄 Deploy ${port.available_cash:,.0f} Proportional to Tangency Weights", type="primary", use_container_width=True):
                            added = 0
                            initial_cash = port.available_cash
                            for t, w in zip(mpt_result["tickers"], mpt_result["w_tan"]):
                                if w > 0.005:  # At least 0.5% weight
                                    amt = initial_cash * w
                                    if amt >= 1.0 and port.available_cash >= amt:
                                        pos = next((p for p in port.positions if p.ticker == t), None)
                                        if pos and pos.current_price > 0:
                                            new_shares = int(amt // pos.current_price)
                                            if new_shares > 0:
                                                total_shares = pos.shares + new_shares
                                                cost_addition = new_shares * pos.current_price
                                                total_cost = (pos.shares * pos.avg_cost_per_share) + cost_addition
                                                pos.avg_cost_per_share = total_cost / total_shares
                                                pos.shares = total_shares
                                                port.available_cash = max(0.0, port.available_cash - cost_addition)
                                                added += 1
                                            
                            if added > 0:
                                st.session_state["_cash_override"] = int(port.available_cash)
                                st.balloons()
                                st.success("✅ Cash fully deployed across holdings tracking the mathematical tangency weights!")
                                st.rerun()

        # ── Dividend income chart ──
        st.divider()
        section_header("💰 Dividend Income by Position")
        st.plotly_chart(dividend_income_chart(port.positions), use_container_width=True, key="dividend_income_tab3")

        # ── Per-position projections ──
        st.divider()
        section_header("📈 Position-Level Projections")
        proj_return_rate = st.slider(
            "Assumed Price Return (% / yr)",
            min_value=3.0, max_value=18.0, value=9.0, step=0.5,
            key="proj_rate_v2"
        ) / 100.0

        info_box(
            "Projected values compound each position's current value at the assumed price return "
            "PLUS that stock's own dividend yield (DRIP). Numbers update instantly with the slider.",
            icon="📐", accent="#3b82f6"
        )

        st.plotly_chart(
            per_position_projection_chart(port.positions, years=[5, 10, 20, 30],
                                          price_return=proj_return_rate),
            use_container_width=True
        )

        # Horizontal detail table for 5/10/20/30
        proj_rows = []
        for p in port.positions:
            proj_rows.append({
                "Ticker": p.ticker,
                "Current Value": f"${p.current_value:,.0f}",
                "5yr": f"${p.projected_value(5,  proj_return_rate + p.dividend_yield):,.0f}",
                "10yr": f"${p.projected_value(10, proj_return_rate + p.dividend_yield):,.0f}",
                "20yr": f"${p.projected_value(20, proj_return_rate + p.dividend_yield):,.0f}",
                "30yr": f"${p.projected_value(30, proj_return_rate + p.dividend_yield):,.0f}",
                "Cumul. Div (30yr)": f"${p.projected_dividends_cumulative(30, proj_return_rate):,.0f}",
            })
        st.dataframe(pd.DataFrame(proj_rows), use_container_width=True, hide_index=True)

        # ── Aggregate portfolio projection ──
        st.divider()
        section_header("🏦 Aggregate Portfolio Projection")
        port_proj_df = port.project_aggregate(
            years=30,
            price_return=proj_return_rate,
            annual_contribution=port_annual_contrib,
            contribution_growth=0.03,
        )
        port_proj_5  = port_proj_df.loc[port_proj_df["Year"] == 5,  "Portfolio Value"].values
        port_proj_10 = port_proj_df.loc[port_proj_df["Year"] == 10, "Portfolio Value"].values
        port_proj_30 = port_proj_df.loc[port_proj_df["Year"] == 30, "Portfolio Value"].values

        ap1, ap2, ap3, ap4 = st.columns(4)
        with ap1:
            st.metric("Current Value", f"${tv:,.0f}")
        with ap2:
            st.metric("Projected (5yr)",  f"${port_proj_5[0]:,.0f}"  if len(port_proj_5)  else "—")
        with ap3:
            st.metric("Projected (10yr)", f"${port_proj_10[0]:,.0f}" if len(port_proj_10) else "—")
        with ap4:
            st.metric("Projected (30yr)", f"${port_proj_30[0]:,.0f}" if len(port_proj_30) else "—")

        st.plotly_chart(portfolio_projection_chart(port_proj_df), use_container_width=True)

        # ── REBALANCING INTELLIGENCE ───────────────────────────────────────────
        st.divider()
        section_header("⚖️ Rebalancing Intelligence & Auto-Deploy")
        
        # Define universal dashboard exclusion filter here so it cascades down to ALL sub-engines
        all_options = sorted([s["ticker"] for stocks_list in BUFFETT_UNIVERSE.values() for s in stocks_list])
        excluded_tickers = st.multiselect("Exclude specific tickers from all auto-suggestions (e.g., KHC)", all_options, key="exclude_sugg_global")

        total_deploy = port.available_cash + port_annual_contrib
        tier_colors = {"mild": "#f59e0b", "moderate": "#f97316", "severe": "#ef4444"}
        tier_icons  = {"mild": "🟡", "moderate": "🟠", "severe": "🔴"}

        if div_alerts:
            buy_suggestions = []
            trim_suggestions = []

            for alert in div_alerts:
                direction = alert["direction"]
                tier      = alert["tier"]
                sector    = alert["sector"]
                act       = alert["actual"]
                tgt       = alert["target"]
                gap_usd   = abs(tgt - act) * tv
                icon      = tier_icons[tier]

                if direction == "underweight":
                    # Recommend buying — find stocks in this sector not already owned, not excluded, and not low-beta
                    sector_picks = []
                    for s in BUFFETT_UNIVERSE.get(sector, []):
                        if s["ticker"] in {p.ticker for p in port.positions}:
                            continue
                        if s["ticker"] in excluded_tickers:
                            continue
                        # Beta safety gate — silently skip dangerously low beta stocks
                        _s_data = fetch_stock_data(s["ticker"])
                        if _s_data.get("beta_floored", False):
                            continue
                        sector_picks.append(s)
                    pick_str = ", ".join([s["ticker"] for s in sector_picks[:3]]) if sector_picks else "any valid position in this sector"

                    if tier == "mild":
                        msg = (f"{icon} **Mild underweight** · {alert['message']}\n\n"
                               f"💡 With new capital, consider adding ~${gap_usd:,.0f} to **{sector}**. "
                               f"Top picks: {pick_str}")
                        buy_suggestions.append((tier, msg))
                    elif tier == "moderate":
                        # Estimate shares to buy from available cash
                        msg = (f"{icon} **Moderate underweight** · {alert['message']}\n\n"
                               f"💡 Deploy ~${gap_usd:,.0f} into **{sector}** to rebalance. "
                               f"Target tickers: {pick_str}. "
                               f"{'Available cash covers this.' if total_deploy >= gap_usd else f'You have ${total_deploy:,.0f} available — prioritise this sector.'} ")
                        buy_suggestions.append((tier, msg))
                    else:  # severe
                        msg = (f"{icon} **Severely underweight** · {alert['message']}\n\n"
                               f"⚠️ This sector needs ~${gap_usd:,.0f} to reach target. "
                               f"**Strongly recommend** adding from: {pick_str}. "
                               f"{'Use available cash + prioritise next contribution here.' if total_deploy < gap_usd else 'Your available cash is sufficient — act soon.'}")
                        buy_suggestions.append((tier, msg))

                else:  # overweight
                    excess_usd = abs(tgt - act) * tv
                    if tier == "mild":
                        msg = (f"{icon} **Mild overweight** · {alert['message']}\n\n"
                               f"💡 Redirect new contributions away from {sector} until balanced.")
                        trim_suggestions.append((tier, msg))
                    elif tier == "moderate":
                        msg = (f"{icon} **Moderate overweight** · {alert['message']}\n\n"
                               f"💡 Pause new buys in {sector}. Redirect ~${excess_usd:,.0f} of "
                               f"future contributions to underweight sectors.")
                        trim_suggestions.append((tier, msg))
                    else:  # severe
                        msg = (f"{icon} **Severely overweight** · {alert['message']}\n\n"
                               f"⚠️ Consider trimming ~${excess_usd:,.0f} from {sector} and "
                               f"redeploying into underweight sectors.")
                        trim_suggestions.append((tier, msg))

            if buy_suggestions:
                st.markdown("##### 🛒 Where to Buy More")
                for tier, msg in sorted(buy_suggestions, key=lambda x: ["severe","moderate","mild"].index(x[0])):
                    if tier == "severe":
                        st.error(msg)
                    elif tier == "moderate":
                        st.warning(msg)
                    else:
                        st.info(msg)

            if trim_suggestions:
                st.markdown("##### ✂️ Where to Reduce (if new capital is tight)")
                for tier, msg in sorted(trim_suggestions, key=lambda x: ["severe","moderate","mild"].index(x[0])):
                    if tier == "severe":
                        st.error(msg)
                    elif tier == "moderate":
                        st.warning(msg)
                    else:
                        st.info(msg)
        else:
            st.success("✅ Portfolio is well-balanced — no rebalancing needed at this time.")

        # ── SMART SUGGESTION ENGINE ────────────────────────────────────────────
        st.divider()
        section_header("🤖 Smart Capital Deployment Suggestions")

        if port.available_cash > 0 or port_annual_contrib > 0:
            total_to_deploy = port.available_cash + port_annual_contrib
            info_box(
                f"Deploying **${total_to_deploy:,.0f}** (${port.available_cash:,.0f} cash + "
                f"${port_annual_contrib:,.0f} annual contribution). "
                "Suggestions scored by DCF upside (50%) + sector gap (50%). "
                "Run DCF on Tab 2 for more accurate scores.",
                icon="💡", accent="#8b5cf6"
            )

            n_suggestions = st.slider("Number of suggestions", 3, 8, 5, key="n_sugg")

            with st.spinner("Generating suggestions…"):
                price_lookup = {t: d.get("current_price", 0) for t, d in
                                [(t, fetch_stock_data(t)) for t in ALL_BUFFETT_TICKERS
                                 if t not in {p.ticker for p in port.positions} and t not in excluded_tickers][:10]}
                suggestions = generate_suggestions(
                    portfolio=port,
                    available_cash=port.available_cash,
                    annual_contribution=port_annual_contrib,
                    dcf_cache=st.session_state.dcf_results_cache,
                    n=n_suggestions,
                    price_lookup=price_lookup,
                    excluded_tickers=excluded_tickers,
                )

            if suggestions:
                for i, s in enumerate(suggestions):
                    with st.expander(
                        f"#{i+1}  {s.ticker} — {s.name}  ·  "
                        f"Score: {s.composite_score:.0f}/100  ·  "
                        f"Suggest: ${s.suggested_dollars:,.0f} ({s.suggested_shares:.0f} shares @ ${s.current_price:.2f})",
                        expanded=(i == 0)
                    ):
                        sg1, sg2, sg3, sg4 = st.columns(4)
                        with sg1:
                            st.metric("Sector", s.sector.split(' ', 1)[1] if ' ' in s.sector else s.sector)
                        with sg2:
                            st.metric("Suggested $", f"${s.suggested_dollars:,.0f}")
                        with sg3:
                            st.metric("Suggested Shares", f"{s.suggested_shares:.0f}")
                        with sg4:
                            dcf_color = "normal" if s.dcf_upside_pct > 0 else "inverse"
                            st.metric("DCF Upside",
                                      f"{s.dcf_upside_pct:+.1f}%" if s.dcf_upside_pct != 0 else "Not analyzed")

                        st.markdown(f"**Rationale:** {s.rationale}")
                        st.caption(f"📌 {s.note}   {'💰 Dividend-focused' if s.div_focused else '📈 Growth-focused'}")

                        if st.button(f"➕ Add {s.suggested_shares:.0f} shares of {s.ticker} to Portfolio",
                                     key=f"quick_add_{s.ticker}"):
                            d_sugg = fetch_stock_data(s.ticker)
                            pos_sugg = Position(
                                ticker=s.ticker,
                                name=s.name,
                                sector=s.sector,
                                shares=s.suggested_shares,
                                avg_cost_per_share=s.current_price,
                                current_price=s.current_price,
                                dividend_yield=d_sugg.get("dividend_yield", 0.0),
                                beta=d_sugg.get("beta", 1.0),
                                dcf_upside_pct=s.dcf_upside_pct,
                                dcf_intrinsic=s.dcf_intrinsic if hasattr(s, 'dcf_intrinsic') else 0.0,
                            )
                            port.add_position(pos_sugg)
                            # Reduce available cash
                            port.available_cash = max(0, port.available_cash - s.suggested_dollars)
                            st.success(f"✅ Added {s.suggested_shares:.0f} shares of {s.ticker}")
                            st.rerun()
            else:
                st.info("All Buffett Universe stocks are already in your portfolio, or no data available.")
        else:
            info_box(
                "Set an **Available Cash** amount or **Annual Contribution** above to get "
                "personalized stock suggestions ranked by DCF upside and sector gap.",
                icon="💡", accent="#8b5cf6"
            )

    else:
        # ── Empty state ──
        info_box(
            "Add your first position above to get started. "
            "Enter a ticker, the number of shares you own, and your average cost per share.",
            icon="👆"
        )

    # ── Buffett Universe Browser ──
    st.divider()
    section_header("🌟 Buffett / Berkshire Universe Reference")
    info_box(
        "Stocks from Berkshire Hathaway's 13-F filings and Warren Buffett's annual shareholder letters. "
        "💰 = dividend-focused · Click any row to pre-fill the add form above."
    )
    for sector_name, stocks in BUFFETT_UNIVERSE.items():
        with st.expander(f"{sector_name} ({len(stocks)} stocks)"):
            cols = st.columns(min(len(stocks), 4))
            for i, s in enumerate(stocks):
                with cols[i % 4]:
                    div_tag = " 💰" if s.get("div_focused") else ""
                    owned = any(p.ticker == s["ticker"] for p in port.positions)
                    owned_badge = " ✅" if owned else ""
                    st.markdown(f"""
                    <div style="background:{'#1a2e1a' if owned else '#1f2937'};
                                border-radius:8px; padding:12px;
                                border:1px solid {'#10b981' if owned else 'rgba(255,255,255,0.08)'};
                                margin-bottom:8px;">
                        <div style="color:#f59e0b; font-weight:700; font-size:15px;">{s['ticker']}{div_tag}{owned_badge}</div>
                        <div style="color:#e5e7eb; font-size:13px;">{s['name']}</div>
                        <div style="color:#6b7280; font-size:11px; margin-top:4px;">{s['note']}</div>
                    </div>
                    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — WATCHLIST & REPORTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    page_header(
        "Watchlist & Client Reports",
        "Track analysis candidates, batch-fetch metrics, and export for client presentations."
    )

    wl = st.session_state.watchlist

    # ── Add to watchlist manually ──
    section_header("📌 Watchlist")
    wl_inp_col, wl_btn_col = st.columns([3, 1])
    with wl_inp_col:
        new_wl_ticker = st.text_input("Add ticker to watchlist", placeholder="e.g. V, MA, NEE")
    with wl_btn_col:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Add to Watchlist") and new_wl_ticker:
            t = new_wl_ticker.strip().upper()
            if t not in wl:
                wl.append(t)
                st.success(f"Added {t}")
            else:
                st.info(f"{t} already in watchlist.")

    if wl:
        st.caption(f"Watchlist: {', '.join(wl)}")

        if st.button("🔄  Refresh All Metrics", type="primary"):
            with st.spinner("Fetching data for all watchlist tickers…"):
                wl_df = batch_fetch_metrics(wl)

            # Merge in any DCF results we've already run
            cache = st.session_state.dcf_results_cache
            dcf_upside = [cache.get(t, {}).get("upside_pct", None) for t in wl_df["Ticker"]]
            dcf_intrinsic = [cache.get(t, {}).get("intrinsic", None) for t in wl_df["Ticker"]]
            wl_df["DCF Upside %"] = [f"{u:+.1f}%" if u is not None else "—" for u in dcf_upside]
            wl_df["DCF Intrinsic"] = [f"${v:.2f}" if v is not None else "—" for v in dcf_intrinsic]

            st.dataframe(wl_df, use_container_width=True, hide_index=True)

            # ── CSV Export ──
            csv = wl_df.to_csv(index=False)
            st.download_button(
                "⬇️  Download Watchlist CSV",
                data=csv,
                file_name="watchlist_export.csv",
                mime="text/csv",
            )
        else:
            st.info("Click **Refresh All Metrics** to load live data for your watchlist.")

        # ── Remove from watchlist ──
        remove_wl = st.selectbox("Remove from watchlist", ["—"] + wl, key="wl_remove")
        if remove_wl != "—":
            if st.button(f"Remove {remove_wl} from watchlist"):
                wl.remove(remove_wl)
                st.rerun()
    else:
        info_box("Your watchlist is empty. Add tickers via the Stock Analysis tab or above.", icon="📭")

    st.divider()

    # ── Portfolio Snapshot Export ──
    section_header("📄 Portfolio Snapshot Export")
    port2: Portfolio = st.session_state.portfolio

    if port2.positions:
        snap_df = port2.to_dataframe()
        snap_csv = snap_df.to_csv(index=False)
        st.dataframe(snap_df, use_container_width=True, hide_index=True)

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                "⬇️  Download Portfolio CSV",
                data=snap_csv,
                file_name="portfolio_snapshot.csv",
                mime="text/csv",
            )
        with dl_col2:
            # ── HTML Client Report ──
            cache = st.session_state.dcf_results_cache
            dcf_rows = ""
            for t, d in cache.items():
                upside_color = "#10b981" if d["upside_pct"] > 0 else "#ef4444"
                dcf_rows += f"""
                <tr>
                    <td><strong>{t}</strong></td>
                    <td>{d['name']}</td>
                    <td>${d['price']:.2f}</td>
                    <td>${d['intrinsic']:.2f}</td>
                    <td style="color:{upside_color}; font-weight:600;">{d['upside_pct']:+.1f}%</td>
                    <td>{d['wacc']:.2%}</td>
                </tr>"""

            portfolio_rows = ""
            for p in port2.positions:
                portfolio_rows += f"""
                <tr>
                    <td><strong>{p.ticker}</strong></td>
                    <td>{p.name}</td>
                    <td>{p.sector}</td>
                    <td>{p.weight*100:.1f}%</td>
                    <td>{p.dividend_yield*100:.2f}%</td>
                    <td>{p.beta:.2f}</td>
                </tr>"""

            from datetime import datetime
            report_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Generational Wealth Portfolio Report</title>
<style>
  body {{ font-family: 'Helvetica Neue', Arial, sans-serif; background: #f9fafb;
          color: #111827; margin: 0; padding: 40px; }}
  .header {{ background: linear-gradient(135deg, #0a0f1e, #1e3a5f);
             color: white; padding: 32px; border-radius: 12px; margin-bottom: 32px; }}
  .header h1 {{ margin: 0; font-size: 28px; color: #f59e0b; }}
  .header p {{ margin: 8px 0 0; color: #9ca3af; }}
  .section {{ margin-bottom: 32px; }}
  .section h2 {{ font-size: 18px; color: #1e3a5f;
                border-bottom: 2px solid #f59e0b; padding-bottom: 8px; }}
  table {{ width: 100%; border-collapse: collapse; border-radius: 8px; overflow: hidden; }}
  th {{ background: #1e3a5f; color: white; padding: 12px 16px; text-align: left; font-size: 13px; }}
  td {{ padding: 10px 16px; border-bottom: 1px solid #e5e7eb; font-size: 13px; }}
  tr:nth-child(even) {{ background: #f3f4f6; }}
  .footer {{ color: #9ca3af; font-size: 11px; margin-top: 40px; text-align: center; }}
</style>
</head>
<body>
<div class="header">
  <h1>💎 Generational Wealth Portfolio Report</h1>
  <p>Prepared: {datetime.now().strftime('%B %d, %Y')} &bull; Long-Term Hold Strategy &bull; Buffett-Style Diversification</p>
</div>
<div class="section">
  <h2>Portfolio Holdings</h2>
  <table>
    <tr><th>Ticker</th><th>Name</th><th>Sector</th><th>Weight</th><th>Div Yield</th><th>Beta</th></tr>
    {portfolio_rows}
  </table>
</div>
<div class="section">
  <h2>DCF Valuation Summary</h2>
  <table>
    <tr><th>Ticker</th><th>Name</th><th>Market Price</th><th>Intrinsic Value</th><th>Upside %</th><th>WACC</th></tr>
    {dcf_rows if dcf_rows else "<tr><td colspan='6' style='color:#9ca3af;text-align:center;'>No DCF analyses run yet.</td></tr>"}
  </table>
</div>
<div class="footer">
  Generated by Generational Wealth Builder &bull; For internal use and client presentation only.
  This is not financial advice. All models involve assumptions and may not reflect future outcomes.
</div>
</body>
</html>"""

            st.download_button(
                "📊  Download Client Report (HTML)",
                data=report_html,
                file_name="wealth_report.html",
                mime="text/html",
            )
    else:
        info_box("Build a portfolio in the Portfolio Builder tab to enable exports.", icon="🏗️")

    # ── Rebalancing Alerts ──
    st.divider()
    section_header("⚠️ Rebalancing Alerts")
    if port2.positions:
        rebal_alerts = port2.rebalancing_alerts(threshold=0.05)
        _, div_alerts = port2.diversification_score()
        all_alerts = rebal_alerts + div_alerts

        if all_alerts:
            for alert in all_alerts:
                st.warning(alert)
        else:
            st.success("✅ Portfolio is balanced — no rebalancing needed at this time.")
    else:
        info_box("Build a portfolio to see rebalancing recommendations.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — API SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
with tab5:
    page_header("API Settings", "Securely configure external AI connectors.")
    
    st.markdown("### AI Provider Configuration")
    st.info("API settings are saved securely to a local `secrets.json` file on your machine. This file is explicitly blocked from GitHub synchronization by the `.gitignore` policy, ensuring your keys stay completely private.")
    st.markdown("Works with any **OpenAI-compatible** endpoint — e.g., OpenAI, Groq, Ollama, or a self-hosted model.")

    new_base = st.text_input("Base URL", value=st.session_state.llm_base_url, placeholder="https://your-endpoint/v1")
    new_model = st.text_input("Model Name", value=st.session_state.llm_model, placeholder="e.g. gpt-4o, llama3, mistral")
    new_key = st.text_input("API Key", type="password", value=st.session_state.llm_api_key, placeholder="sk-...")
    
    if st.button("💾 Save Credentials Securely", type="primary"):
        st.session_state.llm_base_url = new_base
        st.session_state.llm_model = new_model
        st.session_state.llm_api_key = new_key
        
        loaded_secrets["llm_base_url"] = new_base
        loaded_secrets["llm_model"] = new_model
        loaded_secrets["llm_api_key"] = new_key
        save_secrets(loaded_secrets)
        
        st.success("Credentials strictly saved to local disk!")
