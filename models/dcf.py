"""
models/dcf.py
-------------
Forward DCF model — adapted from ThePredictiveDev/DCF-Automator-Program
with significant enhancements for a Streamlit wealth-management context.

Key improvements over the source repo:
  - Streamlit-friendly dataclass I/O (no CLI prompts)
  - All financial inputs fully overridable by the analyst
  - 10-year projection window (better for long-term investing thesis)
  - Sensitivity table generation (WACC × Terminal Growth)
  - Credit rating → default spread table (Damodaran methodology)
  - Robust WACC using Damodaran implied ERP (~4.5% for US market)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple


# ─── Credit Rating Table (Damodaran) ────────────────────────────────────────

RATING_TABLE = [
    (12.5, 0.0059, "AAA"),
    (9.50, 0.0070, "AA"),
    (7.50, 0.0092, "A+"),
    (6.00, 0.0107, "A"),
    (4.50, 0.0121, "A−"),
    (4.00, 0.0147, "BBB"),
    (3.50, 0.0174, "BB+"),
    (3.00, 0.0221, "BB"),
    (2.50, 0.0314, "B+"),
    (2.00, 0.0361, "B"),
    (1.50, 0.0524, "B−"),
    (1.25, 0.0851, "CCC"),
    (0.80, 0.1178, "CC"),
    (0.50, 0.1700, "C"),
]


def get_credit_rating(ebit: float, interest_expense: float) -> Tuple[str, float]:
    """
    Returns (rating_label, default_spread) based on interest coverage ratio.
    Follows Damodaran's synthetic rating methodology.
    """
    if interest_expense <= 0 or ebit <= 0:
        return "BB", 0.0221   # default assumption

    coverage = ebit / max(abs(interest_expense), 1.0)
    for threshold, spread, rating in RATING_TABLE:
        if coverage > threshold:
            return rating, spread
    return "D", 0.2000


# ─── Data containers ─────────────────────────────────────────────────────────

@dataclass
class DCFInputs:
    """All analyst-editable DCF inputs. Pre-populated from yfinance; overridable."""
    ticker: str = ""
    # Income statement (raw dollars)
    revenue: float = 0.0
    cogs: float = 0.0
    sgna: float = 0.0
    rnd: float = 0.0
    ebit: float = 0.0
    interest_expense: float = 0.0
    tax_rate: float = 0.21
    # Balance sheet
    cash: float = 0.0
    total_debt: float = 0.0
    current_assets: float = 0.0
    current_liabilities: float = 0.0
    # Cash flow
    da: float = 0.0
    capex: float = 0.0
    # Historical growth rates (auto-calculated; overridable)
    revenue_growth: float = 0.05
    cogs_growth: float = 0.05
    sgna_growth: float = 0.03
    rnd_growth: float = 0.05
    capex_growth: float = 0.03
    da_growth: float = 0.02
    # WACC inputs
    beta: float = 1.0
    risk_free_rate: float = 0.043
    equity_risk_premium: float = 0.045   # Damodaran implied ERP
    market_value_equity: float = 0.0
    market_value_debt: float = 0.0
    # Valuation parameters
    terminal_growth_rate: float = 0.025
    projection_years: int = 10
    shares_outstanding: float = 0.0
    current_price: float = 0.0
    
    # Flags
    beta_floored: bool = False

@dataclass
class DCFResult:
    """Output from a forward DCF calculation."""
    # WACC components
    beta: float = 0.0
    cost_of_equity: float = 0.0
    cost_of_debt: float = 0.0
    wacc: float = 0.0
    risk_free_rate: float = 0.0
    company_rating: str = ""
    default_spread: float = 0.0
    wacc_floored: bool = False
    # Cash flow projections
    fcff_projections: List[float] = field(default_factory=list)
    revenue_projections: List[float] = field(default_factory=list)
    terminal_value: float = 0.0
    pv_fcff: float = 0.0
    pv_terminal: float = 0.0
    # Valuation
    enterprise_value: float = 0.0
    equity_value: float = 0.0
    intrinsic_value_per_share: float = 0.0
    current_price: float = 0.0
    upside_pct: float = 0.0
    margin_of_safety: float = 0.0
    valuation_label: str = ""
    # Sensitivity
    sensitivity_table: Optional[pd.DataFrame] = None


# ─── Main DCF engine ──────────────────────────────────────────────────────────

class ForwardDCF:
    """
    Discounted Cash Flow model for long-term equity valuation.

    Usage:
        inputs = DCFInputs(ticker="AAPL", ...)
        result = ForwardDCF(inputs).calculate()
    """

    def __init__(self, inputs: DCFInputs):
        self.i = inputs
        self.r = DCFResult()

    def calculate(self) -> DCFResult:
        self._calc_wacc()
        self._project_cash_flows()
        self._calc_valuation()
        self._determine_label()
        self._build_sensitivity_table()
        return self.r

    # ── WACC ──────────────────────────────────────────────────────────────────

    def _calc_wacc(self):
        inp = self.i
        res = self.r

        # Algorithmic Safety Flag for Beta (Do not alter mathematically, just flag)
        if inp.beta < 0.20:
            inp.beta_floored = True
            
        res.beta = inp.beta
            
        res.risk_free_rate = inp.risk_free_rate

        # Cost of equity via CAPM
        res.cost_of_equity = inp.risk_free_rate + res.beta * inp.equity_risk_premium

        # Cost of debt via synthetic credit rating
        rating, spread = get_credit_rating(inp.ebit, inp.interest_expense)
        res.company_rating = rating
        res.default_spread = spread
        res.cost_of_debt = inp.risk_free_rate + spread

        # Weights
        total = inp.market_value_equity + inp.market_value_debt
        if total <= 0:
            # Fall back to 80/20 equity/debt if market values unavailable
            e_weight, d_weight = 0.80, 0.20
        else:
            e_weight = inp.market_value_equity / total
            d_weight = inp.market_value_debt / total

        after_tax_cost_debt = res.cost_of_debt * (1 - inp.tax_rate)
        res.wacc = res.cost_of_equity * e_weight + after_tax_cost_debt * d_weight

        # Sanity check: Apply strict WACC floor to prevent DCF Terminal Denominator crashes
        if res.wacc < 0.065:
            res.wacc = 0.065
            res.wacc_floored = True
        res.wacc = min(0.30, res.wacc)

    # ── Cash flow projection ──────────────────────────────────────────────────

    def _project_cash_flows(self):
        inp = self.i
        res = self.r
        N = inp.projection_years

        wc_base = (inp.current_assets - inp.cash) - inp.current_liabilities
        wc_change_annual = wc_base * 0.05  # assume 5% WC growth per year

        # ── LINEAR DECAY FADE LOGIC ──
        # Fixes unrealistic hyper-growth expectations by mathematically fading all historical trailing 
        # extreme rates linearly towards the 10-year macroeconomic terminal inflation boundaries.
        tg = min(inp.terminal_growth_rate, res.wacc - 0.005)
        
        def calc_faded_projections(base: float, start_g: float, target_g: float, years: int) -> List[float]:
            vals = []
            curr_g = start_g
            curr_val = base
            step = (start_g - target_g) / max(years, 1)
            
            for _ in range(years):
                curr_g -= step
                # Lock bounds tightly
                if start_g > target_g:
                    curr_g = max(curr_g, target_g)
                else:
                    curr_g = min(curr_g, target_g)
                    
                curr_val *= (1 + curr_g)
                vals.append(curr_val)
            return vals

        rev_projs = calc_faded_projections(inp.revenue, inp.revenue_growth, tg, N)
        cogs_projs = calc_faded_projections(inp.cogs, inp.cogs_growth, tg, N)
        sgna_projs = calc_faded_projections(inp.sgna, inp.sgna_growth, tg, N)
        rnd_projs = calc_faded_projections(inp.rnd, inp.rnd_growth, tg, N)
        da_projs = calc_faded_projections(inp.da, inp.da_growth, tg, N)
        capex_projs = calc_faded_projections(inp.capex, inp.capex_growth, tg, N)

        fcff_list = []
        rev_list = []
        
        for yr in range(N):
            rev = rev_projs[yr]
            cogs = cogs_projs[yr]
            sgna = sgna_projs[yr]
            rnd = rnd_projs[yr]
            da = da_projs[yr]
            capex = capex_projs[yr]

            gross_profit = rev - cogs
            ebit_proj = gross_profit - sgna - rnd
            nopat = ebit_proj * (1 - inp.tax_rate)
            fcff = nopat + da - capex - wc_change_annual
            fcff_list.append(fcff)
            rev_list.append(rev)

        res.fcff_projections = fcff_list
        res.revenue_projections = rev_list

        # Terminal value (Gordon Growth)
        tg = min(inp.terminal_growth_rate, res.wacc - 0.005)
        last_fcff = fcff_list[-1] if fcff_list else 0
        res.terminal_value = last_fcff * (1 + tg) / max(res.wacc - tg, 0.001)

    # ── Valuation ─────────────────────────────────────────────────────────────

    def _calc_valuation(self):
        inp = self.i
        res = self.r
        N = inp.projection_years

        res.pv_fcff = sum(
            res.fcff_projections[i] / ((1 + res.wacc) ** (i + 1))
            for i in range(len(res.fcff_projections))
        )
        res.pv_terminal = res.terminal_value / ((1 + res.wacc) ** N)
        res.enterprise_value = res.pv_fcff + res.pv_terminal

        net_debt = inp.total_debt - inp.cash
        res.equity_value = res.enterprise_value - net_debt

        shares = inp.shares_outstanding
        if shares > 0:
            res.intrinsic_value_per_share = res.equity_value / shares
        else:
            res.intrinsic_value_per_share = 0.0

        res.current_price = inp.current_price
        if inp.current_price > 0 and res.intrinsic_value_per_share > 0:
            res.upside_pct = (res.intrinsic_value_per_share / inp.current_price - 1) * 100
            res.margin_of_safety = (res.intrinsic_value_per_share - inp.current_price) / res.intrinsic_value_per_share * 100

    # ── Label ─────────────────────────────────────────────────────────────────

    def _determine_label(self):
        up = self.r.upside_pct
        if up > 20:
            self.r.valuation_label = "Undervalued"
        elif up < -20:
            self.r.valuation_label = "Overvalued"
        elif -5 <= up <= 20:
            self.r.valuation_label = "Fairly Valued"
        else:
            self.r.valuation_label = "Slightly Overvalued"

    # ── Sensitivity table ─────────────────────────────────────────────────────

    def _build_sensitivity_table(self):
        """
        Generate a WACC × Terminal Growth → Intrinsic Value per Share table.
        WACC varies ±200bps, terminal growth ±100bps.
        """
        base_wacc = self.r.wacc
        base_tg = self.i.terminal_growth_rate

        wacc_range = [base_wacc - 0.02, base_wacc - 0.01, base_wacc, base_wacc + 0.01, base_wacc + 0.02]
        tg_range   = [base_tg - 0.01,   base_tg - 0.005,  base_tg,  base_tg + 0.005,  base_tg + 0.01]

        rows = {}
        for wacc in wacc_range:
            wacc = max(0.03, wacc)
            col_data = []
            for tg in tg_range:
                tg = max(0.00, min(tg, wacc - 0.005))
                # Recalculate terminal value with modified rates
                last_fcff = self.r.fcff_projections[-1] if self.r.fcff_projections else 0
                tv = last_fcff * (1 + tg) / max(wacc - tg, 0.001)
                pv_fcff = sum(
                    self.r.fcff_projections[i] / ((1 + wacc) ** (i + 1))
                    for i in range(len(self.r.fcff_projections))
                )
                pv_tv = tv / ((1 + wacc) ** self.i.projection_years)
                ev = pv_fcff + pv_tv
                eq = ev - (self.i.total_debt - self.i.cash)
                ivps = eq / self.i.shares_outstanding if self.i.shares_outstanding > 0 else 0
                col_data.append(round(ivps, 2))
            rows[f"{wacc:.1%}"] = col_data

        tg_labels = [f"{tg:.2%}" for tg in tg_range]
        self.r.sensitivity_table = pd.DataFrame(
            rows,
            index=tg_labels
        ).rename_axis("Terminal Growth → / WACC ↓", axis="columns")


# ─── Convenience builder from fetcher dict ───────────────────────────────────

def dcf_inputs_from_fetch(data: dict) -> DCFInputs:
    """Build a DCFInputs from the dict returned by data.fetcher.fetch_stock_data()."""
    return DCFInputs(
        ticker=data.get("ticker", ""),
        revenue=data.get("revenue", 0),
        cogs=data.get("cogs", 0),
        sgna=data.get("sgna", 0),
        rnd=data.get("rnd", 0),
        ebit=data.get("ebit", 0),
        interest_expense=data.get("interest_expense", 0),
        tax_rate=data.get("tax_rate", 0.21),
        cash=data.get("cash", 0),
        total_debt=data.get("total_debt", 0),
        current_assets=data.get("current_assets", 0),
        current_liabilities=data.get("current_liabilities", 0),
        da=data.get("da", 0),
        capex=data.get("capex", 0),
        revenue_growth=data.get("revenue_growth", 0.05),
        cogs_growth=data.get("cogs_growth", 0.05),
        sgna_growth=data.get("sgna_growth", 0.03),
        rnd_growth=data.get("rnd_growth", 0.05),
        capex_growth=data.get("capex_growth", 0.03),
        da_growth=data.get("da_growth", 0.02),
        beta=data.get("beta", 1.0),
        risk_free_rate=0.043,            # overridden at runtime from ^TNX
        equity_risk_premium=0.045,
        market_value_equity=data.get("market_cap", 0),
        market_value_debt=data.get("total_debt", 0),
        terminal_growth_rate=0.025,
        projection_years=10,
        shares_outstanding=data.get("shares_outstanding", 0),
        current_price=data.get("current_price", 0),
        beta_floored=data.get("beta_floored", False),
    )
