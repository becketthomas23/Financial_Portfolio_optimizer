"""
models/reverse_dcf.py
---------------------
Reverse DCF model — solves for the implied growth rate(s) embedded in the
current market price of a stock.

Two modes:
  1. Simple (single-stage): Solves for one constant growth rate over the
     projection period that makes DCF intrinsic value = current market price.

  2. Two-Stage: Assumes a high-growth phase (years 1–N) followed by a
     stable terminal growth rate. Solves for the Stage 1 rate.
     More realistic for mature companies with predictable terminal phases.

Solver: scipy.optimize.brentq (bracketed root-finding — guaranteed to converge
if a sign change exists in the search interval).
"""

import numpy as np
from scipy.optimize import brentq
from dataclasses import dataclass, field
from typing import Optional, Tuple
from models.dcf import DCFInputs


# ─── Result containers ───────────────────────────────────────────────────────

@dataclass
class ReverseDCFResult:
    mode: str = ""                   # "simple" or "two_stage"
    implied_growth_rate: float = 0.0 # Stage-1 (or only) implied growth
    terminal_growth_rate: float = 0.0
    current_price: float = 0.0
    wacc: float = 0.0
    converged: bool = False
    interpretation: str = ""
    realism_flag: str = ""           # "Realistic", "Optimistic", "Speculative"


# ─── Helper: compute equity value per share given a growth rate ───────────────

def _equity_per_share(
    growth_rate: float,
    inp: DCFInputs,
    wacc: float,
    terminal_growth: float,
    n_years: int,
) -> float:
    """
    Given a single growth rate for the projection period, compute the
    implied equity value per share using the same FCFF structure as ForwardDCF.
    """
    # Start from base revenue and lineitem ratios
    cogs_margin  = inp.cogs  / max(inp.revenue, 1)
    sgna_margin  = inp.sgna  / max(inp.revenue, 1)
    rnd_margin   = inp.rnd   / max(inp.revenue, 1)
    da_margin    = inp.da    / max(inp.revenue, 1)
    capex_margin = inp.capex / max(inp.revenue, 1)
    wc_change    = (inp.current_assets - inp.cash - inp.current_liabilities) * 0.05

    pv_fcff = 0.0
    last_fcff = 0.0

    for yr in range(1, n_years + 1):
        rev    = inp.revenue * ((1 + growth_rate) ** yr)
        cogs   = rev * cogs_margin
        sgna   = rev * sgna_margin
        rnd    = rev * rnd_margin
        da     = rev * da_margin
        capex  = rev * capex_margin
        ebit   = rev - cogs - sgna - rnd
        nopat  = ebit * (1 - inp.tax_rate)
        fcff   = nopat + da - capex - wc_change
        pv_fcff += fcff / ((1 + wacc) ** yr)
        last_fcff = fcff

    tg = min(terminal_growth, wacc - 0.005)
    tv = last_fcff * (1 + tg) / max(wacc - tg, 0.001)
    pv_tv = tv / ((1 + wacc) ** n_years)

    ev = pv_fcff + pv_tv
    net_debt = inp.total_debt - inp.cash
    equity = ev - net_debt
    shares = inp.shares_outstanding

    return equity / shares if shares > 0 else 0.0


def _two_stage_equity_per_share(
    high_growth: float,
    inp: DCFInputs,
    wacc: float,
    terminal_growth: float,
    high_growth_years: int,
) -> float:
    """
    Two-stage: high growth for `high_growth_years`, then stable terminal growth.
    """
    cogs_margin  = inp.cogs  / max(inp.revenue, 1)
    sgna_margin  = inp.sgna  / max(inp.revenue, 1)
    rnd_margin   = inp.rnd   / max(inp.revenue, 1)
    da_margin    = inp.da    / max(inp.revenue, 1)
    capex_margin = inp.capex / max(inp.revenue, 1)
    wc_change    = (inp.current_assets - inp.cash - inp.current_liabilities) * 0.05

    pv_stage1 = 0.0
    last_fcff_stage1 = 0.0

    # Stage 1: high growth phase
    for yr in range(1, high_growth_years + 1):
        rev   = inp.revenue * ((1 + high_growth) ** yr)
        ebit  = rev * (1 - cogs_margin - sgna_margin - rnd_margin)
        nopat = ebit * (1 - inp.tax_rate)
        fcff  = nopat + rev * da_margin - rev * capex_margin - wc_change
        pv_stage1 += fcff / ((1 + wacc) ** yr)
        last_fcff_stage1 = fcff

    # Terminal value at end of Stage 1
    tg = min(terminal_growth, wacc - 0.005)
    tv = last_fcff_stage1 * (1 + tg) / max(wacc - tg, 0.001)
    pv_tv = tv / ((1 + wacc) ** high_growth_years)

    ev = pv_stage1 + pv_tv
    net_debt = inp.total_debt - inp.cash
    equity = ev - net_debt
    shares = inp.shares_outstanding

    return equity / shares if shares > 0 else 0.0


# ─── Realism assessment ───────────────────────────────────────────────────────

def _assess_realism(implied_growth: float, revenue: float, sector: str = "") -> str:
    """
    Classify the implied growth rate relative to economic reality.
    Long-term GDP growth ~2.5–3%. Above 15% sustained is rare for large caps.
    """
    if implied_growth < 0:
        return "⚠️ Negative — market pricing in decline"
    elif implied_growth <= 0.05:
        return "✅ Realistic — in line with GDP/inflation"
    elif implied_growth <= 0.12:
        return "🟡 Optimistic — achievable for strong growers"
    elif implied_growth <= 0.20:
        return "🟠 Aggressive — requires sustained outperformance"
    else:
        return "🔴 Speculative — very few companies maintain this long-term"


def _interpretation(implied_growth: float, historical_growth: float) -> str:
    delta = implied_growth - historical_growth
    if abs(delta) <= 0.02:
        return (
            f"The market is pricing in growth (~{implied_growth:.1%}) roughly "
            f"in line with the company's historical revenue growth ({historical_growth:.1%}). "
            f"Expectations appear reasonable."
        )
    elif delta > 0.02:
        return (
            f"The market requires {implied_growth:.1%} growth to justify today's price, "
            f"vs the company's historical {historical_growth:.1%}. "
            f"This implies the market expects meaningful acceleration — a risk if not delivered."
        )
    else:
        return (
            f"The market is pricing in {implied_growth:.1%} growth, "
            f"below the historical {historical_growth:.1%}. "
            f"This suggests potential undervaluation if historical trends continue."
        )


# ─── Main solver class ────────────────────────────────────────────────────────

class ReverseDCF:
    """
    Solve for the growth rate(s) implied by today's market price.
    """

    def __init__(self, inputs: DCFInputs, wacc: float):
        self.inp = inputs
        self.wacc = wacc

    def solve_simple(
        self,
        n_years: int = 10,
        search_lo: float = -0.20,
        search_hi: float = 1.00,
    ) -> ReverseDCFResult:
        """
        Single-stage: find constant growth rate g such that DCF(g) = market price.
        """
        target = self.inp.current_price
        if target <= 0 or self.inp.shares_outstanding <= 0:
            return ReverseDCFResult(mode="simple", converged=False,
                                    interpretation="Insufficient data to run reverse DCF.")

        try:
            f = lambda g: _equity_per_share(
                g, self.inp, self.wacc,
                self.inp.terminal_growth_rate, n_years
            ) - target

            # Check for sign change before solving
            lo_val = f(search_lo)
            hi_val = f(search_hi)
            if lo_val * hi_val > 0:
                raise ValueError("No sign change in search interval.")

            g_implied = brentq(f, search_lo, search_hi, xtol=1e-6, maxiter=200)
            realism = _assess_realism(g_implied, self.inp.revenue)
            interp  = _interpretation(g_implied, self.inp.revenue_growth)

            return ReverseDCFResult(
                mode="simple",
                implied_growth_rate=g_implied,
                terminal_growth_rate=self.inp.terminal_growth_rate,
                current_price=target,
                wacc=self.wacc,
                converged=True,
                interpretation=interp,
                realism_flag=realism,
            )

        except Exception as e:
            return ReverseDCFResult(
                mode="simple",
                converged=False,
                interpretation=f"Solver did not converge: {str(e)}. "
                               f"Try adjusting WACC or check that financial data is populated."
            )

    def solve_two_stage(
        self,
        terminal_growth: float,
        high_growth_years: int = 10,
        search_lo: float = -0.20,
        search_hi: float = 1.50,
    ) -> ReverseDCFResult:
        """
        Two-stage: find Stage 1 high-growth rate g1 (years 1–N) such that
        the two-stage DCF equals today's market price.
        Terminal growth rate is fixed by the analyst.
        """
        target = self.inp.current_price
        if target <= 0 or self.inp.shares_outstanding <= 0:
            return ReverseDCFResult(mode="two_stage", converged=False,
                                    interpretation="Insufficient data.")

        try:
            f = lambda g: _two_stage_equity_per_share(
                g, self.inp, self.wacc, terminal_growth, high_growth_years
            ) - target

            lo_val = f(search_lo)
            hi_val = f(search_hi)
            if lo_val * hi_val > 0:
                raise ValueError("No sign change in search interval.")

            g_implied = brentq(f, search_lo, search_hi, xtol=1e-6, maxiter=200)
            realism = _assess_realism(g_implied, self.inp.revenue)
            interp  = _interpretation(g_implied, self.inp.revenue_growth)

            return ReverseDCFResult(
                mode="two_stage",
                implied_growth_rate=g_implied,
                terminal_growth_rate=terminal_growth,
                current_price=target,
                wacc=self.wacc,
                converged=True,
                interpretation=interp,
                realism_flag=realism,
            )

        except Exception as e:
            return ReverseDCFResult(
                mode="two_stage",
                converged=False,
                interpretation=f"Two-stage solver did not converge: {str(e)}."
            )
