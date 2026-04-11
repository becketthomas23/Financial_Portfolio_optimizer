"""
models/projections.py
---------------------
Multi-decade wealth projection engine.

Handles:
  - Initial lump-sum investment
  - Annual contributions that grow at a user-defined rate (mirrors income growth)
  - Portfolio expected return compounding annually
  - Dividend reinvestment (DRIP) — dividends treated as additional portfolio return
  - Year-by-year DataFrame output for charting and tables
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class ProjectionResult:
    df: pd.DataFrame          # year-by-year detail
    total_invested: float     # cumulative cash deployed
    final_portfolio_value: float
    total_gain: float
    cagr: float               # compound annual growth rate of final value
    drip_contribution: float  # extra value attributable to dividend reinvestment


class WealthProjection:
    """
    Models long-term portfolio growth including:
      - Compounding returns on existing capital
      - Annual additional contributions (growing each year)
      - DRIP: dividend yield is added on top of price appreciation each year
    """

    def __init__(
        self,
        initial_capital: float,
        annual_contribution: float,
        contribution_growth_rate: float,   # e.g. 0.03 = 3% annual raise
        expected_return_rate: float,       # price appreciation component
        dividend_yield: float,             # DRIP component (reinvested)
        years: int,
    ):
        self.initial_capital = max(initial_capital, 0)
        self.annual_contribution = max(annual_contribution, 0)
        self.contribution_growth = max(contribution_growth_rate, 0)
        self.return_rate = expected_return_rate          # price return
        self.dividend_yield = max(dividend_yield, 0)    # DRIP yield
        self.years = max(years, 1)

    @property
    def total_return_rate(self) -> float:
        """Total annual return = price appreciation + reinvested dividends."""
        return self.return_rate + self.dividend_yield

    def project(self) -> ProjectionResult:
        rows = []

        portfolio_value = self.initial_capital
        total_invested = self.initial_capital
        annual_contrib = self.annual_contribution
        drip_value_no_drip = self.initial_capital  # counter-factual without DRIP

        for year in range(1, self.years + 1):
            # ── Start-of-year: add contribution ──
            portfolio_value += annual_contrib
            total_invested += annual_contrib

            # ── Compound at total return (price + DRIP) ──
            gain_this_year = portfolio_value * self.total_return_rate
            portfolio_value += gain_this_year

            # ── Counter-factual: no DRIP (price return only) ──
            drip_value_no_drip += annual_contrib
            drip_value_no_drip *= (1 + self.return_rate)

            # ── Contribution grows next year ──
            annual_contrib *= (1 + self.contribution_growth)

            rows.append({
                "Year": year,
                "Calendar Year": pd.Timestamp.now().year + year - 1,
                "Annual Contribution": round(annual_contrib / (1 + self.contribution_growth), 2),
                "Cumulative Invested": round(total_invested, 2),
                "Portfolio Value": round(portfolio_value, 2),
                "Total Gain": round(portfolio_value - total_invested, 2),
                "Gain %": round((portfolio_value / total_invested - 1) * 100, 2) if total_invested > 0 else 0,
                "Year Gain": round(gain_this_year, 2),
            })

        df = pd.DataFrame(rows)

        total_gain = portfolio_value - total_invested
        # CAGR on the initial capital (ignores periodic contributions — uses XIRR approximation)
        cagr = (portfolio_value / self.initial_capital) ** (1 / self.years) - 1 if self.initial_capital > 0 else 0
        drip_contribution = portfolio_value - drip_value_no_drip

        return ProjectionResult(
            df=df,
            total_invested=total_invested,
            final_portfolio_value=portfolio_value,
            total_gain=total_gain,
            cagr=cagr,
            drip_contribution=max(drip_contribution, 0),
        )


def format_currency(value: float) -> str:
    """Human-readable currency string."""
    if abs(value) >= 1e9:
        return f"${value / 1e9:,.2f}B"
    elif abs(value) >= 1e6:
        return f"${value / 1e6:,.2f}M"
    elif abs(value) >= 1e3:
        return f"${value / 1e3:,.1f}K"
    return f"${value:,.0f}"
