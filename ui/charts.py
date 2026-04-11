"""
ui/charts.py
------------
All Plotly chart builders — centralised here so app.py stays clean.
Consistent dark-theme styling across all charts.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Any

# ─── Shared theme ──────────────────────────────────────────────────────────────

DARK_BG     = "#0a0f1e"
CARD_BG     = "#111827"
GRID_COLOR  = "rgba(255,255,255,0.06)"
TEXT_COLOR  = "#e5e7eb"
GOLD        = "#f59e0b"
EMERALD     = "#10b981"
RED         = "#ef4444"
BLUE        = "#3b82f6"
PURPLE      = "#8b5cf6"

BASE_LAYOUT = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
    font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=13),
    margin=dict(l=16, r=16, t=48, b=16),
    xaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    yaxis=dict(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)", borderwidth=1),
)


# ─── Wealth Projection Chart ────────────────────────────────────────────────

def projection_area_chart(df: pd.DataFrame) -> go.Figure:
    """Stacked area: Cumulative Invested vs Total Gain over time."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["Cumulative Invested"],
        name="Capital Invested",
        fill="tozeroy",
        line=dict(color=BLUE, width=2),
        fillcolor="rgba(59,130,246,0.25)",
        hovertemplate="Year %{x}<br>Invested: $%{y:,.0f}<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=df["Year"], y=df["Portfolio Value"],
        name="Portfolio Value",
        fill="tonexty",
        line=dict(color=EMERALD, width=2),
        fillcolor="rgba(16,185,129,0.20)",
        hovertemplate="Year %{x}<br>Portfolio: $%{y:,.0f}<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="<b>Wealth Accumulation Over Time</b>", font=dict(color=GOLD, size=16)),
        xaxis_title="Year",
        yaxis_title="Value (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        hovermode="x unified",
    )
    return fig


def projection_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Grouped bar: annual contribution vs year gain."""
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df["Year"], y=df["Annual Contribution"],
        name="Annual Contribution",
        marker_color=BLUE,
        opacity=0.85,
    ))
    fig.add_trace(go.Bar(
        x=df["Year"], y=df["Year Gain"],
        name="Portfolio Return",
        marker_color=EMERALD,
        opacity=0.85,
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="<b>Year-by-Year: Contributions vs Returns</b>", font=dict(color=GOLD, size=16)),
        barmode="group",
        xaxis_title="Year",
        yaxis_title="USD",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
    )
    return fig


# ─── DCF Charts ───────────────────────────────────────────────────────────────

def fcff_waterfall_chart(fcff_projections: List[float], current_price: float,
                          intrinsic_value: float, ticker: str) -> go.Figure:
    """Waterfall of FCFF projections with terminal value bar."""
    years = [f"Yr {i+1}" for i in range(len(fcff_projections))] + ["Terminal\nValue"]
    values_m = [f / 1e6 for f in fcff_projections]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=years[:-1], y=values_m,
        name="FCFF Projection ($M)",
        marker_color=BLUE,
        opacity=0.9,
        hovertemplate="%{x}: $%{y:.1f}M<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"<b>{ticker} — Free Cash Flow Projections</b>", font=dict(color=GOLD, size=16)),
        xaxis_title="Year",
        yaxis_title="FCFF ($M)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
    )
    return fig


def sensitivity_heatmap(sensitivity_df: pd.DataFrame, current_price: float) -> go.Figure:
    """
    Heatmap of intrinsic values from the sensitivity table.
    Colours diverge from current market price: green = upside, red = overvalued.
    """
    z = sensitivity_df.values.astype(float)
    x_labels = list(sensitivity_df.columns)
    y_labels = list(sensitivity_df.index)

    # Create colour scale centred on current price
    z_flat = z.flatten()
    z_min, z_max = float(np.nanmin(z_flat)), float(np.nanmax(z_flat))

    # Annotate with up/down arrows
    annotations = []
    for i, row in enumerate(z):
        for j, val in enumerate(row):
            diff_pct = (val / current_price - 1) * 100 if current_price > 0 else 0
            color = EMERALD if diff_pct > 0 else RED
            annotations.append(dict(
                x=x_labels[j], y=y_labels[i],
                text=f"<b>${val:,.0f}</b><br><span style='color:{color}'>{diff_pct:+.1f}%</span>",
                showarrow=False,
                font=dict(size=11, color=TEXT_COLOR),
            ))

    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale=[
            [0.0, "#7f1d1d"],
            [0.3, "#b91c1c"],
            [0.5, "#374151"],
            [0.7, "#065f46"],
            [1.0, "#10b981"],
        ],
        zmid=current_price,
        showscale=True,
        hovertemplate="WACC: %{x}<br>TG: %{y}<br>Value: $%{z:,.2f}<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="<b>Sensitivity: Intrinsic Value / Share</b><br>"
                        f"<sup>Current Price: ${current_price:.2f} | Green = Upside, Red = Overvalued</sup>",
                   font=dict(color=GOLD, size=15)),
        xaxis_title="WACC",
        yaxis_title="Terminal Growth",
        annotations=annotations,
    )
    return fig


def valuation_gauge(upside_pct: float, ticker: str) -> go.Figure:
    """Gauge chart showing upside/downside vs market price."""
    capped = max(-60, min(80, upside_pct))
    color = EMERALD if upside_pct > 0 else RED

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=upside_pct,
        delta={"reference": 0, "position": "top"},
        number={"suffix": "%", "font": {"color": color, "size": 28}},
        title={"text": f"<b>{ticker}</b><br>DCF Upside vs Market", "font": {"color": TEXT_COLOR, "size": 14}},
        gauge={
            "axis": {"range": [-60, 80], "tickcolor": TEXT_COLOR, "tickfont": {"color": TEXT_COLOR}},
            "bar": {"color": color, "thickness": 0.3},
            "bgcolor": CARD_BG,
            "steps": [
                {"range": [-60, -20], "color": "#7f1d1d"},
                {"range": [-20, -5],  "color": "#92400e"},
                {"range": [-5, 20],   "color": "#1f2937"},
                {"range": [20, 80],   "color": "#064e3b"},
            ],
            "threshold": {"line": {"color": GOLD, "width": 2}, "thickness": 0.8, "value": 0},
        },
    ))
    fig.update_layout(
        paper_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
        margin=dict(l=20, r=20, t=60, b=20),
        height=250,
    )
    return fig


# ─── Portfolio Charts ─────────────────────────────────────────────────────────

def sector_donut(actual: Dict[str, float], targets: Dict[str, float]) -> go.Figure:
    """Side-by-side donut: actual allocation vs target allocation."""
    labels = list(targets.keys())
    act_vals = [actual.get(s, 0) * 100 for s in labels]
    tgt_vals = [targets.get(s, 0) * 100 for s in labels]

    colors = [GOLD, EMERALD, BLUE, PURPLE, RED,
              "#06b6d4", "#f97316", "#a855f7", "#84cc16"]

    fig = go.Figure()

    fig.add_trace(go.Pie(
        labels=labels, values=act_vals,
        name="Actual",
        hole=0.55,
        domain={"x": [0, 0.46]},
        marker=dict(colors=colors, line=dict(color=DARK_BG, width=2)),
        textinfo="percent",
        hovertemplate="%{label}<br>Actual: %{value:.1f}%<extra></extra>",
    ))

    fig.add_trace(go.Pie(
        labels=labels, values=tgt_vals,
        name="Target",
        hole=0.55,
        domain={"x": [0.54, 1.0]},
        marker=dict(colors=colors, line=dict(color=DARK_BG, width=2)),
        textinfo="percent",
        opacity=0.6,
        hovertemplate="%{label}<br>Target: %{value:.1f}%<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="<b>Sector Allocation</b><br><sup>Left: Actual &nbsp;&nbsp; Right: Target</sup>",
                   font=dict(color=GOLD, size=16)),
        annotations=[
            dict(text="<b>Actual</b>", x=0.21, y=0.5, showarrow=False,
                 font=dict(color=TEXT_COLOR, size=14)),
            dict(text="<b>Target</b>", x=0.79, y=0.5, showarrow=False,
                 font=dict(color=TEXT_COLOR, size=14)),
        ],
    )
    return fig


def sector_deviation_bar(actual: Dict[str, float], targets: Dict[str, float]) -> go.Figure:
    """Horizontal bar showing over/underweight deviation per sector."""
    labels, deviations, bar_colors = [], [], []
    for sector in targets:
        act = actual.get(sector, 0.0)
        tgt = targets.get(sector, 0.0)
        dev = (act - tgt) * 100
        labels.append(sector)
        deviations.append(round(dev, 1))
        bar_colors.append(EMERALD if dev >= 0 else RED)

    fig = go.Figure(go.Bar(
        x=deviations, y=labels, orientation="h",
        marker_color=bar_colors,
        text=[f"{d:+.1f}%" for d in deviations],
        textposition="auto",
        hovertemplate="%{y}: %{x:+.1f}%<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="<b>Sector Deviation vs Target</b>", font=dict(color=GOLD, size=16)),
        xaxis_title="Deviation (%)",
        xaxis_zeroline=True,
        xaxis_zerolinecolor=GOLD,
        xaxis_zerolinewidth=2,
    )
    return fig


def price_history_chart(price_df: pd.DataFrame, ticker: str) -> go.Figure:
    """Line chart of historical closing price."""
    if price_df.empty:
        return go.Figure()

    col = price_df.columns[0]
    fig = go.Figure(go.Scatter(
        x=price_df.index, y=price_df[col],
        mode="lines",
        line=dict(color=GOLD, width=2),
        fill="tozeroy",
        fillcolor="rgba(245,158,11,0.08)",
        hovertemplate="%{x|%b %d, %Y}<br>$%{y:,.2f}<extra></extra>",
    ))

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"<b>{ticker} — 5-Year Price History</b>", font=dict(color=GOLD, size=16)),
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        yaxis_tickprefix="$",
    )
    return fig


# ─── Portfolio Builder v2 Charts ──────────────────────────────────────────────

def portfolio_projection_chart(proj_df: pd.DataFrame) -> go.Figure:
    """Area chart for the actual portfolio (current holdings + contributions)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=proj_df["Year"], y=proj_df["Total Invested"],
        name="Capital Deployed",
        fill="tozeroy",
        line=dict(color=BLUE, width=2),
        fillcolor="rgba(59,130,246,0.20)",
        hovertemplate="Year %{x}<br>Deployed: $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=proj_df["Year"], y=proj_df["Portfolio Value"],
        name="Portfolio Value",
        fill="tonexty",
        line=dict(color=EMERALD, width=2.5),
        fillcolor="rgba(16,185,129,0.18)",
        hovertemplate="Year %{x}<br>Value: $%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="<b>Your Portfolio — Projected Growth</b>", font=dict(color=GOLD, size=16)),
        xaxis_title="Year",
        yaxis_title="Value (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        hovermode="x unified",
    )
    return fig


def per_position_projection_chart(positions: list, years: List[int] = None,
                                   price_return: float = 0.09) -> go.Figure:
    """Grouped bar: projected value of each position at key time horizons."""
    if years is None:
        years = [5, 10, 20, 30]
    bar_colors = [GOLD, EMERALD, BLUE, PURPLE, RED,
                  "#06b6d4", "#f97316", "#a855f7", "#84cc16", "#fbbf24"]
    fig = go.Figure()
    for i, pos in enumerate(positions):
        vals = [pos.projected_value(yr, price_return + pos.dividend_yield) for yr in years]
        fig.add_trace(go.Bar(
            name=pos.ticker,
            x=[f"{yr}yr" for yr in years],
            y=vals,
            marker_color=bar_colors[i % len(bar_colors)],
            opacity=0.88,
            hovertemplate=f"<b>{pos.ticker}</b><br>%{{x}}: $%{{y:,.0f}}<extra></extra>",
        ))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="<b>Per-Position Projected Value</b><br>"
                 "<sup>Current value compounded at price return + individual DRIP yield</sup>",
            font=dict(color=GOLD, size=16)),
        barmode="group",
        xaxis_title="Horizon",
        yaxis_title="Projected Value (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
    )
    return fig


def dividend_income_chart(positions: list) -> go.Figure:
    """Horizontal bar of annual dividend income per position."""
    if not positions:
        return go.Figure()
    tickers = [p.ticker for p in positions]
    incomes = [p.annual_dividend_income for p in positions]
    bar_colors = [EMERALD if inc > 0 else "#374151" for inc in incomes]
    fig = go.Figure(go.Bar(
        x=incomes, y=tickers, orientation="h",
        marker_color=bar_colors,
        text=[f"${inc:,.0f}" for inc in incomes],
        textposition="auto",
        hovertemplate="%{y}: $%{x:,.0f}/yr<extra></extra>",
    ))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="<b>Annual Dividend Income per Position</b>", font=dict(color=GOLD, size=16)),
        xaxis_title="Annual Dividend Income (USD)",
        xaxis_tickprefix="$",
        height=max(250, len(positions) * 48),
    )
    return fig


def holdings_treemap(positions: list) -> go.Figure:
    """Treemap sized by current value, coloured by unrealized P&L %."""
    if not positions:
        return go.Figure()
    labels  = [p.ticker for p in positions]
    parents = ["Portfolio"] * len(positions)
    values  = [max(p.current_value, 1) for p in positions]
    pnl_pcts = [p.unrealized_pnl_pct for p in positions]
    hover = [
        f"<b>{p.ticker}</b> — {p.name}<br>"
        f"Shares: {p.shares:,.2f} @ ${p.current_price:.2f}<br>"
        f"Value: ${p.current_value:,.0f}<br>"
        f"Cost Basis: ${p.cost_basis:,.0f}<br>"
        f"P&L: {p.unrealized_pnl_pct:+.1f}%"
        for p in positions
    ]
    fig = go.Figure(go.Treemap(
        labels=["Portfolio"] + labels,
        parents=[""] + parents,
        values=[sum(values)] + values,
        customdata=[""] + [f"{p:+.1f}%" for p in pnl_pcts],
        texttemplate="%{label}<br>%{customdata}",
        hovertemplate="%{hovertext}<extra></extra>",
        hovertext=[""] + hover,
        marker=dict(
            colors=[0] + pnl_pcts,
            colorscale=[[0, "#7f1d1d"], [0.5, "#374151"], [1, "#064e3b"]],
            cmid=0,
            showscale=True,
            colorbar=dict(title="P&L %", ticksuffix="%", thickness=12,
                          tickfont=dict(color=TEXT_COLOR)),
        ),
    ))
    fig.update_layout(
        paper_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
        margin=dict(l=8, r=8, t=48, b=8),
        title=dict(text="<b>Holdings Treemap — Sized by Value · Colored by P&L</b>",
                   font=dict(color=GOLD, size=16)),
    )
    return fig


# ─── Portfolio-Driven Projection Charts ──────────────────────────────────────

def portfolio_stacked_projection(positions: list, years: int = 30,
                                  price_return: float = 0.09,
                                  annual_contribution: float = 0.0,
                                  contribution_growth: float = 0.03) -> go.Figure:
    """
    Stacked area: each stock's projected value year-by-year.
    New contributions are distributed proportionally to current portfolio weights.
    Uses each stock's ACTUAL dividend yield for DRIP compounding.
    """
    if not positions:
        return go.Figure()
    total_value = sum(p.current_value for p in positions)
    if total_value <= 0:
        return go.Figure()

    weights = {p.ticker: p.current_value / total_value for p in positions}
    year_labels = list(range(1, years + 1))
    running = {p.ticker: p.current_value for p in positions}
    ticker_series: Dict[str, List[float]] = {p.ticker: [] for p in positions}
    contrib = annual_contribution

    for yr in range(1, years + 1):
        for p in positions:
            running[p.ticker] += contrib * weights[p.ticker]
            running[p.ticker] *= (1 + price_return + p.dividend_yield)
            ticker_series[p.ticker].append(running[p.ticker])
        contrib *= (1 + contribution_growth)

    PALETTE = [
        GOLD, EMERALD, BLUE, PURPLE, RED,
        "#06b6d4", "#f97316", "#a855f7", "#84cc16", "#fbbf24",
        "#e879f9", "#4ade80", "#fb923c", "#60a5fa", "#34d399",
        "#c084fc", "#f472b6", "#facc15", "#38bdf8", "#a3e635",
    ]
    fig = go.Figure()
    for i, pos in enumerate(positions):
        col = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=year_labels,
            y=ticker_series[pos.ticker],
            name=pos.ticker,
            stackgroup="one",
            mode="lines",
            line=dict(color=col, width=1.5),
            hovertemplate=f"<b>{pos.ticker}</b> ({pos.name})<br>"
                          f"Year %{{x}}: $%{{y:,.0f}}<br>"
                          f"DRIP yield: {pos.dividend_yield*100:.2f}%"
                          f"<extra></extra>",
        ))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="<b>Your Portfolio — Projected Growth by Stock</b><br>"
                 "<sup>Each band = one stock compounded at price return + its own dividend yield (DRIP). "
                 "New contributions distributed by portfolio weight.</sup>",
            font=dict(color=GOLD, size=16),
        ),
        xaxis_title="Year",
        yaxis_title="Projected Value (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        hovermode="x unified",
        height=520,
    )
    fig.update_layout(
        legend=dict(
            orientation="v",
            bgcolor="rgba(0,0,0,0.3)",
            bordercolor="rgba(255,255,255,0.08)",
            borderwidth=1,
        )
    )
    return fig


def milestone_bar_chart(positions: list, milestones: Optional[List[int]] = None,
                         price_return: float = 0.09) -> go.Figure:
    """
    Stacked bar: each stock's projected value at key milestone years.
    """
    if not positions:
        return go.Figure()
    if milestones is None:
        milestones = [5, 10, 20, 30]
    PALETTE = [
        GOLD, EMERALD, BLUE, PURPLE, RED,
        "#06b6d4", "#f97316", "#a855f7", "#84cc16", "#fbbf24",
        "#e879f9", "#4ade80", "#fb923c", "#60a5fa", "#34d399",
    ]
    fig = go.Figure()
    for i, pos in enumerate(positions):
        vals = [pos.projected_value(yr, price_return + pos.dividend_yield)
                for yr in milestones]
        fig.add_trace(go.Bar(
            name=pos.ticker,
            x=[f"{yr}yr" for yr in milestones],
            y=vals,
            marker_color=PALETTE[i % len(PALETTE)],
            opacity=0.88,
            hovertemplate=f"<b>{pos.ticker}</b><br>%{{x}}: $%{{y:,.0f}}<extra></extra>",
        ))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="<b>Portfolio Milestone Projections</b><br>"
                 "<sup>Stacked bars show each stock's contribution to total portfolio value at 5/10/20/30 years</sup>",
            font=dict(color=GOLD, size=16),
        ),
        barmode="stack",
        xaxis_title="Investment Horizon",
        yaxis_title="Projected Portfolio Value (USD)",
        yaxis_tickprefix="$",
        yaxis_tickformat=",.0f",
        height=420,
    )
    return fig

def efficient_frontier_chart(mpt_data: Dict[str, Any]) -> go.Figure:
    """
    Plots the Mean-Variance Optimization Efficient Frontier scatter plot,
    highlighting the Minimum Variance and Tangency portfolios, and drawing the CAL.
    """
    if not mpt_data:
        return go.Figure()
        
    sim_returns = mpt_data["sim_returns"]
    sim_stds = mpt_data["sim_stds"]
    sim_sharpes = mpt_data["sim_sharpes"]
    
    ret_tan = mpt_data["ret_tan"]
    std_tan = mpt_data["std_tan"]
    
    ret_mvp = mpt_data["ret_mvp"]
    std_mvp = mpt_data["std_mvp"]
    
    rf = mpt_data["risk_free_rate"]
    
    fig = go.Figure()
    
    # 1. Plot random portfolio cloud
    fig.add_trace(go.Scatter(
        x=sim_stds,
        y=sim_returns,
        mode="markers",
        marker=dict(
            color=sim_sharpes,
            colorscale="Viridis",
            size=4,
            opacity=0.5,
            showscale=True,
            colorbar=dict(title="Sharpe Ratio")
        ),
        name="Simulated Portfolios",
        hovertemplate="Return: %{y:.1%}<br>Risk (Std. Dev): %{x:.1%}<br>Sharpe: %{marker.color:.2f}<extra></extra>"
    ))
    
    # 2. Minimum Variance Portfolio
    fig.add_trace(go.Scatter(
        x=[std_mvp],
        y=[ret_mvp],
        mode="markers+text",
        marker=dict(color=BLUE, size=14, symbol="star"),
        text=["MVP"],
        textposition="bottom center",
        name="Minimum Variance Portfolio",
        hovertemplate="<b>Minimum Variance</b><br>Return: %{y:.1%}<br>Risk: %{x:.1%}<extra></extra>"
    ))
    
    # 3. Tangency Portfolio (Max Sharpe)
    fig.add_trace(go.Scatter(
        x=[std_tan],
        y=[ret_tan],
        mode="markers+text",
        marker=dict(color=EMERALD, size=14, symbol="star"),
        text=["Optimal (Tangency)"],
        textposition="top center",
        name="Tangency Portfolio",
        hovertemplate="<b>Optimal Tangency</b><br>Return: %{y:.1%}<br>Risk: %{x:.1%}<extra></extra>"
    ))
    
    # 4. Capital Allocation Line (CAL)
    cal_x = [0, std_tan, std_tan * 1.5]
    cal_y = [rf, ret_tan, rf + ((ret_tan - rf) / std_tan) * (std_tan * 1.5)] if std_tan > 0 else [rf, rf, rf]
    
    fig.add_trace(go.Scatter(
        x=cal_x,
        y=cal_y,
        mode="lines",
        line=dict(color=GOLD, width=2, dash="dash"),
        name="Capital Allocation Line (CAL)",
        hoverinfo="skip"
    ))
    
    # 5. Risk Free Rate Dot
    fig.add_trace(go.Scatter(
        x=[0],
        y=[rf],
        mode="markers+text",
        marker=dict(color=RED, size=10),
        text=["Risk-Free Rate"],
        textposition="middle right",
        name="Risk-Free Asset",
        hovertemplate="<b>Risk-Free Rate</b><br>Return: %{y:.1%}<br>Risk: 0%<extra></extra>"
    ))

    fig.update_layout(**BASE_LAYOUT)
    fig.update_layout(
         title=dict(
             text="<b>Efficient Frontier & Portfolio Optimization</b><br>"
                  "<sup>Modern Portfolio Theory (Markowitz). Tangency equates to highest risk-adjusted return (Sharpe).</sup>",
             font=dict(color=GOLD, size=16),
         ),
         xaxis_title="Risk (Standard Deviation / Volatility)",
         yaxis_title="Expected Return",
         xaxis_tickformat=".2%",
         yaxis_tickformat=".2%",
         height=600,
         legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)"),
         hovermode="closest"
    )
    
    max_x = max(sim_stds) if len(sim_stds) > 0 else 0.5
    fig.update_xaxes(range=[-0.01, max_x * 1.05])
    
    return fig
