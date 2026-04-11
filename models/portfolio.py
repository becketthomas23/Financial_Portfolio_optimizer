"""
models/portfolio.py  (v2)
--------------------------
Shares-based portfolio positions, smart suggestion engine, and tiered rebalancing.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import pandas as pd


# ─── Investment Universe (Buffett Classics + Quality Growth Leaders) ──────────

BUFFETT_UNIVERSE: Dict[str, List[dict]] = {

    # ── Buffett / Berkshire Core Holds ────────────────────────────────────────
    "🏦 Financial & Banking": [
        {"ticker": "BAC",  "name": "Bank of America",        "note": "BRK's 2nd largest holding",           "div_focused": True},
        {"ticker": "AXP",  "name": "American Express",        "note": "Held since 1994 — ~28% of float",    "div_focused": True},
        {"ticker": "MCO",  "name": "Moody's Corporation",     "note": "BRK holding — financial moat",       "div_focused": False},
        {"ticker": "USB",  "name": "U.S. Bancorp",            "note": "Classic Buffett banking pick",       "div_focused": True},
        {"ticker": "BK",   "name": "Bank of New York Mellon", "note": "BRK holding — custodian bank",       "div_focused": True},
    ],
    "🛒 Consumer Staples": [
        {"ticker": "KO",   "name": "Coca-Cola",               "note": "BRK since 1988 — dividend machine",  "div_focused": True},
        {"ticker": "KHC",  "name": "Kraft Heinz",             "note": "BRK holding — ~26% stake",           "div_focused": True},
        {"ticker": "PG",   "name": "Procter & Gamble",        "note": "Buffett-approved staples quality",   "div_focused": True},
    ],
    "💻 Technology": [
        {"ticker": "AAPL", "name": "Apple Inc.",              "note": "BRK's largest holding by value",     "div_focused": False},
        {"ticker": "AMZN", "name": "Amazon",                  "note": "BRK initiated position 2019",        "div_focused": False},
    ],
    "⚡ Energy & Utilities": [
        {"ticker": "CVX",  "name": "Chevron",                 "note": "BRK top-5 holding",                  "div_focused": True},
        {"ticker": "OXY",  "name": "Occidental Petroleum",    "note": "BRK owns ~28% — major position",    "div_focused": True},
        {"ticker": "NEE",  "name": "NextEra Energy",           "note": "Buffett-style utility compounder",  "div_focused": True},
    ],
    "🏭 Industrials & Infra": [
        {"ticker": "UPS",  "name": "United Parcel Service",   "note": "Buffett-adjacent logistics moat",    "div_focused": True},
        {"ticker": "WM",   "name": "Waste Management",        "note": "Classic boring compounder",          "div_focused": True},
        {"ticker": "CNI",  "name": "Canadian National Railway","note": "Buffett loves railroads",            "div_focused": True},
    ],
    "💊 Healthcare": [
        {"ticker": "JNJ",  "name": "Johnson & Johnson",       "note": "Dividend king — generational hold",  "div_focused": True},
        {"ticker": "DVA",  "name": "DaVita Inc.",             "note": "BRK holding — ~38% of float",        "div_focused": False},
        {"ticker": "UNH",  "name": "UnitedHealth Group",      "note": "Healthcare moat — dominant insurer", "div_focused": True},
    ],
    "💳 Payments & Finance": [
        {"ticker": "V",    "name": "Visa Inc.",               "note": "High-moat payment network",          "div_focused": False},
        {"ticker": "MA",   "name": "Mastercard",              "note": "Payment network duopoly",            "div_focused": False},
        {"ticker": "VRSN", "name": "VeriSign",                "note": "BRK holding — internet infra moat",  "div_focused": False},
    ],
    "🏠 Real Estate (REITs)": [
        {"ticker": "O",    "name": "Realty Income",           "note": "Monthly dividend REIT — income",     "div_focused": True},
        {"ticker": "AMT",  "name": "American Tower",          "note": "Cell tower REIT — infrastructure",   "div_focused": True},
    ],
    "🌍 Diversified / BRK": [
        {"ticker": "BRK-B","name": "Berkshire Hathaway B",    "note": "The oracle's own vehicle",           "div_focused": False},
        {"ticker": "JPM",  "name": "JPMorgan Chase",          "note": "Buffett-quality — world's largest bank","div_focused": True},
    ],

    # ── Quality Growth Leaders (Emerging & High-Quality Firms) ────────────────
    "🧬 Pharma & Biotech Growth": [
        {"ticker": "LLY",  "name": "Eli Lilly",               "note": "GLP-1 Mounjaro/Zepbound — decade-defining growth",  "div_focused": False},
        {"ticker": "NVO",  "name": "Novo Nordisk",            "note": "Ozempic/Wegovy — global GLP-1 leader",              "div_focused": False},
        {"ticker": "ABBV", "name": "AbbVie",                  "note": "Humira successor pipeline + 4%+ dividend",          "div_focused": True},
        {"ticker": "MRK",  "name": "Merck",                   "note": "Keytruda oncology moat — blockbuster pipeline",      "div_focused": True},
        {"ticker": "TMO",  "name": "Thermo Fisher Scientific","note": "Life sciences picks-and-shovels play",              "div_focused": False},
        {"ticker": "ISRG", "name": "Intuitive Surgical",      "note": "Robotic surgery monopoly — 30yr growth runway",      "div_focused": False},
        {"ticker": "DXCM", "name": "Dexcom",                  "note": "CGM leader — diabetes management growth",            "div_focused": False},
    ],
    "🤖 AI & Tech Leaders": [
        {"ticker": "MSFT", "name": "Microsoft",               "note": "Azure + Copilot AI — dominant cloud+AI platform",   "div_focused": False},
        {"ticker": "GOOGL","name": "Alphabet (Google)",       "note": "Search monopoly + Gemini AI + Waymo",               "div_focused": False},
        {"ticker": "NVDA", "name": "NVIDIA",                  "note": "AI GPU dominant — data center supercycle",          "div_focused": False},
        {"ticker": "META", "name": "Meta Platforms",          "note": "Social media + AR/VR + LLaMa AI ecosystem",         "div_focused": False},
        {"ticker": "ASML", "name": "ASML Holding",            "note": "EUV chip lithography monopoly — irreplaceable",      "div_focused": False},
        {"ticker": "CRM",  "name": "Salesforce",              "note": "CRM leader + Agentforce AI platform",               "div_focused": False},
        {"ticker": "NOW",  "name": "ServiceNow",              "note": "Enterprise workflow automation — high retention",    "div_focused": False},
        {"ticker": "ADBE", "name": "Adobe Inc.",              "note": "Creative cloud monopoly + AI Firefly",              "div_focused": False},
    ],
    "🛍️ Premium Consumer & Retail": [
        {"ticker": "COST", "name": "Costco",                  "note": "Membership-moat retailer — compounding machine",    "div_focused": True},
        {"ticker": "HD",   "name": "Home Depot",              "note": "Housing cycle leader — consistent compounder",     "div_focused": True},
        {"ticker": "MCD",  "name": "McDonald's",              "note": "Franchise-model ROIC machine — global brand",       "div_focused": True},
        {"ticker": "SBUX", "name": "Starbucks",               "note": "Premium brand + China growth — beaten down (value)","div_focused": True},
        {"ticker": "NKE",  "name": "Nike",                    "note": "Global athletic brand — beaten down from ATH",     "div_focused": True},
        {"ticker": "LULU", "name": "Lululemon Athletica",     "note": "Premium athletic wear — high margin loyalty",      "div_focused": False},
    ],
    "🛡️ Defense & Aerospace": [
        {"ticker": "LMT",  "name": "Lockheed Martin",         "note": "F-35 + space — defense spending tailwind",         "div_focused": True},
        {"ticker": "RTX",  "name": "RTX Corporation",         "note": "Raytheon missiles + Pratt engines — NATO ramp",     "div_focused": True},
        {"ticker": "NOC",  "name": "Northrop Grumman",        "note": "B-21 bomber + ICBM modernization",                 "div_focused": True},
        {"ticker": "GD",   "name": "General Dynamics",        "note": "Gulfstream jets + defense systems",                "div_focused": True},
        {"ticker": "CAT",  "name": "Caterpillar",             "note": "Global infrastructure & mining leader",            "div_focused": True},
        {"ticker": "DE",   "name": "Deere & Company",         "note": "Precision ag technology monopoly",                 "div_focused": True},
    ],
    "📊 Data & Financial Services": [
        {"ticker": "SPGI", "name": "S&P Global",              "note": "Ratings + data duopoly — toll-road model",         "div_focused": True},
        {"ticker": "ICE",  "name": "Intercontinental Exchange","note": "NYSE parent — exchange + mortgage data",           "div_focused": True},
        {"ticker": "MSCI", "name": "MSCI Inc.",               "note": "Index licensing monopoly — 95% retention rate",    "div_focused": True},
        {"ticker": "GS",   "name": "Goldman Sachs",           "note": "Investment banking + asset management leader",     "div_focused": True},
        {"ticker": "BLK",  "name": "BlackRock",               "note": "World's largest asset manager — AUM compounder",   "div_focused": True},
    ],
}

ALL_BUFFETT_TICKERS = [
    s["ticker"]
    for sector_stocks in BUFFETT_UNIVERSE.values()
    for s in sector_stocks
]

SECTOR_TARGETS: Dict[str, Dict[str, float]] = {
    "Conservative (Income)": {
        "🏦 Financial & Banking":   0.18,
        "🛒 Consumer Staples":      0.18,
        "💻 Technology":            0.05,
        "⚡ Energy & Utilities":    0.12,
        "🏭 Industrials & Infra":   0.08,
        "💊 Healthcare":            0.12,
        "💳 Payments & Finance":    0.05,
        "🏠 Real Estate (REITs)":   0.10,
        "🌍 Diversified / BRK":     0.02,
        "🧬 Pharma & Biotech Growth": 0.05,
        "🤖 AI & Tech Leaders":      0.02,
        "🛍️ Premium Consumer & Retail": 0.03,
        "🛡️ Defense & Aerospace":   0.00,
        "📊 Data & Financial Services": 0.00,
    },
    "Balanced (Buffett-Style)": {
        "🏦 Financial & Banking":   0.12,
        "🛒 Consumer Staples":      0.08,
        "💻 Technology":            0.10,
        "⚡ Energy & Utilities":    0.06,
        "🏭 Industrials & Infra":   0.06,
        "💊 Healthcare":            0.08,
        "💳 Payments & Finance":    0.08,
        "🏠 Real Estate (REITs)":   0.04,
        "🌍 Diversified / BRK":     0.02,
        "🧬 Pharma & Biotech Growth": 0.10,
        "🤖 AI & Tech Leaders":      0.12,
        "🛍️ Premium Consumer & Retail": 0.05,
        "🛡️ Defense & Aerospace":   0.05,
        "📊 Data & Financial Services": 0.04,
    },
    "Growth": {
        "🏦 Financial & Banking":   0.06,
        "🛒 Consumer Staples":      0.03,
        "💻 Technology":            0.12,
        "⚡ Energy & Utilities":    0.03,
        "🏭 Industrials & Infra":   0.05,
        "💊 Healthcare":            0.06,
        "💳 Payments & Finance":    0.08,
        "🏠 Real Estate (REITs)":   0.02,
        "🌍 Diversified / BRK":     0.01,
        "🧬 Pharma & Biotech Growth": 0.15,
        "🤖 AI & Tech Leaders":      0.22,
        "🛍️ Premium Consumer & Retail": 0.08,
        "🛡️ Defense & Aerospace":   0.05,
        "📊 Data & Financial Services": 0.04,
    },
    "Aggressive Growth": {
        "🏦 Financial & Banking":   0.03,
        "🛒 Consumer Staples":      0.00,
        "💻 Technology":            0.10,
        "⚡ Energy & Utilities":    0.02,
        "🏭 Industrials & Infra":   0.03,
        "💊 Healthcare":            0.05,
        "💳 Payments & Finance":    0.08,
        "🏠 Real Estate (REITs)":   0.00,
        "🌍 Diversified / BRK":     0.00,
        "🧬 Pharma & Biotech Growth": 0.17,
        "🤖 AI & Tech Leaders":      0.32,
        "🛍️ Premium Consumer & Retail": 0.08,
        "🛡️ Defense & Aerospace":   0.07,
        "📊 Data & Financial Services": 0.05,
    },
}


def ticker_to_sector(ticker: str) -> str:
    for sector, stocks in BUFFETT_UNIVERSE.items():
        if any(s["ticker"] == ticker.upper() for s in stocks):
            return sector
    return "🌍 Diversified / BRK"


# ─── Position (shares-based) ─────────────────────────────────────────────────

@dataclass
class Position:
    ticker: str
    name: str
    sector: str
    shares: float
    avg_cost_per_share: float
    current_price: float = 0.0
    dividend_yield: float = 0.0
    beta: float = 1.0
    dcf_upside_pct: float = 0.0
    dcf_intrinsic: float = 0.0
    revenue_growth: float = 0.05

    @property
    def cost_basis(self) -> float:
        return self.shares * self.avg_cost_per_share

    @property
    def current_value(self) -> float:
        return self.shares * self.current_price

    @property
    def unrealized_pnl(self) -> float:
        return self.current_value - self.cost_basis

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.avg_cost_per_share > 0:
            return (self.current_price / self.avg_cost_per_share - 1) * 100
        return 0.0

    @property
    def annual_dividend_income(self) -> float:
        return self.current_value * self.dividend_yield

    def projected_value(self, years: int, total_return_rate: float) -> float:
        return self.current_value * ((1 + total_return_rate) ** years)

    def projected_dividends_cumulative(self, years: int, price_return: float) -> float:
        total = self.current_value * ((1 + price_return + self.dividend_yield) ** years)
        price_only = self.current_value * ((1 + price_return) ** years)
        return total - price_only


# ─── Portfolio ────────────────────────────────────────────────────────────────

class Portfolio:
    def __init__(self, risk_profile: str = "Balanced (Buffett-Style)"):
        self.positions: List[Position] = []
        self.risk_profile = risk_profile
        self.available_cash: float = 0.0

    @property
    def targets(self) -> Dict[str, float]:
        return SECTOR_TARGETS.get(self.risk_profile, SECTOR_TARGETS["Balanced (Buffett-Style)"])

    @property
    def total_value(self) -> float:
        return sum(p.current_value for p in self.positions)

    @property
    def total_cost_basis(self) -> float:
        return sum(p.cost_basis for p in self.positions)

    @property
    def total_unrealized_pnl(self) -> float:
        return self.total_value - self.total_cost_basis

    @property
    def total_unrealized_pnl_pct(self) -> float:
        return (self.total_value / self.total_cost_basis - 1) * 100 if self.total_cost_basis > 0 else 0.0

    @property
    def annual_dividend_income(self) -> float:
        return sum(p.annual_dividend_income for p in self.positions)

    @property
    def weighted_beta(self) -> float:
        tv = self.total_value
        if tv <= 0:
            return 1.0
        return sum(p.beta * p.current_value / tv for p in self.positions)

    @property
    def weighted_dcf_upside(self) -> float:
        tv = self.total_value
        if tv <= 0:
            return 0.0
        return sum(p.dcf_upside_pct * p.current_value / tv for p in self.positions)

    def add_position(self, pos: Position):
        self.positions = [p for p in self.positions if p.ticker != pos.ticker]
        self.positions.append(pos)

    def remove_position(self, ticker: str):
        self.positions = [p for p in self.positions if p.ticker != ticker]

    @property
    def actual_sector_allocation(self) -> Dict[str, float]:
        tv = self.total_value
        alloc: Dict[str, float] = {s: 0.0 for s in self.targets}
        if tv <= 0:
            return alloc
        for pos in self.positions:
            alloc[pos.sector] = alloc.get(pos.sector, 0.0) + pos.current_value / tv
        return alloc

    def diversification_score(self) -> Tuple[float, List[dict]]:
        if not self.positions:
            return 0.0, []
        targets = self.targets
        actual = self.actual_sector_allocation
        total_dev = 0.0
        alerts = []
        for sector, target in targets.items():
            act = actual.get(sector, 0.0)
            dev = act - target
            abs_dev = abs(dev)
            total_dev += abs_dev
            if abs_dev > 0.05:
                if dev > 0:
                    tier = "severe" if abs_dev > 0.15 else "moderate" if abs_dev > 0.10 else "mild"
                    alerts.append({"sector": sector, "direction": "overweight", "tier": tier,
                                   "actual": act, "target": target, "dev": dev,
                                   "message": f"{sector} is **{act:.1%}** vs **{target:.1%}** target — overweight by {abs_dev:.1%}"})
                elif target > 0.02:
                    tier = "severe" if abs_dev > 0.15 else "moderate" if abs_dev > 0.10 else "mild"
                    alerts.append({"sector": sector, "direction": "underweight", "tier": tier,
                                   "actual": act, "target": target, "dev": dev,
                                   "message": f"{sector} is **{act:.1%}** vs **{target:.1%}** target — underweight by {abs_dev:.1%}"})
        score = max(0.0, 100.0 - (total_dev / 2.0) * 100.0)
        return round(score, 1), alerts

    def to_dataframe(self) -> pd.DataFrame:
        if not self.positions:
            return pd.DataFrame()
        tv = self.total_value
        rows = []
        for p in self.positions:
            weight = p.current_value / tv if tv > 0 else 0
            rows.append({
                "Ticker": p.ticker, "Name": p.name, "Sector": p.sector,
                "Shares": p.shares, "Avg Cost": p.avg_cost_per_share,
                "Current Price": p.current_price, "Cost Basis": p.cost_basis,
                "Current Value": p.current_value, "Weight %": weight * 100,
                "Unrealized P&L": p.unrealized_pnl, "P&L %": p.unrealized_pnl_pct,
                "Ann. Dividend": p.annual_dividend_income, "Div Yield %": p.dividend_yield * 100,
                "Beta": p.beta, "DCF Upside %": p.dcf_upside_pct,
            })
        return pd.DataFrame(rows)

    def project_aggregate(self, years: int = 30, price_return: float = 0.09,
                           annual_contribution: float = 0.0,
                           contribution_growth: float = 0.03) -> pd.DataFrame:
        rows = []
        port_value = self.total_value
        available = self.available_cash
        contrib = annual_contribution
        blended_yield = (
            sum(p.dividend_yield * p.current_value for p in self.positions) / self.total_value
            if self.total_value > 0 else 0.0
        )
        total_return = price_return + blended_yield
        total_invested = self.total_cost_basis
        for yr in range(1, years + 1):
            deployed = available + contrib
            port_value += deployed
            total_invested += deployed
            available = 0.0
            gain = port_value * total_return
            port_value += gain
            contrib *= (1 + contribution_growth)
            rows.append({
                "Year": yr,
                "Portfolio Value": round(port_value, 2),
                "Total Invested": round(total_invested, 2),
                "Total Gain": round(port_value - total_invested, 2),
                "Annual Dividends": round(port_value * blended_yield, 2),
            })
        return pd.DataFrame(rows)


# ─── Suggestion Engine ────────────────────────────────────────────────────────

@dataclass
class Suggestion:
    ticker: str
    name: str
    sector: str
    note: str
    dcf_upside_pct: float
    sector_gap_pct: float
    composite_score: float
    suggested_dollars: float
    suggested_shares: float
    current_price: float
    rationale: str
    div_focused: bool = False
    dcf_intrinsic: float = 0.0


def generate_suggestions(
    portfolio: Portfolio,
    available_cash: float,
    annual_contribution: float,
    dcf_cache: dict,
    n: int = 5,
    price_lookup: Optional[Dict[str, float]] = None,
    excluded_tickers: Optional[List[str]] = None,
) -> List[Suggestion]:
    total_deploy = available_cash + annual_contribution
    if total_deploy <= 0:
        return []

    targets = portfolio.targets
    actual = portfolio.actual_sector_allocation
    tv = portfolio.total_value
    future_total = tv + total_deploy

    sector_deficit: Dict[str, float] = {}
    for sector, target in targets.items():
        current_dollars = actual.get(sector, 0.0) * tv
        target_dollars = target * future_total
        sector_deficit[sector] = max(0.0, target_dollars - current_dollars)

    max_deficit = max(sector_deficit.values()) if sector_deficit and max(sector_deficit.values()) > 0 else 1.0
    existing_tickers = {p.ticker for p in portfolio.positions}
    exclude_set = set(excluded_tickers or [])
    candidates = []

    for sector, stocks in BUFFETT_UNIVERSE.items():
        for stock in stocks:
            t = stock["ticker"]
            if t in existing_tickers or t in exclude_set:
                continue
            
            # ── Beta Safety Gate ──
            # Silently reject any stock with beta < 0.20 from suggestions.
            # These carry near-zero systematic risk readings that indicate
            # data errors or highly unusual instruments.
            try:
                import yfinance as yf
                _info = yf.Ticker(t).info or {}
                _raw_beta = float(_info.get("beta") or 1.0)
                if _raw_beta < 0.20:
                    continue
            except Exception:
                pass  # If we can't fetch, don't block — let other guardrails handle it
            
            dcf_info = dcf_cache.get(t, {})
            upside = dcf_info.get("upside_pct", 0.0)
            price  = (price_lookup or {}).get(t) or dcf_info.get("price", 0.0)
            deficit = sector_deficit.get(sector, 0.0)
            normalised_upside = max(0.0, min(1.0, (upside + 30.0) / 90.0))
            normalised_deficit = deficit / max_deficit
            score = 0.50 * normalised_upside + 0.50 * normalised_deficit
            candidates.append({
                "ticker": t, "name": stock["name"], "sector": sector,
                "note": stock["note"], "dcf_upside": upside,
                "sector_gap": deficit / future_total if future_total > 0 else 0,
                "score": score, "price": price,
                "div_focused": stock.get("div_focused", False),
                "dcf_intrinsic": dcf_info.get("intrinsic", 0.0),
            })

    if not candidates:
        return []

    # Sort primarily by score, tie-break using dividend yield or price to ensure variety
    candidates.sort(key=lambda x: (x["score"], x.get("div_focused", False)), reverse=True)
    
    top = []
    sector_counts = {}
    for c in candidates:
        sec = c["sector"]
        if sector_counts.get(sec, 0) < 2:  # STRICT limit of 2 stocks per sector!
            top.append(c)
            sector_counts[sec] = sector_counts.get(sec, 0) + 1
        if len(top) == n:
            break

    total_score = sum(c["score"] for c in top) or 1.0
    suggestions = []

    # ── HYBRID PORTFOLIO THEORY LOGIC ──
    # User requested MPT & Sharpe ratio to actively influence the cash weighting amount!
    # We dynamically calculate Tangency
    mpt_weights = {}
    try:
        from data.mpt_engine import calculate_mpt
        
        top_tickers = [c["ticker"] for c in top]
        if len(top_tickers) > 1:
            mpt_res = calculate_mpt(top_tickers, dcf_cache)
            mpt_weights = mpt_res.get("weights_tangency", {})
    except Exception:
        pass # Graceful fallback if Yahoo Finance rate limits fail

    for c in top:
        # Step 1: Base weight purely from DCF Upside & Sector Set Percentages
        w_score = c["score"] / total_score
        
        # Step 2: Inject MPT Tangency Optimization Weight
        # Fallback to equitable index weight if MPT failed to compute for this stock
        w_mpt = mpt_weights.get(c["ticker"], 1.0 / len(top))
        
        # Step 3: Hybrid Allocation Math
        # 60% MPT Sharpe efficiency + 40% DCF/Sector gap targets
        alloc_frac = (w_mpt * 0.60) + (w_score * 0.40)
        
        dollars = total_deploy * alloc_frac
        price = c["price"]
        shares = int(dollars // price) if price > 0 else 0
        sector_short = c["sector"].split(" ", 1)[1] if " " in c["sector"] else c["sector"]
        gap_str = f"{c['sector_gap']:.1%} sector gap" if c["sector_gap"] > 0.01 else "sector balanced"
        upside_str = f"{c['dcf_upside']:+.1f}% DCF upside" if c["dcf_upside"] != 0 else "DCF upside not yet analyzed"
        rationale = f"{sector_short}: {gap_str} · {upside_str}"
        suggestions.append(Suggestion(
            ticker=c["ticker"], name=c["name"], sector=c["sector"],
            note=c["note"], dcf_upside_pct=c["dcf_upside"],
            sector_gap_pct=c["sector_gap"],
            composite_score=round(c["score"] * 100, 1),
            suggested_dollars=round(dollars, 2),
            suggested_shares=float(shares),
            current_price=price, rationale=rationale,
            div_focused=c["div_focused"],
            dcf_intrinsic=c["dcf_intrinsic"],
        ))

    return suggestions
