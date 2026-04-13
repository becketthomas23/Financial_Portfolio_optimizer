# 💎 Generational Wealth Portfolio Builder

> A professional-grade financial analysis and portfolio management tool built with Python and Streamlit.
> Model long-term wealth compounding with real market data, multi-stage DCF valuation, AI-powered risk reports, and sector-tiered rebalancing intelligence.

> [!WARNING]
> **This project is for educational and informational purposes only.**
> Nothing in this application constitutes financial advice, a solicitation, or a recommendation to buy, sell, or hold any security.
> All projections, valuations, and models rely on historical data and assumptions that may not reflect future results.
> **Always consult a licensed financial professional before making any investment decisions.**

---

## ✨ Features

| Tab | Description |
|-----|-------------|
| 📊 **Portfolio Projections** | 30-year stock-level wealth forecast with DRIP reinvestment, dynamic Sharpe-adjusted returns, and milestone charts |
| 🔬 **Stock Analysis (DCF)** | Forward DCF (intrinsic value) + Reverse DCF (what growth the market is pricing in), with full analyst override panel |
| 🏗️ **Portfolio Builder** | Shares-based holdings management, auto-deploy cash to highest-rated underweight sectors, and tiered rebalancing alerts |
| 📋 **Watchlist & Reports** | Track stocks, generate a downloadable client-ready HTML report |
| ⚙️ **API Settings** | Configure your AI provider (any OpenAI-compatible endpoint) for SEC 10-K risk analysis |

---

## 🚀 Quick Start

> **One command is all you need.** The app will handle dependency installation and launch automatically.

### Prerequisites
- **Python 3.9+** — [Download here](https://www.python.org/downloads/)
- A virtual environment is recommended but optional

### Run the App

```powershell
# Clone the repo
git clone https://github.com/your-username/generational-wealth-builder.git
cd generational-wealth-builder

# Launch — dependencies install automatically on first run
python app.py
```

The app will open at **http://localhost:8501** in your browser.

> **Windows users:** You can also double-click `run.bat` instead of opening a terminal.

---

## ⚙️ AI / API Setup (Optional)

The SEC 10-K AI Analyst feature requires an **OpenAI-compatible API endpoint** (e.g., OpenAI, Groq, Ollama, or any self-hosted model).

1. Copy the example secrets file:
   ```powershell
   copy secrets.json.example secrets.json
   ```
2. Fill in your credentials in `secrets.json`:
   ```json
   {
       "llm_base_url": "https://your-endpoint/v1",
       "llm_model":    "your-model-name",
       "llm_api_key":  "sk-your-api-key-here"
   }
   ```
3. Alternatively, configure credentials directly inside the **⚙️ API Settings** tab — they save automatically to `secrets.json`.

> `secrets.json` is listed in `.gitignore` and will **never** be committed to the repo.

---

## 🗂️ Project Structure

```
.
├── app.py                  # Main entry point — run this to start the app
├── run.bat                 # Windows convenience launcher (calls app.py)
├── requirements.txt        # Python dependencies
├── secrets.json.example    # API credentials template (copy → secrets.json)
│
├── data/
│   ├── fetcher.py          # Yahoo Finance data pipeline (prices, betas, financials)
│   ├── mpt_engine.py       # Modern Portfolio Theory — efficient frontier, Sharpe ratio
│   └── sec_edgar.py        # SEC EDGAR 10-K filing scraper
│
├── models/
│   ├── dcf.py              # Forward DCF model (WACC, FCFF projections, sensitivity)
│   ├── reverse_dcf.py      # Reverse DCF solver (implied growth rate)
│   ├── portfolio.py        # Portfolio / Position classes, suggestion engine
│   ├── projections.py      # Wealth projection engine (DRIP, compounding)
│   └── ai_analyst.py       # LLM connector for 10-K risk analysis
│
└── ui/
    ├── charts.py           # Plotly chart builders (area, waterfall, donut, heatmap)
    └── components.py       # Streamlit UI helpers (CSS injection, badges, cards)
```

---

## 🛡️ Disclaimer

This application is for **educational and modeling purposes only**. It does not constitute financial advice. All investment involves risk, and all models rely on assumptions that may not reflect future outcomes. Always consult a licensed financial professional before making investment decisions.
