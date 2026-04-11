# 💎 Generational Wealth Portfolio Builder

A sophisticated financial analysis and portfolio management tool designed to model long-term wealth compounding using professional-grade valuation techniques.

## 🚀 Key Features

- **📊 Portfolio Projections**: Model 30-year wealth growth with stock-level DRIP (Dividend Reinvestment) and dynamic risk-adjusted returns.
- **🔬 Advanced Stock Analysis**:
  - **Forward DCF**: Calculate intrinsic value based on multi-stage Discounted Cash Flow models.
  - **Reverse DCF**: Solve for the growth rate the market is currently pricing in.
- **🏗️ Smart Portfolio Builder**: Shares-based holdings management with automated capital deployment suggestions and sector-tiered rebalancing.
- **🤖 AI-Powered Risk Reports**: Seamless integration with the SEC EDGAR database to scrape 10-K filings and analyze qualitative risks using Llama 4.
- **📋 Client-Ready Reporting**: Generate comprehensive HTML reports summarizing portfolio health and valuation assessments.

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.9+
- A virtual environment (recommended)

### Local Launch
You can launch the application directly using Python. The app will automatically handle dependency updates and Streamlit configuration.

```powershell
python app.py
```

*Note: The app will automatically find an available port (defaulting to 8501 or 8502).*

## ⚙️ Configuration
The app uses a `secrets.json` file to store sensitive API credentials for the AI Analyst. You can configure these directly within the **API Settings** tab of the application.

## 🛡️ Disclaimer
*This application is for educational and modeling purposes only. It does not constitute financial advice. All investment involves risk.*
