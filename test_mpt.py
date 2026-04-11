import sys; sys.path.append('.')
from data.mpt_engine import calculate_mpt, fetch_historical_returns

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "BRK-B", "JPM", "JNJ", "V", "PG"]
ret = fetch_historical_returns(tickers)
mpt = calculate_mpt(ret, {})
print("Tangency Weights:")
for k, v in mpt.get("weights_tangency", {}).items():
    if v > 0.01:
        print(f"  {k}: {v:.2%}")
