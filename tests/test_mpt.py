"""
tests/test_mpt.py
-----------------
Quick smoke test for the MPT engine.
Run from the project root:  python tests/test_mpt.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.mpt_engine import calculate_mpt, fetch_historical_returns

tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "BRK-B", "JPM", "JNJ", "V", "PG"]
ret = fetch_historical_returns(tickers)
mpt = calculate_mpt(ret, {})
print("Tangency Weights:")
for k, v in mpt.get("weights_tangency", {}).items():
    if v > 0.01:
        print(f"  {k}: {v:.2%}")
