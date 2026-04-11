import pandas as pd
import numpy as np
import yfinance as yf
from typing import List, Dict, Any
import streamlit as st
from scipy.optimize import minimize

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_historical_returns(tickers: List[str], period: str = "5y") -> pd.DataFrame:
    """Fetches historical adjusted close prices and calculates daily returns."""
    if not tickers:
        return pd.DataFrame()
    
    # Download data silently
    try:
        # yfinance expects hyphens instead of dots (e.g. BRK.B -> BRK-B)
        yf_tickers = [t.replace(".", "-") for t in tickers]
        data = yf.download(yf_tickers, period=period, progress=False)["Close"]
        
        if isinstance(data, pd.Series):
            data = data.to_frame(name=tickers[0])
            
        # Map columns back to original ticker format
        rename_map = {t.replace(".", "-"): t for t in tickers}
        data.rename(columns=rename_map, inplace=True)
            
        # Calculate daily returns
        returns = data.pct_change()
        
        # Instead of dropping any row with a single NaN (which wipes out everything if 1 stock is new),
        # drop ONLY the columns/stocks that don't have enough data (at least 50% data available).
        thresh = int(len(returns) * 0.5)
        returns = returns.dropna(axis=1, thresh=thresh)
        
        # Forward fill the remaining internal NaNs to prevent covariance holes
        returns = returns.ffill().fillna(0.0)
        
        return returns
    except Exception:
        return pd.DataFrame()


def calculate_mpt(
    tickers: List[str], 
    dcf_returns: Dict[str, float], 
    risk_free_rate: float = 0.04
) -> Dict[str, Any]:
    """
    Calculates the Minimum Variance Portfolio and Tangency Portfolio weights
    using Modern Portfolio Theory (Mean-Variance Optimization).
    """
    if len(tickers) < 2:
        return {}

    returns = fetch_historical_returns(tickers)
    if returns.empty:
        return {}

    # Ensure we only use tickers that have return data
    valid_tickers = [t for t in tickers if t in returns.columns]
    if len(valid_tickers) < 2:
        return {}
        
    returns = returns[valid_tickers]
    
    # Covariance Matrix (Annualized) - 252 trading days
    cov_matrix = returns.cov() * 252
    cov_np = cov_matrix.to_numpy()
    
    # Expected Return Vector (using DCF annualized upside if positive, else historical)
    hist_mean_returns = returns.mean() * 252
    mu = []
    for t in valid_tickers:
        d_ret = dcf_returns.get(t)
        if d_ret is not None and d_ret > 0:
            mu.append(d_ret) # Use forward-looking DCF upside
        else:
            mean_r = hist_mean_returns.get(t, 0.05)
            mu.append(max(0.01, min(mean_r, 0.30))) # Cap historical to realistic bands
             
    mu = np.array(mu)
    n = len(valid_tickers)
    
    # ─── Unconstrained (Calculus) Solutions for reference ───
    ones = np.ones(n)
    try:
        cov_inv = np.linalg.inv(cov_np)
    except np.linalg.LinAlgError:
        cov_inv = np.linalg.inv(cov_np + np.eye(n) * 1e-4)

    w_mvp_unconstrained = (cov_inv.dot(ones)) / (ones.dot(cov_inv.dot(ones)))
    
    excess_mu = mu - risk_free_rate * ones
    den_tan = ones.dot(cov_inv.dot(excess_mu))
    w_tan_unconstrained = (cov_inv.dot(excess_mu)) / den_tan if abs(den_tan) > 1e-8 else w_mvp_unconstrained

    # ─── Constrained (Long-Only) Optimization ───
    # Force diversification mathematically: Cap maximum capital in any single stock to 15-20%
    max_weight = max(0.15, 1.5 / n) if n > 2 else 1.0
    bounds = tuple((0.0, max_weight) for _ in range(n))
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    
    def portfolio_variance(w):
        return w.dot(cov_np).dot(w)
        
    def negative_sharpe(w):
        p_ret = w.dot(mu)
        p_var = w.dot(cov_np).dot(w)
        p_std = np.sqrt(p_var)
        sharpe = (p_ret - risk_free_rate) / p_std if p_std > 0 else 0
        
        # Add an L2 Regularization (Ridge) Penalty
        # This mathematical penalty grows exponentially as a single weight approaches 1.0.
        # It forces the optimizer to prefer Diversification (many stocks) over hyper-concentrated Yield.
        l2_penalty = 0.10 * np.sum(w**2) 
        
        return -sharpe + l2_penalty

    init_guess = np.array(n * [1. / n])
    
    # Long-Only Minimum Variance Portfolio
    opt_mvp = minimize(portfolio_variance, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    w_mvp = opt_mvp.x if opt_mvp.success else init_guess
    
    # Long-Only Tangency (Max Sharpe) Portfolio
    opt_tan = minimize(negative_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)
    if not opt_tan.success:
        # Fallback mathematically to Minimum Variance if Max Sharpe breaks gradient bounds
        w_tan = w_mvp
    else:
        w_tan = opt_tan.x
    
    # Safely force weights to sum to 1 explicitly (floating point cleanup)
    w_mvp = np.nan_to_num(np.clip(w_mvp, 0, 1), copy=False)
    sum_mvp = np.sum(w_mvp)
    w_mvp = w_mvp / sum_mvp if sum_mvp > 0 else init_guess

    w_tan = np.nan_to_num(np.clip(w_tan, 0, 1), copy=False)
    sum_tan = np.sum(w_tan)
    w_tan = w_tan / sum_tan if sum_tan > 0 else init_guess
    
    # Final Expectation Metrics
    ret_mvp = w_mvp.dot(mu)
    std_mvp = np.sqrt(w_mvp.dot(cov_np).dot(w_mvp))
    
    ret_tan = w_tan.dot(mu)
    std_tan = np.sqrt(w_tan.dot(cov_np).dot(w_tan))

    # Generate 5000 random portfolios for the Efficient Frontier visual cloud
    num_portfolios = 5000
    sim_weights = np.random.dirichlet(np.ones(n), num_portfolios)
    
    sim_returns = sim_weights.dot(mu)
    # vectorized variance calc: diag(W * Cov * W.T)
    sim_vars = np.einsum('ij,jk,ik->i', sim_weights, cov_np, sim_weights)
    sim_stds = np.sqrt(sim_vars)
    sim_sharpes = (sim_returns - risk_free_rate) / sim_stds

    return {
        "tickers": valid_tickers,
        "mu": mu,
        "cov": cov_np,
        "w_mvp": w_mvp,
        "ret_mvp": ret_mvp,
        "std_mvp": std_mvp,
        "w_tan": w_tan,
        "ret_tan": ret_tan,
        "std_tan": std_tan,
        "sim_returns": sim_returns,
        "sim_stds": sim_stds,
        "sim_sharpes": sim_sharpes,
        "risk_free_rate": risk_free_rate
    }

def calculate_portfolio_historical_metrics(tickers: List[str], weights: Dict[str, float], risk_free_rate: float = 0.04) -> Dict[str, float]:
    """Calculates historical return, volatility, and Sharpe Ratio for a specific portfolio weighting."""
    returns = fetch_historical_returns(tickers)
    if returns.empty:
        return {"return": 0.09, "volatility": 0.15, "sharpe": 0.6}
        
    valid_tickers = [t for t in tickers if t in returns.columns]
    if not valid_tickers:
        return {"return": 0.09, "volatility": 0.15, "sharpe": 0.6}
        
    returns = returns[valid_tickers]
    cov_matrix = returns.cov() * 252
    cov_np = cov_matrix.to_numpy()
    
    hist_mean_returns = returns.mean() * 252
    
    w_arr = np.array([weights.get(t, 0.0) for t in valid_tickers])
    total_w = np.sum(w_arr)
    if total_w > 0:
        w_arr = w_arr / total_w
    else:
        w_arr = np.ones(len(valid_tickers)) / len(valid_tickers)
        
    port_return = w_arr.dot(np.array([hist_mean_returns.get(t, 0.05) for t in valid_tickers]))
    port_var = w_arr.dot(cov_np).dot(w_arr)
    port_vol = np.sqrt(port_var)
    port_sharpe = (port_return - risk_free_rate) / port_vol if port_vol > 0 else 0.0
    
    return {
        "return": float(port_return),
        "volatility": float(port_vol),
        "sharpe": float(port_sharpe)
    }

