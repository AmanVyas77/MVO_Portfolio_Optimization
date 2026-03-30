import yfinance as yf
import pandas as pd
import numpy as np
import scipy.optimize as sco
import scipy.stats as stats
from datetime import datetime, timedelta

# ==========================================
# Step 1: Data Ingestion
# ==========================================

# 100 Liquid Large-Cap US Stocks (Hardcoded to ensure availability)
tickers = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "BRK-B", "LLY", "AVGO",
    "JPM", "V", "UNH", "XOM", "MA", "JNJ", "PG", "HD", "COST", "ABBV",
    "MRK", "ORCL", "CVX", "BAC", "CRM", "KO", "AMD", "ACN", "PEP", "NFLX",
    "LIN", "DIS", "MCD", "WMT", "CSCO", "INTC", "VZ", "PFE", "CMCSA", "T",
    "NKE", "PM", "IBM", "GE", "UNP", "CAT", "RTX", "HON", "AMGN", "MMM",
    "COP", "BA", "LMT", "GS", "MS", "C", "WFC", "AXP", "SPGI", "BLK",
    "SCHW", "MDT", "ABT", "DHR", "INTU", "QCOM", "TXN", "AMAT", "NOW", "ISRG",
    "ZTS", "GILD", "BKNG", "SYK", "EL", "ADP", "TJX", "PLD", "MMC", "CB",
    "PGR", "CI", "ETN", "LOW", "VRTX", "BSX", "REGN", "ADI", "PANW", "KLAC",
    "SNPS", "CDNS", "DE", "NEE", "SO", "DUK", "MO", "USB", "TFC"
]

benchmarks = ["^GSPC", "^IRX"]
all_tickers = tickers + benchmarks

print(f"Downloading data for {len(all_tickers)} assets...")
start_date = (datetime.now() - timedelta(days=365*10)).strftime('%Y-%m-%d')
end_date = datetime.now().strftime('%Y-%m-%d')

# Download data
# Download data
raw_data = yf.download(all_tickers, start=start_date, end=end_date, progress=False)

print(f"Data columns levels: {raw_data.columns}")

if 'Adj Close' in raw_data.columns:
    data = raw_data['Adj Close']
elif 'Adj Close' in raw_data.columns.get_level_values(0):
    # MultiIndex case where Adj Close is the first level
    data = raw_data.xs('Adj Close', axis=1, level=0)
else:
    print("'Adj Close' not found. Available columns:", raw_data.columns)
    # Fallback to Close if available
    if 'Close' in raw_data.columns:
        print("Using 'Close' instead.")
        data = raw_data['Close']
    elif 'Close' in raw_data.columns.get_level_values(0):
         data = raw_data.xs('Close', axis=1, level=0)
    else:
        raise KeyError("'Adj Close' and 'Close' columns not found in downloaded data.")

missing_counts = data.isnull().sum()
valid_assets = missing_counts[missing_counts < len(data) * 0.1].index # Drop assets with >10% missing
data = data[valid_assets]

# Separate benchmarks and stocks
irx = data['^IRX']
market = data['^GSPC']
stocks = data.drop(columns=['^GSPC', '^IRX'], errors='ignore')

# Calculate Returns
# Convert IRX from annualized percentage to daily decimal
# Approximation: IRX is %, so divide by 100, then divide by 252
rf_rate = (irx / 100) / 252 
rf_rate = rf_rate.fillna(method='ffill').fillna(0) # Fill gaps in IRX

stock_returns = stocks.pct_change().dropna()
market_returns = market.pct_change().dropna()
rf_rate = rf_rate.reindex(stock_returns.index).ffill()

# Calculate Excess Returns
excess_stock_returns = stock_returns.sub(rf_rate, axis=0)
excess_market_returns = market_returns.sub(rf_rate, axis=0)

# ==========================================
# Step 2: Train/Test Split
# ==========================================
split_date = '2025-01-01'
is_data = excess_stock_returns.loc[:split_date]
oos_data = excess_stock_returns.loc[split_date:]

is_market = excess_market_returns.loc[:split_date]
oos_market = excess_market_returns.loc[split_date:]

print(f"In-Sample Period: {is_data.index.min().date()} to {is_data.index.max().date()}")
print(f"Out-of-Sample Period: {oos_data.index.min().date()} to {oos_data.index.max().date()}")

# ==========================================
# Step 3: Unrestricted MVO (Analytical)
# ==========================================
print("\n--- Unrestricted MVO (Analytical) ---")

mu = is_data.mean()
sigma = is_data.cov()
sigma_inv = np.linalg.inv(sigma)
ones = np.ones(len(mu))

# Tangency Portfolio Weights (Unrestricted)
# w = (Sigma^-1 * mu) / (1.T * Sigma^-1 * mu) --- NOTE: This formula is for GMV or Tangency depending on mu usage.
# Standard Tangency Portfolio formula to maximize Sharpe (assuming Rf=0 since we use excess returns):
# w ~ Sigma^-1 * mu. Then normalize so sum(w) = 1.
raw_weights = sigma_inv @ mu
w_unrestricted = raw_weights / (np.ones(len(mu)) @ raw_weights)

# Metrics
is_portfolio_ret = is_data @ w_unrestricted
is_sharpe = (is_portfolio_ret.mean() / is_portfolio_ret.std()) * np.sqrt(252)

market_sharpe = (is_market.mean() / is_market.std()) * np.sqrt(252)

print(f"IS Market Sharpe Ratio: {market_sharpe:.4f}")
print(f"IS Unrestricted MVO Sharpe Ratio: {is_sharpe:.4f}")
print(f"Max Weight: {w_unrestricted.max():.4f}")
print(f"Min Weight: {w_unrestricted.min():.4f}")

if w_unrestricted.max() > 2 or w_unrestricted.min() < -2:
    print("Comment: Extreme weights observed. Leverage is significant.")
else:
    print("Comment: Weights are within reasonable bounds.")

# ==========================================
# Step 4: Out-of-Sample Performance (Unrestricted)
# ==========================================
oos_portfolio_ret = oos_data @ w_unrestricted
oos_sharpe = (oos_portfolio_ret.mean() / oos_portfolio_ret.std()) * np.sqrt(252)
oos_cum_ret = (1 + oos_portfolio_ret).cumprod()

print(f"OOS Unrestricted MVO Sharpe Ratio: {oos_sharpe:.4f}")

# ==========================================
# Step 5: Restricted Optimization (Numerical)
# ==========================================
print("\n--- Restricted MVO (Numerical) ---")

def neg_sharpe_ratio(weights, mu, sigma):
    p_ret = weights @ mu
    p_vol = np.sqrt(weights.T @ sigma @ weights)
    return -(p_ret / p_vol)

constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
bounds = tuple((0, 1) for _ in range(len(mu))) # Long-only constraint

initial_guess = np.ones(len(mu)) / len(mu)
result = sco.minimize(neg_sharpe_ratio, initial_guess, args=(mu, sigma),
                      method='SLSQP', bounds=bounds, constraints=constraints)

w_restricted = result.x

# Metrics
is_rest_ret = is_data @ w_restricted
is_rest_sharpe = (is_rest_ret.mean() / is_rest_ret.std()) * np.sqrt(252)

oos_rest_ret = oos_data @ w_restricted
oos_rest_sharpe = (oos_rest_ret.mean() / oos_rest_ret.std()) * np.sqrt(252)

print(f"IS Restricted MVO Sharpe Ratio: {is_rest_sharpe:.4f}")
print(f"OOS Restricted MVO Sharpe Ratio: {oos_rest_sharpe:.4f}")


import scipy.stats as stats

# ... (omitted code) ...

# ==========================================
# Step 6: Alpha Analysis
# ==========================================
print("\n--- Alpha Analysis ---")

def calculate_alpha(strategy_excess_returns, market_excess_returns):
    # Align data
    combined = pd.concat([strategy_excess_returns, market_excess_returns], axis=1).dropna()
    y = combined.iloc[:, 0]
    x = combined.iloc[:, 1]
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    
    alpha = intercept
    # t-stat for the intercept (alpha) is not directly provided by linregress (it gives p-value for slope).
    # We need to calculate t-stat for alpha manually if we want it, or rely on p-value if we can derive it.
    # However, linregress p-value is for the slope (beta), NOT alpha.
    # So we should use sm.OLS... but sm is broken.
    # Alternative: Use numpy for OLS to get alpha and manually compute t-stat.
    
    # Recalculating using Matrix Algebra for correct Alpha t-stats
    X = np.vstack([np.ones(len(x)), x]).T
    beta_hat = np.linalg.inv(X.T @ X) @ X.T @ y
    alpha = beta_hat[0]
    
    # Residuals
    y_hat = X @ beta_hat
    residuals = y - y_hat
    dof = len(y) - 2
    sigma_squared = np.sum(residuals**2) / dof
    var_beta = sigma_squared * np.linalg.inv(X.T @ X)
    se_alpha = np.sqrt(var_beta[0, 0])
    
    t_stat = alpha / se_alpha
    # Two-tailed p-value
    p_value_alpha = 2 * (1 - stats.t.cdf(np.abs(t_stat), dof))
    
    return alpha, t_stat, p_value_alpha

# Unrestricted
alpha_unr_is, t_unr_is, p_unr_is = calculate_alpha(is_portfolio_ret, is_market)
alpha_unr_oos, t_unr_oos, p_unr_oos = calculate_alpha(oos_portfolio_ret, oos_market)

# Restricted
alpha_res_is, t_res_is, p_res_is = calculate_alpha(is_rest_ret, is_market)
alpha_res_oos, t_res_oos, p_res_oos = calculate_alpha(oos_rest_ret, oos_market)


print("Unrestricted Strategy:")
print(f"  IS Alpha (Daily): {alpha_unr_is:.6f} (t={t_unr_is:.2f}, p={p_unr_is:.4f})")
print(f"  OOS Alpha (Daily): {alpha_unr_oos:.6f} (t={t_unr_oos:.2f}, p={p_unr_oos:.4f})")

print("Restricted Strategy:")
print(f"  IS Alpha (Daily): {alpha_res_is:.6f} (t={t_res_is:.2f}, p={p_res_is:.4f})")
print(f"  OOS Alpha (Daily): {alpha_res_oos:.6f} (t={t_res_oos:.2f}, p={p_res_oos:.4f})")

print("\nConclusion:")
if p_unr_oos < 0.05:
    print("Unrestricted strategy has statistically significant OOS alpha.")
else:
    print("Unrestricted strategy does NOT have statistically significant OOS alpha.")

if p_res_oos < 0.05:
    print("Restricted strategy has statistically significant OOS alpha.")
else:
    print("Restricted strategy does NOT have statistically significant OOS alpha.")

# ==========================================
# Step 7: Export Data for Visualization
# ==========================================
print("\n--- Exporting Data ---")
unrestricted_returns = pd.concat([is_portfolio_ret, oos_portfolio_ret])
restricted_returns = pd.concat([is_rest_ret, oos_rest_ret])
# Ensure indices align
market_full = pd.concat([is_market, oos_market])

export_df = pd.DataFrame({
    'Market': market_full,
    'Unrestricted': unrestricted_returns,
    'Restricted': restricted_returns
})

export_df.to_csv('returns_data.csv')
print("Returns data saved to returns_data.csv")
