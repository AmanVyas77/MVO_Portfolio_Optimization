import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import scipy.optimize as sco
import sys
import os

# --- Configuration ---
TICKERS = [
    'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA', 'META', 'TSLA', 'JPM', 'JNJ', 'V',
    'PG', 'MA', 'HD', 'CVX', 'MRK', 'ABBV', 'PEP', 'KO', 'LLY', 'BAC',
    'AVGO', 'COST', 'WMT', 'TMO', 'CSCO', 'MCD', 'DIS', 'PFE', 'ABT', 'DHR',
    'NFLX', 'NKE', 'ORCL', 'CMCSA', 'ADBE', 'XOM', 'TXN', 'VZ', 'PM', 'UNH'
] # 40 Stocks
START_DATE = '2019-01-01'
END_DATE = '2024-01-01'
DATA_FILENAME = 'adjusted_close_prices.csv'
TRADING_DAYS = 252

def get_data(tickers, start, end, filename):
    print("Step 1: Data Ingestion...")
    try:
        print(f"Attempting to download data for {len(tickers)} tickers from yfinance...")
        data = yf.download(tickers, start=start, end=end)
        
        # Check if 'Adj Close' exists, otherwise use 'Close'
        if 'Adj Close' in data.columns.get_level_values(0):
            data = data['Adj Close']
        elif 'Close' in data.columns.get_level_values(0):
            print("'Adj Close' not found. Using 'Close' (likely auto-adjusted).")
            data = data['Close']
        else:
            raise ValueError("Neither 'Adj Close' nor 'Close' found in data.")

        if data.empty or data.shape[1] < 2:
             raise ValueError("yfinance returned insufficient data.")
        # Drop columns with too many NaNs if any
        data = data.dropna(axis=1, how='any') # Keep only stocks with full history
        print("Data downloaded successfully.")
    except Exception as e:
        print(f"yfinance failed: {e}")
        print(f"Fallback: Loading from {filename}...")
        if os.path.exists(filename):
            data = pd.read_csv(filename, index_col=0, parse_dates=True)
            # Filter for columns that are in our ticker list if possible, or just use what's there
            common_tickers = list(set(data.columns) & set(tickers))
            if common_tickers:
                data = data[common_tickers]
            print("Loaded data from file.")
        else:
            print(f"Error: {filename} not found.")
            sys.exit(1)
    
    return data

def portfolio_volatility_analytical(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(TRADING_DAYS)

def portfolio_return(weights, mean_returns):
    return np.sum(mean_returns * weights) * TRADING_DAYS

def min_variance_analytical(mean_returns, cov_matrix):
    # Standard Lagrangian Analytic Solution
    # Inverse Covariance
    inv_cov = np.linalg.inv(cov_matrix)
    ones = np.ones(len(mean_returns))
    
    A = np.dot(ones.T, np.dot(inv_cov, ones))
    B = np.dot(ones.T, np.dot(inv_cov, mean_returns))
    C = np.dot(mean_returns.T, np.dot(inv_cov, mean_returns))
    D = A * C - B**2
    
    return A, B, C, D

def get_analytical_frontier_vol(r, A, B, C, D):
    # Variance at return r: var = (A*r^2 - 2*B*r + C) / D
    # This is for the hyperbola in Mean-StdDev space (parabola in Mean-Var space)
    # Actually, the formula for variance sigma^2 is:
    # sigma^2 = (A*r^2 - 2*B*r + C) / D  <-- wait, check this.
    # The standard equation is usually sigma^2 = (C - 2*B*E + A*E^2) / D
    # Let's verify:
    # L = w'Sw - lam1(w'1 - 1) - lam2(w'mu - E)
    # Result: sigma^2 = (A*E^2 - 2*B*E + C) / D
    
    var = (A * r**2 - 2 * B * r + C) / D
    # Ensure non-negative (float matching issues)
    var = np.maximum(var, 0)
    return np.sqrt(var * TRADING_DAYS) # Annualized Volatility (assuming inputs were daily, but matrix algebra usually on annualized directly or consistent units)
    # Actually if inputs are daily, A,B,C are based on daily.
    # Let's standardize: pass ANNUALIZED mean and covariance to this function.

# --- Main Logic ---

# 1. Get Data
data = get_data(TICKERS, START_DATE, END_DATE, DATA_FILENAME)
returns = np.log(data / data.shift(1)).dropna()

# Annualize stats for Optimization
mu_daily = returns.mean()
cov_daily = returns.cov()

mu_annual = mu_daily * TRADING_DAYS
cov_annual = cov_daily * TRADING_DAYS

print(f"Using {len(mu_annual)} stocks for analysis.")

# 2. Diversification Analysis
print("Step 2: Diversification Analysis (Risk vs N)...")
ns = range(2, len(mu_annual) + 1)
diversification_vols = []

for n in ns:
    # Random selection
    selected_tickers = np.random.choice(mu_annual.index, n, replace=False)
    
    # Equal weights
    w = np.ones(n) / n
    
    # Subset covariance
    # Need to be careful to select sub-matrix properly
    sub_cov = cov_annual.loc[selected_tickers, selected_tickers]
    
    vol = np.sqrt(np.dot(w.T, np.dot(sub_cov, w)))
    diversification_vols.append(vol)

plt.figure(figsize=(10, 6))
plt.plot(ns, diversification_vols, marker='o')
plt.title("Diversification Benefit: Portfolio Risk vs Number of Stocks")
plt.xlabel("Number of Stocks (N)")
plt.ylabel("Annualized Portfolio Volatility")
plt.grid(True)
# Determine output directory based on script location
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd() # Fallback for Jupyter Notebooks
output_dir = script_dir # Save in same folder as script

plt.savefig(os.path.join(output_dir, "diversification.png"))
print(f"Saved {os.path.join(output_dir, 'diversification.png')}")

# 3. Analytical Frontier (Unconstrained)
print("Step 3: Analytical Efficient Frontier...")
A, B, C, D = min_variance_analytical(mu_annual, cov_annual)

# Generate returns range for plotting
target_returns = np.linspace(mu_annual.min(), mu_annual.max(), 100)
analytical_vols = [np.sqrt((A * r**2 - 2 * B * r + C) / D) for r in target_returns]
# Note: Input mu and cov were already annualized, so A,B,C,D are annualized units. No need to mul by sqrt(252) again.

# 4. Numerical Frontier (Constrained: 0 <= w <= 1)
print("Step 4: Numerical Efficient Frontier (Constrained)...")

def get_constrained_frontier(mean_rets, cov_mat, targets):
    frontier_vols = []
    num_assets = len(mean_rets)
    bounds = tuple((0, 1) for _ in range(num_assets))
    
    # Initial guess: Equal weights
    init_guess = num_assets * [1. / num_assets,]
    
    for target in targets:
        constraints = (
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},         # sum(w) = 1
            {'type': 'eq', 'fun': lambda x: np.sum(x * mean_rets) - target} # Expected Return = target
        )
        
        result = sco.minimize(
            lambda x: np.dot(x.T, np.dot(cov_mat, x)), # Minimize Variance
            init_guess,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        if result.success:
            frontier_vols.append(np.sqrt(result.fun))
        else:
            frontier_vols.append(np.nan) # Solver failed for this target
            
    return frontier_vols

constrained_vols = get_constrained_frontier(mu_annual, cov_annual, target_returns)

# 5. Subset Analysis (First 15 stocks)
print("Step 5: Subset Analysis (Constrained, N=15)...")
subset_tickers = mu_annual.index[:15]
subset_mu = mu_annual[subset_tickers]
subset_cov = cov_annual.loc[subset_tickers, subset_tickers]

# Range for subset might be different, let's stick to the same range to see comparison, 
# or clip to subset min/max to avoid infeasible targets
subset_targets = np.linspace(subset_mu.min(), subset_mu.max(), 100)
subset_vols = get_constrained_frontier(subset_mu, subset_cov, subset_targets)


# 6. Final Visualization
print("Step 6: Final Visualization...")
plt.figure(figsize=(12, 8))

# Analytical
plt.plot(analytical_vols, target_returns, 'r--', label='Analytical (Unconstrained, Shorting Allowed)')

# Constrained (All)
plt.plot(constrained_vols, target_returns, 'b-', linewidth=2, label=f'Constrained (All {len(mu_annual)} stocks, No Shorting)')

# Constrained (Subset)
plt.plot(subset_vols, subset_targets, 'g-', linewidth=2, label=f'Constrained Subset ({len(subset_mu)} stocks, No Shorting)')

plt.title("Mean-Variance Efficient Frontiers")
plt.xlabel("Annualized Volatility (Risk)")
plt.ylabel("Annualized Expected Return")
plt.legend()
plt.grid(True)

plt.savefig(os.path.join(output_dir, "efficient_frontiers.png"))
print(f"Saved {os.path.join(output_dir, 'efficient_frontiers.png')}")

# Analysis
print("\n--- Analysis ---")
print("Does the mean-variance frontier move when we reduce the universe of stocks?")
print("Yes, the frontier contracts (shifts to the right/down).")
print("\nHow and why?")
print("1. Diversification: A larger universe offers more imperfectly correlated assets, allowing for better risk reduction (lower volatility) for a given level of return.")
print("2. Opportunity Set: By restricting the universe to a subset (e.g., 15 stocks), we remove potential assets that could have improved the portfolio's risk-return profile. The unconstrained/full-universe frontier will always be equal to or 'better' (more to the left/up) than the subset frontier.")
print("3. Constraints: The 'No Short Selling' constraint also pulls the frontier inward compared to the analytical unconstrained solution, as we cannot exploit negative correlations via short positions.")

print("\nDone.")
