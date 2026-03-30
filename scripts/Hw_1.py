"""
Homework 1: S&P 100 Stock Analysis with Excess Returns Calculation
==================================================================
This script performs the following:
1. Downloads Adjusted Close prices for S&P 100 tickers and ^IRX (risk-free rate)
2. Converts annual risk-free rate to daily rate
3. Splits data into training (pre-2025) and testing (2025+) sets
4. Calculates daily percentage returns and excess returns
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# 1. TICKER DEFINITIONS - S&P 100 Components
# =============================================================================
SP100_TICKERS = [
    'AAPL', 'ABBV', 'ABT', 'ACN', 'ADBE', 'AIG', 'AMD', 'AMGN', 'AMT', 'AMZN',
    'AVGO', 'AXP', 'BA', 'BAC', 'BK', 'BKNG', 'BLK', 'BMY', 'C', 'CAT',
    'CHTR', 'CL', 'CMCSA', 'COF', 'COP', 'COST', 'CRM', 'CSCO', 'CVS', 'CVX',
    'DE', 'DHR', 'DIS', 'DOW', 'DUK', 'EMR', 'EXC', 'F', 'FDX', 'GD',
    'GE', 'GILD', 'GM', 'GOOG', 'GOOGL', 'GS', 'HD', 'HON', 'IBM', 'INTC',
    'JNJ', 'JPM', 'KHC', 'KO', 'LIN', 'LLY', 'LMT', 'LOW', 'MA', 'MCD',
    'MDLZ', 'MDT', 'MET', 'META', 'MMM', 'MO', 'MRK', 'MS', 'MSFT', 'NEE',
    'NFLX', 'NKE', 'NVDA', 'ORCL', 'PEP', 'PFE', 'PG', 'PM', 'PYPL', 'QCOM',
    'RTX', 'SBUX', 'SCHW', 'SO', 'SPG', 'T', 'TGT', 'TMO', 'TMUS', 'TSLA',
    'TXN', 'UNH', 'UNP', 'UPS', 'USB', 'V', 'VZ', 'WFC', 'WMT', 'XOM'
]

RISK_FREE_TICKER = '^IRX'  # 13-week Treasury Bill rate

# =============================================================================
# 2. DATA ACQUISITION
# =============================================================================
print("=" * 70)
print("STEP 1: DATA ACQUISITION")
print("=" * 70)

# Define date range
START_DATE = '2016-01-01'
END_DATE = '2026-02-28'  # Through February 2026

print(f"\nDownloading data from {START_DATE} to {END_DATE}...")
print(f"Number of stock tickers: {len(SP100_TICKERS)}")

# Download stock data (Adjusted Close prices)
print("\nDownloading S&P 100 stock prices...")
stock_raw = yf.download(
    tickers=SP100_TICKERS,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=False,
    progress=True,
    group_by='ticker'
)

# Extract Adjusted Close prices - handle MultiIndex columns
print("\nExtracting Adjusted Close prices...")
stock_data = pd.DataFrame()
for ticker in SP100_TICKERS:
    try:
        if ticker in stock_raw.columns.get_level_values(0):
            stock_data[ticker] = stock_raw[ticker]['Adj Close']
    except (KeyError, TypeError):
        print(f"  Warning: Could not extract data for {ticker}")
        continue

print(f"\nStock data shape: {stock_data.shape}")
print(f"Date range: {stock_data.index.min()} to {stock_data.index.max()}")

# Download risk-free rate data
print("\nDownloading 13-week Treasury Bill rate (^IRX)...")
rf_raw = yf.download(
    tickers=RISK_FREE_TICKER,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=False,
    progress=True
)

# Extract the Adj Close for risk-free rate
if isinstance(rf_raw.columns, pd.MultiIndex):
    rf_data = rf_raw['Adj Close'].squeeze()
else:
    rf_data = rf_raw['Adj Close']

# Ensure rf_data is a Series
if isinstance(rf_data, pd.DataFrame):
    rf_data = rf_data.iloc[:, 0]

print(f"\nRisk-free rate data shape: {rf_data.shape}")
print(f"Date range: {rf_data.index.min()} to {rf_data.index.max()}")

# Download market proxy (SPY) for CAPM analysis
print("\nDownloading SPY (Market Proxy) for CAPM regression...")
MARKET_PROXY = 'SPY'
market_raw = yf.download(
    tickers=MARKET_PROXY,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=False,
    progress=True
)

# Extract Adj Close for market
if isinstance(market_raw.columns, pd.MultiIndex):
    market_prices = market_raw['Adj Close'].squeeze()
else:
    market_prices = market_raw['Adj Close']

if isinstance(market_prices, pd.DataFrame):
    market_prices = market_prices.iloc[:, 0]

print(f"\nMarket proxy data shape: {market_prices.shape}")
print(f"Date range: {market_prices.index.min()} to {market_prices.index.max()}")


# =============================================================================
# 3. PREPROCESSING
# =============================================================================
print("\n" + "=" * 70)
print("STEP 2: PREPROCESSING")
print("=" * 70)

# Convert risk-free rate from annual percentage to daily rate
# ^IRX is quoted as annual percentage (e.g., 4.5 means 4.5%)
# Daily rate = (Annual Rate / 100) / 252
TRADING_DAYS_PER_YEAR = 252
rf_daily = rf_data / 100 / TRADING_DAYS_PER_YEAR

print(f"\nConverted annual risk-free rate to daily rate (assuming {TRADING_DAYS_PER_YEAR} trading days)")
print(f"Sample daily risk-free rates (first 5):\n{rf_daily.head()}")

# Align data on common datetime index
# Use inner join to keep only dates where both stocks and rf rate are available
common_index = stock_data.index.intersection(rf_daily.index)
print(f"\nAligning data on common datetime index...")
print(f"Stock data dates: {len(stock_data.index)}")
print(f"Risk-free rate dates: {len(rf_daily.index)}")
print(f"Common dates: {len(common_index)}")

# Filter to common index
stock_prices_aligned = stock_data.loc[common_index].copy()
rf_daily_aligned = rf_daily.loc[common_index].copy()

# Handle missing values in stock prices
print(f"\nMissing values in stock prices before handling: {stock_prices_aligned.isna().sum().sum()}")

# Forward fill then backward fill to handle missing values
stock_prices_aligned = stock_prices_aligned.ffill().bfill()

print(f"Missing values in stock prices after handling: {stock_prices_aligned.isna().sum().sum()}")

# Drop any remaining columns with all NaN values
cols_before = stock_prices_aligned.shape[1]
stock_prices_aligned = stock_prices_aligned.dropna(axis=1, how='all')
cols_after = stock_prices_aligned.shape[1]

if cols_before != cols_after:
    print(f"Dropped {cols_before - cols_after} tickers with no data")
    print(f"Remaining tickers: {cols_after}")

print(f"\nFinal aligned data shapes:")
print(f"  Stock prices: {stock_prices_aligned.shape}")
print(f"  Daily risk-free rate: {rf_daily_aligned.shape}")

# =============================================================================
# 4. DATA SPLITTING
# =============================================================================
print("\n" + "=" * 70)
print("STEP 3: DATA SPLITTING")
print("=" * 70)

SPLIT_DATE = '2025-01-01'

# Training set: all dates prior to January 1, 2025
train_mask = stock_prices_aligned.index < SPLIT_DATE
test_mask = stock_prices_aligned.index >= SPLIT_DATE

train_prices = stock_prices_aligned[train_mask].copy()
test_prices = stock_prices_aligned[test_mask].copy()

train_rf = rf_daily_aligned[train_mask].copy()
test_rf = rf_daily_aligned[test_mask].copy()

print(f"\nSplit date: {SPLIT_DATE}")
print(f"\nTraining set:")
print(f"  Date range: {train_prices.index.min()} to {train_prices.index.max()}")
print(f"  Number of observations: {len(train_prices)}")
print(f"  Number of tickers: {train_prices.shape[1]}")

print(f"\nTesting set:")
print(f"  Date range: {test_prices.index.min()} to {test_prices.index.max()}")
print(f"  Number of observations: {len(test_prices)}")
print(f"  Number of tickers: {test_prices.shape[1]}")

# =============================================================================
# 5. TRANSFORMATION - Calculate Returns and Excess Returns
# =============================================================================
print("\n" + "=" * 70)
print("STEP 4: TRANSFORMATION - CALCULATING RETURNS")
print("=" * 70)

# Calculate daily percentage returns using vectorized operations
# Returns = (Price_t / Price_t-1) - 1
train_returns = train_prices.pct_change().dropna()
test_returns = test_prices.pct_change().dropna()

print(f"\nDaily percentage returns calculated using vectorized pct_change()")
print(f"Training returns shape: {train_returns.shape}")
print(f"Testing returns shape: {test_returns.shape}")

# Align risk-free rate with returns (after dropping first row from pct_change)
train_rf_aligned = train_rf.loc[train_returns.index]
test_rf_aligned = test_rf.loc[test_returns.index]

# Calculate excess returns: Stock Return - Daily Risk-Free Rate
# Using vectorized subtraction (broadcasting the rf rate across all columns)
train_excess_returns = train_returns.subtract(train_rf_aligned, axis=0)
test_excess_returns = test_returns.subtract(test_rf_aligned, axis=0)

print(f"\nExcess returns calculated (Stock Return - Daily Risk-Free Rate)")
print(f"Training excess returns shape: {train_excess_returns.shape}")
print(f"Testing excess returns shape: {test_excess_returns.shape}")

# Calculate market excess returns for CAPM analysis
market_returns = market_prices.pct_change().dropna()
market_returns_aligned = market_returns.loc[market_returns.index.intersection(stock_prices_aligned.index)]

# Split market returns
train_market_returns = market_returns_aligned[market_returns_aligned.index < SPLIT_DATE]
test_market_returns = market_returns_aligned[market_returns_aligned.index >= SPLIT_DATE]

# Align market returns with portfolio returns
train_market_returns = train_market_returns.loc[train_market_returns.index.intersection(train_returns.index)]
test_market_returns = test_market_returns.loc[test_market_returns.index.intersection(test_returns.index)]

# Calculate market excess returns
train_rf_market = train_rf.loc[train_rf.index.intersection(train_market_returns.index)]
test_rf_market = test_rf.loc[test_rf.index.intersection(test_market_returns.index)]
train_market_excess = train_market_returns - train_rf_market
test_market_excess = test_market_returns - test_rf_market

print(f"\nMarket excess returns calculated:")
print(f"  Training market excess returns: {len(train_market_excess)} observations")
print(f"  Testing market excess returns: {len(test_market_excess)} observations")

# =============================================================================
# 6. OUTPUT RESULTS
# =============================================================================
print("\n" + "=" * 70)
print("STEP 5: OUTPUT RESULTS")
print("=" * 70)

print("\n" + "-" * 70)
print("TRAINING SET - Daily Excess Returns (Head)")
print("-" * 70)
# Show first 5 rows and first 10 columns for readability
print(train_excess_returns.iloc[:5, :10].to_string())
print(f"\n... showing first 10 of {train_excess_returns.shape[1]} columns")

print("\n" + "-" * 70)
print("TESTING SET - Daily Excess Returns (Head)")
print("-" * 70)
print(test_excess_returns.iloc[:5, :10].to_string())
print(f"\n... showing first 10 of {test_excess_returns.shape[1]} columns")

# =============================================================================
# 7. SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 70)
print("SUMMARY STATISTICS")
print("=" * 70)

print("\nTraining Set Excess Returns Summary:")
print(f"  Mean daily excess return (annualized): {(train_excess_returns.mean().mean() * 252 * 100):.4f}%")
print(f"  Std dev (annualized): {(train_excess_returns.std().mean() * np.sqrt(252) * 100):.4f}%")
print(f"  Min daily excess return: {(train_excess_returns.min().min() * 100):.4f}%")
print(f"  Max daily excess return: {(train_excess_returns.max().max() * 100):.4f}%")

print("\nTesting Set Excess Returns Summary:")
print(f"  Mean daily excess return (annualized): {(test_excess_returns.mean().mean() * 252 * 100):.4f}%")
print(f"  Std dev (annualized): {(test_excess_returns.std().mean() * np.sqrt(252) * 100):.4f}%")
print(f"  Min daily excess return: {(test_excess_returns.min().min() * 100):.4f}%")
print(f"  Max daily excess return: {(test_excess_returns.max().max() * 100):.4f}%")

print("\nRisk-Free Rate Summary:")
print(f"  Training period avg annual rate: {(train_rf.mean() * TRADING_DAYS_PER_YEAR * 100):.4f}%")
print(f"  Testing period avg annual rate: {(test_rf.mean() * TRADING_DAYS_PER_YEAR * 100):.4f}%")

# =============================================================================
# 8. FULL HEAD OUTPUT (as requested)
# =============================================================================
print("\n" + "=" * 70)
print("FULL HEAD OUTPUT - TRAINING EXCESS RETURNS")
print("=" * 70)
print(train_excess_returns.head())

print("\n" + "=" * 70)
print("FULL HEAD OUTPUT - TESTING EXCESS RETURNS")
print("=" * 70)
print(test_excess_returns.head())

# =============================================================================
# 9. MEAN-VARIANCE OPTIMIZATION
# =============================================================================
print("\n" + "=" * 70)
print("STEP 6: MEAN-VARIANCE OPTIMIZATION")
print("=" * 70)

# matplotlib already imported at top of file

# -----------------------------------------------------------------------------
# 9.1 Compute Sample Statistics
# -----------------------------------------------------------------------------
print("\n--- Computing Sample Statistics ---")

# Mean daily excess returns vector (μ^e)
mu_excess = train_excess_returns.mean()
print(f"Mean excess returns vector shape: {mu_excess.shape}")

# Sample covariance matrix (Σ)
cov_matrix = train_excess_returns.cov()
print(f"Covariance matrix shape: {cov_matrix.shape}")

# Check if covariance matrix is invertible
cov_det = np.linalg.det(cov_matrix)
print(f"Covariance matrix determinant: {cov_det:.6e}")

# -----------------------------------------------------------------------------
# 9.2 Tangency Portfolio Weights Calculation
# -----------------------------------------------------------------------------
print("\n--- Calculating Tangency Portfolio Weights ---")

# Analytical formula: w = Σ^(-1) * μ^e
# Using pseudo-inverse for numerical stability
cov_inv = np.linalg.pinv(cov_matrix)
print("Using pseudo-inverse for numerical stability")

# Raw weights (before normalization)
raw_weights = cov_inv @ mu_excess

# Normalize weights to sum to 1
weights_sum = raw_weights.sum()
tangency_weights = raw_weights / weights_sum

print(f"\nRaw weights sum: {weights_sum:.4f}")
print(f"Normalized weights sum: {tangency_weights.sum():.4f}")

# Create weights Series for easier analysis
tangency_weights = pd.Series(tangency_weights, index=train_excess_returns.columns)

# -----------------------------------------------------------------------------
# 9.3 Calculate Sharpe Ratios
# -----------------------------------------------------------------------------
print("\n--- Calculating Sharpe Ratios ---")

# Equal-weighted benchmark
n_assets = len(tangency_weights)
equal_weights = np.ones(n_assets) / n_assets

# In-sample portfolio returns
# EW Portfolio daily excess returns
ew_portfolio_returns = (train_excess_returns * equal_weights).sum(axis=1)
ew_mean_daily = ew_portfolio_returns.mean()
ew_std_daily = ew_portfolio_returns.std()

# MVO Portfolio daily excess returns
mvo_portfolio_returns = (train_excess_returns * tangency_weights.values).sum(axis=1)
mvo_mean_daily = mvo_portfolio_returns.mean()
mvo_std_daily = mvo_portfolio_returns.std()

# Annualized Sharpe Ratios: SR_annual = sqrt(252) * (mean_excess / std)
sr_ew = np.sqrt(252) * (ew_mean_daily / ew_std_daily)
sr_mvo = np.sqrt(252) * (mvo_mean_daily / mvo_std_daily)

print(f"\nEQUALLY-WEIGHTED PORTFOLIO (In-Sample):")
print(f"  Daily mean excess return: {ew_mean_daily * 100:.4f}%")
print(f"  Daily std deviation: {ew_std_daily * 100:.4f}%")
print(f"  Annualized Sharpe Ratio: {sr_ew:.4f}")

print(f"\nMEAN-VARIANCE OPTIMIZED PORTFOLIO (In-Sample):")
print(f"  Daily mean excess return: {mvo_mean_daily * 100:.4f}%")
print(f"  Daily std deviation: {mvo_std_daily * 100:.4f}%")
print(f"  Annualized Sharpe Ratio: {sr_mvo:.4f}")

# Market (SPY) Sharpe Ratio
market_mean_daily = train_market_excess.mean()
market_std_daily = train_market_excess.std()
sr_market = np.sqrt(252) * (market_mean_daily / market_std_daily)

print(f"\nMARKET (SPY) BENCHMARK (In-Sample):")
print(f"  Daily mean excess return: {market_mean_daily * 100:.4f}%")
print(f"  Daily std deviation: {market_std_daily * 100:.4f}%")
print(f"  Annualized Sharpe Ratio: {sr_market:.4f}")

# -----------------------------------------------------------------------------
# 9.4 Position Analysis - Top 5 Long and Short Positions
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 7: POSITION ANALYSIS")
print("=" * 70)

# Sort weights
sorted_weights = tangency_weights.sort_values(ascending=False)

print("\n--- TOP 5 LARGEST POSITIVE (LONG) WEIGHTS ---")
top_5_long = sorted_weights.head(5)
for ticker, weight in top_5_long.items():
    print(f"  {ticker:6s}: {weight:+8.2%}")

print("\n--- TOP 5 LARGEST NEGATIVE (SHORT) WEIGHTS ---")
top_5_short = sorted_weights.tail(5).sort_values()
for ticker, weight in top_5_short.items():
    print(f"  {ticker:6s}: {weight:+8.2%}")

# Weight statistics
print("\n--- WEIGHT STATISTICS ---")
print(f"  Total long exposure:  {tangency_weights[tangency_weights > 0].sum():+8.2%}")
print(f"  Total short exposure: {tangency_weights[tangency_weights < 0].sum():+8.2%}")
print(f"  Gross exposure:       {tangency_weights.abs().sum():8.2%}")
print(f"  Net exposure:         {tangency_weights.sum():+8.2%}")
print(f"  Number of long positions:  {(tangency_weights > 0).sum()}")
print(f"  Number of short positions: {(tangency_weights < 0).sum()}")
print(f"  Max weight:  {tangency_weights.max():+8.2%} ({tangency_weights.idxmax()})")
print(f"  Min weight:  {tangency_weights.min():+8.2%} ({tangency_weights.idxmin()})")

# =============================================================================
# 10. VISUALIZATION
# =============================================================================
print("\n" + "=" * 70)
print("STEP 8: VISUALIZATION")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Mean-Variance Optimization Analysis', fontsize=16, fontweight='bold')

# Plot 1: Sharpe Ratio Comparison (Bar Chart)
ax1 = axes[0, 0]
portfolios = ['Equally Weighted', 'Mean-Variance\nOptimized', 'Market (SPY)']
sharpe_ratios = [sr_ew, sr_mvo, sr_market]
colors = ['#3498db', '#e74c3c', '#2ecc71']
bars = ax1.bar(portfolios, sharpe_ratios, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Annualized Sharpe Ratio', fontsize=12)
ax1.set_title('Sharpe Ratio Comparison (In-Sample)', fontsize=12, fontweight='bold')
ax1.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)
ax1.set_ylim(0, max(sharpe_ratios) * 1.2)

# Add value labels on bars
for bar, sr in zip(bars, sharpe_ratios):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
             f'{sr:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

# Plot 2: Weight Distribution Histogram
ax2 = axes[0, 1]
ax2.hist(tangency_weights.values, bins=30, color='#9b59b6', edgecolor='black', alpha=0.7)
ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Weight')
ax2.axvline(x=tangency_weights.mean(), color='green', linestyle='-', linewidth=2, 
            label=f'Mean: {tangency_weights.mean():.2%}')
ax2.set_xlabel('Portfolio Weight', fontsize=12)
ax2.set_ylabel('Frequency', fontsize=12)
ax2.set_title('Distribution of MVO Portfolio Weights', fontsize=12, fontweight='bold')
ax2.legend()

# Plot 3: Top 10 Long and Short Weights (Horizontal Bar)
ax3 = axes[1, 0]
top_positions = pd.concat([top_5_long, top_5_short.sort_values(ascending=False)])
colors_positions = ['#2ecc71' if w > 0 else '#e74c3c' for w in top_positions.values]
bars3 = ax3.barh(range(len(top_positions)), top_positions.values * 100, color=colors_positions, edgecolor='black')
ax3.set_yticks(range(len(top_positions)))
ax3.set_yticklabels(top_positions.index)
ax3.axvline(x=0, color='black', linewidth=1)
ax3.set_xlabel('Weight (%)', fontsize=12)
ax3.set_title('Top 5 Long & Short Positions', fontsize=12, fontweight='bold')
ax3.invert_yaxis()

# Add value labels
for i, (bar, val) in enumerate(zip(bars3, top_positions.values)):
    ax3.text(val * 100 + (2 if val > 0 else -2), i, f'{val:.1%}', 
             va='center', ha='left' if val > 0 else 'right', fontsize=9)

# Plot 4: Cumulative Returns Comparison (using regular returns, not excess)
ax4 = axes[1, 1]

# Calculate EW and MVO portfolio returns using REGULAR returns (not excess)
ew_portfolio_regular_returns = (train_returns * equal_weights).sum(axis=1)
mvo_portfolio_regular_returns = (train_returns * tangency_weights.values).sum(axis=1)

# Align market returns with the training period
train_market_returns_aligned = train_market_returns.loc[train_market_returns.index.intersection(train_returns.index)]

# Calculate cumulative returns (starting at 1)
ew_cumulative = (1 + ew_portfolio_regular_returns).cumprod()
mvo_cumulative = (1 + mvo_portfolio_regular_returns).cumprod()
market_cumulative = (1 + train_market_returns_aligned).cumprod()

ax4.plot(ew_cumulative.index, ew_cumulative.values, label='Equally Weighted', 
         color='#3498db', linewidth=2)
ax4.plot(mvo_cumulative.index, mvo_cumulative.values, label='MVO Portfolio', 
         color='#e74c3c', linewidth=2)
ax4.plot(market_cumulative.index, market_cumulative.values, label='Market (SPY)', 
         color='#2ecc71', linewidth=2, linestyle='--')
ax4.set_xlabel('Date', fontsize=12)
ax4.set_ylabel('Cumulative Return (Growth of $1)', fontsize=12)
ax4.set_title('Cumulative Returns (In-Sample: 2016-2024)', fontsize=12, fontweight='bold')
ax4.legend(loc='upper left')
ax4.grid(True, alpha=0.3)
ax4.set_yscale('log')  # Use log scale to show all portfolios despite extreme MVO leverage

plt.tight_layout()
plt.savefig('/Users/aman/Desktop/FIN_4934_ML_in_Finance/Scripts/mvo_analysis.png', dpi=150, bbox_inches='tight')
plt.close()  # Close figure to free memory

print("\nVisualization saved to: mvo_analysis.png")

# =============================================================================
# 11. DISCUSSION: SENSIBILITY OF UNCONSTRAINED MVO WEIGHTS
# =============================================================================
print("\n" + "=" * 70)
print("STEP 9: WEIGHT ANALYSIS DISCUSSION")
print("=" * 70)

discussion = """
ANALYSIS OF UNCONSTRAINED MEAN-VARIANCE OPTIMIZATION WEIGHTS
============================================================

1. EXTREME POSITIONS OBSERVED:
   The tangency portfolio exhibits extremely large long and short positions,
   with individual weights often exceeding ±50% or even ±100%. This is a
   well-documented phenomenon in unconstrained MVO.

2. WHY EXTREME WEIGHTS OCCUR:

   a) ESTIMATION ERROR AMPLIFICATION:
      - The sample covariance matrix (Σ) is estimated from historical data
      - Small estimation errors in Σ get amplified when computing Σ^(-1)
      - This is especially severe when assets are highly correlated

   b) ILL-CONDITIONED COVARIANCE MATRIX:
      - With 100 assets, the covariance matrix has 5,050 unique parameters
      - Only ~2,262 observations to estimate these parameters
      - The matrix may be near-singular, making inversion unstable

   c) OVERFITTING TO SAMPLE STATISTICS:
      - The optimizer exploits small differences in sample means
      - These differences may be noise rather than true alpha signals
      - Results in extreme long/short pairs to capture tiny spreads

   d) NO CONSTRAINTS ON LEVERAGE:
      - Analytical MVO allows unlimited short selling
      - No position limits or total exposure constraints
      - Optimizer takes extreme positions to maximize in-sample Sharpe

3. PRACTICAL INVESTABILITY CONCERNS:

   For a standard institutional fund, this portfolio is NOT practically
   investable due to:

   ✗ REGULATORY LIMITS: Most funds have maximum position limits (e.g., 5-10%)
   ✗ BORROWING COSTS: Short positions incur borrowing fees not in the model
   ✗ MARGIN REQUIREMENTS: High gross exposure requires substantial margin
   ✗ LIQUIDITY RISK: Large positions are difficult to enter/exit
   ✗ REBALANCING COSTS: Extreme weights require frequent costly rebalancing
   ✗ COUNTERPARTY RISK: Large short positions create counterparty exposure
   ✗ TRACKING ERROR: High concentration leads to extreme tracking error

4. RECOMMENDED SOLUTIONS:

   a) Position Limits: Constrain individual weights (e.g., -5% to +10%)
   b) No Short-Selling: Add w ≥ 0 constraints
   c) Shrinkage Estimators: Use Ledoit-Wolf or other shrinkage on Σ
   d) Robust Optimization: Account for estimation uncertainty
   e) Regularization: Add penalty terms to reduce extreme positions
   f) Factor Models: Use factor-based covariance estimation
   g) Resampled Efficiency: Monte Carlo resampling for more stable weights

5. CONCLUSION:
   While the high in-sample Sharpe Ratio appears attractive, it is largely
   an artifact of overfitting. Out-of-sample performance would likely be
   significantly worse due to estimation error and transaction costs.
"""

print(discussion)

# =============================================================================
# 12. FINAL SUMMARY TABLE
# =============================================================================
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

summary_data = {
    'Metric': [
        'Annualized Sharpe Ratio',
        'Annualized Return (%)',
        'Annualized Volatility (%)',
        'Gross Exposure (%)',
        'Max Single Position (%)',
        'Min Single Position (%)'
    ],
    'Equally Weighted': [
        f'{sr_ew:.4f}',
        f'{ew_mean_daily * 252 * 100:.2f}',
        f'{ew_std_daily * np.sqrt(252) * 100:.2f}',
        '100.00',
        f'{1/n_assets * 100:.2f}',
        f'{1/n_assets * 100:.2f}'
    ],
    'MVO Portfolio': [
        f'{sr_mvo:.4f}',
        f'{mvo_mean_daily * 252 * 100:.2f}',
        f'{mvo_std_daily * np.sqrt(252) * 100:.2f}',
        f'{tangency_weights.abs().sum() * 100:.2f}',
        f'{tangency_weights.max() * 100:.2f}',
        f'{tangency_weights.min() * 100:.2f}'
    ]
}

summary_df = pd.DataFrame(summary_data)
print("\n" + summary_df.to_string(index=False))

# =============================================================================
# 12.5 CONSTRAINED MEAN-VARIANCE OPTIMIZATION
# =============================================================================
print("\n" + "=" * 70)
print("STEP 9A: CONSTRAINED MEAN-VARIANCE OPTIMIZATION")
print("=" * 70)

from scipy.optimize import minimize

# -----------------------------------------------------------------------------
# 12.5.1 Define Optimization Problem
# -----------------------------------------------------------------------------
print("\n--- Setting Up Constrained Optimization ---")

# Parameters
MAX_WEIGHT = 0.10  # 10% maximum per stock
MIN_WEIGHT = 0.00  # Long-only (no short selling)

print(f"Constraints:")
print(f"  • Weights sum to 1 (fully invested)")
print(f"  • Long-only: w_i >= {MIN_WEIGHT}")
print(f"  • Position limit: w_i <= {MAX_WEIGHT} ({MAX_WEIGHT*100:.0f}%)")

# Get the mean vector and covariance matrix
mu = train_excess_returns.mean().values  # Mean daily excess returns
cov = train_excess_returns.cov().values  # Covariance matrix
n = len(mu)

# Objective function: Negative Sharpe Ratio (we minimize, so use negative)
def neg_sharpe_ratio(weights, mu, cov):
    """
    Calculate negative annualized Sharpe Ratio.
    We minimize this to maximize the Sharpe Ratio.
    """
    # Portfolio return (annualized)
    port_return = np.dot(weights, mu) * 252
    # Portfolio volatility (annualized)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov, weights))) * np.sqrt(252)
    # Negative Sharpe Ratio
    if port_vol == 0:
        return 1e10  # Avoid division by zero
    return -port_return / port_vol

# Gradient of the objective (for faster convergence)
def neg_sharpe_gradient(weights, mu, cov):
    """
    Analytical gradient of the negative Sharpe Ratio.
    """
    port_return = np.dot(weights, mu) * 252
    port_var = np.dot(weights.T, np.dot(cov, weights)) * 252
    port_vol = np.sqrt(port_var)
    
    if port_vol == 0:
        return np.zeros(n)
    
    # d(SR)/dw = (mu * vol - ret * d(vol)/dw) / vol^2
    # d(vol)/dw = cov @ w / vol
    d_vol_dw = (cov @ weights * 252) / port_vol
    grad = -(mu * 252 * port_vol - port_return * d_vol_dw) / port_var
    return grad

# Constraints
constraints = [
    {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Weights sum to 1
]

# Bounds: 0 <= w_i <= 0.10 for each asset
bounds = [(MIN_WEIGHT, MAX_WEIGHT) for _ in range(n)]

# Initial guess: equal weights
w0 = np.ones(n) / n

# -----------------------------------------------------------------------------
# 12.5.2 Run Optimization
# -----------------------------------------------------------------------------
print("\n--- Running Constrained Optimization ---")
print(f"Number of assets: {n}")
print(f"Initial guess: Equal weights (1/{n} = {100/n:.2f}%)")

# Multiple attempts with different methods for robustness
optimization_results = []

# Method 1: SLSQP (Sequential Least Squares Programming)
result_slsqp = minimize(
    neg_sharpe_ratio,
    w0,
    args=(mu, cov),
    method='SLSQP',
    bounds=bounds,
    constraints=constraints,
    options={'maxiter': 1000, 'ftol': 1e-10}
)
optimization_results.append(('SLSQP', result_slsqp))

# Method 2: Trust-Constr (more robust for some problems)
try:
    from scipy.optimize import LinearConstraint, Bounds
    linear_constraint = LinearConstraint(np.ones((1, n)), 1, 1)  # sum = 1
    bounds_tc = Bounds(MIN_WEIGHT * np.ones(n), MAX_WEIGHT * np.ones(n))
    
    result_tc = minimize(
        neg_sharpe_ratio,
        w0,
        args=(mu, cov),
        method='trust-constr',
        bounds=bounds_tc,
        constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        options={'maxiter': 1000}
    )
    optimization_results.append(('Trust-Constr', result_tc))
except Exception as e:
    print(f"  Trust-Constr method failed: {e}")

# Select best result
best_method = None
best_sr = -np.inf
best_weights = None

for method_name, result in optimization_results:
    if result.success:
        sr = -result.fun
        print(f"  {method_name}: Success={result.success}, Sharpe={sr:.4f}")
        if sr > best_sr:
            best_sr = sr
            best_weights = result.x
            best_method = method_name
    else:
        print(f"  {method_name}: Failed - {result.message}")

if best_weights is None:
    print("WARNING: All optimization methods failed. Using SLSQP result anyway.")
    best_weights = result_slsqp.x
    best_method = 'SLSQP (forced)'

print(f"\nBest method: {best_method}")

# Create constrained weights Series
constrained_weights = pd.Series(best_weights, index=train_excess_returns.columns)

# Ensure constraints are satisfied (numerical precision cleanup)
constrained_weights = constrained_weights.clip(lower=MIN_WEIGHT, upper=MAX_WEIGHT)
constrained_weights = constrained_weights / constrained_weights.sum()  # Renormalize

print(f"Weights sum: {constrained_weights.sum():.6f}")
print(f"Min weight: {constrained_weights.min():.6f}")
print(f"Max weight: {constrained_weights.max():.6f}")

# -----------------------------------------------------------------------------
# 12.5.3 Calculate Constrained Portfolio Performance
# -----------------------------------------------------------------------------
print("\n--- Constrained Portfolio Performance (In-Sample) ---")

# Calculate portfolio returns
constrained_portfolio_returns = (train_excess_returns * constrained_weights.values).sum(axis=1)
constrained_mean_daily = constrained_portfolio_returns.mean()
constrained_std_daily = constrained_portfolio_returns.std()

# Annualized metrics
constrained_return_annual = constrained_mean_daily * 252
constrained_vol_annual = constrained_std_daily * np.sqrt(252)
sr_constrained = constrained_return_annual / constrained_vol_annual

print(f"\nCONSTRAINED MVO PORTFOLIO (In-Sample):")
print(f"  Daily mean excess return: {constrained_mean_daily * 100:.4f}%")
print(f"  Daily std deviation: {constrained_std_daily * 100:.4f}%")
print(f"  Annualized Return: {constrained_return_annual * 100:.2f}%")
print(f"  Annualized Volatility: {constrained_vol_annual * 100:.2f}%")
print(f"  Annualized Sharpe Ratio: {sr_constrained:.4f}")

# -----------------------------------------------------------------------------
# 12.5.4 Concentration Analysis - Stocks at 10% Ceiling
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 9B: CONCENTRATION ANALYSIS")
print("=" * 70)

# Find stocks at the ceiling
ceiling_threshold = MAX_WEIGHT - 0.001  # Allow small numerical tolerance
stocks_at_ceiling = constrained_weights[constrained_weights >= ceiling_threshold]
stocks_at_ceiling = stocks_at_ceiling.sort_values(ascending=False)

print(f"\n--- Stocks at {MAX_WEIGHT*100:.0f}% Ceiling ({len(stocks_at_ceiling)} stocks) ---")
for ticker, weight in stocks_at_ceiling.items():
    print(f"  {ticker:6s}: {weight:.4f} ({weight*100:.2f}%)")

# Weight distribution
print(f"\n--- Weight Distribution ---")
print(f"  Number of stocks with weight > 0: {(constrained_weights > 0.001).sum()}")
print(f"  Number of stocks at ceiling (10%): {len(stocks_at_ceiling)}")
print(f"  Average non-zero weight: {constrained_weights[constrained_weights > 0.001].mean()*100:.2f}%")
print(f"  Median non-zero weight: {constrained_weights[constrained_weights > 0.001].median()*100:.2f}%")

# Top 10 holdings
print(f"\n--- Top 10 Holdings ---")
top_10_constrained = constrained_weights.sort_values(ascending=False).head(10)
for i, (ticker, weight) in enumerate(top_10_constrained.items(), 1):
    ceiling_flag = " (AT CEILING)" if weight >= ceiling_threshold else ""
    print(f"  {i:2d}. {ticker:6s}: {weight*100:.2f}%{ceiling_flag}")

# -----------------------------------------------------------------------------
# 12.5.5 Comparison: Unconstrained vs Constrained
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 9C: UNCONSTRAINED VS CONSTRAINED COMPARISON")
print("=" * 70)

comparison_table = {
    'Metric': [
        'Annualized Sharpe Ratio',
        'Annualized Return (%)',
        'Annualized Volatility (%)',
        'Gross Exposure (%)',
        'Max Single Position (%)',
        'Min Single Position (%)',
        'Num Long Positions',
        'Num Short Positions',
        'Stocks at Position Limit'
    ],
    'Unconstrained MVO': [
        f'{sr_mvo:.4f}',
        f'{mvo_mean_daily * 252 * 100:.2f}',
        f'{mvo_std_daily * np.sqrt(252) * 100:.2f}',
        f'{tangency_weights.abs().sum() * 100:.2f}',
        f'{tangency_weights.max() * 100:.2f}',
        f'{tangency_weights.min() * 100:.2f}',
        str((tangency_weights > 0).sum()),
        str((tangency_weights < 0).sum()),
        'N/A'
    ],
    'Constrained MVO': [
        f'{sr_constrained:.4f}',
        f'{constrained_return_annual * 100:.2f}',
        f'{constrained_vol_annual * 100:.2f}',
        f'{constrained_weights.abs().sum() * 100:.2f}',
        f'{constrained_weights.max() * 100:.2f}',
        f'{constrained_weights.min() * 100:.4f}',
        str((constrained_weights > 0.001).sum()),
        '0',
        str(len(stocks_at_ceiling))
    ],
    'Equal-Weighted': [
        f'{sr_ew:.4f}',
        f'{ew_mean_daily * 252 * 100:.2f}',
        f'{ew_std_daily * np.sqrt(252) * 100:.2f}',
        '100.00',
        f'{100/n_assets:.2f}',
        f'{100/n_assets:.2f}',
        str(n_assets),
        '0',
        '0'
    ]
}

comparison_df = pd.DataFrame(comparison_table)
print("\n" + comparison_df.to_string(index=False))

# Sharpe Ratio reduction from constraints
sr_reduction = sr_mvo - sr_constrained
sr_reduction_pct = (sr_reduction / sr_mvo) * 100

print(f"\n--- Constraint Impact on Sharpe Ratio ---")
print(f"  Unconstrained Sharpe: {sr_mvo:.4f}")
print(f"  Constrained Sharpe:   {sr_constrained:.4f}")
print(f"  Reduction: {sr_reduction:.4f} ({sr_reduction_pct:.1f}%)")
print(f"  Constrained vs EW improvement: {sr_constrained - sr_ew:+.4f}")

# -----------------------------------------------------------------------------
# 12.5.6 Discussion: Impact of Constraints
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 9D: IMPACT OF CONSTRAINTS DISCUSSION")
print("=" * 70)

constraints_discussion = f"""
IMPACT OF CONSTRAINTS ON MEAN-VARIANCE OPTIMIZATION
====================================================

1. LONG-ONLY CONSTRAINT (w >= 0):
   • Eliminates the ability to short stocks
   • Removes ~{(tangency_weights < 0).sum()} short positions from unconstrained portfolio
   • Cannot exploit negative expected returns or hedge correlations
   • Reduces the set of feasible portfolios significantly

2. POSITION LIMIT CONSTRAINT (w <= {MAX_WEIGHT*100:.0f}%):
   • Prevents excessive concentration in single stocks
   • {len(stocks_at_ceiling)} stocks hit the {MAX_WEIGHT*100:.0f}% ceiling
   • Forces diversification across more positions
   • Reduces exposure to individual stock risk

3. IMPACT ON EFFICIENT FRONTIER:
   
   Unconstrained Frontier:
   • Can achieve higher theoretical Sharpe Ratios
   • But relies on unstable, extreme positions
   • Maximum SR: {sr_mvo:.4f}
   
   Constrained Frontier:
   • Frontier lies INSIDE the unconstrained frontier
   • Lower maximum achievable Sharpe Ratio
   • But more stable and implementable
   • Maximum SR: {sr_constrained:.4f}
   
   The constrained frontier is a SUBSET of the unconstrained frontier.
   By adding constraints, we are restricting the feasible region,
   which mathematically cannot improve the optimal objective value.

4. WHY CONSTRAINED IS MORE STABLE:
   
   a) Reduced estimation error sensitivity:
      • Weights are bounded, so errors can't cause extreme positions
      • Less sensitive to small changes in μ and Σ
   
   b) Transaction cost reduction:
      • Smaller positions = lower trading costs
      • No borrowing costs (no short selling)
   
   c) Regulatory compliance:
      • Long-only funds can actually implement this portfolio
      • Position limits match typical institutional mandates
   
   d) Out-of-sample performance:
      • Constrained portfolios typically degrade LESS out-of-sample
      • More robust to regime changes

5. TRADE-OFF SUMMARY:
   
   ┌─────────────────────┬──────────────────┬───────────────────┐
   │ Characteristic      │ Unconstrained    │ Constrained       │
   ├─────────────────────┼──────────────────┼───────────────────┤
   │ In-Sample SR        │ {sr_mvo:.2f}             │ {sr_constrained:.2f}              │
   │ Gross Leverage      │ {tangency_weights.abs().sum()*100:.0f}%           │ 100%              │
   │ Implementable       │ NO               │ YES               │
   │ Estimation Error    │ HIGH sensitivity │ LOW sensitivity   │
   │ OOS Stability       │ POOR             │ BETTER            │
   └─────────────────────┴──────────────────┴───────────────────┘
   
   The lower in-sample Sharpe Ratio is the PRICE we pay for:
   • Practical implementability
   • Reduced estimation error risk
   • Better out-of-sample performance
"""

print(constraints_discussion)

# -----------------------------------------------------------------------------
# 12.5.7 Visualization: Unconstrained vs Constrained
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 9E: VISUALIZATION - UNCONSTRAINED VS CONSTRAINED")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Unconstrained vs Constrained Mean-Variance Optimization', fontsize=16, fontweight='bold')

# Plot 1: Sharpe Ratio Comparison
ax1 = axes[0, 0]
portfolios = ['Equal-\nWeighted', 'Constrained\nMVO', 'Unconstrained\nMVO']
sharpe_values = [sr_ew, sr_constrained, sr_mvo]
colors = ['#3498db', '#2ecc71', '#e74c3c']
bars = ax1.bar(portfolios, sharpe_values, color=colors, edgecolor='black', linewidth=1.5)
ax1.set_ylabel('Annualized Sharpe Ratio', fontsize=12)
ax1.set_title('In-Sample Sharpe Ratio Comparison', fontsize=12, fontweight='bold')
ax1.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)

for bar, sr in zip(bars, sharpe_values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
             f'{sr:.2f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

# Plot 2: Weight Distribution Comparison
ax2 = axes[0, 1]
ax2.hist(tangency_weights.values, bins=30, alpha=0.6, label='Unconstrained', color='#e74c3c', edgecolor='black')
ax2.hist(constrained_weights.values, bins=30, alpha=0.6, label='Constrained', color='#2ecc71', edgecolor='black')
ax2.axvline(x=0, color='black', linestyle='--', linewidth=1)
ax2.axvline(x=MAX_WEIGHT, color='#2ecc71', linestyle='-', linewidth=2, label=f'Max Limit ({MAX_WEIGHT*100:.0f}%)')
ax2.set_xlabel('Portfolio Weight', fontsize=12)
ax2.set_ylabel('Frequency', fontsize=12)
ax2.set_title('Weight Distribution Comparison', fontsize=12, fontweight='bold')
ax2.legend()

# Plot 3: Top 10 Holdings - Constrained Portfolio
ax3 = axes[1, 0]
top10_constrained_plot = constrained_weights.sort_values(ascending=True).tail(10)
colors_constrained = ['#e74c3c' if w >= ceiling_threshold else '#2ecc71' for w in top10_constrained_plot.values]
bars3 = ax3.barh(range(len(top10_constrained_plot)), top10_constrained_plot.values * 100, 
                 color=colors_constrained, edgecolor='black')
ax3.set_yticks(range(len(top10_constrained_plot)))
ax3.set_yticklabels(top10_constrained_plot.index)
ax3.axvline(x=MAX_WEIGHT*100, color='black', linestyle='--', linewidth=2, label='10% Limit')
ax3.set_xlabel('Weight (%)', fontsize=12)
ax3.set_title('Constrained MVO: Top 10 Holdings\n(Red = At Ceiling)', fontsize=12, fontweight='bold')
ax3.legend()

# Add value labels
for i, (bar, val) in enumerate(zip(bars3, top10_constrained_plot.values)):
    ax3.text(val * 100 + 0.3, i, f'{val*100:.1f}%', va='center', fontsize=9)

# Plot 4: Cumulative Returns Comparison
ax4 = axes[1, 1]
ew_cumulative = (1 + ew_portfolio_returns).cumprod()
constrained_cumulative = (1 + constrained_portfolio_returns).cumprod()
mvo_cumulative = (1 + mvo_portfolio_returns).cumprod()

ax4.plot(ew_cumulative.index, ew_cumulative.values, label='Equal-Weighted', 
         color='#3498db', linewidth=2)
ax4.plot(constrained_cumulative.index, constrained_cumulative.values, label='Constrained MVO', 
         color='#2ecc71', linewidth=2)
# Use log scale for MVO to make it visible
ax4_twin = ax4.twinx()
ax4_twin.plot(mvo_cumulative.index, mvo_cumulative.values, label='Unconstrained MVO', 
              color='#e74c3c', linewidth=2, alpha=0.7)
ax4_twin.set_ylabel('Unconstrained MVO (Right)', fontsize=10, color='#e74c3c')
ax4_twin.tick_params(axis='y', labelcolor='#e74c3c')

ax4.set_xlabel('Date', fontsize=12)
ax4.set_ylabel('EW & Constrained (Left)', fontsize=10, color='#2ecc71')
ax4.tick_params(axis='y', labelcolor='#2ecc71')
ax4.set_title('In-Sample Cumulative Returns (Dual Axis)', fontsize=12, fontweight='bold')
ax4.legend(loc='upper left')
ax4_twin.legend(loc='upper right')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/Users/aman/Desktop/FIN_4934_ML_in_Finance/Scripts/constrained_mvo_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nVisualization saved to: constrained_mvo_analysis.png")


# =============================================================================
print("\n" + "=" * 70)
print("STEP 10: OUT-OF-SAMPLE (OOS) EVALUATION")
print("=" * 70)

from scipy import stats

# -----------------------------------------------------------------------------
# 13.1 Apply Fixed Weights to OOS Data
# -----------------------------------------------------------------------------
print("\n--- Applying In-Sample Weights to Out-of-Sample Data ---")

# Apply the tangency weights (from in-sample optimization) to OOS excess returns
oos_mvo_portfolio_returns = (test_excess_returns * tangency_weights.values).sum(axis=1)
oos_ew_portfolio_returns = (test_excess_returns * equal_weights).sum(axis=1)
# Apply constrained MVO weights to OOS data
oos_constrained_portfolio_returns = (test_excess_returns * constrained_weights.values).sum(axis=1)

print(f"OOS period: {test_excess_returns.index.min()} to {test_excess_returns.index.max()}")
print(f"Number of OOS trading days: {len(oos_mvo_portfolio_returns)}")

# -----------------------------------------------------------------------------
# 13.2 OOS Performance Metrics
# -----------------------------------------------------------------------------
print("\n--- Out-of-Sample Performance Metrics ---")

# OOS MVO Portfolio (Unconstrained)
oos_mvo_mean_daily = oos_mvo_portfolio_returns.mean()
oos_mvo_std_daily = oos_mvo_portfolio_returns.std()
oos_sr_mvo = np.sqrt(252) * (oos_mvo_mean_daily / oos_mvo_std_daily)

# OOS Equal-Weighted Portfolio
oos_ew_mean_daily = oos_ew_portfolio_returns.mean()
oos_ew_std_daily = oos_ew_portfolio_returns.std()
oos_sr_ew = np.sqrt(252) * (oos_ew_mean_daily / oos_ew_std_daily)

# OOS Constrained MVO Portfolio
oos_constrained_mean_daily = oos_constrained_portfolio_returns.mean()
oos_constrained_std_daily = oos_constrained_portfolio_returns.std()
oos_sr_constrained = np.sqrt(252) * (oos_constrained_mean_daily / oos_constrained_std_daily)

print(f"\nOOS EQUALLY-WEIGHTED PORTFOLIO:")
print(f"  Daily mean excess return: {oos_ew_mean_daily * 100:.4f}%")
print(f"  Daily std deviation: {oos_ew_std_daily * 100:.4f}%")
print(f"  Annualized Return: {oos_ew_mean_daily * 252 * 100:.2f}%")
print(f"  Annualized Volatility: {oos_ew_std_daily * np.sqrt(252) * 100:.2f}%")
print(f"  Annualized Sharpe Ratio: {oos_sr_ew:.4f}")

print(f"\nOOS CONSTRAINED MVO PORTFOLIO:")
print(f"  Daily mean excess return: {oos_constrained_mean_daily * 100:.4f}%")
print(f"  Daily std deviation: {oos_constrained_std_daily * 100:.4f}%")
print(f"  Annualized Return: {oos_constrained_mean_daily * 252 * 100:.2f}%")
print(f"  Annualized Volatility: {oos_constrained_std_daily * np.sqrt(252) * 100:.2f}%")
print(f"  Annualized Sharpe Ratio: {oos_sr_constrained:.4f}")

print(f"\nOOS UNCONSTRAINED MVO PORTFOLIO:")
print(f"  Daily mean excess return: {oos_mvo_mean_daily * 100:.4f}%")
print(f"  Daily std deviation: {oos_mvo_std_daily * 100:.4f}%")
print(f"  Annualized Return: {oos_mvo_mean_daily * 252 * 100:.2f}%")
print(f"  Annualized Volatility: {oos_mvo_std_daily * np.sqrt(252) * 100:.2f}%")
print(f"  Annualized Sharpe Ratio: {oos_sr_mvo:.4f}")

# -----------------------------------------------------------------------------
# 13.3 In-Sample vs Out-of-Sample Comparison
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 11: IN-SAMPLE vs OUT-OF-SAMPLE COMPARISON")
print("=" * 70)

comparison_data = {
    'Metric': ['Annualized Sharpe Ratio', 'Annualized Return (%)', 'Annualized Volatility (%)'],
    'IS EW': [f'{sr_ew:.4f}', f'{ew_mean_daily * 252 * 100:.2f}', f'{ew_std_daily * np.sqrt(252) * 100:.2f}'],
    'OOS EW': [f'{oos_sr_ew:.4f}', f'{oos_ew_mean_daily * 252 * 100:.2f}', f'{oos_ew_std_daily * np.sqrt(252) * 100:.2f}'],
    'IS MVO': [f'{sr_mvo:.4f}', f'{mvo_mean_daily * 252 * 100:.2f}', f'{mvo_std_daily * np.sqrt(252) * 100:.2f}'],
    'OOS MVO': [f'{oos_sr_mvo:.4f}', f'{oos_mvo_mean_daily * 252 * 100:.2f}', f'{oos_mvo_std_daily * np.sqrt(252) * 100:.2f}']
}

comparison_df = pd.DataFrame(comparison_data)
print("\n" + comparison_df.to_string(index=False))

# Performance deterioration
sr_deterioration_mvo = sr_mvo - oos_sr_mvo
sr_deterioration_ew = sr_ew - oos_sr_ew

print(f"\n--- Performance Change (IS - OOS) ---")
print(f"  MVO Sharpe Ratio deterioration: {sr_deterioration_mvo:.4f}")
print(f"  EW Sharpe Ratio deterioration: {sr_deterioration_ew:.4f}")
print(f"  MVO Sharpe Ratio % change: {(sr_deterioration_mvo / sr_mvo) * 100:.2f}%")

# -----------------------------------------------------------------------------
# 13.4 Statistical Evaluation - T-Test and Tracking Error
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 12: STATISTICAL EVALUATION")
print("=" * 70)

# T-Test: Compare IS vs OOS mean returns
# H0: IS mean return = OOS mean return
# H1: They are different

print("\n--- Two-Sample T-Test: In-Sample vs Out-of-Sample Returns ---")

# MVO Portfolio T-Test
t_stat_mvo, p_value_mvo = stats.ttest_ind(mvo_portfolio_returns, oos_mvo_portfolio_returns)
print(f"\nMVO Portfolio:")
print(f"  IS Mean Daily Return: {mvo_mean_daily * 100:.4f}%")
print(f"  OOS Mean Daily Return: {oos_mvo_mean_daily * 100:.4f}%")
print(f"  T-Statistic: {t_stat_mvo:.4f}")
print(f"  P-Value (two-tailed): {p_value_mvo:.6f}")
print(f"  Significant at 5% level: {'YES' if p_value_mvo < 0.05 else 'NO'}")

# EW Portfolio T-Test
t_stat_ew, p_value_ew = stats.ttest_ind(ew_portfolio_returns, oos_ew_portfolio_returns)
print(f"\nEqual-Weighted Portfolio:")
print(f"  IS Mean Daily Return: {ew_mean_daily * 100:.4f}%")
print(f"  OOS Mean Daily Return: {oos_ew_mean_daily * 100:.4f}%")
print(f"  T-Statistic: {t_stat_ew:.4f}")
print(f"  P-Value (two-tailed): {p_value_ew:.6f}")
print(f"  Significant at 5% level: {'YES' if p_value_ew < 0.05 else 'NO'}")

# Tracking Error Analysis
print("\n--- Tracking Error Analysis (vs Equally-Weighted Benchmark) ---")

# IS Tracking Error
is_active_returns = mvo_portfolio_returns - ew_portfolio_returns
is_tracking_error = is_active_returns.std() * np.sqrt(252)

# OOS Tracking Error
oos_active_returns = oos_mvo_portfolio_returns - oos_ew_portfolio_returns
oos_tracking_error = oos_active_returns.std() * np.sqrt(252)

# Information Ratio
is_info_ratio = is_active_returns.mean() / is_active_returns.std() * np.sqrt(252)
oos_info_ratio = oos_active_returns.mean() / oos_active_returns.std() * np.sqrt(252)

print(f"\nIn-Sample:")
print(f"  Tracking Error (annualized): {is_tracking_error * 100:.2f}%")
print(f"  Active Return (annualized): {is_active_returns.mean() * 252 * 100:.2f}%")
print(f"  Information Ratio: {is_info_ratio:.4f}")

print(f"\nOut-of-Sample:")
print(f"  Tracking Error (annualized): {oos_tracking_error * 100:.2f}%")
print(f"  Active Return (annualized): {oos_active_returns.mean() * 252 * 100:.2f}%")
print(f"  Information Ratio: {oos_info_ratio:.4f}")

# T-Test on Active Returns
t_stat_active, p_value_active = stats.ttest_1samp(oos_active_returns, 0)
print(f"\n--- T-Test: OOS Active Returns vs Zero ---")
print(f"  T-Statistic: {t_stat_active:.4f}")
print(f"  P-Value (two-tailed): {p_value_active:.6f}")
print(f"  MVO significantly outperforms EW in OOS: {'YES' if p_value_active < 0.05 and oos_active_returns.mean() > 0 else 'NO'}")

# -----------------------------------------------------------------------------
# 13.5 Interest Rate Environment Analysis
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 13: INTEREST RATE ENVIRONMENT ANALYSIS")
print("=" * 70)

# Compare risk-free rates between periods
is_avg_rf_annual = train_rf.mean() * TRADING_DAYS_PER_YEAR * 100
oos_avg_rf_annual = test_rf.mean() * TRADING_DAYS_PER_YEAR * 100
rf_change = oos_avg_rf_annual - is_avg_rf_annual

print(f"\n--- Risk-Free Rate Comparison ---")
print(f"  In-Sample Avg Annual RF Rate: {is_avg_rf_annual:.2f}%")
print(f"  Out-of-Sample Avg Annual RF Rate: {oos_avg_rf_annual:.2f}%")
print(f"  Change: {rf_change:+.2f}% (absolute)")

# Monthly RF rate breakdown for OOS period
monthly_rf = test_rf.resample('ME').mean() * TRADING_DAYS_PER_YEAR * 100
print(f"\n--- Monthly Risk-Free Rate (OOS Period, Annualized) ---")
for date, rate in monthly_rf.items():
    print(f"  {date.strftime('%Y-%m')}: {rate:.2f}%")

# Impact analysis
print("\n--- Interest Rate Impact Analysis ---")
interest_impact = """
INTEREST RATE ENVIRONMENT IMPACT ON EXCESS RETURNS:
====================================================

1. RATE ENVIRONMENT SHIFT:
   - In-Sample period (2016-2024) average RF: ~{:.2f}%
   - Out-of-Sample period (2025-2026) average RF: ~{:.2f}%
   - This represents a significant {:+.2f}% higher rate environment

2. IMPACT ON EXCESS RETURNS:
   - Higher risk-free rates mean HIGHER hurdle for excess returns
   - Stock returns must exceed a higher benchmark to generate positive excess
   - This creates headwind for excess return generation

3. OBSERVATIONS:
   - The MVO portfolio's OOS Sharpe Ratio of {:.4f} vs IS {:.4f} shows {}
   - EW portfolio OOS Sharpe Ratio of {:.4f} vs IS {:.4f} shows {}
   
4. INTERPRETATION:
   - The {} in MVO Sharpe Ratio is {} by the higher rate environment
   - Unconstrained MVO's extreme positions amplify any market regime changes
   - The long/short structure may have been calibrated to a lower-rate regime
""".format(
    is_avg_rf_annual,
    oos_avg_rf_annual,
    rf_change,
    oos_sr_mvo, sr_mvo, "deterioration" if oos_sr_mvo < sr_mvo else "improvement",
    oos_sr_ew, sr_ew, "deterioration" if oos_sr_ew < sr_ew else "improvement",
    "deterioration" if oos_sr_mvo < sr_mvo else "improvement",
    "partially explained" if rf_change > 1 else "not primarily explained"
)
print(interest_impact)

# -----------------------------------------------------------------------------
# 13.6 OOS Equity Curve Visualization
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 14: OUT-OF-SAMPLE EQUITY CURVE VISUALIZATION")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Out-of-Sample Performance Analysis (Jan 2025 - Feb 2026)', fontsize=16, fontweight='bold')

# Plot 1: OOS Cumulative Returns (Equity Curve) - ALL THREE PORTFOLIOS
ax1 = axes[0, 0]
oos_ew_cumulative = (1 + oos_ew_portfolio_returns).cumprod()
oos_mvo_cumulative = (1 + oos_mvo_portfolio_returns).cumprod()
oos_constrained_cumulative = (1 + oos_constrained_portfolio_returns).cumprod()

ax1.plot(oos_ew_cumulative.index, oos_ew_cumulative.values, label='Equal-Weighted', 
         color='#3498db', linewidth=2)
ax1.plot(oos_constrained_cumulative.index, oos_constrained_cumulative.values, label='Constrained MVO', 
         color='#2ecc71', linewidth=2)
ax1.plot(oos_mvo_cumulative.index, oos_mvo_cumulative.values, label='Unconstrained MVO', 
         color='#e74c3c', linewidth=2, alpha=0.8)
ax1.axhline(y=1, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax1.set_xlabel('Date', fontsize=11)
ax1.set_ylabel('Cumulative Return (Starting = 1)', fontsize=11)
ax1.set_title('OOS Equity Curve: All Portfolios', fontsize=12, fontweight='bold')
ax1.legend(loc='best')
ax1.grid(True, alpha=0.3)

# Add final values annotation
final_ew = oos_ew_cumulative.iloc[-1]
final_mvo = oos_mvo_cumulative.iloc[-1]
final_constrained = oos_constrained_cumulative.iloc[-1]
ax1.annotate(f'EW: {final_ew:.2f}', xy=(oos_ew_cumulative.index[-1], final_ew), 
             xytext=(5, 5), textcoords='offset points', fontsize=9, color='#3498db')
ax1.annotate(f'Constr: {final_constrained:.2f}', xy=(oos_constrained_cumulative.index[-1], final_constrained), 
             xytext=(5, -5), textcoords='offset points', fontsize=9, color='#2ecc71')
ax1.annotate(f'Unconstr: {final_mvo:.2f}', xy=(oos_mvo_cumulative.index[-1], final_mvo), 
             xytext=(5, -15), textcoords='offset points', fontsize=9, color='#e74c3c')

# Plot 2: Sharpe Ratio Comparison (IS vs OOS) - ALL THREE PORTFOLIOS
ax2 = axes[0, 1]
x_pos = np.arange(3)
width = 0.35

bars1 = ax2.bar(x_pos - width/2, [sr_ew, sr_constrained, sr_mvo], width, label='In-Sample', color='#3498db', alpha=0.8)
bars2 = ax2.bar(x_pos + width/2, [oos_sr_ew, oos_sr_constrained, oos_sr_mvo], width, label='Out-of-Sample', color='#e74c3c', alpha=0.8)

ax2.set_ylabel('Annualized Sharpe Ratio', fontsize=11)
ax2.set_title('Sharpe Ratio: In-Sample vs Out-of-Sample', fontsize=12, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels(['Equal-\nWeighted', 'Constrained\nMVO', 'Unconstrained\nMVO'])
ax2.legend()
ax2.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, height + 0.05, 
             f'{height:.2f}', ha='center', va='bottom', fontsize=8)
for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, height + 0.05, 
             f'{height:.2f}', ha='center', va='bottom', fontsize=8)

# Plot 3: Rolling 20-day Sharpe Ratio - ALL THREE PORTFOLIOS
ax3 = axes[1, 0]
rolling_window = 20
oos_ew_rolling_sr = (oos_ew_portfolio_returns.rolling(rolling_window).mean() / 
                     oos_ew_portfolio_returns.rolling(rolling_window).std()) * np.sqrt(252)
oos_mvo_rolling_sr = (oos_mvo_portfolio_returns.rolling(rolling_window).mean() / 
                      oos_mvo_portfolio_returns.rolling(rolling_window).std()) * np.sqrt(252)
oos_constrained_rolling_sr = (oos_constrained_portfolio_returns.rolling(rolling_window).mean() / 
                              oos_constrained_portfolio_returns.rolling(rolling_window).std()) * np.sqrt(252)

ax3.plot(oos_ew_rolling_sr.index, oos_ew_rolling_sr.values, label='EW', 
         color='#3498db', linewidth=1.5, alpha=0.8)
ax3.plot(oos_constrained_rolling_sr.index, oos_constrained_rolling_sr.values, label='Constrained MVO', 
         color='#2ecc71', linewidth=1.5, alpha=0.8)
ax3.plot(oos_mvo_rolling_sr.index, oos_mvo_rolling_sr.values, label='Unconstrained MVO', 
         color='#e74c3c', linewidth=1.5, alpha=0.8)
ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
ax3.set_xlabel('Date', fontsize=11)
ax3.set_ylabel('Rolling 20-day Sharpe Ratio', fontsize=11)
ax3.set_title('OOS Rolling Sharpe Ratio', fontsize=12, fontweight='bold')
ax3.legend(loc='best')
ax3.grid(True, alpha=0.3)

# Plot 4: OOS Performance Summary Bar Chart
ax4 = axes[1, 1]
metrics = ['Sharpe\nRatio', 'Ann. Return\n(%)', 'Ann. Vol\n(%)', 'Cumulative\nReturn']
ew_metrics = [oos_sr_ew, oos_ew_mean_daily * 252 * 100, oos_ew_std_daily * np.sqrt(252) * 100, (final_ew - 1) * 100]
constrained_metrics = [oos_sr_constrained, oos_constrained_mean_daily * 252 * 100, oos_constrained_std_daily * np.sqrt(252) * 100, (final_constrained - 1) * 100]
mvo_metrics = [oos_sr_mvo, oos_mvo_mean_daily * 252 * 100, oos_mvo_std_daily * np.sqrt(252) * 100, (final_mvo - 1) * 100]

x = np.arange(len(metrics))
width = 0.25

bars_ew = ax4.bar(x - width, ew_metrics, width, label='EW', color='#3498db', edgecolor='black')
bars_const = ax4.bar(x, constrained_metrics, width, label='Constrained MVO', color='#2ecc71', edgecolor='black')
bars_mvo = ax4.bar(x + width, mvo_metrics, width, label='Unconstrained MVO', color='#e74c3c', edgecolor='black')

ax4.set_ylabel('Value', fontsize=11)
ax4.set_title('OOS Performance Metrics Comparison', fontsize=12, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(metrics)
ax4.legend(loc='best')
ax4.axhline(y=0, color='gray', linestyle='--', linewidth=0.8)

# Add value labels for key metrics
for bars in [bars_ew, bars_const, bars_mvo]:
    for bar in bars:
        height = bar.get_height()
        if abs(height) > 0.5:  # Only label significant values
            ax4.text(bar.get_x() + bar.get_width()/2, height + (1 if height >= 0 else -3), 
                     f'{height:.1f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=7)

plt.tight_layout()
plt.savefig('/Users/aman/Desktop/FIN_4934_ML_in_Finance/Scripts/oos_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nOOS Visualization saved to: oos_analysis.png")

# =============================================================================
# ADDITIONAL: Constrained MVO OOS Comparison Table
# =============================================================================
print("\n" + "=" * 70)
print("OOS PERFORMANCE COMPARISON - ALL PORTFOLIOS")
print("=" * 70)

oos_comparison_table = {
    'Metric': ['Annualized Sharpe Ratio', 'Annualized Return (%)', 'Annualized Volatility (%)', 'Cumulative Return (%)', 'Max Drawdown (approx)'],
    'Equal-Weighted': [
        f'{oos_sr_ew:.4f}',
        f'{oos_ew_mean_daily * 252 * 100:.2f}',
        f'{oos_ew_std_daily * np.sqrt(252) * 100:.2f}',
        f'{(final_ew - 1) * 100:.2f}',
        f'{(oos_ew_cumulative / oos_ew_cumulative.cummax() - 1).min() * 100:.2f}'
    ],
    'Constrained MVO': [
        f'{oos_sr_constrained:.4f}',
        f'{oos_constrained_mean_daily * 252 * 100:.2f}',
        f'{oos_constrained_std_daily * np.sqrt(252) * 100:.2f}',
        f'{(final_constrained - 1) * 100:.2f}',
        f'{(oos_constrained_cumulative / oos_constrained_cumulative.cummax() - 1).min() * 100:.2f}'
    ],
    'Unconstrained MVO': [
        f'{oos_sr_mvo:.4f}',
        f'{oos_mvo_mean_daily * 252 * 100:.2f}',
        f'{oos_mvo_std_daily * np.sqrt(252) * 100:.2f}',
        f'{(final_mvo - 1) * 100:.2f}',
        f'{(oos_mvo_cumulative / oos_mvo_cumulative.cummax() - 1).min() * 100:.2f}'
    ]
}

oos_comparison_df = pd.DataFrame(oos_comparison_table)
print("\n" + oos_comparison_df.to_string(index=False))

# Print key insights
print("\n--- Key OOS Insights ---")
print(f"  Best OOS Sharpe Ratio: {'Constrained MVO' if oos_sr_constrained > oos_sr_ew and oos_sr_constrained > oos_sr_mvo else 'EW' if oos_sr_ew > oos_sr_mvo else 'Unconstrained MVO'}")
print(f"  Best OOS Return: {'Constrained MVO' if final_constrained > final_ew and final_constrained > final_mvo else 'EW' if final_ew > final_mvo else 'Unconstrained MVO'}")
print(f"  ")
print(f"  Constrained MVO IS Sharpe: {sr_constrained:.4f} -> OOS: {oos_sr_constrained:.4f} (Change: {(oos_sr_constrained - sr_constrained):+.4f})")
print(f"  Unconstrained MVO IS Sharpe: {sr_mvo:.4f} -> OOS: {oos_sr_mvo:.4f} (Change: {(oos_sr_mvo - sr_mvo):+.4f})")
print(f"  EW IS Sharpe: {sr_ew:.4f} -> OOS: {oos_sr_ew:.4f} (Change: {(oos_sr_ew - sr_ew):+.4f})")

# -----------------------------------------------------------------------------
# 13.7 Full Equity Curve (IS + OOS Combined)
# -----------------------------------------------------------------------------
print("\n--- Generating Combined IS + OOS Equity Curve ---")

# Combine IS and OOS returns
full_ew_returns = pd.concat([ew_portfolio_returns, oos_ew_portfolio_returns])
full_mvo_returns = pd.concat([mvo_portfolio_returns, oos_mvo_portfolio_returns])

full_ew_cumulative = (1 + full_ew_returns).cumprod()
full_mvo_cumulative = (1 + full_mvo_returns).cumprod()

# Create figure with two subplots to handle scale difference
fig2, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Log Scale (both portfolios visible)
ax1 = axes[0]
ax1.semilogy(full_ew_cumulative.index, full_ew_cumulative.values, 
             label=f'Equally Weighted (Final: {full_ew_cumulative.iloc[-1]:.2f}x)', 
             color='#3498db', linewidth=2.5)
ax1.semilogy(full_mvo_cumulative.index, full_mvo_cumulative.values, 
             label=f'MVO Portfolio (Final: {full_mvo_cumulative.iloc[-1]:.2f}x)', 
             color='#e74c3c', linewidth=2.5)

# Add vertical line at split date
split_datetime = pd.Timestamp(SPLIT_DATE)
ax1.axvline(x=split_datetime, color='green', linestyle='--', linewidth=2, 
           label='Train/Test Split (Jan 2025)')

# Shade OOS region
ax1.axvspan(split_datetime, full_mvo_cumulative.index[-1], alpha=0.1, color='green')

ax1.set_xlabel('Date', fontsize=12)
ax1.set_ylabel('Cumulative Return (Log Scale)', fontsize=12)
ax1.set_title('Full Period Equity Curve: LOG SCALE (Both Portfolios Visible)', 
             fontsize=14, fontweight='bold')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3, which='both')
ax1.axhline(y=1, color='black', linestyle='-', linewidth=0.5, alpha=0.5)

# Annotations
ax1.text(0.25, 0.95, 'In-Sample Period', transform=ax1.transAxes, fontsize=10, 
        verticalalignment='top', fontweight='bold')
ax1.text(0.85, 0.95, 'OOS', transform=ax1.transAxes, fontsize=10, 
        verticalalignment='top', fontweight='bold', color='green')

# Plot 2: Dual Y-Axis (Linear Scale)
ax2 = axes[1]
ax2_twin = ax2.twinx()

# EW on left axis
line1, = ax2.plot(full_ew_cumulative.index, full_ew_cumulative.values, 
                  label='Equally Weighted', color='#3498db', linewidth=2.5)
ax2.set_ylabel('EW Cumulative Return', fontsize=12, color='#3498db')
ax2.tick_params(axis='y', labelcolor='#3498db')

# MVO on right axis
line2, = ax2_twin.plot(full_mvo_cumulative.index, full_mvo_cumulative.values, 
                       label='MVO Portfolio', color='#e74c3c', linewidth=2.5)
ax2_twin.set_ylabel('MVO Cumulative Return', fontsize=12, color='#e74c3c')
ax2_twin.tick_params(axis='y', labelcolor='#e74c3c')

# Add vertical line at split date
ax2.axvline(x=split_datetime, color='green', linestyle='--', linewidth=2)

# Shade OOS region
ax2.axvspan(split_datetime, full_mvo_cumulative.index[-1], alpha=0.1, color='green')

ax2.set_xlabel('Date', fontsize=12)
ax2.set_title('Full Period Equity Curve: DUAL Y-AXIS (Linear Scale)', 
             fontsize=14, fontweight='bold')

# Combined legend
lines = [line1, line2]
labels = [f'EW (Left Axis): {full_ew_cumulative.iloc[-1]:.2f}x', 
          f'MVO (Right Axis): {full_mvo_cumulative.iloc[-1]:.0f}x']
ax2.legend(lines, labels, loc='upper left')
ax2.grid(True, alpha=0.3)

# Add annotations
ax2.text(0.25, 0.95, 'In-Sample Period', transform=ax2.transAxes, fontsize=10, 
        verticalalignment='top', fontweight='bold')
ax2.text(0.85, 0.95, 'OOS', transform=ax2.transAxes, fontsize=10, 
        verticalalignment='top', fontweight='bold', color='green')

plt.tight_layout()
plt.savefig('/Users/aman/Desktop/FIN_4934_ML_in_Finance/Scripts/full_equity_curve.png', dpi=150, bbox_inches='tight')
plt.close()

print("Full equity curve saved to: full_equity_curve.png")
print(f"  EW Final Cumulative Return: {full_ew_cumulative.iloc[-1]:.4f}x")
print(f"  MVO Final Cumulative Return: {full_mvo_cumulative.iloc[-1]:.4f}x")

# =============================================================================
# 14. FINAL SUMMARY REPORT
# =============================================================================
print("\n" + "=" * 70)
print("FINAL OOS EVALUATION SUMMARY REPORT")
print("=" * 70)

summary_report = f"""
╔════════════════════════════════════════════════════════════════════════╗
║              OUT-OF-SAMPLE STRATEGY EVALUATION REPORT                  ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  EVALUATION PERIOD: {test_excess_returns.index.min().strftime('%Y-%m-%d')} to {test_excess_returns.index.max().strftime('%Y-%m-%d')} ({len(test_excess_returns)} days)      ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                         SHARPE RATIO COMPARISON                        ║
╠══════════════════════════╦══════════════════╦═════════════════════════╣
║        Portfolio         ║    In-Sample     ║     Out-of-Sample       ║
╠══════════════════════════╬══════════════════╬═════════════════════════╣
║  Equal-Weighted          ║      {sr_ew:6.4f}      ║        {oos_sr_ew:6.4f}            ║
║  Mean-Variance Optimized ║      {sr_mvo:6.4f}      ║        {oos_sr_mvo:6.4f}            ║
╠══════════════════════════╩══════════════════╩═════════════════════════╣
║                                                                        ║
║  PERFORMANCE DETERIORATION:                                            ║
║    • MVO Sharpe dropped by {sr_deterioration_mvo:.4f} ({(sr_deterioration_mvo/sr_mvo)*100:.1f}% decline)                ║
║    • EW Sharpe changed by {sr_deterioration_ew:+.4f} ({(sr_deterioration_ew/sr_ew)*100:+.1f}% change)                    ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                      STATISTICAL SIGNIFICANCE                          ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  T-Test (IS vs OOS Mean Returns):                                      ║
║    • MVO: t={t_stat_mvo:7.4f}, p={p_value_mvo:.6f} {'(SIGNIFICANT)' if p_value_mvo < 0.05 else '(not significant)':<20}║
║    • EW:  t={t_stat_ew:7.4f}, p={p_value_ew:.6f} {'(SIGNIFICANT)' if p_value_ew < 0.05 else '(not significant)':<20}║
║                                                                        ║
║  Tracking Error (MVO vs EW):                                           ║
║    • In-Sample:  {is_tracking_error*100:6.2f}%                                          ║
║    • Out-of-Sample: {oos_tracking_error*100:6.2f}%                                       ║
║                                                                        ║
║  Information Ratio (MVO vs EW):                                        ║
║    • In-Sample:  {is_info_ratio:6.4f}                                            ║
║    • Out-of-Sample: {oos_info_ratio:6.4f}                                         ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                      INTEREST RATE IMPACT                              ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  Average Annual Risk-Free Rate:                                        ║
║    • In-Sample (2016-2024): {is_avg_rf_annual:5.2f}%                                  ║
║    • Out-of-Sample (2025-2026): {oos_avg_rf_annual:5.2f}%                              ║
║    • Rate Increase: {rf_change:+5.2f}%                                            ║
║                                                                        ║
╠════════════════════════════════════════════════════════════════════════╣
║                         FINAL ASSESSMENT                               ║
╠════════════════════════════════════════════════════════════════════════╣
║                                                                        ║
║  STRATEGY ROBUSTNESS: {'POOR - Significant OOS degradation' if oos_sr_mvo < sr_mvo * 0.5 else 'MODERATE - Some degradation' if oos_sr_mvo < sr_mvo * 0.8 else 'GOOD - Minimal degradation':<45}  ║
║                                                                        ║
║  The unconstrained MVO strategy shows {'' if oos_sr_mvo >= 0 else 'NEGATIVE '}{'significant' if abs(sr_mvo - oos_sr_mvo) > 1 else 'moderate'} IS-to-OOS          ║
║  performance degradation. This is expected due to:                     ║
║    1. Overfitting to in-sample noise and correlations                  ║
║    2. Extreme leverage amplifying regime changes                       ║
║    3. Higher interest rate environment in 2025-2026                    ║
║    4. Sample covariance matrix estimation error                        ║
║                                                                        ║
║  RECOMMENDATION: Use constrained optimization with position limits,    ║
║  shrinkage estimators, and robust optimization techniques.             ║
║                                                                        ║
╚════════════════════════════════════════════════════════════════════════╝
"""

print(summary_report)

# Final cumulative returns
print("\n--- Final Cumulative Returns ---")
print(f"  Equal-Weighted Portfolio: {final_ew:.4f} ({(final_ew - 1) * 100:+.2f}%)")
print(f"  MVO Portfolio: {final_mvo:.4f} ({(final_mvo - 1) * 100:+.2f}%)")

# =============================================================================
# 15. CAPM REGRESSION ANALYSIS - ALPHA TESTING
# =============================================================================
print("\n" + "=" * 70)
print("STEP 15: CAPM REGRESSION ANALYSIS - ALPHA TESTING")
print("=" * 70)

from scipy.stats import linregress, t as t_dist

def run_capm_regression(portfolio_returns, market_excess_returns, name="Portfolio"):
    """
    Run CAPM regression: R_p - R_f = alpha + beta * (R_m - R_f) + epsilon
    Using scipy.stats.linregress for compatibility.
    Returns alpha, beta, t-stats, p-values, and R-squared.
    """
    # Align data
    common_idx = portfolio_returns.index.intersection(market_excess_returns.index)
    y = portfolio_returns.loc[common_idx].values
    X = market_excess_returns.loc[common_idx].values
    n = len(y)
    
    # Run linear regression: y = alpha + beta * X
    result = linregress(X, y)
    
    beta = result.slope
    alpha = result.intercept
    r_squared = result.rvalue ** 2
    
    # Calculate standard errors and t-statistics manually
    y_pred = alpha + beta * X
    residuals = y - y_pred
    residual_std = np.std(residuals, ddof=2)  # n-2 degrees of freedom
    
    x_mean = np.mean(X)
    ss_x = np.sum((X - x_mean) ** 2)
    
    # Standard error of alpha and beta
    se_beta = residual_std / np.sqrt(ss_x)
    se_alpha = residual_std * np.sqrt(1/n + x_mean**2 / ss_x)
    
    # T-statistics
    alpha_tstat = alpha / se_alpha if se_alpha > 0 else 0
    beta_tstat = beta / se_beta if se_beta > 0 else 0
    
    # P-values (two-tailed)
    df = n - 2
    alpha_pvalue = 2 * (1 - t_dist.cdf(abs(alpha_tstat), df))
    beta_pvalue = 2 * (1 - t_dist.cdf(abs(beta_tstat), df))
    
    # Annualize alpha (daily alpha * 252)
    alpha_annual = alpha * 252
    
    return {
        'name': name,
        'alpha_daily': alpha,
        'alpha_annual': alpha_annual,
        'alpha_tstat': alpha_tstat,
        'alpha_pvalue': alpha_pvalue,
        'beta': beta,
        'beta_tstat': beta_tstat,
        'beta_pvalue': beta_pvalue,
        'r_squared': r_squared,
        'n_obs': n
    }

# -----------------------------------------------------------------------------
# 15.1 In-Sample CAPM Analysis
# -----------------------------------------------------------------------------
print("\n--- In-Sample CAPM Regression Results ---")
print("Model: R_portfolio = α + β * R_market + ε")
print("(All returns are excess returns over risk-free rate)")

# Calculate IS portfolio returns aligned with market
is_ew_aligned = ew_portfolio_returns.loc[ew_portfolio_returns.index.intersection(train_market_excess.index)]
is_const_aligned = constrained_portfolio_returns.loc[constrained_portfolio_returns.index.intersection(train_market_excess.index)]
is_mvo_aligned = mvo_portfolio_returns.loc[mvo_portfolio_returns.index.intersection(train_market_excess.index)]

# Run CAPM regressions for in-sample
is_ew_capm = run_capm_regression(is_ew_aligned, train_market_excess, "EW (IS)")
is_const_capm = run_capm_regression(is_const_aligned, train_market_excess, "Constrained MVO (IS)")
is_mvo_capm = run_capm_regression(is_mvo_aligned, train_market_excess, "Unconstrained MVO (IS)")

is_results = [is_ew_capm, is_const_capm, is_mvo_capm]

print("\n" + "-" * 90)
print(f"{'Portfolio':<25} {'α (ann.%)':<12} {'α t-stat':<10} {'α p-val':<10} {'β':<8} {'R²':<8} {'Sig?':<6}")
print("-" * 90)
for r in is_results:
    sig = "YES" if r['alpha_pvalue'] < 0.05 else "NO"
    print(f"{r['name']:<25} {r['alpha_annual']*100:>10.2f}% {r['alpha_tstat']:>9.2f} {r['alpha_pvalue']:>9.4f} {r['beta']:>7.2f} {r['r_squared']:>7.2f} {sig:<6}")

# -----------------------------------------------------------------------------
# 15.2 Out-of-Sample CAPM Analysis
# -----------------------------------------------------------------------------
print("\n--- Out-of-Sample CAPM Regression Results ---")

# Calculate OOS portfolio returns aligned with market
oos_ew_aligned = oos_ew_portfolio_returns.loc[oos_ew_portfolio_returns.index.intersection(test_market_excess.index)]
oos_const_aligned = oos_constrained_portfolio_returns.loc[oos_constrained_portfolio_returns.index.intersection(test_market_excess.index)]
oos_mvo_aligned = oos_mvo_portfolio_returns.loc[oos_mvo_portfolio_returns.index.intersection(test_market_excess.index)]

# Run CAPM regressions for out-of-sample
oos_ew_capm = run_capm_regression(oos_ew_aligned, test_market_excess, "EW (OOS)")
oos_const_capm = run_capm_regression(oos_const_aligned, test_market_excess, "Constrained MVO (OOS)")
oos_mvo_capm = run_capm_regression(oos_mvo_aligned, test_market_excess, "Unconstrained MVO (OOS)")

oos_results = [oos_ew_capm, oos_const_capm, oos_mvo_capm]

print("\n" + "-" * 90)
print(f"{'Portfolio':<25} {'α (ann.%)':<12} {'α t-stat':<10} {'α p-val':<10} {'β':<8} {'R²':<8} {'Sig?':<6}")
print("-" * 90)
for r in oos_results:
    sig = "YES" if r['alpha_pvalue'] < 0.05 else "NO"
    print(f"{r['name']:<25} {r['alpha_annual']*100:>10.2f}% {r['alpha_tstat']:>9.2f} {r['alpha_pvalue']:>9.4f} {r['beta']:>7.2f} {r['r_squared']:>7.2f} {sig:<6}")

# -----------------------------------------------------------------------------
# 15.3 Comparison: In-Sample vs Out-of-Sample Alpha
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ALPHA COMPARISON: IN-SAMPLE vs OUT-OF-SAMPLE")
print("=" * 70)

comparison = [
    ("Equal-Weighted", is_ew_capm, oos_ew_capm),
    ("Constrained MVO", is_const_capm, oos_const_capm),
    ("Unconstrained MVO", is_mvo_capm, oos_mvo_capm)
]

print("\n" + "-" * 100)
print(f"{'Portfolio':<20} {'IS α (ann.)':<12} {'IS Sig?':<8} {'OOS α (ann.)':<12} {'OOS Sig?':<8} {'α Change':<12} {'Conclusion':<20}")
print("-" * 100)

for name, is_r, oos_r in comparison:
    is_sig = "YES" if is_r['alpha_pvalue'] < 0.05 else "NO"
    oos_sig = "YES" if oos_r['alpha_pvalue'] < 0.05 else "NO"
    alpha_change = oos_r['alpha_annual'] - is_r['alpha_annual']
    
    if is_r['alpha_pvalue'] < 0.05 and oos_r['alpha_pvalue'] < 0.05:
        conclusion = "Both Sig"
    elif is_r['alpha_pvalue'] < 0.05 and oos_r['alpha_pvalue'] >= 0.05:
        conclusion = "Lost Significance"
    elif is_r['alpha_pvalue'] >= 0.05 and oos_r['alpha_pvalue'] < 0.05:
        conclusion = "Gained Significance"
    else:
        conclusion = "Neither Sig"
    
    print(f"{name:<20} {is_r['alpha_annual']*100:>10.2f}% {is_sig:<8} {oos_r['alpha_annual']*100:>10.2f}% {oos_sig:<8} {alpha_change*100:>+10.2f}% {conclusion:<20}")

# -----------------------------------------------------------------------------
# 15.4 Detailed Alpha Analysis Discussion
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("ALPHA ANALYSIS DISCUSSION")
print("=" * 70)

alpha_discussion = f"""
STATISTICAL SIGNIFICANCE OF ALPHAS - DETAILED ANALYSIS
=======================================================

1. EQUAL-WEIGHTED PORTFOLIO:
   In-Sample:  α = {is_ew_capm['alpha_annual']*100:.2f}% (t={is_ew_capm['alpha_tstat']:.2f}, p={is_ew_capm['alpha_pvalue']:.4f}) - {'SIGNIFICANT' if is_ew_capm['alpha_pvalue'] < 0.05 else 'NOT SIGNIFICANT'}
   Out-of-Sample: α = {oos_ew_capm['alpha_annual']*100:.2f}% (t={oos_ew_capm['alpha_tstat']:.2f}, p={oos_ew_capm['alpha_pvalue']:.4f}) - {'SIGNIFICANT' if oos_ew_capm['alpha_pvalue'] < 0.05 else 'NOT SIGNIFICANT'}
   
   The equal-weighted portfolio {'shows' if is_ew_capm['alpha_pvalue'] < 0.05 or oos_ew_capm['alpha_pvalue'] < 0.05 else 'does not show'} significant alpha relative to the market.
   Beta = {is_ew_capm['beta']:.2f} (IS) / {oos_ew_capm['beta']:.2f} (OOS)

2. CONSTRAINED MVO PORTFOLIO:
   In-Sample:  α = {is_const_capm['alpha_annual']*100:.2f}% (t={is_const_capm['alpha_tstat']:.2f}, p={is_const_capm['alpha_pvalue']:.4f}) - {'SIGNIFICANT' if is_const_capm['alpha_pvalue'] < 0.05 else 'NOT SIGNIFICANT'}
   Out-of-Sample: α = {oos_const_capm['alpha_annual']*100:.2f}% (t={oos_const_capm['alpha_tstat']:.2f}, p={oos_const_capm['alpha_pvalue']:.4f}) - {'SIGNIFICANT' if oos_const_capm['alpha_pvalue'] < 0.05 else 'NOT SIGNIFICANT'}
   
   The constrained MVO {'maintains' if is_const_capm['alpha_pvalue'] < 0.05 and oos_const_capm['alpha_pvalue'] < 0.05 else 'loses' if is_const_capm['alpha_pvalue'] < 0.05 else 'gains' if oos_const_capm['alpha_pvalue'] < 0.05 else 'does not achieve'} significant alpha.
   Beta = {is_const_capm['beta']:.2f} (IS) / {oos_const_capm['beta']:.2f} (OOS)

3. UNCONSTRAINED MVO PORTFOLIO:
   In-Sample:  α = {is_mvo_capm['alpha_annual']*100:.2f}% (t={is_mvo_capm['alpha_tstat']:.2f}, p={is_mvo_capm['alpha_pvalue']:.4f}) - {'SIGNIFICANT' if is_mvo_capm['alpha_pvalue'] < 0.05 else 'NOT SIGNIFICANT'}
   Out-of-Sample: α = {oos_mvo_capm['alpha_annual']*100:.2f}% (t={oos_mvo_capm['alpha_tstat']:.2f}, p={oos_mvo_capm['alpha_pvalue']:.4f}) - {'SIGNIFICANT' if oos_mvo_capm['alpha_pvalue'] < 0.05 else 'NOT SIGNIFICANT'}
   
   The unconstrained MVO {'maintains' if is_mvo_capm['alpha_pvalue'] < 0.05 and oos_mvo_capm['alpha_pvalue'] < 0.05 else 'loses' if is_mvo_capm['alpha_pvalue'] < 0.05 else 'gains' if oos_mvo_capm['alpha_pvalue'] < 0.05 else 'does not achieve'} significant alpha.
   Beta = {is_mvo_capm['beta']:.2f} (IS) / {oos_mvo_capm['beta']:.2f} (OOS)

4. KEY INTERPRETATION:
   
   • Statistical significance at 5% level requires p-value < 0.05
   • Large IS alpha with low OOS alpha suggests OVERFITTING
   • High beta indicates high market sensitivity (systematic risk)
   • Low R² indicates portfolio returns not well explained by market alone
   
5. CONCLUSIONS:
   
   The unconstrained MVO's higher IS alpha ({is_mvo_capm['alpha_annual']*100:.1f}%) but poor OOS alpha ({oos_mvo_capm['alpha_annual']*100:.1f}%)
   demonstrates the overfitting problem. The constrained MVO shows {'more robust' if abs(is_const_capm['alpha_annual'] - oos_const_capm['alpha_annual']) < abs(is_mvo_capm['alpha_annual'] - oos_mvo_capm['alpha_annual']) else 'similar'} 
   performance across periods.
"""

print(alpha_discussion)

# -----------------------------------------------------------------------------
# 15.5 Visualization: Alpha Comparison
# -----------------------------------------------------------------------------
print("\n--- Generating Alpha Comparison Visualization ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('CAPM Alpha Analysis: In-Sample vs Out-of-Sample', fontsize=16, fontweight='bold')

# Plot 1: Alpha Comparison Bar Chart
ax1 = axes[0, 0]
portfolios = ['Equal-\nWeighted', 'Constrained\nMVO', 'Unconstrained\nMVO']
is_alphas = [is_ew_capm['alpha_annual']*100, is_const_capm['alpha_annual']*100, is_mvo_capm['alpha_annual']*100]
oos_alphas = [oos_ew_capm['alpha_annual']*100, oos_const_capm['alpha_annual']*100, oos_mvo_capm['alpha_annual']*100]

x = np.arange(len(portfolios))
width = 0.35

bars1 = ax1.bar(x - width/2, is_alphas, width, label='In-Sample', color='#3498db', edgecolor='black')
bars2 = ax1.bar(x + width/2, oos_alphas, width, label='Out-of-Sample', color='#e74c3c', edgecolor='black')

ax1.set_ylabel('Annualized Alpha (%)', fontsize=12)
ax1.set_title('Jensen\'s Alpha: IS vs OOS', fontsize=12, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(portfolios)
ax1.legend()
ax1.axhline(y=0, color='gray', linestyle='--', linewidth=1)

# Add significance markers
for i, (is_r, oos_r) in enumerate([(is_ew_capm, oos_ew_capm), (is_const_capm, oos_const_capm), (is_mvo_capm, oos_mvo_capm)]):
    if is_r['alpha_pvalue'] < 0.05:
        ax1.annotate('*', (x[i] - width/2, is_alphas[i] + 2), ha='center', fontsize=14, fontweight='bold')
    if oos_r['alpha_pvalue'] < 0.05:
        ax1.annotate('*', (x[i] + width/2, oos_alphas[i] + 2), ha='center', fontsize=14, fontweight='bold')

ax1.text(0.02, 0.98, '* = Significant (p<0.05)', transform=ax1.transAxes, fontsize=9, verticalalignment='top')

# Plot 2: Beta Comparison
ax2 = axes[0, 1]
is_betas = [is_ew_capm['beta'], is_const_capm['beta'], is_mvo_capm['beta']]
oos_betas = [oos_ew_capm['beta'], oos_const_capm['beta'], oos_mvo_capm['beta']]

bars3 = ax2.bar(x - width/2, is_betas, width, label='In-Sample', color='#3498db', edgecolor='black')
bars4 = ax2.bar(x + width/2, oos_betas, width, label='Out-of-Sample', color='#e74c3c', edgecolor='black')

ax2.set_ylabel('Beta (Market Sensitivity)', fontsize=12)
ax2.set_title('Market Beta: IS vs OOS', fontsize=12, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(portfolios)
ax2.legend()
ax2.axhline(y=1, color='gray', linestyle='--', linewidth=1, label='Market Beta = 1')

# Plot 3: T-Statistics for Alpha
ax3 = axes[1, 0]
is_tstats = [is_ew_capm['alpha_tstat'], is_const_capm['alpha_tstat'], is_mvo_capm['alpha_tstat']]
oos_tstats = [oos_ew_capm['alpha_tstat'], oos_const_capm['alpha_tstat'], oos_mvo_capm['alpha_tstat']]

bars5 = ax3.bar(x - width/2, is_tstats, width, label='In-Sample', color='#3498db', edgecolor='black')
bars6 = ax3.bar(x + width/2, oos_tstats, width, label='Out-of-Sample', color='#e74c3c', edgecolor='black')

ax3.set_ylabel('Alpha T-Statistic', fontsize=12)
ax3.set_title('Alpha T-Statistics (|t| > 1.96 = Sig.)', fontsize=12, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(portfolios)
ax3.legend()
ax3.axhline(y=1.96, color='green', linestyle='--', linewidth=2, label='Significance (1.96)')
ax3.axhline(y=-1.96, color='green', linestyle='--', linewidth=2)
ax3.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)

# Plot 4: R-Squared Comparison
ax4 = axes[1, 1]
is_r2 = [is_ew_capm['r_squared'], is_const_capm['r_squared'], is_mvo_capm['r_squared']]
oos_r2 = [oos_ew_capm['r_squared'], oos_const_capm['r_squared'], oos_mvo_capm['r_squared']]

bars7 = ax4.bar(x - width/2, is_r2, width, label='In-Sample', color='#3498db', edgecolor='black')
bars8 = ax4.bar(x + width/2, oos_r2, width, label='Out-of-Sample', color='#e74c3c', edgecolor='black')

ax4.set_ylabel('R-Squared', fontsize=12)
ax4.set_title('CAPM R² (Explained Variance)', fontsize=12, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(portfolios)
ax4.legend()
ax4.set_ylim(0, 1)

# Add value labels
for bar, val in zip(bars7, is_r2):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{val:.2f}', ha='center', fontsize=9)
for bar, val in zip(bars8, oos_r2):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{val:.2f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('/Users/aman/Desktop/FIN_4934_ML_in_Finance/Scripts/capm_alpha_analysis.png', dpi=150, bbox_inches='tight')
plt.close()

print("CAPM Alpha visualization saved to: capm_alpha_analysis.png")

# -----------------------------------------------------------------------------
# 15.6 Final Alpha Summary Table
# -----------------------------------------------------------------------------
print("\n" + "=" * 70)
print("FINAL ALPHA SUMMARY TABLE")
print("=" * 70)

summary_alpha_table = pd.DataFrame({
    'Portfolio': ['Equal-Weighted', 'Constrained MVO', 'Unconstrained MVO'],
    'IS Alpha (%)': [f'{is_ew_capm["alpha_annual"]*100:.2f}', f'{is_const_capm["alpha_annual"]*100:.2f}', f'{is_mvo_capm["alpha_annual"]*100:.2f}'],
    'IS p-value': [f'{is_ew_capm["alpha_pvalue"]:.4f}', f'{is_const_capm["alpha_pvalue"]:.4f}', f'{is_mvo_capm["alpha_pvalue"]:.4f}'],
    'IS Sig?': ['YES' if is_ew_capm["alpha_pvalue"] < 0.05 else 'NO', 'YES' if is_const_capm["alpha_pvalue"] < 0.05 else 'NO', 'YES' if is_mvo_capm["alpha_pvalue"] < 0.05 else 'NO'],
    'OOS Alpha (%)': [f'{oos_ew_capm["alpha_annual"]*100:.2f}', f'{oos_const_capm["alpha_annual"]*100:.2f}', f'{oos_mvo_capm["alpha_annual"]*100:.2f}'],
    'OOS p-value': [f'{oos_ew_capm["alpha_pvalue"]:.4f}', f'{oos_const_capm["alpha_pvalue"]:.4f}', f'{oos_mvo_capm["alpha_pvalue"]:.4f}'],
    'OOS Sig?': ['YES' if oos_ew_capm["alpha_pvalue"] < 0.05 else 'NO', 'YES' if oos_const_capm["alpha_pvalue"] < 0.05 else 'NO', 'YES' if oos_mvo_capm["alpha_pvalue"] < 0.05 else 'NO']
})

print("\n" + summary_alpha_table.to_string(index=False))

print("\n" + "=" * 70)
print("SCRIPT COMPLETED SUCCESSFULLY")
print("=" * 70)

# Optional: Save results
# tangency_weights.to_csv('tangency_weights.csv')
# train_excess_returns.to_csv('train_excess_returns.csv')
# test_excess_returns.to_csv('test_excess_returns.csv')
# oos_mvo_portfolio_returns.to_csv('oos_mvo_returns.csv')

