import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

def get_data():
    """
    Downloads data from yfinance. If it fails, tries to load from 'financial_data.csv'.
    Returns a DataFrame containing Adjusted Close prices for GLD and ^GSPC, 
    and the latest Annualized Risk Free Rate from ^IRX.
    """
    tickers = ["GLD", "^GSPC", "^IRX"]
    
    try:
        print("Attempting to download data from yfinance...")
        raw_data = yf.download(tickers, period="2y", progress=False)
        
        # specific handling for yfinance versions/column names
        if 'Adj Close' in raw_data.columns.get_level_values(0):
            data = raw_data['Adj Close']
        else:
            print("'Adj Close' not found. Using 'Close' instead.")
            data = raw_data['Close']
        
        if data.empty:
            raise ValueError("Downloaded data is empty.")
            
        print("Data successfully downloaded.")
        # Save to CSV for future use/fallback
        data.to_csv('financial_data.csv')
        print("Data saved to 'financial_data.csv'.")
        return data
        
    except Exception as e:
        print(f"yfinance download failed or incomplete: {e}")
        print("Attempting to load from 'financial_data.csv'...")
        try:
            # Assuming CSV has 'Date' as index and columns matching tickers
            data = pd.read_csv('financial_data.csv', index_col=0, parse_dates=True)
            print("Data loaded from 'financial_data.csv'.")
            return data
        except FileNotFoundError:
            print("Error: 'financial_data.csv' not found. Exiting.")
            return None

def main():
    # 1. Data Extraction
    data = get_data()
    if data is None:
        return

    # Separate price data and risk-free rate
    # GLD and ^GSPC are assets, ^IRX is interest rate
    prices = data[["GLD", "^GSPC"]].dropna()
    
    # Handle ^IRX: It's an annualized percentage (e.g., 5.0 for 5%)
    # We need to convert it to decimal. We'll use the most recent available rate 
    # as the static annual Risk-Free Rate for the Sharpe calculation.
    try:
        # Fill missing values just in case, or take the last valid one
        risk_free_series = data["^IRX"].fillna(method='ffill')
        current_rf_percent = risk_free_series.iloc[-1]
        rf_rate = current_rf_percent / 100.0
    except KeyError:
        # Fallback if ^IRX is missing from CSV
        print("Warning: ^IRX data missing. Assuming Rf = 0.04 (4%).")
        rf_rate = 0.04

    print(f" Using Risk-Free Rate (Annualized): {rf_rate:.2%}")

    # 2. Calculations
    # Calculate Daily Simple Returns
    returns = prices.pct_change().dropna()
    
    # Correlation Matrix
    correlation_matrix = returns.corr()
    correlation_coeff = correlation_matrix.loc["GLD", "^GSPC"]
    print("\nCorrelation Matrix:")
    print(correlation_matrix)
    print(f"Correlation between GLD and S&P 500: {correlation_coeff:.4f}")

    # Annualized Mean Return and Volatility (252 trading days)
    # Mean of daily returns * 252
    annual_returns = returns.mean() * 252
    # Standard deviation of daily returns * sqrt(252)
    annual_volatility = returns.std() * np.sqrt(252)

    print("\nAnnualized Metrics:")
    print(f"GLD  - Return: {annual_returns['GLD']:.2%}, Volatility: {annual_volatility['GLD']:.2%}")
    print(f"GSPC - Return: {annual_returns['^GSPC']:.2%}, Volatility: {annual_volatility['^GSPC']:.2%}")

    # 3. Portfolio Simulation
    portfolio_results = []
    
    # Weights for GLD from 0.0 to 1.0 (step 0.01 for smoother plot)
    weights_gld = np.linspace(0, 1, 101)
    
    for w_gld in weights_gld:
        w_sp = 1.0 - w_gld
        
        # Portfolio Expected Return
        # E(Rp) = w1*E(R1) + w2*E(R2)
        port_return = w_gld * annual_returns["GLD"] + w_sp * annual_returns["^GSPC"]
        
        # Portfolio Volatility
        # sigma_p = sqrt(w1^2 * sigma1^2 + w2^2 * sigma2^2 + 2*w1*w2*sigma1*sigma2*rho)
        var_gld = annual_volatility["GLD"] ** 2
        var_sp = annual_volatility["^GSPC"] ** 2
        covar = annual_volatility["GLD"] * annual_volatility["^GSPC"] * correlation_coeff
        
        port_volatility = np.sqrt(
            (w_gld ** 2 * var_gld) + 
            (w_sp ** 2 * var_sp) + 
            (2 * w_gld * w_sp * covar)
        )
        
        # Sharpe Ratio
        sharpe_ratio = (port_return - rf_rate) / port_volatility
        
        portfolio_results.append({
            "Weight_GLD": w_gld,
            "Weight_GSPC": w_sp,
            "Return": port_return,
            "Volatility": port_volatility,
            "Sharpe": sharpe_ratio
        })

    df_portfolios = pd.DataFrame(portfolio_results)

    # 4. Output & Visualization
    # Find specific points
    gld_only = df_portfolios[df_portfolios["Weight_GLD"] == 1.0].iloc[0]
    sp_only = df_portfolios[df_portfolios["Weight_GSPC"] == 1.0].iloc[0]
    max_sharpe = df_portfolios.loc[df_portfolios["Sharpe"].idxmax()]

    print("\n--- Portfolio Analysis Results ---")
    print(f"GLD Only (100%): Sharpe Ratio = {gld_only['Sharpe']:.4f}")
    print(f"S&P Only (100%): Sharpe Ratio = {sp_only['Sharpe']:.4f}")
    print(f"\nMax Sharpe Portfolio:")
    print(f"  Weights: {max_sharpe['Weight_GLD']:.0%} GLD, {max_sharpe['Weight_GSPC']:.0%} S&P 500")
    print(f"  Return: {max_sharpe['Return']:.2%}")
    print(f"  Volatility: {max_sharpe['Volatility']:.2%}")
    print(f"  Sharpe Ratio: {max_sharpe['Sharpe']:.4f}")

    print("\nWhy combine assets?")
    print("Combining assets with correlation < 1 (imperfect correlation) usually reduces portfolio volatility")
    print("relative to the weighted average expected return. This 'diversification benefit' often leads")
    print("to a higher Sharpe Ratio (better risk-adjusted return) than holding individual assets alone.")

    # Plot Efficient Frontier
    plt.figure(figsize=(10, 6))
    plt.scatter(df_portfolios["Volatility"], df_portfolios["Return"], 
                c=df_portfolios["Sharpe"], cmap='viridis', marker='o', s=15, label='Portfolios')
    plt.colorbar(label='Sharpe Ratio')
    
    # Mark special points
    plt.scatter(gld_only["Volatility"], gld_only["Return"], c='gold', s=100, edgecolors='black', label='100% GLD')
    plt.scatter(sp_only["Volatility"], sp_only["Return"], c='blue', s=100, edgecolors='black', label='100% S&P 500')
    plt.scatter(max_sharpe["Volatility"], max_sharpe["Return"], c='red', marker='*', s=200, edgecolors='black', label='Max Sharpe')

    plt.title(f"Efficient Frontier: GLD vs S&P 500 (Rf = {rf_rate:.2%})")
    plt.xlabel("Annualized Volatility (Risk)")
    plt.ylabel("Annualized Expected Return")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save the plot instead of showing it (since this might run in a headless environment)
    # but plt.show() is requested. I'll include plt.show().
    output_img = "efficient_frontier.png"
    plt.savefig(output_img)
    print(f"\nPlot saved to {output_img}")
    plt.show()

if __name__ == "__main__":
    main()
