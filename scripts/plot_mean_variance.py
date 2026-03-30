import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

def get_data():
    """
    Downloads data from yfinance. If it fails, tries to load from 'financial_data.csv'.
    """
    # Fetch IRX too so the CSV is compatible with portfolio_analysis.py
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
        data.to_csv('financial_data.csv')
        
        # For this script, we only want GLD and S&P 500
        return data[["GLD", "^GSPC"]]
        
    except Exception as e:
        print(f"yfinance download failed: {e}")
        print("Attempting to load from 'financial_data.csv'...")
        try:
            # Try loading from current directory
            data = pd.read_csv('financial_data.csv', index_col=0, parse_dates=True)
            # Filter for just the columns we need if IRX is in there
            cols = [c for c in data.columns if c in ["GLD", "^GSPC"]]
            return data[cols]
        except FileNotFoundError:
            print("Error: 'financial_data.csv' not found. Exiting.")
            return None

def main():
    # 1. Data Extraction
    data = get_data()
    if data is None:
        return

    prices = data.dropna()
    returns = prices.pct_change().dropna()
    
    # 2. Annualized Metrics (252 trading days)
    annual_returns = returns.mean() * 252
    annual_volatility = returns.std() * np.sqrt(252)
    
    # Correlation for simulation
    correlation_matrix = returns.corr()
    corr = correlation_matrix.loc["GLD", "^GSPC"]

    print("Annualized Metrics:")
    print(pd.concat([annual_returns.rename("Return"), annual_volatility.rename("Volatility")], axis=1))

    # 3. Portfolio Simulation for the Curve
    weights_gld = np.linspace(0, 1, 100)
    port_returns = []
    port_vols = []

    for w in weights_gld:
        w_sp = 1 - w
        
        # Return
        r = w * annual_returns["GLD"] + w_sp * annual_returns["^GSPC"]
        
        # Volatility
        var_gld = annual_volatility["GLD"]**2
        var_sp = annual_volatility["^GSPC"]**2
        cov = annual_volatility["GLD"] * annual_volatility["^GSPC"] * corr
        
        vol = np.sqrt(w**2 * var_gld + w_sp**2 * var_sp + 2*w*w_sp*cov)
        
        port_returns.append(r)
        port_vols.append(vol)

    # 4. Plotting
    plt.figure(figsize=(10, 6))
    
    # Plot the Efficient Frontier Curve
    plt.plot(port_vols, port_returns, 'b-', label='Portfolio Combinations', linewidth=2)
    
    # Plot Individual Assets
    plt.scatter(annual_volatility["GLD"], annual_returns["GLD"], color='gold', s=150, edgecolors='black', label='GLD', zorder=5)
    plt.scatter(annual_volatility["^GSPC"], annual_returns["^GSPC"], color='blue', s=150, edgecolors='black', label='S&P 500', zorder=5)

    # Annotate with Annualized Values
    offset_y = 0.005 # Small offset for text
    
    # GLD Annotation
    label_gld = f"GLD\nReturn: {annual_returns['GLD']:.1%}\nVol: {annual_volatility['GLD']:.1%}"
    plt.annotate(label_gld, 
                 (annual_volatility["GLD"], annual_returns["GLD"]),
                 xytext=(10, 10), textcoords='offset points',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gold", alpha=0.9))

    # S&P Annotation
    label_sp = f"S&P 500\nReturn: {annual_returns['^GSPC']:.1%}\nVol: {annual_volatility['^GSPC']:.1%}"
    plt.annotate(label_sp, 
                 (annual_volatility["^GSPC"], annual_returns["^GSPC"]),
                 xytext=(10, -40), textcoords='offset points',
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="blue", alpha=0.9))

    plt.title("Portfolio Mean Return vs Annualized Standard Deviation")
    plt.xlabel("Annualized Standard Deviation (Volatility)")
    plt.ylabel("Annualized Expected Return")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    
    output_file = "mean_variance_plot.png"
    plt.savefig(output_file)
    print(f"\nPlot saved to {output_file}")
    plt.show()

if __name__ == "__main__":
    main()
