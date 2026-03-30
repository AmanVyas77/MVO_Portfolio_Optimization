import pandas as pd
import matplotlib.pyplot as plt

def main():
    try:
        df = pd.read_csv('returns_data.csv', index_col=0, parse_dates=True)
    except FileNotFoundError:
        print("Error: returns_data.csv not found. Please run Class_4.py first.")
        return

    # Calculate Cumulative Returns
    cum_returns = (1 + df).cumprod()

    plt.figure(figsize=(12, 6))
    
    # Plot lines with specific styling
    plt.plot(cum_returns.index, cum_returns['Market'], label='Market (^GSPC)', color='black', alpha=0.5, linewidth=1.5)
    plt.plot(cum_returns.index, cum_returns['Unrestricted'], label='Unrestricted MVO', color='red', linewidth=1.5)
    plt.plot(cum_returns.index, cum_returns['Restricted'], label='Restricted MVO (Long Only)', color='blue', linewidth=1.5)

    # Add vertical line for OOS split using the exact date from the main script
    split_date = pd.Timestamp('2025-01-01')
    plt.axvline(split_date, color='green', linestyle='--', label='OOS Split (Jan 2025)')

    # Add text annotation for IS/OOS regions
    ylim = plt.gca().get_ylim()
    y_pos = ylim[1] * 0.95  # Near the top
    
    # Check if data spans both sides to avoid error if zoomed in/short data
    if cum_returns.index.min() < split_date:
        plt.text(split_date - pd.Timedelta(days=100), y_pos, 'In-Sample', horizontalalignment='right', color='green', alpha=0.8)
    if cum_returns.index.max() > split_date:
        plt.text(split_date + pd.Timedelta(days=100), y_pos, 'Out-of-Sample', horizontalalignment='left', color='green', alpha=0.8)

    plt.title('MVO Strategy Cumulative Returns (IS & OOS)')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return (Growth of $1)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    output_file = 'MVO_Cumulative_Returns.png'
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")
    plt.close()

if __name__ == "__main__":
    main()
