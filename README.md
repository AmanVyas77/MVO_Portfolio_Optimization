# MVO Portfolio Optimization

**Course:** FIN 4934 — Machine Learning in Finance
**Topic:** Mean-Variance Optimization (MVO) & Portfolio Construction

## Overview

This project implements Modern Portfolio Theory using Mean-Variance Optimization (MVO) to construct and evaluate equity portfolios. It compares equal-weighted (EW) portfolios against MVO-optimized portfolios across in-sample and out-of-sample periods, analyzing the efficient frontier, diversification benefits, and risk-adjusted returns.

## Project Structure

```
MVO_Portfolio_Optimization/
├── scripts/
│   ├── Hw_1.py                  # Main homework script — full MVO pipeline
│   ├── portfolio_analysis.py    # Portfolio construction and performance analysis
│   ├── visualize_MVO.py         # Efficient frontier and portfolio visualizations
│   ├── frontier_analysis.py     # Efficient frontier computation
│   ├── plot_mean_variance.py    # Mean-variance scatter plots
│   └── Class_4.py               # Class exercise — MVO foundations
├── images/                      # Output visualizations
│   ├── efficient_frontier.png
│   ├── MVO_Cumulative_Returns.png
│   ├── diversification.png
│   └── ...
├── data/                        # ⚠️ Not tracked by Git (see .gitignore)
│   ├── Stock Returns FIN Special Topics.csv
│   └── returns_data.csv
├── .gitignore
└── README.md
```

## Key Concepts Covered

- Mean-Variance Optimization (Markowitz framework)
- Efficient frontier construction
- Equal-weighted vs. MVO portfolio comparison
- In-sample vs. out-of-sample portfolio evaluation
- Constrained optimization (no short-selling)
- Cumulative return and risk analysis

## Setup

### Requirements

```bash
pip install numpy pandas scipy matplotlib seaborn
```

### Data

The data files are not included in this repository due to size. Place the following files in the `data/` directory before running:

- `Stock Returns FIN Special Topics.csv` — historical stock return panel
- `returns_data.csv` — processed return data

### Run

```bash
python scripts/Hw_1.py
```

Output charts will be saved to the `images/` directory.

## Results

Key outputs include:
- Efficient frontier with MVO and EW portfolio positions
- In-sample vs. out-of-sample MVO portfolio weights
- Cumulative return comparison between EW and MVO portfolios
- Diversification benefit analysis
