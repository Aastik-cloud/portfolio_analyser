import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os

class PortfolioAnalyzer:
    def __init__(self, portfolio_file):
        self.portfolio = pd.read_csv(portfolio_file)
        self.data = None
        self.returns = None

    def fetch_data(self, start_date="2023-01-01", end_date=None):
        if end_date is None:
            end_date = datetime.today().strftime('%Y-%m-%d')

        tickers = self.portfolio['Ticker'].tolist()
        
        # Download data using yfinance
        df = yf.download(tickers, start=start_date, end=end_date)
        
        # Handle the data structure correctly
        if isinstance(df.columns, pd.MultiIndex):
            # MultiIndex columns case - extract Adj Close or Close
            if 'Adj Close' in df.columns.get_level_values(0):
                self.data = df['Adj Close']
            else:
                self.data = df['Close']
        else:
            # Single ticker case
            if 'Adj Close' in df.columns:
                self.data = df['Adj Close']
            else:
                self.data = df['Close']
        
        print("Data fetched successfully.")
        print(f"Data shape: {self.data.shape}")

    def calculate_returns(self):
        if self.data is None:
            raise ValueError("No data available. Please run fetch_data() first.")
        
        self.returns = self.data.pct_change().dropna()
        print("Daily returns calculated.")

    def portfolio_performance(self):
        if self.returns is None:
            raise ValueError("No returns calculated. Please run calculate_returns() first.")
        
        # Calculate equal weights for simplicity
        tickers = list(self.data.columns)
        weights = np.array([1/len(tickers)] * len(tickers))
        
        mean_daily_return = np.sum(self.returns.mean() * weights)
        annual_return = mean_daily_return * 252

        daily_volatility = np.sqrt(np.dot(weights.T, np.dot(self.returns.cov(), weights)))
        annual_volatility = daily_volatility * np.sqrt(252)

        sharpe_ratio = annual_return / annual_volatility if annual_volatility != 0 else 0

        return {
            "Annual Return": round(annual_return * 100, 2),
            "Annual Volatility": round(annual_volatility * 100, 2),
            "Sharpe Ratio": round(sharpe_ratio, 2),
            "Tickers Analyzed": len(tickers)
        }

    def plot_portfolio_growth(self):
        if self.returns is None:
            raise ValueError("No returns calculated. Please run calculate_returns() first.")
        
        # Ensure charts directory exists
        os.makedirs('charts', exist_ok=True)
        
        # Calculate equal weights
        tickers = list(self.data.columns)
        weights = np.array([1/len(tickers)] * len(tickers))
        
        portfolio_daily_returns = (self.returns * weights).sum(axis=1)
        cumulative_returns = (1 + portfolio_daily_returns).cumprod()

        plt.figure(figsize=(12, 7))
        plt.plot(cumulative_returns, label="Portfolio", linewidth=2)
        plt.title("Portfolio Growth Over Time", fontsize=14, fontweight='bold')
        plt.xlabel("Date", fontsize=12)
        plt.ylabel("Cumulative Returns", fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("charts/portfolio_growth.png", dpi=300, bbox_inches='tight')
        plt.show()

if __name__ == "__main__":
    analyzer = PortfolioAnalyzer("sample_portfolio.csv")
    analyzer.fetch_data()
    analyzer.calculate_returns()
    performance = analyzer.portfolio_performance()
    print("\nPortfolio Performance Metrics:")
    for k, v in performance.items():
        print(f"{k}: {v}")

    analyzer.plot_portfolio_growth()
