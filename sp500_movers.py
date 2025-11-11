#!/usr/bin/env python3
"""
S&P 500 Movers Analysis

This script identifies the largest gainers and losers among S&P 500 members
over a specified date range. The S&P 500 membership is determined based on
the end date of the interval.
"""

import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')


class SP500Movers:
    """Class to analyze S&P 500 movers over a specified interval."""

    def __init__(self, historical_csv: str = 'S&P 500 Historical Components & Changes(11-09-2025).csv'):
        """
        Initialize the SP500Movers class.

        Args:
            historical_csv: Path to the historical S&P 500 components CSV file
        """
        self.historical_csv = historical_csv
        self.df = None
        self._load_historical_data()

    def _load_historical_data(self):
        """Load the historical S&P 500 components data."""
        try:
            self.df = pd.read_csv(self.historical_csv, index_col='date')
            # Convert ticker column from CSV string to list
            self.df['tickers'] = self.df['tickers'].apply(lambda x: sorted(x.split(',')))
            print(f"✓ Loaded historical data from {self.historical_csv}")
            print(f"  Date range: {self.df.index[0]} to {self.df.index[-1]}")
        except FileNotFoundError:
            raise FileNotFoundError(f"Could not find {self.historical_csv}")

    def get_sp500_members(self, date: str) -> List[str]:
        """
        Get S&P 500 members on or before a specific date.

        Args:
            date: Date string in 'YYYY-MM-DD' format

        Returns:
            List of ticker symbols that were in the S&P 500 on that date
        """
        # Filter to rows on or before the specified date
        df_filtered = self.df[self.df.index <= date]

        if df_filtered.empty:
            raise ValueError(f"No data available for date {date} or earlier")

        # Get the last row (most recent date on or before specified date)
        last_row = df_filtered.tail(1)
        tickers = last_row['tickers'].iloc[0]

        actual_date = last_row.index[0]
        print(f"✓ Found {len(tickers)} S&P 500 members as of {actual_date}")

        return tickers

    def fetch_price_data(self, tickers: List[str], start_date: str,
                        end_date: str) -> pd.DataFrame:
        """
        Fetch historical price data for a list of tickers.

        Args:
            tickers: List of ticker symbols
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format

        Returns:
            DataFrame with adjusted close prices for each ticker
        """
        print(f"\n⟳ Fetching price data for {len(tickers)} tickers...")
        print(f"  Date range: {start_date} to {end_date}")

        # Download data for all tickers at once
        # auto_adjust=False ensures we get Adj Close column
        data = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            progress=False,
            threads=True,
            auto_adjust=False
        )

        # Extract adjusted close prices
        # Check if column exists in MultiIndex or simple Index
        if isinstance(data.columns, pd.MultiIndex):
            # MultiIndex case (multiple tickers)
            if 'Adj Close' in data.columns.get_level_values(0):
                prices = data['Adj Close']
            else:
                prices = data['Close']
        else:
            # Simple Index case (single ticker)
            if 'Adj Close' in data.columns:
                prices = data['Adj Close']
            else:
                prices = data['Close']
            prices = pd.DataFrame({tickers[0]: prices})

        print(f"✓ Successfully fetched price data")

        return prices

    def calculate_percentage_changes(self, prices: pd.DataFrame,
                                     start_date: str,
                                     end_date: str) -> pd.Series:
        """
        Calculate percentage changes for each ticker over the interval.

        Args:
            prices: DataFrame with price data
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format

        Returns:
            Series with percentage changes for each ticker
        """
        print(f"\n⟳ Calculating percentage changes...")

        # Get the closest available dates
        available_dates = prices.index

        # Find closest start date
        start_prices = prices.loc[prices.index >= start_date].iloc[0] \
                      if any(prices.index >= start_date) else None

        # Find closest end date
        end_prices = prices.loc[prices.index <= end_date].iloc[-1] \
                    if any(prices.index <= end_date) else None

        if start_prices is None or end_prices is None:
            raise ValueError("Could not find prices for the specified date range")

        # Calculate percentage change
        pct_change = ((end_prices - start_prices) / start_prices) * 100

        # Remove NaN values (stocks with missing data)
        pct_change = pct_change.dropna()

        print(f"✓ Calculated changes for {len(pct_change)} stocks")
        print(f"  {len(prices.columns) - len(pct_change)} stocks excluded due to missing data")

        return pct_change

    def get_movers(self, pct_change: pd.Series, n_top: int,
                   n_bottom: int) -> Tuple[pd.Series, pd.Series]:
        """
        Get the top N gainers and bottom P losers.

        Args:
            pct_change: Series with percentage changes
            n_top: Number of top gainers to return
            n_bottom: Number of bottom losers to return

        Returns:
            Tuple of (top_gainers, bottom_losers) as Series
        """
        # Sort by percentage change
        sorted_changes = pct_change.sort_values(ascending=False)

        # Get top N gainers
        top_gainers = sorted_changes.head(n_top)

        # Get bottom P losers
        bottom_losers = sorted_changes.tail(n_bottom).sort_values()

        return top_gainers, bottom_losers

    def generate_movers_table(self, start_date: str, end_date: str,
                             n_top: int = 10, n_bottom: int = 10) -> pd.DataFrame:
        """
        Generate a complete movers table for the specified parameters.

        Args:
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            n_top: Number of top gainers to include (default: 10)
            n_bottom: Number of bottom losers to include (default: 10)

        Returns:
            DataFrame with movers data
        """
        print(f"\n{'='*60}")
        print(f"S&P 500 MOVERS ANALYSIS")
        print(f"{'='*60}")
        print(f"Interval: {start_date} to {end_date}")
        print(f"Top gainers: {n_top} | Bottom losers: {n_bottom}")
        print(f"{'='*60}\n")

        # Step 1: Get S&P 500 members as of end date
        tickers = self.get_sp500_members(end_date)

        # Step 2: Fetch price data
        prices = self.fetch_price_data(tickers, start_date, end_date)

        # Step 3: Calculate percentage changes
        pct_change = self.calculate_percentage_changes(prices, start_date, end_date)

        # Step 4: Get top and bottom movers
        top_gainers, bottom_losers = self.get_movers(pct_change, n_top, n_bottom)

        # Step 5: Create combined results table
        results = pd.DataFrame({
            'Top Gainers': [f"{ticker}: {change:+.2f}%"
                          for ticker, change in top_gainers.items()],
            'Bottom Losers': [f"{ticker}: {change:+.2f}%"
                            for ticker, change in bottom_losers.items()]
        })

        # Pad with empty strings if lengths differ
        max_len = max(len(top_gainers), len(bottom_losers))
        for col in results.columns:
            if len(results[col]) < max_len:
                results[col] = list(results[col]) + [''] * (max_len - len(results[col]))

        print(f"\n{'='*60}")
        print(f"RESULTS")
        print(f"{'='*60}\n")

        return results


def main():
    """Main function to demonstrate usage."""
    # Initialize the movers analyzer
    analyzer = SP500Movers()

    # Example: Get movers for 2024
    start_date = '2024-01-01'
    end_date = '2024-12-31'

    # Generate movers table
    results = analyzer.generate_movers_table(
        start_date=start_date,
        end_date=end_date,
        n_top=10,
        n_bottom=10
    )

    print(results.to_string(index=False))
    print()


if __name__ == '__main__':
    main()
