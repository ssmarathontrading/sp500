# S&P 500 Movers Analysis Tool

A Python tool to identify the largest percentage gainers and losers among S&P 500 members over any specified date range.

## Features

- **Historical Accuracy**: Uses S&P 500 membership as of the **end date** to avoid survivorship bias
- **Flexible Analysis**: Analyze any date range from 1996 to present
- **Customizable Output**: Choose how many top gainers and bottom losers to display
- **Automatic Data Fetching**: Downloads historical price data from Yahoo Finance
- **Handles Corporate Actions**: Uses adjusted close prices to account for splits and dividends

## Installation

### Prerequisites

```bash
pip install pandas yfinance
```

If you encounter issues installing `multitasking` (a yfinance dependency), you can install it manually:

```bash
curl -L https://raw.githubusercontent.com/ranaroussi/multitasking/master/multitasking/__init__.py \
  -o $(python3 -c "import site; print(site.USER_SITE)")/multitasking.py
```

## Usage

### Basic Command Line Usage

```python
python3 sp500_movers.py
```

This will run the default example (2024 movers).

### Python API Usage

```python
from sp500_movers import SP500Movers

# Initialize the analyzer
analyzer = SP500Movers()

# Generate movers table
results = analyzer.generate_movers_table(
    start_date='2024-01-01',
    end_date='2024-12-31',
    n_top=10,      # Number of top gainers
    n_bottom=10    # Number of bottom losers
)

print(results)
```

### Interactive Jupyter Notebook

See `sp500_movers_demo.ipynb` for interactive examples and step-by-step usage.

## API Reference

### `SP500Movers` Class

#### `__init__(historical_csv='S&P 500 Historical Components & Changes(11-09-2025).csv')`

Initialize the analyzer with the path to the historical S&P 500 components CSV file.

#### `get_sp500_members(date: str) -> List[str]`

Get S&P 500 members on or before a specific date.

**Parameters:**
- `date`: Date string in 'YYYY-MM-DD' format

**Returns:**
- List of ticker symbols

**Example:**
```python
tickers = analyzer.get_sp500_members('2024-12-31')
```

#### `generate_movers_table(start_date: str, end_date: str, n_top: int = 10, n_bottom: int = 10) -> pd.DataFrame`

Generate a complete movers table.

**Parameters:**
- `start_date`: Start date in 'YYYY-MM-DD' format
- `end_date`: End date in 'YYYY-MM-DD' format
- `n_top`: Number of top gainers (default: 10)
- `n_bottom`: Number of bottom losers (default: 10)

**Returns:**
- DataFrame with two columns: 'Top Gainers' and 'Bottom Losers'

**Example:**
```python
results = analyzer.generate_movers_table(
    start_date='2024-01-01',
    end_date='2024-12-31',
    n_top=15,
    n_bottom=15
)
```

## Examples

### Example 1: Annual Performance (2024)

```python
analyzer = SP500Movers()
results = analyzer.generate_movers_table(
    start_date='2024-01-01',
    end_date='2024-12-31',
    n_top=10,
    n_bottom=10
)
```

### Example 2: Quarterly Performance (Q4 2024)

```python
results = analyzer.generate_movers_table(
    start_date='2024-10-01',
    end_date='2024-12-31',
    n_top=5,
    n_bottom=5
)
```

### Example 3: Multi-Year Analysis

```python
results = analyzer.generate_movers_table(
    start_date='2020-01-01',
    end_date='2024-12-31',
    n_top=20,
    n_bottom=20
)
```

### Example 4: Historical Analysis

```python
# Analyze the dot-com boom
results = analyzer.generate_movers_table(
    start_date='1998-01-01',
    end_date='2000-03-31',
    n_top=15,
    n_bottom=15
)
```

## How It Works

1. **Membership Determination**: The tool reads the historical S&P 500 components CSV file and identifies which stocks were members of the index as of the **end date** of your analysis period

2. **Price Data Fetching**: Historical adjusted close prices are downloaded from Yahoo Finance for all identified stocks

3. **Percentage Change Calculation**: The tool calculates the percentage change from the start date to the end date for each stock

4. **Ranking**: Stocks are sorted by percentage change, and the top N gainers and bottom P losers are selected

5. **Result Formatting**: Results are displayed in a clean table format

## Important Notes

### Survivorship Bias

This tool correctly handles survivorship bias by using S&P 500 membership **as of the end date**. This means:

- If you analyze 2024 performance, it uses the S&P 500 composition from the end of 2024
- Stocks that left the index during the analysis period are included
- Stocks that joined after the start date are included
- This provides a more realistic view of how the index actually performed

### Data Limitations

- **Historical Coverage**: S&P 500 composition data is available from 1996-01-02 onwards
- **Price Data**: Some stocks may be excluded if Yahoo Finance doesn't have sufficient price data
- **Delisted Stocks**: Recently delisted stocks may not have complete price data
- **Corporate Actions**: Adjusted close prices account for splits and dividends

### Performance

- **Network Dependency**: The tool requires internet access to fetch price data
- **API Limits**: Yahoo Finance may rate-limit requests; large date ranges may take longer
- **Processing Time**: Analyzing 500+ stocks typically takes 30-60 seconds

## Troubleshooting

### Missing Price Data

Some stocks may show "YFTzMissingError" or "YFPricesMissingError". This typically happens for:
- Recently delisted stocks
- Stocks with ticker symbol changes
- Stocks with limited trading history

These stocks are automatically excluded from the analysis.

### SSL/TLS Errors

If you encounter SSL errors, try updating your certificates:
```bash
pip install --upgrade certifi
```

## Files

- `sp500_movers.py` - Main Python script with SP500Movers class
- `sp500_movers_demo.ipynb` - Interactive Jupyter notebook with examples
- `README_MOVERS.md` - This documentation file
- `S&P 500 Historical Components & Changes(11-09-2025).csv` - Historical S&P 500 composition data

## License

This tool uses the existing S&P 500 historical data maintained in this repository.

## Acknowledgments

- Historical S&P 500 composition data from "Trading Evolved" by Andreas Clenow (1996-2019) and Wikipedia (2019-present)
- Price data from Yahoo Finance via the yfinance library
