"""
CSV-Based DataCollector
Uses static historical data from Kaggle dataset
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union
import warnings
import logging
from datetime import datetime, timedelta
import os
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')


class DataCollector:
    """
    CSV-based DataCollector that loads historical data from kaggle dataset
    """

    def __init__(self, data_directory: str = None, custom_portfolio: Optional[Dict[str, List[str]]] = None):
        """
        Initialize with data directory and portfolio

        Args:
            data_directory: Directory containing CSV files (defaults to ../data from script location)
            custom_portfolio: Optional custom portfolio structure
        """
        # Default to data directory relative to this file's location
        if data_directory is None:
            script_dir = Path(__file__).parent
            data_directory = script_dir.parent / "data"

        self.data_directory = Path(data_directory)

        self.portfolio = custom_portfolio or {
            'Tech': ['AAPL', 'GOOGL', 'MSFT', 'NVDA'],
            'Finance': ['JPM', 'BAC', 'WFC', 'GS'],
            'Healthcare': ['JNJ', 'PFE', 'UNH', 'ABBV'],
            'Energy': ['XOM', 'CVX', 'COP', 'SLB']
        }

        # Flatten portfolio for easy access
        self.all_symbols = [symbol for sector in self.portfolio.values() for symbol in sector]

        # Cache for loaded data to improve performance
        self._data_cache = {}

        # Create data directory if it doesn't exist
        self.data_directory.mkdir(exist_ok=True)

        logger.info(f"CSV DataCollector initialized")
        logger.info(f"Data directory: {self.data_directory.absolute()}")
        logger.info(f"Portfolio: {len(self.all_symbols)} symbols across {len(self.portfolio)} sectors")

        # Check for existing data files
        self._check_data_availability()

    def _check_data_availability(self):
        """Check which data files are available"""
        available_files = list(self.data_directory.glob("*_data.csv"))
        available_symbols = [f.stem.replace('_data', '').upper() for f in available_files]

        missing_symbols = set(self.all_symbols) - set(available_symbols)

        logger.info(f"Available data files: {len(available_files)}")
        logger.info(f"Available symbols: {available_symbols[:10]}{'...' if len(available_symbols) > 10 else ''}")

        if missing_symbols:
            logger.warning(f"Missing data for: {list(missing_symbols)[:5]}{'...' if len(missing_symbols) > 5 else ''}")
            logger.info("Add the missing CSV files to your data directory")

    def validate_symbols(self, symbols: List[str]) -> List[str]:
        """Validate stock symbols format"""
        valid_symbols = []
        for symbol in symbols:
            if isinstance(symbol, str) and len(symbol.strip()) > 0:
                clean_symbol = symbol.strip().upper()
                if len(clean_symbol) <= 6 and clean_symbol.replace('.', '').isalnum():
                    valid_symbols.append(clean_symbol)
                else:
                    logger.warning(f"Invalid symbol format: {symbol}")
            else:
                logger.warning(f"Invalid symbol type or empty: {symbol}")
        return valid_symbols

    def _load_csv_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Load data for a single symbol from CSV file"""

        # Check cache first
        if symbol in self._data_cache:
            return self._data_cache[symbol].copy()

        csv_file = self.data_directory / f"{symbol}_data.csv"

        if not csv_file.exists():
            logger.warning(f"📁 No data file found for {symbol}: {csv_file}")
            return None

        try:
            # Try different CSV formats that are commonly used
            for date_parser in [None, 'Date', 'date', 'Datetime']:
                try:
                    if date_parser:
                        df = pd.read_csv(csv_file, index_col=date_parser, parse_dates=True)
                    else:
                        df = pd.read_csv(csv_file)

                        # Try to find date column
                        date_columns = [col for col in df.columns if 'date' in col.lower()]
                        if date_columns:
                            df[date_columns[0]] = pd.to_datetime(df[date_columns[0]])
                            df.set_index(date_columns[0], inplace=True)
                        elif 'Date' in df.columns:
                            df['Date'] = pd.to_datetime(df['Date'])
                            df.set_index('Date', inplace=True)

                    break
                except Exception:
                    continue

            # Standardize column names
            column_mapping = {
                'open': 'Open', 'Open': 'Open',
                'high': 'High', 'High': 'High',
                'low': 'Low', 'Low': 'Low',
                'close': 'Close', 'Close': 'Close', 'Adj Close': 'Close',
                'volume': 'Volume', 'Volume': 'Volume',
                'adj_close': 'Close', 'adjusted_close': 'Close'
            }

            # Rename columns to standard format
            df.columns = [column_mapping.get(col, col) for col in df.columns]

            # Ensure required columns present
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in df.columns]

            if missing_columns:
                logger.warning(f"{symbol}: Missing columns {missing_columns}")

                # Try to create missing columns if we have Close
                if 'Close' in df.columns:
                    if 'Open' not in df.columns:
                        df['Open'] = df['Close'].shift(1).fillna(df['Close'])
                    if 'High' not in df.columns:
                        df['High'] = df['Close'] * 1.02  # Approximate
                    if 'Low' not in df.columns:
                        df['Low'] = df['Close'] * 0.98   # Approximate
                    if 'Volume' not in df.columns:
                        df['Volume'] = 1000000  # Default volume

            # Sort by date
            df.sort_index(inplace=True)

            # Remove invalid data
            df = df.dropna(subset=['Close'])

            # Cache the data
            self._data_cache[symbol] = df.copy()

            logger.info(f"{symbol}: Loaded {len(df)} days of data")
            return df

        except Exception as e:
            logger.error(f"Error loading {symbol}: {e}")
            return None

    def get_stock_data(self, symbols: Union[str, List[str]], period: str = '2y',
                      interval: str = '1d', max_retries: int = 3) -> Optional[pd.DataFrame]:
        """
        Load stock data from CSV files

        Args:
            symbols: Stock symbol(s) - can be string or list
            period: Time period to filter data ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', etc.)
            interval: Data interval (only 1d supported for CSV data)
            max_retries: Not used for CSV data
        """

        # Normalize symbols to list
        if isinstance(symbols, str):
            symbols = [symbols]

        # Validate symbols
        valid_symbols = self.validate_symbols(symbols)

        if not valid_symbols:
            logger.error("No valid symbols provided")
            return None

            logger.info(f"Loading data for {len(valid_symbols)} symbols (period: {period})...")

        successful_data = {}
        failed_symbols = []

        for symbol in valid_symbols:
            data = self._load_csv_data(symbol)

            if data is not None and not data.empty:
                # Filter data by period
                filtered_data = self._filter_by_period(data, period)

                if filtered_data is not None and not filtered_data.empty:
                    successful_data[symbol] = filtered_data
                else:
                    logger.warning(f"⚠️ {symbol}: No data for period {period}")
                    failed_symbols.append(symbol)
            else:
                failed_symbols.append(symbol)

        if not successful_data:
            logger.error("No data loaded for any symbols")
            return None

        if failed_symbols:
            logger.warning(f"Failed to load: {failed_symbols}")

        # Format data for consistent structure
        if len(successful_data) == 1:
            # Single symbol - return simple DataFrame
            return list(successful_data.values())[0]
        else:
            # Multiple symbols - create MultiIndex DataFrame
            try:
                combined_data = pd.concat(successful_data, axis=1)
                logger.info(f"Combined data shape: {combined_data.shape}")
                return combined_data
            except Exception as e:
                logger.error(f"Error combining data: {e}")
                return None

    def _filter_by_period(self, data: pd.DataFrame, period: str) -> pd.DataFrame:
        """Filter data by time period"""
        if data.empty:
            return data

        end_date = data.index.max()

        # Calculate start date based on period
        period_days = {
            '1d': 1, '5d': 5, '1mo': 30, '3mo': 90,
            '6mo': 180, '1y': 365, '2y': 730, '5y': 1825, '10y': 3650
        }

        if period == 'max':
            return data
        elif period == 'ytd':
            start_date = pd.Timestamp(end_date.year, 1, 1)
        elif period in period_days:
            days = period_days[period]
            start_date = end_date - pd.Timedelta(days=days)
        else:
            logger.warning(f"Unknown period: {period}, using full data")
            return data

        # Filter data
        filtered_data = data[data.index >= start_date]

        logger.debug(f"Filtered to {len(filtered_data)} days from {start_date.date()} to {end_date.date()}")
        return filtered_data

    # All the same methods as your original DataCollector
    def get_all_portfolio_data(self, period: str = '2y', **kwargs) -> Optional[pd.DataFrame]:
        """Get data for entire predefined portfolio"""
        return self.get_stock_data(self.all_symbols, period=period, **kwargs)

    def get_sector_data(self, sector: str, period: str = '2y', **kwargs) -> Optional[pd.DataFrame]:
        """Get data for specific sector"""
        if sector not in self.portfolio:
            available_sectors = list(self.portfolio.keys())
            logger.error(f"Sector '{sector}' not found. Available: {available_sectors}")
            return None
        return self.get_stock_data(self.portfolio[sector], period=period, **kwargs)

    def get_single_stock_data(self, symbol: str, period: str = '2y', **kwargs) -> Optional[pd.DataFrame]:
        """Get data for a single stock"""
        return self.get_stock_data([symbol], period=period, **kwargs)

    def add_symbol_to_portfolio(self, sector: str, symbol: str) -> bool:
        """Add a new symbol to existing sector"""
        valid_symbols = self.validate_symbols([symbol])
        if not valid_symbols:
            logger.error(f"Invalid symbol: {symbol}")
            return False

        symbol = valid_symbols[0]

        if sector not in self.portfolio:
            logger.error(f"Sector '{sector}' not found")
            return False

        if symbol not in self.portfolio[sector]:
            self.portfolio[sector].append(symbol)
            self.all_symbols = [sym for sec in self.portfolio.values() for sym in sec]
            logger.info(f"Added {symbol} to {sector} sector")
            return True
        else:
            logger.warning(f"Symbol {symbol} already exists in {sector}")
            return False

    def create_custom_portfolio(self, portfolio_dict: Dict[str, List[str]]) -> bool:
        """Create a custom portfolio structure"""
        try:
            validated_portfolio = {}
            for sector, symbols in portfolio_dict.items():
                valid_symbols = self.validate_symbols(symbols)
                if valid_symbols:
                    validated_portfolio[sector] = valid_symbols
                else:
                    logger.warning(f"No valid symbols for sector: {sector}")

            if validated_portfolio:
                self.portfolio = validated_portfolio
                self.all_symbols = [sym for sec in self.portfolio.values() for sym in sec]
                logger.info(f"Created custom portfolio with {len(self.all_symbols)} symbols")
                return True
            else:
                logger.error("No valid symbols in custom portfolio")
                return False

        except Exception as e:
            logger.error(f"Error creating custom portfolio: {e}")
            return False

    def get_available_symbols(self) -> Dict[str, List[str]]:
        """Get current portfolio structure"""
        return self.portfolio.copy()

    def get_data_info(self, data: pd.DataFrame) -> Dict:
        """Get information about the loaded data"""
        if data is None or data.empty:
            return {"error": "No data available"}

        info = {
            "shape": data.shape,
            "date_range": {
                "start": data.index.min().strftime("%Y-%m-%d") if not data.empty else None,
                "end": data.index.max().strftime("%Y-%m-%d") if not data.empty else None
            },
            "symbols": [],
            "missing_data_percentage": 0,
            "data_source": "CSV files"
        }

        # Get symbols
        if hasattr(data.columns, 'levels') and len(data.columns.levels) > 1:
            info["symbols"] = list(data.columns.levels[0])
        else:
            info["symbols"] = ["single_symbol"]

        # Calculate missing data percentage
        total_cells = data.size
        missing_cells = data.isnull().sum().sum()
        info["missing_data_percentage"] = (missing_cells / total_cells * 100) if total_cells > 0 else 0

        return info

    def download_sample_data(self, symbols: Optional[List[str]] = None):
        """
        Instructions for downloading sample data
        This method provides guidance on getting historical data files
        """
        target_symbols = symbols or self.all_symbols[:5]  # First 5 symbols as example

        print("DOWNLOAD HISTORICAL DATA INSTRUCTIONS")
        print("=" * 50)
        print("Option 1: Yahoo Finance Historical Data (Browser)")
        print("1. Go to https://finance.yahoo.com")
        print("2. Search for a stock (e.g., AAPL)")
        print("3. Click 'Historical Data' tab")
        print("4. Set date range (e.g., 5 years)")
        print("5. Click 'Download' to get CSV file")
        print("6. Save as {symbol}.csv in your data/ directory")
        print()
        print("Option 2: Kaggle Datasets")
        print("1. Visit https://www.kaggle.com/datasets")
        print("2. Search for 'stock market data' or 'S&P 500'")
        print("3. Download CSV files")
        print("4. Rename files to match symbol names")
        print()
        print("Option 3: Sample Data Generator")
        print("Run: collector.generate_sample_data()")
        print()
        print(f"Required files for your portfolio:")
        for symbol in target_symbols:
            print(f"{self.data_directory}/{symbol}_data.csv")


def test_csv_collector():
    """Test the CSV-based DataCollector"""
    print("TESTING CSV DATACOLLECTOR")
    print("=" * 50)

    # Create collector
    collector = DataCollector()

    # Check available data files
    data_files = list(collector.data_directory.glob("*_data.csv"))
    print(f"Found {len(data_files)} data files")

    if len(data_files) == 0:
        print("ERROR: No data files found! Check your data directory.")
        return False

    # Test single symbol
    print("\nTesting single symbol...")
    single_data = collector.get_stock_data('AAPL', period='1y')

    if single_data is not None and not single_data.empty:
        print(f"Single symbol: {single_data.shape}")
        print(f"Latest close: ${single_data['Close'].iloc[-1]:.2f}")

        # Test multiple symbols
        print("\nTesting multiple symbols...")
        multi_data = collector.get_stock_data(['AAPL', 'GOOGL'], period='6mo')

        if multi_data is not None and not multi_data.empty:
            print(f"Multiple symbols: {multi_data.shape}")
            return True
        else:
            print("ERROR: Multiple symbols failed")
    else:
        print("ERROR: Single symbol failed")

    return False


if __name__ == "__main__":
    test_csv_collector()