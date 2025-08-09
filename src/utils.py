"""
Utility functions for financial analysis dashboard with
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Union, Optional, List, Dict, Any
import logging
import re

logger = logging.getLogger(__name__)


def format_percentage(value: Union[float, int, None], decimals: int = 2,
                     include_sign: bool = True) -> str:
    """
    Format decimal as percentage string

    Args:
        value: Decimal value to format
        decimals: Number of decimal places
        include_sign: Whether to include + sign for positive values

    Returns:
        Formatted percentage string
    """
    try:
        if value is None or not np.isfinite(value):
            return "N/A"

        if decimals < 0 or decimals > 10:
            decimals = 2

        percentage = value * 100
        sign = "+" if include_sign and percentage > 0 else ""

        return f"{sign}{percentage:.{decimals}f}%"

    except (TypeError, ValueError) as e:
        logger.warning(f"Error formatting percentage {value}: {e}")
        return "N/A"


def format_currency(value: Union[float, int, None], symbol: str = "$",
                   decimals: int = 2, thousands_sep: bool = True) -> str:
    """
    Format number as currency

    Args:
        value: Numeric value to format
        symbol: Currency symbol
        decimals: Number of decimal places
        thousands_sep: Whether to include thousands separator

    Returns:
        Formatted currency string
    """
    try:
        if value is None or not np.isfinite(value):
            return f"{symbol}N/A"

        if decimals < 0 or decimals > 10:
            decimals = 2

        if thousands_sep:
            return f"{symbol}{value:,.{decimals}f}"
        else:
            return f"{symbol}{value:.{decimals}f}"

    except (TypeError, ValueError) as e:
        logger.warning(f"Error formatting currency {value}: {e}")
        return f"{symbol}N/A"


def format_large_number(value: Union[float, int, None], decimals: int = 1) -> str:
    """
    Format large numbers with suffixes (K, M, B, T)

    Args:
        value: Numeric value to format
        decimals: Number of decimal places

    Returns:
        Formatted number string with suffix
    """
    try:
        if value is None or not np.isfinite(value):
            return "N/A"

        abs_value = abs(value)
        sign = "-" if value < 0 else ""

        if abs_value >= 1e12:
            return f"{sign}${abs_value / 1e12:.{decimals}f}T"
        elif abs_value >= 1e9:
            return f"{sign}${abs_value / 1e9:.{decimals}f}B"
        elif abs_value >= 1e6:
            return f"{sign}${abs_value / 1e6:.{decimals}f}M"
        elif abs_value >= 1e3:
            return f"{sign}${abs_value / 1e3:.{decimals}f}K"
        else:
            return f"{sign}${abs_value:.{decimals}f}"

    except (TypeError, ValueError) as e:
        logger.warning(f"Error formatting large number {value}: {e}")
        return "N/A"


def calculate_annualized_return(start_value: float, end_value: float,
                              days: int, trading_days: bool = True) -> float:
    """
    Calculate annualized return from start/end values

    Args:
        start_value: Starting value
        end_value: Ending value
        days: Number of days in period
        trading_days: Whether to use trading days (252) or calendar days (365)

    Returns:
        Annualized return as decimal
    """
    try:
        if not all(np.isfinite([start_value, end_value])) or start_value <= 0 or end_value <= 0:
            logger.warning("Invalid values for annualized return calculation")
            return 0.0

        if days <= 0:
            logger.warning("Invalid days value for annualized return calculation")
            return 0.0

        total_return = (end_value / start_value) - 1
        days_per_year = 252 if trading_days else 365

        if days >= days_per_year:
            annualized_return = (1 + total_return) ** (days_per_year / days) - 1
        else:
            # For periods less than a year, extrapolate with caution
            annualized_return = total_return * (days_per_year / days)

        return annualized_return

    except (TypeError, ValueError, ZeroDivisionError) as e:
        logger.error(f"Error calculating annualized return: {e}")
        return 0.0


def validate_stock_symbol(symbol: str) -> bool:
    """
    stock symbol validation

    Args:
        symbol: Stock symbol to validate

    Returns:
        True if valid symbol format
    """
    try:
        if not isinstance(symbol, str):
            return False

        # Clean the symbol
        symbol = symbol.strip().upper()

        if not symbol:
            return False

        # Basic format validation
        if len(symbol) > 6:  # Most symbols are 1-5 characters, some ETFs can be 6
            return False

        # Allow alphanumeric characters and dots (for some international symbols)
        if not re.match(r'^[A-Z0-9.]+$', symbol):
            return False

        # Common invalid patterns
        invalid_patterns = [
            r'^\d+$',  # All numbers
            r'^\.+$',  # All dots
        ]

        for pattern in invalid_patterns:
            if re.match(pattern, symbol):
                return False

        return True

    except Exception as e:
        logger.error(f"Error validating symbol {symbol}: {e}")
        return False


def get_trading_days_between(start_date: datetime, end_date: datetime,
                           include_weekends: bool = False) -> int:
    """
    Calculate number of trading days between dates

    Args:
        start_date: Start date
        end_date: End date
        include_weekends: Whether to include weekends

    Returns:
        Number of trading days
    """
    try:
        if start_date > end_date:
            start_date, end_date = end_date, start_date

        total_days = (end_date - start_date).days

        if include_weekends:
            return total_days

        # Approximate trading days (excludes weekends, rough holiday adjustment)
        weeks = total_days // 7
        remaining_days = total_days % 7

        # Count weekdays in remaining days
        weekdays_remaining = 0
        current_date = start_date + timedelta(days=weeks * 7)

        for i in range(remaining_days):
            if (current_date + timedelta(days=i)).weekday() < 5:  # Monday = 0, Friday = 4
                weekdays_remaining += 1

        # Approximate market holidays (about 9 per year in US)
        trading_days = weeks * 5 + weekdays_remaining
        holidays_adjustment = int(trading_days * 9 / 252)  # Rough holiday adjustment

        return max(0, trading_days - holidays_adjustment)

    except Exception as e:
        logger.error(f"Error calculating trading days: {e}")
        return 0


def clean_dataframe(df: pd.DataFrame, method: str = 'forward_fill') -> pd.DataFrame:
    """
    dataframe cleaning

    Args:
        df: DataFrame to clean
        method: Cleaning method ('forward_fill', 'interpolate', 'drop', 'zero_fill')

    Returns:
        Cleaned DataFrame
    """
    try:
        if df is None or df.empty:
            return pd.DataFrame()

        # Remove rows where all values are NaN
        df_cleaned = df.dropna(how='all')

        if df_cleaned.empty:
            logger.warning("DataFrame is empty after removing all-NaN rows")
            return df_cleaned

        # Apply cleaning method
        if method == 'forward_fill':
            df_cleaned = df_cleaned.fillna(method='ffill')
            # Fill any remaining NaN at the beginning with backward fill
            df_cleaned = df_cleaned.fillna(method='bfill')

        elif method == 'interpolate':
            # Use interpolation for numeric columns
            numeric_columns = df_cleaned.select_dtypes(include=[np.number]).columns
            df_cleaned[numeric_columns] = df_cleaned[numeric_columns].interpolate(method='linear')

            # Forward fill for non-numeric columns
            non_numeric_columns = df_cleaned.select_dtypes(exclude=[np.number]).columns
            df_cleaned[non_numeric_columns] = df_cleaned[non_numeric_columns].fillna(method='ffill')

        elif method == 'drop':
            df_cleaned = df_cleaned.dropna()

        elif method == 'zero_fill':
            df_cleaned = df_cleaned.fillna(0)

        else:
            logger.warning(f"Unknown cleaning method: {method}. Using forward fill.")
            df_cleaned = df_cleaned.fillna(method='ffill')

        return df_cleaned

    except Exception as e:
        logger.error(f"Error cleaning dataframe: {e}")
        return df


def portfolio_weights_equal(symbols: List[str]) -> Dict[str, float]:
    """
    Generate equal weights for portfolio

    Args:
        symbols: List of stock symbols

    Returns:
        Dictionary of equal weights
    """
    try:
        if not symbols or not isinstance(symbols, list):
            logger.error("Invalid symbols list provided")
            return {}

        # Filter out invalid symbols
        valid_symbols = [s for s in symbols if validate_stock_symbol(str(s))]

        if not valid_symbols:
            logger.error("No valid symbols provided")
            return {}

        weight = 1.0 / len(valid_symbols)
        return {symbol: weight for symbol in valid_symbols}

    except Exception as e:
        logger.error(f"Error creating equal weights: {e}")
        return {}


def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.045,
                         annualize: bool = True) -> float:
    """
    Calculate Sharpe ratio

    Args:
        returns: Series of returns
        risk_free_rate: Risk-free rate (default 4.5%)
        annualize: Whether to annualize the ratio

    Returns:
        Sharpe ratio
    """
    try:
        if returns is None or returns.empty:
            logger.warning("Empty returns series for Sharpe ratio calculation")
            return 0.0

        # Clean returns
        clean_returns = returns.dropna()

        if len(clean_returns) < 2:
            logger.warning("Insufficient data for Sharpe ratio calculation")
            return 0.0

        if annualize:
            mean_return = clean_returns.mean() * 252
            volatility = clean_returns.std() * np.sqrt(252)
        else:
            mean_return = clean_returns.mean()
            volatility = clean_returns.std()

        if volatility <= 0:
            logger.warning("Zero or negative volatility in Sharpe ratio calculation")
            return 0.0

        excess_return = mean_return - risk_free_rate
        sharpe_ratio = excess_return / volatility

        # Sanity check
        if not np.isfinite(sharpe_ratio):
            logger.warning("Non-finite Sharpe ratio calculated")
            return 0.0

        return sharpe_ratio

    except Exception as e:
        logger.error(f"Error calculating Sharpe ratio: {e}")
        return 0.0


def calculate_max_drawdown(price_series: pd.Series) -> float:
    """
    Calculate maximum drawdown

    Args:
        price_series: Series of prices

    Returns:
        Maximum drawdown as negative decimal
    """
    try:
        if price_series is None or price_series.empty:
            logger.warning("Empty price series for drawdown calculation")
            return 0.0

        # Clean data
        clean_prices = price_series.dropna()

        if len(clean_prices) < 2:
            logger.warning("Insufficient data for drawdown calculation")
            return 0.0

        # Calculate rolling maximum
        rolling_max = clean_prices.expanding().max()

        # Calculate drawdown
        drawdown = (clean_prices / rolling_max) - 1

        # Get maximum drawdown (most negative value)
        max_drawdown = drawdown.min()

        # Ensure it's negative or zero
        if max_drawdown > 0:
            max_drawdown = 0.0

        return max_drawdown

    except Exception as e:
        logger.error(f"Error calculating max drawdown: {e}")
        return 0.0


def calculate_volatility(returns: pd.Series, annualize: bool = True) -> float:
    """
    Calculate volatility

    Args:
        returns: Series of returns
        annualize: Whether to annualize the volatility

    Returns:
        Volatility as decimal
    """
    try:
        if returns is None or returns.empty:
            return 0.0

        clean_returns = returns.dropna()

        if len(clean_returns) < 2:
            return 0.0

        volatility = clean_returns.std()

        if annualize:
            volatility *= np.sqrt(252)

        return volatility if np.isfinite(volatility) else 0.0

    except Exception as e:
        logger.error(f"Error calculating volatility: {e}")
        return 0.0


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safe division with default value for zero/invalid denominators

    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value for invalid division

    Returns:
        Division result or default value
    """
    try:
        if not np.isfinite(numerator) or not np.isfinite(denominator):
            return default

        if abs(denominator) < 1e-10:  # Avoid division by very small numbers
            return default

        result = numerator / denominator
        return result if np.isfinite(result) else default

    except (ZeroDivisionError, TypeError):
        return default
def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safe division with default value for zero/invalid denominators

    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value for invalid division

    Returns:
        Division result or default value
    """
    try:
        if not np.isfinite(numerator) or not np.isfinite(denominator):
            return default

        if abs(denominator) < 1e-10:  # Avoid division by very small numbers
            return default

        result = numerator / denominator
        return result if np.isfinite(result) else default

    except (ZeroDivisionError, TypeError):
        return default


def validate_date_range(start_date: datetime, end_date: datetime,
                       max_years: int = 10) -> bool:
    """
    Validate date range for data requests

    Args:
        start_date: Start date
        end_date: End date
        max_years: Maximum allowed years in range

    Returns:
        True if valid date range
    """
    try:
        if not isinstance(start_date, datetime) or not isinstance(end_date, datetime):
            return False

        if start_date >= end_date:
            return False

        if end_date > datetime.now():
            return False

        years_diff = (end_date - start_date).days / 365.25
        if years_diff > max_years:
            return False

        return True

    except Exception as e:
        logger.error(f"Error validating date range: {e}")
        return False


def create_date_range(period: str) -> tuple[datetime, datetime]:
    """
    Create date range from period string

    Args:
        period: Period string ('1d', '1mo', '3mo', '6mo', '1y', '2y', etc.)

    Returns:
        Tuple of (start_date, end_date)
    """
    try:
        end_date = datetime.now()

        period_map = {
            '1d': timedelta(days=1),
            '5d': timedelta(days=5),
            '1mo': timedelta(days=30),
            '3mo': timedelta(days=90),
            '6mo': timedelta(days=180),
            '1y': timedelta(days=365),
            '2y': timedelta(days=730),
            '5y': timedelta(days=1825),
            '10y': timedelta(days=3650),
            'ytd': timedelta(days=(datetime.now() - datetime(datetime.now().year, 1, 1)).days)
        }

        if period in period_map:
            start_date = end_date - period_map[period]
        else:
            logger.warning(f"Unknown period: {period}. Using 1 year default.")
            start_date = end_date - timedelta(days=365)

        return start_date, end_date

    except Exception as e:
        logger.error(f"Error creating date range for period {period}: {e}")
        # Default to 1 year
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365)
        return start_date, end_date


class ColorScheme:
    """color scheme for visualizations"""

    # Primary colors
    PRIMARY = "#1f77b4"
    SECONDARY = "#ff7f0e"
    SUCCESS = "#2ca02c"
    DANGER = "#d62728"
    WARNING = "#ff9800"
    INFO = "#17a2b8"

    # Extended color palette
    COLORS = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
    ]

    # Sector-specific colors
    SECTOR_COLORS = {
        'Tech': "#1f77b4",
        'Technology': "#1f77b4",
        'Finance': "#ff7f0e",
        'Financial': "#ff7f0e",
        'Healthcare': "#2ca02c",
        'Health Care': "#2ca02c",
        'Energy': "#d62728",
        'Market ETFs': "#9467bd",
        'ETFs': "#9467bd",
        'Consumer': "#8c564b",
        'Industrial': "#e377c2",
        'Materials': "#7f7f7f",
        'Utilities': "#bcbd22",
        'Real Estate': "#17becf"
    }

    # Risk level colors
    RISK_COLORS = {
        'low': "#2ca02c",
        'medium': "#ff9800",
        'high': "#d62728"
    }

    # Performance colors
    PERFORMANCE_COLORS = {
        'positive': "#2ca02c",
        'negative': "#d62728",
        'neutral': "#7f7f7f"
    }

    @classmethod
    def get_color(cls, index: int) -> str:
        """Get color by index with cycling"""
        return cls.COLORS[index % len(cls.COLORS)]

    @classmethod
    def get_sector_color(cls, sector: str) -> str:
        """Get color for sector with fallback"""
        return cls.SECTOR_COLORS.get(sector, cls.PRIMARY)

    @classmethod
    def get_performance_color(cls, value: float) -> str:
        """Get color based on performance value"""
        if value > 0:
            return cls.PERFORMANCE_COLORS['positive']
        elif value < 0:
            return cls.PERFORMANCE_COLORS['negative']
        else:
            return cls.PERFORMANCE_COLORS['neutral']


class DataValidator:
    """data validation utilities"""

    @staticmethod
    def validate_dataframe(df: pd.DataFrame, required_columns: List[str] = None,
                         min_rows: int = 1) -> Dict[str, Any]:
        """
        DataFrame validation

        Args:
            df: DataFrame to validate
            required_columns: List of required column names
            min_rows: Minimum number of rows required

        Returns:
            Dictionary with validation results
        """
        validation_result = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'info': {}
        }

        try:
            # Basic checks
            if df is None:
                validation_result['is_valid'] = False
                validation_result['errors'].append("DataFrame is None")
                return validation_result

            if df.empty:
                validation_result['is_valid'] = False
                validation_result['errors'].append("DataFrame is empty")
                return validation_result

            # Row count check
            if len(df) < min_rows:
                validation_result['is_valid'] = False
                validation_result['errors'].append(f"Insufficient rows: {len(df)} < {min_rows}")

            # Column checks
            if required_columns:
                missing_columns = [col for col in required_columns if col not in df.columns]
                if missing_columns:
                    validation_result['is_valid'] = False
                    validation_result['errors'].append(f"Missing required columns: {missing_columns}")

            # Data quality checks
            total_cells = df.size
            null_cells = df.isnull().sum().sum()
            null_percentage = (null_cells / total_cells) * 100 if total_cells > 0 else 0

            validation_result['info']['shape'] = df.shape
            validation_result['info']['null_percentage'] = null_percentage
            validation_result['info']['dtypes'] = df.dtypes.to_dict()

            if null_percentage > 50:
                validation_result['warnings'].append(f"High null percentage: {null_percentage:.1f}%")

            # Check for duplicate index values
            if df.index.duplicated().any():
                validation_result['warnings'].append("Duplicate index values found")

            # Check for infinite values in numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if np.isinf(df[col]).any():
                    validation_result['warnings'].append(f"Infinite values found in column: {col}")

        except Exception as e:
            validation_result['is_valid'] = False
            validation_result['errors'].append(f"Validation error: {str(e)}")

        return validation_result

    @staticmethod
    def validate_returns_series(returns: pd.Series) -> Dict[str, Any]:
        """
        Validate returns series for financial calculations

        Args:
            returns: Series of returns

        Returns:
            Dictionary with validation results
        """
        validation_result = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'stats': {}
        }

        try:
            if returns is None or returns.empty:
                validation_result['is_valid'] = False
                validation_result['errors'].append("Returns series is None or empty")
                return validation_result

            clean_returns = returns.dropna()

            if len(clean_returns) < 10:
                validation_result['warnings'].append(f"Few observations: {len(clean_returns)}")

            # Check for extreme values
            if abs(clean_returns).max() > 1.0:  # 100% daily return is extreme
                validation_result['warnings'].append("Extreme return values detected (>100%)")

            # Basic statistics
            validation_result['stats'] = {
                'count': len(clean_returns),
                'mean': clean_returns.mean(),
                'std': clean_returns.std(),
                'min': clean_returns.min(),
                'max': clean_returns.max(),
                'skew': clean_returns.skew(),
                'kurtosis': clean_returns.kurtosis()
            }

        except Exception as e:
            validation_result['is_valid'] = False
            validation_result['errors'].append(f"Returns validation error: {str(e)}")

        return validation_result


# Enhanced constants with validation
class FinancialConstants:
    """Financial constants and market parameters"""

    # Risk-free rates by region (as of 2025)
    RISK_FREE_RATES = {
        'US': 0.045,     # 10-year Treasury
        'EU': 0.025,     # German 10-year Bund
        'UK': 0.035,     # UK 10-year Gilt
        'JP': 0.005,     # Japanese 10-year Bond
    }

    # Trading calendar constants
    TRADING_DAYS_PER_YEAR = 252
    TRADING_DAYS_PER_MONTH = 21
    TRADING_DAYS_PER_WEEK = 5
    WEEKS_PER_YEAR = 52
    MONTHS_PER_YEAR = 12

    # Market hours (US Eastern Time)
    MARKET_OPEN = 930   # 9:30 AM
    MARKET_CLOSE = 1600  # 4:00 PM

    # Volatility thresholds
    VOLATILITY_THRESHOLDS = {
        'low': 0.15,      # 15% annual volatility
        'medium': 0.25,   # 25% annual volatility
        'high': 0.40      # 40% annual volatility
    }

    # Sharpe ratio benchmarks
    SHARPE_BENCHMARKS = {
        'poor': 0.5,
        'acceptable': 1.0,
        'good': 1.5,
        'excellent': 2.0
    }

    @classmethod
    def get_risk_free_rate(cls, region: str = 'US') -> float:
        """Get risk-free rate for region"""
        return cls.RISK_FREE_RATES.get(region.upper(), cls.RISK_FREE_RATES['US'])

    @classmethod
    def classify_volatility(cls, volatility: float) -> str:
        """Classify volatility level"""
        if volatility < cls.VOLATILITY_THRESHOLDS['low']:
            return 'Low'
        elif volatility < cls.VOLATILITY_THRESHOLDS['medium']:
            return 'Medium'
        elif volatility < cls.VOLATILITY_THRESHOLDS['high']:
            return 'High'
        else:
            return 'Very High'

    @classmethod
    def classify_sharpe_ratio(cls, sharpe: float) -> str:
        """Classify Sharpe ratio performance"""
        if sharpe < cls.SHARPE_BENCHMARKS['poor']:
            return 'Poor'
        elif sharpe < cls.SHARPE_BENCHMARKS['acceptable']:
            return 'Below Average'
        elif sharpe < cls.SHARPE_BENCHMARKS['good']:
            return 'Good'
        elif sharpe < cls.SHARPE_BENCHMARKS['excellent']:
            return 'Very Good'
        else:
            return 'Excellent'


def log_performance(func):
    """Decorator to log function performance"""
    import time
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            logger.info(f"{func.__name__} completed in {end_time - start_time:.2f} seconds")
            return result
        except Exception as e:
            end_time = time.time()
            logger.error(f"{func.__name__} failed after {end_time - start_time:.2f} seconds: {e}")
            raise

    return wrapper