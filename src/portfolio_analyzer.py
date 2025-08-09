"""
Portfolio analysis module for calculating risk-return metrics.
Handles portfolio optimization, correlation analysis, and performance metrics with robust error handling.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple, Union
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class PortfolioAnalyzer:
    """Calculate portfolio performance and risk metrics with error handling"""

    def __init__(self, data: pd.DataFrame):
        """
        Initialize with stock data

        Args:
            data: Multi-symbol stock data from DataCollector
        """
        if data is None or data.empty:
            raise ValueError("Data cannot be None or empty")

        self.data = data
        self.risk_free_rate = 0.045  # Current 10-year Treasury rate
        logger.info(f"Initialized PortfolioAnalyzer with data shape: {data.shape}")

    def _extract_closing_prices(self, symbols: List[str]) -> pd.DataFrame:
        """
        Extract closing prices for given symbols with error handling

        Args:
            symbols: List of stock symbols

        Returns:
            DataFrame with closing prices
        """
        portfolio_data = pd.DataFrame()
        valid_symbols = []

        try:
            # Check data structure
            if hasattr(self.data.columns, 'levels') and len(self.data.columns.levels) > 1:
                # Multi-stock data with MultiIndex columns
                available_symbols = self.data.columns.levels[0]
                for symbol in symbols:
                    if symbol in available_symbols:
                        try:
                            close_data = self.data[symbol]['Close']
                            if not close_data.empty and not close_data.isnull().all():
                                portfolio_data[symbol] = close_data
                                valid_symbols.append(symbol)
                        except KeyError:
                            logger.warning(f"Close price not found for symbol: {symbol}")
                        except Exception as e:
                            logger.warning(f"Error extracting data for {symbol}: {e}")
            else:
                # Single stock data or flat structure
                if len(symbols) == 1 and 'Close' in self.data.columns:
                    symbol = symbols[0]
                    close_data = self.data['Close']
                    if not close_data.empty and not close_data.isnull().all():
                        portfolio_data[symbol] = close_data
                        valid_symbols.append(symbol)
                elif 'Close' in self.data.columns:
                    # Assume data is for the first symbol if structure is unclear
                    symbol = symbols[0]
                    portfolio_data[symbol] = self.data['Close']
                    valid_symbols.append(symbol)

        except Exception as e:
            logger.error(f"Error extracting closing prices: {e}")

        if portfolio_data.empty:
            logger.warning(f"No valid closing price data found for symbols: {symbols}")
        else:
            # Remove columns with all NaN values
            portfolio_data = portfolio_data.dropna(axis=1, how='all')
            valid_symbols = [sym for sym in valid_symbols if sym in portfolio_data.columns]

        return portfolio_data, valid_symbols

    def _validate_weights(self, symbols: List[str], weights: Optional[Dict[str, float]]) -> Dict[str, float]:
        """
        Validate and normalize portfolio weights

        Args:
            symbols: List of valid symbols
            weights: Dictionary of weights

        Returns:
            Dictionary of normalized weights
        """
        if not symbols:
            return {}

        if weights is None:
            # Equal weights
            weight_value = 1.0 / len(symbols)
            return {symbol: weight_value for symbol in symbols}

        # Filter weights to only include valid symbols
        valid_weights = {symbol: weights.get(symbol, 0.0) for symbol in symbols}

        # Check for negative weights
        for symbol, weight in valid_weights.items():
            if weight < 0:
                logger.warning(f"Negative weight for {symbol}: {weight}. Setting to 0.")
                valid_weights[symbol] = 0.0

        # Normalize weights to sum to 1
        total_weight = sum(valid_weights.values())
        if total_weight <= 0:
            logger.warning("Total weights is zero or negative. Using equal weights.")
            weight_value = 1.0 / len(symbols)
            return {symbol: weight_value for symbol in symbols}

        # Normalize
        normalized_weights = {symbol: weight / total_weight for symbol, weight in valid_weights.items()}

        logger.info(f"Normalized weights: {normalized_weights}")
        return normalized_weights

    def calculate_portfolio_returns(self, symbols: List[str],
                                    weights: Optional[Dict[str, float]] = None) -> Tuple[pd.Series, Dict]:
        """
        Calculate portfolio returns and key metrics

        Args:
            symbols: List of stock symbols
            weights: Dictionary of weights (defaults to equal weights)

        Returns:
            Tuple of (portfolio_returns_series, metrics_dict)
        """
        try:
            # Extract closing prices
            portfolio_data, valid_symbols = self._extract_closing_prices(symbols)

            if portfolio_data.empty or not valid_symbols:
                logger.warning(f"No valid data found for symbols: {symbols}")
                return self._get_empty_metrics()

            # Validate and normalize weights
            valid_weights = self._validate_weights(valid_symbols, weights)

            if not valid_weights:
                logger.error("No valid weights available")
                return self._get_empty_metrics()

            # Calculate daily returns
            returns = portfolio_data.pct_change().dropna()

            if returns.empty:
                logger.warning("No return data available after calculations")
                return self._get_empty_metrics()

            # Calculate weighted portfolio returns
            portfolio_returns = pd.Series(0.0, index=returns.index, name='Portfolio_Returns')

            for symbol in valid_symbols:
                if symbol in returns.columns and symbol in valid_weights:
                    portfolio_returns += returns[symbol] * valid_weights[symbol]

            # Validate portfolio returns
            if portfolio_returns.empty or len(portfolio_returns) == 0:
                logger.warning("Portfolio returns calculation resulted in empty series")
                return self._get_empty_metrics()

            # Remove any NaN values
            portfolio_returns = portfolio_returns.dropna()

            if portfolio_returns.empty:
                logger.warning("Portfolio returns empty after removing NaN values")
                return self._get_empty_metrics()

            # Calculate metrics
            metrics = self._calculate_performance_metrics(portfolio_returns)

            return portfolio_returns, metrics

        except Exception as e:
            logger.error(f"Error calculating portfolio returns: {e}")
            return self._get_empty_metrics()

    def _calculate_performance_metrics(self, portfolio_returns: pd.Series) -> Dict:
        """
        Calculate performance metrics from portfolio returns

        Args:
            portfolio_returns: Series of portfolio returns

        Returns:
            Dictionary of performance metrics
        """
        try:
            if portfolio_returns.empty or len(portfolio_returns) == 0:
                return self._get_empty_metrics()[1]

            # Basic metrics
            total_return = (1 + portfolio_returns).prod() - 1
            days_in_period = len(portfolio_returns)

            # Annualized return
            if days_in_period > 0:
                annualized_return = (1 + total_return) ** (252 / days_in_period) - 1
            else:
                annualized_return = 0.0

            # Volatility
            annualized_volatility = portfolio_returns.std() * np.sqrt(252)

            # Sharpe ratio
            excess_return = annualized_return - self.risk_free_rate
            sharpe_ratio = excess_return / annualized_volatility if annualized_volatility > 0 else 0.0

            # Calculate portfolio value for drawdown calculation
            portfolio_value = (1 + portfolio_returns).cumprod() * 100

            # Maximum drawdown
            rolling_max = portfolio_value.expanding().max()
            drawdown = (portfolio_value / rolling_max) - 1
            max_drawdown = drawdown.min()

            # Additional metrics
            best_day = portfolio_returns.max()
            worst_day = portfolio_returns.min()
            positive_days_ratio = (portfolio_returns > 0).sum() / len(portfolio_returns)

            # Downside deviation
            negative_returns = portfolio_returns[portfolio_returns < 0]
            downside_deviation = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0.0

            # Sortino ratio
            sortino_ratio = excess_return / downside_deviation if downside_deviation > 0 else 0.0

            # Calmar ratio
            calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown < 0 else 0.0

            metrics = {
                'Total Return': total_return,
                'Annualized Return': annualized_return,
                'Annualized Volatility': annualized_volatility,
                'Sharpe Ratio': sharpe_ratio,
                'Sortino Ratio': sortino_ratio,
                'Calmar Ratio': calmar_ratio,
                'Max Drawdown': max_drawdown,
                'Downside Deviation': downside_deviation,
                'Best Day': best_day,
                'Worst Day': worst_day,
                'Positive Days': positive_days_ratio,
                'Total Days': days_in_period
            }

            # Validate all metrics are finite
            for key, value in metrics.items():
                if not np.isfinite(value):
                    logger.warning(f"Invalid metric value for {key}: {value}")
                    metrics[key] = 0.0

            return metrics

        except Exception as e:
            logger.error(f"Error calculating performance metrics: {e}")
            return self._get_empty_metrics()[1]

    def _get_empty_metrics(self) -> Tuple[pd.Series, Dict]:
        """Return empty metrics when calculation fails"""
        empty_series = pd.Series(dtype=float, name='Portfolio_Returns')
        empty_metrics = {
            'Total Return': 0.0,
            'Annualized Return': 0.0,
            'Annualized Volatility': 0.0,
            'Sharpe Ratio': 0.0,
            'Sortino Ratio': 0.0,
            'Calmar Ratio': 0.0,
            'Max Drawdown': 0.0,
            'Downside Deviation': 0.0,
            'Best Day': 0.0,
            'Worst Day': 0.0,
            'Positive Days': 0.0,
            'Total Days': 0
        }
        return empty_series, empty_metrics

    def calculate_correlation_matrix(self, symbols: List[str]) -> pd.DataFrame:
        """
        Calculate correlation matrix for given symbols

        Args:
            symbols: List of stock symbols

        Returns:
            Correlation matrix DataFrame
        """
        try:
            # Extract closing prices
            closes, valid_symbols = self._extract_closing_prices(symbols)

            if closes.empty or not valid_symbols:
                logger.warning(f"No data found for correlation calculation with symbols: {symbols}")
                return pd.DataFrame()

            # Calculate returns
            returns = closes.pct_change().dropna()

            if returns.empty:
                logger.warning("No return data available for correlation calculation")
                return pd.DataFrame()

            # Remove columns with insufficient data
            min_observations = max(10, len(returns) // 4)  # At least 10 observations or 25% of data
            valid_columns = []

            for col in returns.columns:
                if returns[col].count() >= min_observations:
                    valid_columns.append(col)
                else:
                    logger.warning(f"Insufficient data for {col}: {returns[col].count()} observations")

            if not valid_columns:
                logger.warning("No columns with sufficient data for correlation")
                return pd.DataFrame()

            returns = returns[valid_columns]

            # Calculate correlation matrix
            correlation_matrix = returns.corr()

            # Replace any NaN values with 0
            correlation_matrix = correlation_matrix.fillna(0)

            return correlation_matrix

        except Exception as e:
            logger.error(f"Error calculating correlation matrix: {e}")
            return pd.DataFrame()

    def compare_sectors(self, portfolio_dict: Dict[str, List[str]]) -> pd.DataFrame:
        """
        Compare performance across different sectors

        Args:
            portfolio_dict: Dictionary with sector names as keys, symbol lists as values

        Returns:
            DataFrame with sector performance comparison
        """
        sector_metrics = []

        for sector, symbols in portfolio_dict.items():
            try:
                if not symbols:
                    logger.warning(f"Empty symbol list for sector: {sector}")
                    continue

                returns, metrics = self.calculate_portfolio_returns(symbols)

                sector_data = {
                    'Sector': sector,
                    'Total Return': metrics.get('Total Return', 0.0),
                    'Annualized Return': metrics.get('Annualized Return', 0.0),
                    'Volatility': metrics.get('Annualized Volatility', 0.0),
                    'Sharpe Ratio': metrics.get('Sharpe Ratio', 0.0),
                    'Sortino Ratio': metrics.get('Sortino Ratio', 0.0),
                    'Max Drawdown': metrics.get('Max Drawdown', 0.0),
                    'Symbol Count': len(symbols),
                    'Valid Data': not returns.empty
                }
                sector_metrics.append(sector_data)

            except Exception as e:
                logger.error(f"Error calculating metrics for sector {sector}: {e}")
                # Add default values for failed sector
                sector_data = {
                    'Sector': sector,
                    'Total Return': 0.0,
                    'Annualized Return': 0.0,
                    'Volatility': 0.0,
                    'Sharpe Ratio': 0.0,
                    'Sortino Ratio': 0.0,
                    'Max Drawdown': 0.0,
                    'Symbol Count': len(symbols),
                    'Valid Data': False
                }
                sector_metrics.append(sector_data)

        return pd.DataFrame(sector_metrics)

    def calculate_individual_stock_metrics(self, symbols: List[str]) -> pd.DataFrame:
        """
        Calculate metrics for individual stocks

        Args:
            symbols: List of stock symbols

        Returns:
            DataFrame with individual stock performance
        """
        stock_metrics = []

        for symbol in symbols:
            try:
                # Extract single stock data
                stock_data = None

                if hasattr(self.data.columns, 'levels') and len(self.data.columns.levels) > 1:
                    if symbol in self.data.columns.levels[0]:
                        try:
                            stock_data = self.data[symbol]['Close']
                        except KeyError:
                            logger.warning(f"Close price not found for {symbol}")
                            continue
                else:
                    # Single stock data
                    if len(symbols) == 1 and 'Close' in self.data.columns:
                        stock_data = self.data['Close']
                    else:
                        continue

                if stock_data is None or stock_data.empty or len(stock_data) < 2:
                    logger.warning(f"Insufficient data for {symbol}")
                    continue

                # Remove NaN values
                stock_data = stock_data.dropna()

                if len(stock_data) < 2:
                    continue

                # Calculate returns
                returns = stock_data.pct_change().dropna()

                if returns.empty:
                    continue

                # Calculate metrics
                total_return = (stock_data.iloc[-1] / stock_data.iloc[0]) - 1
                days_in_period = len(returns)

                if days_in_period > 0:
                    annualized_return = (1 + total_return) ** (252 / days_in_period) - 1
                else:
                    annualized_return = 0.0

                volatility = returns.std() * np.sqrt(252)

                # Sharpe ratio
                excess_return = annualized_return - self.risk_free_rate
                sharpe = excess_return / volatility if volatility > 0 else 0.0

                # Max drawdown
                rolling_max = stock_data.expanding().max()
                drawdown = (stock_data / rolling_max) - 1
                max_dd = drawdown.min()

                # Current metrics
                current_price = stock_data.iloc[-1]
                price_change_1d = returns.iloc[-1] if len(returns) > 0 else 0.0

                # Additional metrics
                positive_days_ratio = (returns > 0).sum() / len(returns) if len(returns) > 0 else 0.0
                negative_returns = returns[returns < 0]
                downside_deviation = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0.0
                sortino_ratio = excess_return / downside_deviation if downside_deviation > 0 else 0.0

                stock_metrics.append({
                    'Symbol': symbol,
                    'Total Return': total_return,
                    'Annualized Return': annualized_return,
                    'Volatility': volatility,
                    'Sharpe Ratio': sharpe,
                    'Sortino Ratio': sortino_ratio,
                    'Max Drawdown': max_dd,
                    'Current Price': current_price,
                    'Price Change (1D)': price_change_1d,
                    'Positive Days': positive_days_ratio,
                    'Downside Deviation': downside_deviation,
                    'Data Points': len(returns)
                })

            except Exception as e:
                logger.error(f"Error calculating metrics for {symbol}: {e}")
                continue

        return pd.DataFrame(stock_metrics)

    def calculate_risk_metrics(self, symbols: List[str], confidence_level: float = 0.05) -> Dict:
        """
        Calculate advanced risk metrics

        Args:
            symbols: List of stock symbols
            confidence_level: VaR confidence level (default 5%)

        Returns:
            Dictionary of risk metrics
        """
        try:
            # Validate confidence level
            if not 0 < confidence_level < 1:
                logger.warning(f"Invalid confidence level: {confidence_level}. Using default 0.05")
                confidence_level = 0.05

            # Get portfolio returns
            portfolio_returns, portfolio_metrics = self.calculate_portfolio_returns(symbols)

            if portfolio_returns.empty:
                logger.warning("No portfolio returns available for risk calculation")
                return self._get_empty_risk_metrics()

            # Remove any remaining NaN values
            clean_returns = portfolio_returns.dropna()

            if len(clean_returns) < 30:  # Need sufficient data for risk metrics
                logger.warning(f"Insufficient data for reliable risk metrics: {len(clean_returns)} observations")
                return self._get_empty_risk_metrics()

            # Value at Risk (VaR)
            var_percentile = confidence_level * 100
            var_value = np.percentile(clean_returns, var_percentile)

            # Expected Shortfall (Conditional VaR)
            tail_returns = clean_returns[clean_returns <= var_value]
            expected_shortfall = tail_returns.mean() if len(tail_returns) > 0 else 0.0

            # Skewness and Kurtosis
            skewness = clean_returns.skew()
            kurtosis = clean_returns.kurtosis()

            # Downside deviation (volatility of negative returns only)
            downside_returns = clean_returns[clean_returns < 0]
            downside_deviation = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0.0

            # Calmar Ratio
            annual_return = clean_returns.mean() * 252
            max_drawdown = abs(portfolio_metrics.get('Max Drawdown', 0.0))
            calmar_ratio = annual_return / max_drawdown if max_drawdown > 0 else 0.0

            # Ulcer Index (alternative drawdown measure)
            portfolio_value = (1 + clean_returns).cumprod() * 100
            rolling_max = portfolio_value.expanding().max()
            drawdown_series = (portfolio_value / rolling_max) - 1
            ulcer_index = np.sqrt((drawdown_series ** 2).mean())

            risk_metrics = {
                'VaR (95%)': var_value,
                'Expected Shortfall (95%)': expected_shortfall,
                'Skewness': skewness,
                'Kurtosis': kurtosis,
                'Downside Deviation': downside_deviation,
                'Calmar Ratio': calmar_ratio,
                'Ulcer Index': ulcer_index,
                'Observations': len(clean_returns)
            }

            # Validate all metrics are finite
            for key, value in risk_metrics.items():
                if key != 'Observations' and not np.isfinite(value):
                    logger.warning(f"Invalid risk metric value for {key}: {value}")
                    risk_metrics[key] = 0.0

            return risk_metrics

        except Exception as e:
            logger.error(f"Error calculating risk metrics: {e}")
            return self._get_empty_risk_metrics()

    def _get_empty_risk_metrics(self) -> Dict:
        """Return empty risk metrics when calculation fails"""
        return {
            'VaR (95%)': 0.0,
            'Expected Shortfall (95%)': 0.0,
            'Skewness': 0.0,
            'Kurtosis': 0.0,
            'Downside Deviation': 0.0,
            'Calmar Ratio': 0.0,
            'Ulcer Index': 0.0,
            'Observations': 0
        }

    def calculate_rolling_metrics(self, symbols: List[str], window: int = 252) -> pd.DataFrame:
        """
        Calculate rolling performance metrics

        Args:
            symbols: List of stock symbols
            window: Rolling window size in days

        Returns:
            DataFrame with rolling metrics
        """
        try:
            portfolio_returns, _ = self.calculate_portfolio_returns(symbols)

            if portfolio_returns.empty or len(portfolio_returns) < window:
                logger.warning("Insufficient data for rolling metrics calculation")
                return pd.DataFrame()

            # Calculate rolling metrics
            rolling_return = portfolio_returns.rolling(window=window).apply(
                lambda x: (1 + x).prod() - 1, raw=False
            )

            rolling_volatility = portfolio_returns.rolling(window=window).std() * np.sqrt(252)

            rolling_sharpe = portfolio_returns.rolling(window=window).apply(
                lambda x: (x.mean() * 252 - self.risk_free_rate) / (x.std() * np.sqrt(252)) if x.std() > 0 else 0,
                raw=False
            )

            # Calculate rolling max drawdown
            portfolio_value = (1 + portfolio_returns).cumprod() * 100
            rolling_max_dd = portfolio_value.rolling(window=window).apply(
                lambda x: ((x / x.expanding().max()) - 1).min(),
                raw=False
            )

            rolling_metrics = pd.DataFrame({
                'Rolling_Return': rolling_return,
                'Rolling_Volatility': rolling_volatility,
                'Rolling_Sharpe': rolling_sharpe,
                'Rolling_Max_Drawdown': rolling_max_dd
            })

            return rolling_metrics.dropna()

        except Exception as e:
            logger.error(f"Error calculating rolling metrics: {e}")
            return pd.DataFrame()

    def efficient_frontier_analysis(self, symbols: List[str], num_portfolios: int = 100) -> pd.DataFrame:
        """
        Generate efficient frontier data points

        Args:
            symbols: List of stock symbols
            num_portfolios: Number of portfolio combinations to generate

        Returns:
            DataFrame with efficient frontier data
        """
        try:
            # Extract returns data
            closes, valid_symbols = self._extract_closing_prices(symbols)

            if closes.empty or len(valid_symbols) < 2:
                logger.warning("Need at least 2 valid symbols for efficient frontier")
                return pd.DataFrame()

            returns = closes.pct_change().dropna()

            if returns.empty:
                return pd.DataFrame()

            # Calculate expected returns and covariance matrix
            mean_returns = returns.mean() * 252
            cov_matrix = returns.cov() * 252

            results = []

            # Generate random portfolio weights
            np.random.seed(42)  # For reproducible results

            for _ in range(num_portfolios):
                # Generate random weights
                weights = np.random.random(len(valid_symbols))
                weights /= weights.sum()  # Normalize to sum to 1

                # Calculate portfolio metrics
                portfolio_return = np.sum(weights * mean_returns)
                portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
                sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_volatility

                results.append({
                    'Return': portfolio_return,
                    'Volatility': portfolio_volatility,
                    'Sharpe_Ratio': sharpe_ratio,
                    'Weights': dict(zip(valid_symbols, weights))
                })

            return pd.DataFrame(results)

        except Exception as e:
            logger.error(f"Error calculating efficient frontier: {e}")
            return pd.DataFrame()

    def get_portfolio_summary(self, symbols: List[str]) -> Dict:
        """
        Get comprehensive portfolio summary

        Args:
            symbols: List of stock symbols

        Returns:
            Dictionary with portfolio summary
        """
        try:
            # Basic metrics
            portfolio_returns, portfolio_metrics = self.calculate_portfolio_returns(symbols)

            # Risk metrics
            risk_metrics = self.calculate_risk_metrics(symbols)

            # Individual stock metrics
            individual_metrics = self.calculate_individual_stock_metrics(symbols)

            # Data quality info
            data_info = {
                'total_symbols_requested': len(symbols),
                'symbols_with_data': len(individual_metrics) if not individual_metrics.empty else 0,
                'data_period_days': len(portfolio_returns) if not portfolio_returns.empty else 0
            }

            summary = {
                'portfolio_metrics': portfolio_metrics,
                'risk_metrics': risk_metrics,
                'data_info': data_info,
                'top_performers': individual_metrics.nlargest(3, 'Total Return').to_dict(
                    'records') if not individual_metrics.empty else [],
                'worst_performers': individual_metrics.nsmallest(3, 'Total Return').to_dict(
                    'records') if not individual_metrics.empty else []
            }

            return summary

        except Exception as e:
            logger.error(f"Error generating portfolio summary: {e}")
            return {
                'portfolio_metrics': self._get_empty_metrics()[1],
                'risk_metrics': self._get_empty_risk_metrics(),
                'data_info': {'error': str(e)},
                'top_performers': [],
                'worst_performers': []
            }