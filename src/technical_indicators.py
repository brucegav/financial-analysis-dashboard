"""
Technical indicators module for financial analysis.
Calculates moving averages, RSI, Bollinger Bands, and other indicators with robust error handling.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Union
import logging

logger = logging.getLogger(__name__)


class TechnicalIndicators:
    """Calculate various technical indicators for stock analysis"""

    @staticmethod
    def _validate_data_structure(data: pd.DataFrame, symbol: str) -> Optional[pd.DataFrame]:
        """
        Validate and extract stock data for a specific symbol

        Args:
            data: Stock data from DataCollector
            symbol: Stock symbol

        Returns:
            Stock data DataFrame or None if not found
        """
        try:
            if data is None or data.empty:
                logger.error("Data is None or empty")
                return None

            # Check for multi-level columns (multiple stocks)
            if hasattr(data.columns, 'levels') and len(data.columns.levels) > 1:
                if symbol not in data.columns.levels[0]:
                    available_symbols = list(data.columns.levels[0])
                    logger.error(f"Symbol {symbol} not found. Available: {available_symbols}")
                    return None

                stock_data = data[symbol].copy()
            else:
                # Single stock data or flat structure
                required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
                missing_columns = [col for col in required_columns if col not in data.columns]

                if missing_columns:
                    logger.error(f"Missing required columns: {missing_columns}")
                    return None

                stock_data = data.copy()

            # Validate required columns exist
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in stock_data.columns]

            if missing_columns:
                logger.error(f"Missing required columns for {symbol}: {missing_columns}")
                return None

            # Remove rows with all NaN values
            stock_data = stock_data.dropna(how='all')

            if stock_data.empty:
                logger.error(f"No valid data after cleaning for {symbol}")
                return None

            # Ensure numeric data types
            numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            for col in numeric_columns:
                if col in stock_data.columns:
                    stock_data[col] = pd.to_numeric(stock_data[col], errors='coerce')

            return stock_data

        except Exception as e:
            logger.error(f"Error validating data structure for {symbol}: {e}")
            return None

    @staticmethod
    def _validate_parameters(window: int, min_window: int = 1, max_window: int = 1000) -> bool:
        """
        Validate parameter values

        Args:
            window: Window size parameter
            min_window: Minimum allowed window
            max_window: Maximum allowed window

        Returns:
            True if valid
        """
        if not isinstance(window, int):
            logger.error(f"Window must be integer, got {type(window)}")
            return False

        if window < min_window or window > max_window:
            logger.error(f"Window {window} outside valid range [{min_window}, {max_window}]")
            return False

        return True

    @staticmethod
    def calculate_moving_averages(data: pd.DataFrame, symbol: str,
                                short_window: int = 20, long_window: int = 50) -> Optional[pd.DataFrame]:
        """
        Calculate short and long moving averages

        Args:
            data: Stock data from DataCollector
            symbol: Stock symbol
            short_window: Short MA period (default 20)
            long_window: Long MA period (default 50)

        Returns:
            DataFrame with MA columns added or None if error
        """
        try:
            # Validate parameters
            if not TechnicalIndicators._validate_parameters(short_window, 1, 200):
                return None
            if not TechnicalIndicators._validate_parameters(long_window, 1, 500):
                return None

            if short_window >= long_window:
                logger.error(f"Short window ({short_window}) must be less than long window ({long_window})")
                return None

            # Validate and extract data
            stock = TechnicalIndicators._validate_data_structure(data, symbol)
            if stock is None:
                return None

            # Check if we have enough data
            if len(stock) < long_window:
                logger.warning(f"Insufficient data for {symbol}: {len(stock)} rows, need {long_window}")
                # Still calculate with available data, but warn user

            # Calculate moving averages
            stock[f'MA_{short_window}'] = stock['Close'].rolling(
                window=short_window, min_periods=1
            ).mean()

            stock[f'MA_{long_window}'] = stock['Close'].rolling(
                window=long_window, min_periods=1
            ).mean()

            # Add signal column
            stock['MA_Signal'] = np.where(
                stock[f'MA_{short_window}'] > stock[f'MA_{long_window}'],
                'Bullish',
                'Bearish'
            )

            logger.info(f"Successfully calculated moving averages for {symbol}")
            return stock

        except Exception as e:
            logger.error(f"Error calculating moving averages for {symbol}: {e}")
            return None

    @staticmethod
    def calculate_rsi(data: pd.DataFrame, symbol: str, window: int = 14) -> Optional[pd.DataFrame]:
        """
        Calculate Relative Strength Index (RSI)

        Args:
            data: Stock data
            symbol: Stock symbol
            window: RSI calculation period (default 14)

        Returns:
            DataFrame with RSI column added or None if error
        """
        try:
            # Validate parameters
            if not TechnicalIndicators._validate_parameters(window, 2, 100):
                return None

            # Validate and extract data
            stock = TechnicalIndicators._validate_data_structure(data, symbol)
            if stock is None:
                return None

            # Check for sufficient data
            if len(stock) < window + 1:
                logger.warning(f"Insufficient data for RSI calculation: {len(stock)} rows, need {window + 1}")

            close = stock['Close'].copy()

            # Calculate price changes
            delta = close.diff()

            # Separate gains and losses
            gains = delta.where(delta > 0, 0)
            losses = -delta.where(delta < 0, 0)

            # Calculate average gains and losses using Wilder's smoothing
            avg_gains = gains.ewm(alpha=1/window, adjust=False).mean()
            avg_losses = losses.ewm(alpha=1/window, adjust=False).mean()

            # Avoid division by zero
            rs = avg_gains / avg_losses.replace(0, np.nan)

            # Calculate RSI
            rsi = 100 - (100 / (1 + rs))

            # Handle edge cases
            rsi = rsi.fillna(50)  # Neutral RSI when no clear trend
            stock['RSI'] = rsi

            # Add RSI signal columns
            stock['RSI_Oversold'] = rsi < 30
            stock['RSI_Overbought'] = rsi > 70
            stock['RSI_Signal'] = np.where(
                rsi < 30, 'Oversold',
                np.where(rsi > 70, 'Overbought', 'Neutral')
            )

            logger.info(f"Successfully calculated RSI for {symbol}")
            return stock

        except Exception as e:
            logger.error(f"Error calculating RSI for {symbol}: {e}")
            return None

    @staticmethod
    def calculate_bollinger_bands(data: pd.DataFrame, symbol: str,
                                window: int = 20, num_std: float = 2.0) -> Optional[pd.DataFrame]:
        """
        Calculate Bollinger Bands

        Args:
            data: Stock data
            symbol: Stock symbol
            window: Moving average window (default 20)
            num_std: Number of standard deviations (default 2.0)

        Returns:
            DataFrame with Bollinger Band columns added or None if error
        """
        try:
            # Validate parameters
            if not TechnicalIndicators._validate_parameters(window, 2, 100):
                return None

            if not isinstance(num_std, (int, float)) or num_std <= 0 or num_std > 5:
                logger.error(f"Invalid num_std: {num_std}. Must be between 0 and 5")
                return None

            # Validate and extract data
            stock = TechnicalIndicators._validate_data_structure(data, symbol)
            if stock is None:
                return None

            # Check for sufficient data
            if len(stock) < window:
                logger.warning(f"Insufficient data for Bollinger Bands: {len(stock)} rows, need {window}")

            close = stock['Close']

            # Calculate rolling mean and standard deviation
            rolling_mean = close.rolling(window=window, min_periods=1).mean()
            rolling_std = close.rolling(window=window, min_periods=1).std()

            # Calculate Bollinger Bands
            stock['BB_Upper'] = rolling_mean + (rolling_std * num_std)
            stock['BB_Lower'] = rolling_mean - (rolling_std * num_std)
            stock['BB_Middle'] = rolling_mean

            # Calculate %B (position within bands)
            stock['BB_Percent'] = (close - stock['BB_Lower']) / (stock['BB_Upper'] - stock['BB_Lower'])

            # Calculate bandwidth
            stock['BB_Bandwidth'] = (stock['BB_Upper'] - stock['BB_Lower']) / stock['BB_Middle']

            # Add signal columns
            stock['BB_Signal'] = np.where(
                close > stock['BB_Upper'], 'Above_Upper',
                np.where(close < stock['BB_Lower'], 'Below_Lower', 'Within_Bands')
            )

            logger.info(f"Successfully calculated Bollinger Bands for {symbol}")
            return stock

        except Exception as e:
            logger.error(f"Error calculating Bollinger Bands for {symbol}: {e}")
            return None

    @staticmethod
    def calculate_macd(data: pd.DataFrame, symbol: str,
                      fast_period: int = 12, slow_period: int = 26, signal_period: int = 9) -> Optional[pd.DataFrame]:
        """
        Calculate Moving Average Convergence Divergence

        Args:
            data: Stock data
            symbol: Stock symbol
            fast_period: Fast EMA period (default 12)
            slow_period: Slow EMA period (default 26)
            signal_period: Signal line EMA period (default 9)

        Returns:
            DataFrame with MACD columns added or None if error
        """
        try:
            # Validate parameters
            if not all(TechnicalIndicators._validate_parameters(p, 1, 100) for p in [fast_period, slow_period, signal_period]):
                return None

            if fast_period >= slow_period:
                logger.error(f"Fast period ({fast_period}) must be less than slow period ({slow_period})")
                return None

            # Validate and extract data
            stock = TechnicalIndicators._validate_data_structure(data, symbol)
            if stock is None:
                return None

            close = stock['Close']

            # Calculate EMAs
            ema_fast = close.ewm(span=fast_period).mean()
            ema_slow = close.ewm(span=slow_period).mean()

            # Calculate MACD line
            macd_line = ema_fast - ema_slow

            # Calculate signal line
            signal_line = macd_line.ewm(span=signal_period).mean()

            # Calculate histogram
            histogram = macd_line - signal_line

            # Add to dataframe
            stock['MACD'] = macd_line
            stock['MACD_Signal'] = signal_line
            stock['MACD_Histogram'] = histogram

            # Add trading signals
            stock['MACD_Bullish'] = (macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))
            stock['MACD_Bearish'] = (macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1))

            logger.info(f"Successfully calculated MACD for {symbol}")
            return stock

        except Exception as e:
            logger.error(f"Error calculating MACD for {symbol}: {e}")
            return None

    @staticmethod
    def calculate_stochastic(data: pd.DataFrame, symbol: str,
                           k_period: int = 14, d_period: int = 3) -> Optional[pd.DataFrame]:
        """
        Calculate Stochastic Oscillator

        Args:
            data: Stock data
            symbol: Stock symbol
            k_period: %K period (default 14)
            d_period: %D period (default 3)

        Returns:
            DataFrame with Stochastic columns added or None if error
        """
        try:
            # Validate parameters
            if not all(TechnicalIndicators._validate_parameters(p, 1, 50) for p in [k_period, d_period]):
                return None

            # Validate and extract data
            stock = TechnicalIndicators._validate_data_structure(data, symbol)
            if stock is None:
                return None

            high = stock['High']
            low = stock['Low']
            close = stock['Close']

            # Calculate %K
            lowest_low = low.rolling(window=k_period, min_periods=1).min()
            highest_high = high.rolling(window=k_period, min_periods=1).max()

            k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))

            # Calculate %D (smoothed %K)
            d_percent = k_percent.rolling(window=d_period, min_periods=1).mean()

            # Handle division by zero
            k_percent = k_percent.fillna(50)
            d_percent = d_percent.fillna(50)

            stock['Stoch_K'] = k_percent
            stock['Stoch_D'] = d_percent

            # Add signal columns
            stock['Stoch_Oversold'] = (k_percent < 20) | (d_percent < 20)
            stock['Stoch_Overbought'] = (k_percent > 80) | (d_percent > 80)

            logger.info(f"Successfully calculated Stochastic for {symbol}")
            return stock

        except Exception as e:
            logger.error(f"Error calculating Stochastic for {symbol}: {e}")
            return None

    @staticmethod
    def calculate_all_indicators(data: pd.DataFrame, symbol: str,
                               custom_params: Optional[Dict] = None) -> Optional[pd.DataFrame]:
        """
        Calculate all technical indicators for a symbol with custom parameters

        Args:
            data: Stock data from DataCollector
            symbol: Stock symbol
            custom_params: Optional dictionary of custom parameters

        Returns:
            DataFrame with all indicators added or None if error
        """
        try:
            # Default parameters
            params = {
                'ma_short': 20,
                'ma_long': 50,
                'rsi_period': 14,
                'bb_period': 20,
                'bb_std': 2.0,
                'macd_fast': 12,
                'macd_slow': 26,
                'macd_signal': 9,
                'stoch_k': 14,
                'stoch_d': 3
            }

            # Update with custom parameters if provided
            if custom_params:
                params.update(custom_params)

            # Validate and extract base data
            stock = TechnicalIndicators._validate_data_structure(data, symbol)
            if stock is None:
                return None

            logger.info(f"Calculating all indicators for {symbol}")

            # Calculate daily returns first
            stock['Daily_Return'] = stock['Close'].pct_change()
            stock['Log_Return'] = np.log(stock['Close'] / stock['Close'].shift(1))

            # Calculate all indicators sequentially
            try:
                # Moving Averages
                stock[f'MA_{params["ma_short"]}'] = stock['Close'].rolling(
                    window=params['ma_short'], min_periods=1
                ).mean()

                stock[f'MA_{params["ma_long"]}'] = stock['Close'].rolling(
                    window=params['ma_long'], min_periods=1
                ).mean()

                # RSI
                delta = stock['Close'].diff()
                gains = delta.where(delta > 0, 0)
                losses = -delta.where(delta < 0, 0)
                avg_gains = gains.ewm(alpha=1/params['rsi_period'], adjust=False).mean()
                avg_losses = losses.ewm(alpha=1/params['rsi_period'], adjust=False).mean()
                rs = avg_gains / avg_losses.replace(0, np.nan)
                stock['RSI'] = (100 - (100 / (1 + rs))).fillna(50)

                # Bollinger Bands
                rolling_mean = stock['Close'].rolling(window=params['bb_period'], min_periods=1).mean()
                rolling_std = stock['Close'].rolling(window=params['bb_period'], min_periods=1).std()
                stock['BB_Upper'] = rolling_mean + (rolling_std * params['bb_std'])
                stock['BB_Lower'] = rolling_mean - (rolling_std * params['bb_std'])
                stock['BB_Middle'] = rolling_mean
                stock['BB_Percent'] = (stock['Close'] - stock['BB_Lower']) / (stock['BB_Upper'] - stock['BB_Lower'])

                # MACD
                ema_fast = stock['Close'].ewm(span=params['macd_fast']).mean()
                ema_slow = stock['Close'].ewm(span=params['macd_slow']).mean()
                stock['MACD'] = ema_fast - ema_slow
                stock['MACD_Signal'] = stock['MACD'].ewm(span=params['macd_signal']).mean()
                stock['MACD_Histogram'] = stock['MACD'] - stock['MACD_Signal']

                # Stochastic
                lowest_low = stock['Low'].rolling(window=params['stoch_k'], min_periods=1).min()
                highest_high = stock['High'].rolling(window=params['stoch_k'], min_periods=1).max()
                stock['Stoch_K'] = (100 * ((stock['Close'] - lowest_low) / (highest_high - lowest_low))).fillna(50)
                stock['Stoch_D'] = stock['Stoch_K'].rolling(window=params['stoch_d'], min_periods=1).mean()

                # Additional technical indicators
                # Average True Range (ATR)
                high_low = stock['High'] - stock['Low']
                high_close = np.abs(stock['High'] - stock['Close'].shift())
                low_close = np.abs(stock['Low'] - stock['Close'].shift())
                tr = np.maximum(high_low, np.maximum(high_close, low_close))
                stock['ATR'] = tr.rolling(window=14, min_periods=1).mean()

                # Volume indicators
                stock['Volume_MA'] = stock['Volume'].rolling(window=20, min_periods=1).mean()
                stock['Volume_Ratio'] = stock['Volume'] / stock['Volume_MA']

                logger.info(f"Successfully calculated all indicators for {symbol}")

            except Exception as e:
                logger.error(f"Error in indicator calculation: {e}")
                # Return partial results if some indicators failed
                pass

            return stock

        except Exception as e:
            logger.error(f"Error calculating all indicators for {symbol}: {e}")
            return None

    @staticmethod
    def generate_trading_signals(enhanced_data: pd.DataFrame,
                               signal_params: Optional[Dict] = None) -> Optional[pd.DataFrame]:
        """
        Generate trading signals from technical indicators

        Args:
            enhanced_data: DataFrame with technical indicators
            signal_params: Optional dictionary of signal parameters

        Returns:
            DataFrame with signal columns added or None if error
        """
        try:
            if enhanced_data is None or enhanced_data.empty:
                logger.error("No data provided for signal generation")
                return None

            signals = enhanced_data.copy()

            # Default signal parameters
            params = {
                'rsi_oversold': 30,
                'rsi_overbought': 70,
                'bb_squeeze_threshold': 0.1,
                'volume_spike_threshold': 2.0
            }

            if signal_params:
                params.update(signal_params)

            # Moving Average Signals
            if 'MA_20' in signals.columns and 'MA_50' in signals.columns:
                # Golden Cross (MA20 crosses above MA50)
                signals['Golden_Cross'] = (
                    (signals['MA_20'] > signals['MA_50']) &
                    (signals['MA_20'].shift(1) <= signals['MA_50'].shift(1))
                )

                # Death Cross (MA20 crosses below MA50)
                signals['Death_Cross'] = (
                    (signals['MA_20'] < signals['MA_50']) &
                    (signals['MA_20'].shift(1) >= signals['MA_50'].shift(1))
                )

                # Trend direction
                signals['MA_Trend'] = np.where(
                    signals['MA_20'] > signals['MA_50'], 'Bullish', 'Bearish'
                )

            # RSI Signals
            if 'RSI' in signals.columns:
                signals['RSI_Oversold'] = signals['RSI'] < params['rsi_oversold']
                signals['RSI_Overbought'] = signals['RSI'] > params['rsi_overbought']

                # RSI divergence (simplified)
                signals['RSI_Bullish_Divergence'] = (
                    (signals['Close'] < signals['Close'].shift(5)) &
                    (signals['RSI'] > signals['RSI'].shift(5)) &
                    (signals['RSI'] < 50)
                )

            # Bollinger Band Signals
            if all(col in signals.columns for col in ['BB_Upper', 'BB_Lower', 'BB_Percent']):
                signals['BB_Breakout_Upper'] = signals['Close'] > signals['BB_Upper']
                signals['BB_Breakout_Lower'] = signals['Close'] < signals['BB_Lower']

                # Bollinger Band squeeze
                if 'BB_Bandwidth' in signals.columns:
                    signals['BB_Squeeze'] = signals['BB_Bandwidth'] < params['bb_squeeze_threshold']

                # Mean reversion signals
                signals['BB_Mean_Reversion_Buy'] = (
                    (signals['Close'] <= signals['BB_Lower']) &
                    (signals['Close'].shift(1) > signals['BB_Lower'].shift(1))
                )

                signals['BB_Mean_Reversion_Sell'] = (
                    (signals['Close'] >= signals['BB_Upper']) &
                    (signals['Close'].shift(1) < signals['BB_Upper'].shift(1))
                )

            # MACD Signals
            if all(col in signals.columns for col in ['MACD', 'MACD_Signal']):
                # MACD crossover
                signals['MACD_Bullish_Cross'] = (
                    (signals['MACD'] > signals['MACD_Signal']) &
                    (signals['MACD'].shift(1) <= signals['MACD_Signal'].shift(1))
                )

                signals['MACD_Bearish_Cross'] = (
                    (signals['MACD'] < signals['MACD_Signal']) &
                    (signals['MACD'].shift(1) >= signals['MACD_Signal'].shift(1))
                )

                # MACD histogram signals
                if 'MACD_Histogram' in signals.columns:
                    signals['MACD_Histogram_Bullish'] = (
                        (signals['MACD_Histogram'] > 0) &
                        (signals['MACD_Histogram'] > signals['MACD_Histogram'].shift(1))
                    )

            # Stochastic Signals
            if all(col in signals.columns for col in ['Stoch_K', 'Stoch_D']):
                signals['Stoch_Oversold'] = (signals['Stoch_K'] < 20) & (signals['Stoch_D'] < 20)
                signals['Stoch_Overbought'] = (signals['Stoch_K'] > 80) & (signals['Stoch_D'] > 80)

                # Stochastic crossover
                signals['Stoch_Bullish_Cross'] = (
                    (signals['Stoch_K'] > signals['Stoch_D']) &
                    (signals['Stoch_K'].shift(1) <= signals['Stoch_D'].shift(1)) &
                    (signals['Stoch_K'] < 50)
                )

            # Volume Signals
            if all(col in signals.columns for col in ['Volume', 'Volume_MA']):
                signals['Volume_Spike'] = signals['Volume'] > (signals['Volume_MA'] * params['volume_spike_threshold'])

                # Volume confirmation
                if 'Daily_Return' in signals.columns:
                    signals['Volume_Confirmed_Breakout'] = (
                        (abs(signals['Daily_Return']) > signals['Daily_Return'].rolling(20).std()) &
                        (signals['Volume'] > signals['Volume_MA'])
                    )

            # Composite Signals
            signals['Bullish_Signal_Count'] = 0
            signals['Bearish_Signal_Count'] = 0

            # Count bullish signals
            bullish_columns = [col for col in signals.columns if
                             any(keyword in col.lower() for keyword in ['golden', 'bullish', 'oversold']) and
                             col not in ['RSI_Oversold']]  # RSI oversold is actually bullish

            if 'RSI_Oversold' in signals.columns:
                bullish_columns.append('RSI_Oversold')

            for col in bullish_columns:
                if col in signals.columns:
                    signals['Bullish_Signal_Count'] += signals[col].astype(int)

            # Count bearish signals
            bearish_columns = [col for col in signals.columns if
                             any(keyword in col.lower() for keyword in ['death', 'bearish', 'overbought'])]

            for col in bearish_columns:
                if col in signals.columns:
                    signals['Bearish_Signal_Count'] += signals[col].astype(int)

            # Overall signal strength
            signals['Signal_Strength'] = signals['Bullish_Signal_Count'] - signals['Bearish_Signal_Count']

            # Final recommendation
            signals['Recommendation'] = np.where(
                signals['Signal_Strength'] >= 2, 'Strong_Buy',
                np.where(signals['Signal_Strength'] == 1, 'Buy',
                        np.where(signals['Signal_Strength'] == 0, 'Hold',
                                np.where(signals['Signal_Strength'] == -1, 'Sell', 'Strong_Sell')))
            )

            logger.info("Successfully generated trading signals")
            return signals

        except Exception as e:
            logger.error(f"Error generating trading signals: {e}")
            return enhanced_data  # Return original data if signal generation fails

    @staticmethod
    def calculate_support_resistance(data: pd.DataFrame, symbol: str,
                                   window: int = 20, min_touches: int = 2) -> Optional[Dict]:
        """
        Calculate support and resistance levels

        Args:
            data: Stock data
            symbol: Stock symbol
            window: Window for local extrema detection
            min_touches: Minimum touches to confirm level

        Returns:
            Dictionary with support and resistance levels or None if error
        """
        try:
            # Validate and extract data
            stock = TechnicalIndicators._validate_data_structure(data, symbol)
            if stock is None:
                return None

            if len(stock) < window * 2:
                logger.warning(f"Insufficient data for support/resistance calculation: {len(stock)} rows")
                return None

            high = stock['High']
            low = stock['Low']
            close = stock['Close']

            # Find local maxima (resistance levels)
            resistance_levels = []
            for i in range(window, len(high) - window):
                if high.iloc[i] == high.iloc[i-window:i+window+1].max():
                    resistance_levels.append((stock.index[i], high.iloc[i]))

            # Find local minima (support levels)
            support_levels = []
            for i in range(window, len(low) - window):
                if low.iloc[i] == low.iloc[i-window:i+window+1].min():
                    support_levels.append((stock.index[i], low.iloc[i]))

            # Group nearby levels and count touches
            def group_levels(levels, tolerance=0.02):
                if not levels:
                    return []

                grouped = []
                levels_sorted = sorted(levels, key=lambda x: x[1])

                current_group = [levels_sorted[0]]

                for level in levels_sorted[1:]:
                    if abs(level[1] - current_group[0][1]) / current_group[0][1] <= tolerance:
                        current_group.append(level)
                    else:
                        if len(current_group) >= min_touches:
                            avg_price = sum(l[1] for l in current_group) / len(current_group)
                            grouped.append({
                                'level': avg_price,
                                'touches': len(current_group),
                                'dates': [l[0] for l in current_group]
                            })
                        current_group = [level]

                # Don't forget the last group
                if len(current_group) >= min_touches:
                    avg_price = sum(l[1] for l in current_group) / len(current_group)
                    grouped.append({
                        'level': avg_price,
                        'touches': len(current_group),
                        'dates': [l[0] for l in current_group]
                    })

                return grouped

            # Group and filter levels
            support_groups = group_levels(support_levels)
            resistance_groups = group_levels(resistance_levels)

            # Current price for context
            current_price = close.iloc[-1]

            # Find nearest levels
            nearby_support = [s for s in support_groups if s['level'] < current_price]
            nearby_resistance = [r for r in resistance_groups if r['level'] > current_price]

            # Sort by distance from current price
            if nearby_support:
                nearby_support.sort(key=lambda x: current_price - x['level'])
            if nearby_resistance:
                nearby_resistance.sort(key=lambda x: x['level'] - current_price)

            result = {
                'current_price': current_price,
                'support_levels': support_groups,
                'resistance_levels': resistance_groups,
                'nearest_support': nearby_support[0] if nearby_support else None,
                'nearest_resistance': nearby_resistance[0] if nearby_resistance else None,
                'analysis_window': window,
                'min_touches_required': min_touches
            }

            logger.info(f"Successfully calculated support/resistance for {symbol}")
            return result

        except Exception as e:
            logger.error(f"Error calculating support/resistance for {symbol}: {e}")
            return None

    @staticmethod
    def get_indicator_summary(data: pd.DataFrame, symbol: str) -> Optional[Dict]:
        """
        Get a summary of all technical indicators for a symbol

        Args:
            data: Enhanced stock data with indicators
            symbol: Stock symbol

        Returns:
            Dictionary with indicator summary or None if error
        """
        try:
            if data is None or data.empty:
                logger.error("No data provided for indicator summary")
                return None

            latest = data.iloc[-1]
            summary = {
                'symbol': symbol,
                'current_price': latest.get('Close', 0),
                'date': latest.name.strftime('%Y-%m-%d') if hasattr(latest.name, 'strftime') else str(latest.name),
                'indicators': {},
                'signals': {},
                'overall_sentiment': 'Neutral'
            }

            # Technical indicators
            indicators = summary['indicators']

            if 'RSI' in latest:
                indicators['RSI'] = {
                    'value': latest['RSI'],
                    'signal': 'Oversold' if latest['RSI'] < 30 else 'Overbought' if latest['RSI'] > 70 else 'Neutral'
                }

            if all(col in latest for col in ['MA_20', 'MA_50']):
                indicators['Moving_Averages'] = {
                    'MA_20': latest['MA_20'],
                    'MA_50': latest['MA_50'],
                    'signal': 'Bullish' if latest['MA_20'] > latest['MA_50'] else 'Bearish'
                }

            if 'BB_Percent' in latest:
                indicators['Bollinger_Bands'] = {
                    'position': latest['BB_Percent'],
                    'signal': 'Above_Upper' if latest['BB_Percent'] > 1 else 'Below_Lower' if latest['BB_Percent'] < 0 else 'Within_Bands'
                }

            if all(col in latest for col in ['MACD', 'MACD_Signal']):
                indicators['MACD'] = {
                    'macd': latest['MACD'],
                    'signal': latest['MACD_Signal'],
                    'histogram': latest.get('MACD_Histogram', 0),
                    'signal_type': 'Bullish' if latest['MACD'] > latest['MACD_Signal'] else 'Bearish'
                }

            # Count overall signals
            bullish_count = 0
            bearish_count = 0

            for indicator, values in indicators.items():
                if isinstance(values, dict) and 'signal' in values:
                    signal = values['signal']
                    if 'Bullish' in signal or 'Oversold' in signal:
                        bullish_count += 1
                    elif 'Bearish' in signal or 'Overbought' in signal:
                        bearish_count += 1

            # Overall sentiment
            if bullish_count > bearish_count:
                summary['overall_sentiment'] = 'Bullish'
            elif bearish_count > bullish_count:
                summary['overall_sentiment'] = 'Bearish'
            else:
                summary['overall_sentiment'] = 'Neutral'

            summary['signal_counts'] = {
                'bullish': bullish_count,
                'bearish': bearish_count,
                'total': bullish_count + bearish_count
            }

            return summary

        except Exception as e:
            logger.error(f"Error creating indicator summary for {symbol}: {e}")
            return None