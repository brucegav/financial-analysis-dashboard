"""
Streamlit Financial Dashboard - Enhanced Interactive Web Application
Advanced portfolio analysis with comprehensive error handling and user experience improvements
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import logging
from typing import Optional, Dict, Any
import sys
from pathlib import Path
from src.data_collector import DataCollector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

try:
    from src.data_collector import DataCollector
    from src.technical_indicators import TechnicalIndicators
    from src.portfolio_analyzer import PortfolioAnalyzer
    from src.utils import (format_percentage, format_currency, format_large_number,
                           ColorScheme, FinancialConstants, DataValidator)
except ImportError:
    try:
        from src.data_collector import DataCollector
        from technical_indicators import TechnicalIndicators
        from portfolio_analyzer import PortfolioAnalyzer
        from utils import (format_percentage, format_currency, format_large_number,
                           ColorScheme, FinancialConstants, DataValidator)
    except ImportError as e:
        st.error(f"Import error: {e}")
        st.stop()

# Page configuration
st.set_page_config(
    page_title="Financial Analysis Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/your-repo/financial-dashboard',
        'Report a bug': 'https://github.com/your-repo/financial-dashboard/issues',
        'About': """
        # Financial Analysis Dashboard v2.0

        Advanced portfolio analytics and technical analysis platform.
        Built with Streamlit, yfinance, and Plotly.
        """
    }
)

# CSS styling
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(90deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.2rem;
        border-radius: 10px;
        border: 1px solid #dee2e6;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }

    .positive { 
        color: #28a745; 
        font-weight: bold;
    }

    .negative { 
        color: #dc3545; 
        font-weight: bold;
    }

    .neutral {
        color: #6c757d;
        font-weight: bold;
    }

    .stAlert > div {
        padding: 0.8rem;
        border-radius: 8px;
    }

    .main-header {
        background: linear-gradient(90deg, #1f77b4 0%, #ff7f0e 100%);
        padding: 2rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }

    .stButton > button {
        background-color: #1f77b4;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        background-color: #0d5aa7;
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
</style>
""", unsafe_allow_html=True)


class DashboardState:
    """Manage dashboard state and caching"""

    @staticmethod
    @st.cache_data(ttl=300, show_spinner=False)  # Cache for 5 minutes
    def load_data(period: str = '1y') -> tuple[Optional[pd.DataFrame], Optional[DataCollector]]:
        """Load and cache portfolio data with error handling"""
        try:
            with st.spinner('Loading market data...'):
                collector = DataCollector()
                data = collector.get_all_portfolio_data(period=period)

                if data is None or data.empty:
                    return None, collector

                return data, collector

        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return None, None

    @staticmethod
    @st.cache_data(ttl=600, show_spinner=False)  # Cache for 10 minutes
    def get_market_summary() -> Dict[str, Any]:
        """Get cached market summary data"""
        try:
            collector = DataCollector()

            # Get major indices
            indices = ['SPY', 'QQQ', 'VTI']
            index_data = collector.get_stock_data(indices, period='5d')

            if index_data is None:
                return {}

            summary = {}
            for symbol in indices:
                try:
                    if hasattr(index_data.columns, 'levels') and symbol in index_data.columns.levels[0]:
                        close_prices = index_data[symbol]['Close'].dropna()
                        if len(close_prices) >= 2:
                            daily_change = (close_prices.iloc[-1] / close_prices.iloc[-2]) - 1
                            summary[symbol] = {
                                'price': close_prices.iloc[-1],
                                'change': daily_change
                            }
                except Exception as e:
                    logger.warning(f"Error processing {symbol}: {e}")
                    continue

            return summary

        except Exception as e:
            logger.error(f"Error getting market summary: {e}")
            return {}


def create_header():
    """dashboard header with market summary"""
    st.markdown("""
    <div class="main-header">
        <h1>Financial Analysis Dashboard</h1>
        <p>Advanced Portfolio Analytics & Technical Analysis Platform</p>
    </div>
    """, unsafe_allow_html=True)

    # Market summary
    market_summary = DashboardState.get_market_summary()

    if market_summary:
        st.markdown("### Market Overview")
        cols = st.columns(len(market_summary))

        for i, (symbol, data) in enumerate(market_summary.items()):
            with cols[i]:
                change_pct = format_percentage(data['change'])
                color_class = "positive" if data['change'] > 0 else "negative" if data['change'] < 0 else "neutral"

                st.markdown(f"""
                <div class="metric-card">
                    <h4>{symbol}</h4>
                    <p style="font-size: 1.2em;">${data['price']:.2f}</p>
                    <p class="{color_class}">{change_pct}</p>
                </div>
                """, unsafe_allow_html=True)


def create_sidebar() -> Dict[str, Any]:
    """sidebar with controls"""
    st.sidebar.header("Dashboard Controls")

    # Time period selection with descriptions
    period_options = {
        '1mo': '1 Month',
        '3mo': '3 Months',
        '6mo': '6 Months',
        '1y': '1 Year',
        '2y': '2 Years'
    }

    period = st.sidebar.selectbox(
        "Select Time Period",
        options=list(period_options.keys()),
        format_func=lambda x: period_options[x],
        index=2  # Default to 6mo
    )

    # Advanced options
    with st.sidebar.expander("Advanced Options"):
        risk_free_rate = st.slider(
            "Risk-free Rate (%)",
            min_value=0.0,
            max_value=10.0,
            value=4.5,
            step=0.1,
            help="Used for Sharpe ratio and risk-adjusted return calculations"
        ) / 100

        confidence_level = st.slider(
            "VaR Confidence Level (%)",
            min_value=90,
            max_value=99,
            value=95,
            step=1,
            help="Confidence level for Value at Risk calculations"
        ) / 100

        min_data_points = st.number_input(
            "Minimum Data Points",
            min_value=10,
            max_value=500,
            value=30,
            help="Minimum number of observations required for reliable calculations"
        )

    # Data refresh controls
    st.sidebar.markdown("---")
    col1, col2 = st.sidebar.columns(2)

    with col1:
        if st.button("Refresh Data", help="Clear cache and reload data"):
            DashboardState.load_data.clear()
            DashboardState.get_market_summary.clear()
            st.rerun()

    with col2:
        if st.button("Export Data", help="Download current analysis"):
            st.sidebar.info("Export feature coming soon!")

    # System information
    with st.sidebar.expander("System Info"):
        last_updated = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        st.write(f"**Last Updated:** {last_updated}")
        st.write(f"**Selected Period:** {period_options[period]}")
        st.write(f"**Cache Status:** Active")

    return {
        'period': period,
        'risk_free_rate': risk_free_rate,
        'confidence_level': 1 - confidence_level,  # Convert to alpha
        'min_data_points': min_data_points
    }


def display_stock_table(df: pd.DataFrame, title: str):
    """Display formatted stock performance table"""
    if df.empty:
        st.warning("No data available to display.")
        return

    st.markdown(f"#### {title}")

    # Format dataframe for display
    display_df = df.copy()

    # Select and format columns
    columns_to_show = ['Symbol', 'Total Return', 'Sharpe Ratio', 'Volatility', 'Current Price', 'Price Change (1D)']
    available_columns = [col for col in columns_to_show if col in display_df.columns]

    if len(available_columns) < 2:
        st.error("Insufficient data columns available for display.")
        return

    display_df = display_df[available_columns]

    # Format numeric columns
    format_map = {
        'Total Return': lambda x: format_percentage(x),
        'Sharpe Ratio': lambda x: f"{x:.2f}" if pd.notna(x) else "N/A",
        'Volatility': lambda x: format_percentage(x),
        'Current Price': lambda x: format_currency(x),
        'Price Change (1D)': lambda x: format_percentage(x)
    }

    for col, formatter in format_map.items():
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(formatter)

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Symbol": st.column_config.TextColumn("Symbol", width="small"),
            "Total Return": st.column_config.TextColumn("Total Return", width="medium"),
            "Sharpe Ratio": st.column_config.TextColumn("Sharpe Ratio", width="small"),
            "Volatility": st.column_config.TextColumn("Volatility", width="medium"),
            "Current Price": st.column_config.TextColumn("Current Price", width="medium"),
            "Price Change (1D)": st.column_config.TextColumn("1D Change", width="medium")
        }
    )


def show_portfolio_overview(analyzer: PortfolioAnalyzer, collector: DataCollector, config: Dict):
    """portfolio overview with metrics"""
    st.header("💼 Portfolio Performance Overview")

    try:
        # Calculate overall portfolio metrics
        all_symbols = collector.all_symbols
        portfolio_returns, portfolio_metrics = analyzer.calculate_portfolio_returns(all_symbols)

        # Data validation
        if not portfolio_metrics or all(v == 0.0 for v in portfolio_metrics.values()):
            st.error("Unable to calculate portfolio metrics. Please try a different time period.")
            st.info(
                "**Suggestions:**\n- Select a longer time period (6mo or 1y)\n- Check internet connection\n- Try refreshing the data")
            return

        # Key metrics cards
        st.markdown("### Key Performance Metrics")
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            total_return = portfolio_metrics.get('Total Return', 0.0)
            st.metric("Total Return", format_percentage(total_return))

        with col2:
            sharpe_ratio = portfolio_metrics.get('Sharpe Ratio', 0.0)
            st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")

        with col3:
            volatility = portfolio_metrics.get('Annualized Volatility', 0.0)
            st.metric("Volatility", format_percentage(volatility))

        with col4:
            max_drawdown = portfolio_metrics.get('Max Drawdown', 0.0)
            st.metric("Max Drawdown", format_percentage(max_drawdown))

        # Enhanced performance chart
        if not portfolio_returns.empty and len(portfolio_returns) > 1:
            st.markdown("### Portfolio Performance Over Time")

            portfolio_value = (1 + portfolio_returns).cumprod() * 100

            fig = go.Figure()

            # Main portfolio line
            fig.add_trace(go.Scatter(
                x=portfolio_value.index,
                y=portfolio_value.values,
                mode='lines',
                name='Portfolio Value',
                line=dict(color=ColorScheme.PRIMARY, width=3)
            ))

            fig.update_layout(
                title="Portfolio Value Growth (Starting at $100)",
                xaxis_title="Date",
                yaxis_title="Portfolio Value ($)",
                hovermode='x unified',
                height=500,
                showlegend=True
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Insufficient data for portfolio performance chart.")

        # Risk metrics section
        st.markdown("### Risk Analysis")
        risk_metrics = analyzer.calculate_risk_metrics(all_symbols, config['confidence_level'])

        if risk_metrics and risk_metrics.get('Observations', 0) >= config['min_data_points']:
            col1, col2, col3 = st.columns(3)

            with col1:
                var_value = risk_metrics.get('VaR (95%)', 0)
                st.metric("Value at Risk (95%)", format_percentage(var_value))

            with col2:
                sortino_ratio = portfolio_metrics.get('Sortino Ratio', 0)
                st.metric("Sortino Ratio", f"{sortino_ratio:.2f}")

            with col3:
                calmar_ratio = portfolio_metrics.get('Calmar Ratio', 0)
                st.metric("Calmar Ratio", f"{calmar_ratio:.2f}")
        else:
            st.info(f"Need at least {config['min_data_points']} data points for reliable risk metrics.")

        # Top performers section
        st.markdown("### Individual Stock Performance")
        individual_metrics = analyzer.calculate_individual_stock_metrics(all_symbols)

        if not individual_metrics.empty and 'Total Return' in individual_metrics.columns:
            # Create tabs for different views
            tab1, tab2, tab3 = st.tabs(["Top Performers", "Underperformers", "All Stocks"])

            with tab1:
                top_performers = individual_metrics.nlargest(10, 'Total Return')
                display_stock_table(top_performers, "Top 10 Performers")

            with tab2:
                bottom_performers = individual_metrics.nsmallest(10, 'Total Return')
                display_stock_table(bottom_performers, "Bottom 10 Performers")

            with tab3:
                all_stocks = individual_metrics.sort_values('Total Return', ascending=False)
                display_stock_table(all_stocks, "All Stocks Performance")
        else:
            st.warning(
                "No individual stock data available. This may be due to insufficient data for the selected time period.")
            st.info("Try selecting a longer time period (6mo or 1y) for better results.")

    except Exception as e:
        logger.error(f"Error in portfolio overview: {e}")
        st.error(f"Error in portfolio overview: {e}")
        st.info("Please try refreshing the data or selecting a different time period.")


def show_technical_analysis(data: pd.DataFrame, collector: DataCollector, config: Dict):
    """technical analysis with indicators"""
    st.header("Technical Analysis")

    try:
        # Stock selection
        selected_symbol = st.selectbox(
            "Select Stock for Technical Analysis",
            options=collector.all_symbols,
            index=0,
            help="Choose a stock symbol to analyze"
        )

        if selected_symbol:
            # Calculate technical indicators
            with st.spinner(f'Calculating technical indicators for {selected_symbol}...'):
                enhanced_data = TechnicalIndicators.calculate_all_indicators(data, selected_symbol)

            if enhanced_data is None or enhanced_data.empty:
                st.error(f"No data available for {selected_symbol}. Please try a different stock or time period.")
                return

            # Data quality check
            if len(enhanced_data) < 20:
                st.warning(
                    f"Limited data available for {selected_symbol} ({len(enhanced_data)} days)")

            # Create technical chart
            create_technical_chart(enhanced_data, selected_symbol)

            # Technical indicators summary
            col1, col2 = st.columns(2)

            with col1:
                display_current_metrics(enhanced_data, selected_symbol)

            with col2:
                display_trading_signals(enhanced_data, selected_symbol)

    except Exception as e:
        logger.error(f"Error in technical analysis: {e}")
        st.error(f"Error in technical analysis: {e}")
        st.info("Please try selecting a different stock or refreshing the data.")


def create_technical_chart(enhanced_data: pd.DataFrame, symbol: str):
    """Create technical analysis chart"""
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f'{symbol} - Price & Technical Indicators', 'Volume', 'RSI'),
        row_heights=[0.6, 0.2, 0.2]
    )

    # Candlestick chart
    fig.add_trace(
        go.Candlestick(
            x=enhanced_data.index,
            open=enhanced_data['Open'],
            high=enhanced_data['High'],
            low=enhanced_data['Low'],
            close=enhanced_data['Close'],
            name='Price'
        ),
        row=1, col=1
    )

    # Moving averages
    for ma_col in ['MA_20', 'MA_50']:
        if ma_col in enhanced_data.columns and not enhanced_data[ma_col].isna().all():
            color = ColorScheme.WARNING if 'MA_20' in ma_col else ColorScheme.DANGER
            fig.add_trace(
                go.Scatter(
                    x=enhanced_data.index,
                    y=enhanced_data[ma_col],
                    mode='lines',
                    name=ma_col,
                    line=dict(color=color, width=1),
                    opacity=0.8
                ),
                row=1, col=1
            )

    # Volume
    fig.add_trace(
        go.Bar(
            x=enhanced_data.index,
            y=enhanced_data['Volume'],
            name='Volume',
            marker_color='lightblue',
            opacity=0.7,
            showlegend=False
        ),
        row=2, col=1
    )

    # RSI
    if 'RSI' in enhanced_data.columns and not enhanced_data['RSI'].isna().all():
        fig.add_trace(
            go.Scatter(
                x=enhanced_data.index,
                y=enhanced_data['RSI'],
                mode='lines',
                name='RSI',
                line=dict(color=ColorScheme.INFO, width=2),
                showlegend=False
            ),
            row=3, col=1
        )

        # RSI reference lines
        fig.add_hline(y=70, line_dash="dash", line_color="red", opacity=0.5, row=3, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.5, row=3, col=1)

    fig.update_layout(
        height=800,
        xaxis_rangeslider_visible=False,
        showlegend=True
    )

    st.plotly_chart(fig, use_container_width=True)


def display_current_metrics(enhanced_data: pd.DataFrame, symbol: str):
    """Display current technical metrics"""
    st.markdown("#### Current Metrics")

    latest_data = enhanced_data.iloc[-1]

    # Current price and change
    daily_return = latest_data.get('Daily_Return', 0.0)
    if not pd.isna(daily_return):
        change_color = "🟢" if daily_return > 0 else "🔴" if daily_return < 0 else "⚪"
        st.markdown(f"**Current Price:** {format_currency(latest_data['Close'])} {change_color}")
        st.markdown(f"**Daily Change:** {format_percentage(daily_return)}")

    # RSI
    rsi_value = latest_data.get('RSI', 0.0)
    if not pd.isna(rsi_value):
        rsi_signal = "🟢 Oversold" if rsi_value < 30 else "🔴 Overbought" if rsi_value > 70 else "⚪ Neutral"
        st.markdown(f"**RSI:** {rsi_value:.1f} ({rsi_signal})")

    # Moving average signal
    if 'MA_20' in latest_data and 'MA_50' in latest_data:
        ma_20 = latest_data.get('MA_20', 0.0)
        ma_50 = latest_data.get('MA_50', 0.0)
        if not pd.isna(ma_20) and not pd.isna(ma_50):
            ma_signal = "🟢 Bullish" if ma_20 > ma_50 else "🔴 Bearish"
            st.markdown(f"**MA Signal:** {ma_signal}")


def display_trading_signals(enhanced_data: pd.DataFrame, symbol: str):
    """Generate and display trading signals"""
    st.markdown("#### Trading Signals")

    # Generate signals
    signals_data = TechnicalIndicators.generate_trading_signals(enhanced_data)

    if signals_data is None or signals_data.empty:
        st.warning("Unable to generate trading signals.")
        return

    # Get indicator summary
    indicator_summary = TechnicalIndicators.get_indicator_summary(signals_data, symbol)

    if indicator_summary:
        overall_sentiment = indicator_summary.get('overall_sentiment', 'Neutral')
        signal_counts = indicator_summary.get('signal_counts', {})

        # Overall recommendation
        sentiment_color = {
            'Bullish': '🟢',
            'Bearish': '🔴',
            'Neutral': '⚪'
        }.get(overall_sentiment, '⚪')

        st.markdown(f"### {sentiment_color} Overall Sentiment: **{overall_sentiment}**")

        # Signal strength
        bullish_count = signal_counts.get('bullish', 0)
        bearish_count = signal_counts.get('bearish', 0)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Bullish Signals", bullish_count)
        with col2:
            st.metric("Bearish Signals", bearish_count)


def show_sector_analysis(analyzer: PortfolioAnalyzer, collector: DataCollector, config: Dict):
    """sector comparison with analysis"""
    st.header("Sector Performance Analysis")

    try:
        # Calculate sector metrics
        with st.spinner('Analyzing sector performance...'):
            sector_comparison = analyzer.compare_sectors(collector.portfolio)

        if sector_comparison.empty:
            st.error("No sector data available. Please try a different time period.")
            return

        # Sector performance table
        st.markdown("### Sector Performance Comparison")

        if not sector_comparison.empty:
            display_df = sector_comparison.copy()

            # Format numeric columns
            format_columns = {
                'Total Return': lambda x: format_percentage(x),
                'Annualized Return': lambda x: format_percentage(x),
                'Volatility': lambda x: format_percentage(x),
                'Sharpe Ratio': lambda x: f"{x:.2f}" if pd.notna(x) else "N/A",
                'Max Drawdown': lambda x: format_percentage(x)
            }

            for col, formatter in format_columns.items():
                if col in display_df.columns:
                    display_df[col] = display_df[col].apply(formatter)

            st.dataframe(display_df, use_container_width=True, hide_index=True)

    except Exception as e:
        logger.error(f"Error in sector analysis: {e}")
        st.error(f"Error in sector analysis: {e}")
        st.info("Please try refreshing the data or selecting a different time period.")


def show_correlation_analysis(analyzer: PortfolioAnalyzer, collector: DataCollector, config: Dict):
    """correlation analysis"""
    st.header("Correlation Analysis")

    try:
        # Sector selection for correlation
        selected_sectors = st.multiselect(
            "Select Sectors for Correlation Analysis",
            options=list(collector.portfolio.keys()),
            default=['Tech', 'Finance'],
            help="Choose sectors to include in correlation analysis"
        )

        if not selected_sectors:
            st.info("Please select at least one sector to analyze correlations.")
            return

        # Get symbols from selected sectors
        symbols = []
        for sector in selected_sectors:
            symbols.extend(collector.portfolio[sector])

        if not symbols:
            st.warning("No symbols found for selected sectors.")
            return

        # Limit number of symbols for performance
        if len(symbols) > 20:
            st.warning(f"Too many symbols ({len(symbols)}). Limiting to first 20 for performance.")
            symbols = symbols[:20]

        # Calculate correlation matrix
        with st.spinner('Calculating correlation matrix...'):
            correlation_matrix = analyzer.calculate_correlation_matrix(symbols)

        if correlation_matrix.empty:
            st.error("Unable to calculate correlations. Please try a different time period or sector selection.")
            return

        # Display correlation heatmap
        st.markdown("### Correlation Heatmap")

        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            aspect="auto",
            color_continuous_scale='RdBu_r',
            title="Asset Correlation Matrix"
        )

        fig.update_layout(height=max(400, len(correlation_matrix) * 30))
        st.plotly_chart(fig, use_container_width=True)

        # Simple correlation insights
        if correlation_matrix.shape[0] > 1:
            st.markdown("### Correlation Insights")

            # Extract correlation values (excluding diagonal)
            correlation_values = correlation_matrix.values.copy()
            np.fill_diagonal(correlation_values, np.nan)

            if not np.isnan(correlation_values).all():
                avg_correlation = np.nanmean(correlation_values)

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Average Correlation", f"{avg_correlation:.3f}")

                with col2:
                    max_corr = np.nanmax(correlation_values)
                    st.metric("Highest Correlation", f"{max_corr:.3f}")

                with col3:
                    min_corr = np.nanmin(correlation_values)
                    st.metric("Lowest Correlation", f"{min_corr:.3f}")

    except Exception as e:
        logger.error(f"Error in correlation analysis: {e}")
        st.error(f"Error in correlation analysis: {e}")
        st.info("Please try selecting different sectors or refreshing the data.")


def main():
    """Main application function with error handling"""
    try:
        # Create header
        create_header()

        # Create sidebar and get configuration
        config = create_sidebar()

        # Load data with error handling
        data, collector = DashboardState.load_data(config['period'])

        if data is None or collector is None:
            st.error("Failed to load market data. Please check your internet connection and try again.")
            st.info(
                "**Troubleshooting Tips:**\n- Check your internet connection\n- Try a different time period\n- Refresh the page")
            return

        if data.empty:
            st.error("No data available for the selected time period. Please try a different period.")
            return

        # Initialize analyzer with error handling
        try:
            analyzer = PortfolioAnalyzer(data)
            analyzer.risk_free_rate = config['risk_free_rate']
        except Exception as e:
            st.error(f"Error initializing analyzer: {e}")
            return

        # Main dashboard tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "Portfolio Overview",
            "Technical Analysis",
            "Sector Analysis",
            "Correlation Matrix"
        ])

        # Portfolio Overview Tab
        with tab1:
            with st.container():
                show_portfolio_overview(analyzer, collector, config)

        # Technical Analysis Tab
        with tab2:
            with st.container():
                show_technical_analysis(data, collector, config)

        # Sector Analysis Tab
        with tab3:
            with st.container():
                show_sector_analysis(analyzer, collector, config)

        # Correlation Analysis Tab
        with tab4:
            with st.container():
                show_correlation_analysis(analyzer, collector, config)

        # Footer
        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Financial Dashboard v2.0**")

        with col2:
            st.markdown("Data refreshes every 5 minutes")

        with col3:
            if st.button("Export Report"):
                st.info("Export functionality coming soon!")

    except Exception as e:
        logger.error(f"Fatal error in main application: {e}")
        st.error("A critical error occurred. Please refresh the page.")

        with st.expander("Error Details"):
            st.code(str(e))
            st.info("If this error persists, please report it to the development team.")


if __name__ == "__main__":
    # Check for required dependencies
    required_packages = ['streamlit', 'pandas', 'numpy', 'plotly', 'yfinance']
    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)

    if missing_packages:
        st.error(f"Missing required packages: {', '.join(missing_packages)}")
        st.info("Please install missing packages: `pip install " + " ".join(missing_packages) + "`")
        st.stop()

    # Run the main application
    main()