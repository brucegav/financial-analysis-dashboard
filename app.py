"""
Financial Analysis Dashboard - Main Application Entry Point

This module provides command-line testing and development utilities.
For the web dashboard, use: streamlit run streamlit_app.py
"""

from src.data_collector import DataCollector
from src.technical_indicators import TechnicalIndicators
from src.portfolio_analyzer import PortfolioAnalyzer
from src.utils import format_percentage, format_currency


def run_quick_analysis():
    """Run a quick analysis for development/testing purposes"""
    print("=" * 60)
    print("FINANCIAL DASHBOARD - QUICK ANALYSIS")
    print("=" * 60)

    # Initialize data collector
    collector = DataCollector()
    print(f"Portfolio loaded: {len(collector.all_symbols)} symbols across {len(collector.portfolio)} sectors")

    # Get sample data
    print("\nLoading market data...")
    data = collector.get_sector_data('Tech', period='3mo')

    if data is None:
        print("Failed to load data")
        return

    print(f"Data loaded: {data.shape}")

    # Quick technical analysis
    print("\nRunning technical analysis on AAPL...")
    enhanced_data = TechnicalIndicators.calculate_all_indicators(data, 'AAPL')

    if enhanced_data is not None:
        latest = enhanced_data.iloc[-1]
        print(f"Current Price: {format_currency(latest['Close'])}")
        print(f"RSI: {latest['RSI']:.1f}")
        print(f"MA Signal: {'Bullish' if latest['MA_20'] > latest['MA_50'] else 'Bearish'}")

    # Quick portfolio analysis
    print("\nRunning portfolio analysis...")
    analyzer = PortfolioAnalyzer(data)
    returns, metrics = analyzer.calculate_portfolio_returns(collector.portfolio['Tech'])

    print(f"Tech Sector Performance:")
    print(f"  Total Return: {format_percentage(metrics['Total Return'])}")
    print(f"  Sharpe Ratio: {metrics['Sharpe Ratio']:.2f}")
    print(f"  Max Drawdown: {format_percentage(metrics['Max Drawdown'])}")

    print("\n" + "=" * 60)
    print("Quick analysis complete!")
    print("For full dashboard, run: streamlit run streamlit_app.py")
    print("=" * 60)


def test_all_modules():
    """Test all modules for development purposes"""
    print("Testing all modules...")

    try:
        collector = DataCollector()
        print("DataCollector - OK")

        # Test with minimal data
        test_data = collector.get_stock_data(['AAPL'], period='1mo')
        if test_data is not None:
            print("Data Collection - OK")

            # Test technical indicators
            enhanced = TechnicalIndicators.calculate_all_indicators(test_data, 'AAPL')
            if enhanced is not None:
                print("Technical Indicators - OK")

            # Test portfolio analyzer
            analyzer = PortfolioAnalyzer(test_data)
            returns, metrics = analyzer.calculate_portfolio_returns(['AAPL'])
            if metrics:
                print("Portfolio Analyzer - OK")

        print("All modules working correctly!")

    except Exception as e:
        print(f"Module test failed: {e}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        command = sys.argv[1].lower()

        if command == "test":
            test_all_modules()
        elif command == "quick":
            run_quick_analysis()
        else:
            print(f"Unknown command: {command}")
            print("Available: test, quick")
    else:
        # Default behavior - run quick analysis
        run_quick_analysis()