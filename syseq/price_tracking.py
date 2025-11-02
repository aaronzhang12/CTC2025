#!/usr/bin/env python3
"""
Example: Price Tracking Integration
Shows how to use PriceTracker with the trading API
"""

import os
import time
from dotenv import load_dotenv
import requests
from price_tracker import PriceTracker


class TradingClient:
    """Simple trading API client"""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url
        self.headers = {"X-API-Key": api_key}

    def get_symbols(self):
        """Get all available symbols"""
        response = requests.get(
            f"{self.base_url}/api/v1/symbols",
            headers=self.headers
        )
        if response.status_code == 200:
            return response.json().get("symbols", [])
        return []

    def get_orderbook(self, symbol: str):
        """Get orderbook for a symbol"""
        response = requests.get(
            f"{self.base_url}/api/v1/orderbook/{symbol}",
            headers=self.headers
        )
        if response.status_code == 200:
            return response.json()
        return None


def main():
    """
    Main price tracking loop

    This demonstrates:
    1. Fetching symbols and their trading status
    2. Continuously tracking prices
    3. Detecting mean reversion and trend signals
    4. Handling when trading stops
    """

    # Configuration
    load_dotenv()

    CTC_API_KEY = os.getenv("CTC_API_KEY")
    CTC_BASE_URL = os.getenv("CTC_API_URL")

    # Initialize
    client = TradingClient(CTC_BASE_URL, CTC_API_KEY)
    tracker = PriceTracker(lookback_periods=1000, log_dir="price_history")

    print("=" * 60)
    print("Starting Price Tracker")
    print("=" * 60)

    # Get all symbols and their status
    print("\n[SETUP] Fetching available symbols...")
    symbols_info = client.get_symbols()

    if not symbols_info:
        print("[ERROR] Could not fetch symbols. Check API connection.")
        return

    # Track which symbols are tradable
    tradable_symbols = []
    for symbol_info in symbols_info:
        symbol = symbol_info.get("symbol")
        is_halted = symbol_info.get("trading_halted", False)

        tracker.set_trading_status(symbol, is_halted)

        if not is_halted:
            tradable_symbols.append(symbol)

    print(f"[SETUP] Found {len(tradable_symbols)} tradable symbols: {tradable_symbols}")

    # Main tracking loop
    print("\n[TRACKING] Starting price tracking loop...")
    print("Press Ctrl+C to stop\n")

    iteration = 0
    try:
        while True:
            iteration += 1
            timestamp = time.strftime("%H:%M:%S")

            # Fetch orderbook data for all symbols
            for symbol in tradable_symbols:
                # Check if trading is still active
                if not tracker.is_trading_active(symbol):
                    continue

                orderbook = client.get_orderbook(symbol)
                if orderbook:
                    # Update price tracker
                    tracker.update_from_orderbook(symbol, orderbook)

                    # Check if trading was halted
                    if orderbook.get("trading_halted"):
                        tracker.set_trading_status(symbol, True)

            # Every 10 iterations, analyze signals
            if iteration % 10 == 0:
                print(f"\n[{timestamp}] === Analysis (Iteration {iteration}) ===")

                for symbol in tradable_symbols:
                    if not tracker.is_trading_active(symbol):
                        continue

                    # Get statistics
                    stats = tracker.get_statistics(symbol, window=100)
                    if not stats or stats.count < 20:
                        continue

                    # Get signals
                    mr_signal, z_score = tracker.detect_mean_reversion_signal(
                        symbol, z_threshold=2.0, window=100
                    )
                    trend_signal, slope = tracker.detect_trend_signal(
                        symbol, slope_threshold=0.01, window=100
                    )

                    # Display
                    print(f"\n{symbol}:")
                    print(f"  Price: ${stats.current:.2f} (mean: ${stats.mean:.2f}, vol: {stats.volatility:.2f}%)")
                    print(f"  Mean Reversion: {mr_signal} (z={z_score:.2f})")
                    print(f"  Trend: {trend_signal} (slope={slope:.4f})")

                    # Example: Trading logic based on signals
                    if mr_signal == "BUY" and trend_signal == "BUY":
                        print(f"  >>> STRONG BUY signal (both strategies agree)")
                    elif mr_signal == "SELL" and trend_signal == "SELL":
                        print(f"  >>> STRONG SELL signal (both strategies agree)")
                    elif mr_signal != "HOLD" or trend_signal != "HOLD":
                        print(f"  >>> Mixed signals (strategies disagree)")

            # Every 100 iterations, print summary
            if iteration % 100 == 0:
                print(f"\n[{timestamp}] === Summary ===")
                summary = tracker.get_summary()
                print(f"Total symbols tracked: {summary['total_symbols']}")
                for sym, info in summary['symbols'].items():
                    status = "ACTIVE" if info['trading_active'] else "HALTED"
                    print(f"  {sym}: {info['data_points']} points, {status}")

                # Export to CSV
                export_path = f"prices_{time.strftime('%Y%m%d_%H%M%S')}.csv"
                tracker.export_for_analysis(export_path)

            # Sleep before next iteration
            time.sleep(1)  # Adjust polling frequency as needed

    except KeyboardInterrupt:
        print("\n\n[SHUTDOWN] Stopping price tracker...")

    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")

    finally:
        # Final summary
        print("\n" + "=" * 60)
        print("Final Summary")
        print("=" * 60)
        summary = tracker.get_summary()
        for sym, info in summary['symbols'].items():
            print(f"{sym}: {info['data_points']} data points collected")

        # Export final data
        final_export = f"prices_final_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        tracker.export_for_analysis(final_export)
        print(f"\nData exported to: {final_export}")
        print(f"Session log: {tracker.session_file}")


if __name__ == "__main__":
    main()