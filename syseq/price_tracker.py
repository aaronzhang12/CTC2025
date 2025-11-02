#!/usr/bin/env python3
"""
Price Tracker for Trading Algorithms
Tracks price history over time for mean reversion and trend following strategies
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import deque, defaultdict
from dataclasses import dataclass, asdict
import threading
import numpy as np


@dataclass
class PricePoint:
    """Single price observation"""
    timestamp: str
    symbol: str
    bid: Optional[float]
    ask: Optional[float]
    mid: Optional[float]
    spread: Optional[float]
    volume_bid: int = 0
    volume_ask: int = 0


@dataclass
class PriceStats:
    """Statistical metrics for price analysis"""
    symbol: str
    count: int
    mean: float
    std: float
    min: float
    max: float
    current: float
    z_score: float  # For mean reversion
    trend_slope: float  # For trend following
    volatility: float


class PriceTracker:
    """
    Tracks price history for all tradable symbols

    Features:
    - Thread-safe price storage
    - Configurable lookback window
    - Statistical analysis (mean, std, z-score, trend)
    - Trading halt detection
    - Persistent storage to disk
    """

    def __init__(self,
                 lookback_periods: int = 1000,
                 log_dir: str = "price_history"):
        """
        Initialize price tracker

        Args:
            lookback_periods: Number of price points to keep in memory per symbol
            log_dir: Directory to store price history files
        """
        self.lookback_periods = lookback_periods
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

        # Price history: symbol -> deque of PricePoint
        self.price_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=lookback_periods)
        )

        # Trading status tracking
        self.trading_halted: Dict[str, bool] = {}
        self.last_update: Dict[str, datetime] = {}

        # Thread lock for thread-safe operations
        self.lock = threading.Lock()

        # Session log file
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_file = os.path.join(log_dir, f"prices_{session_id}.jsonl")

        print(f"[PRICE_TRACKER] Initialized with lookback={lookback_periods}")
        print(f"[PRICE_TRACKER] Logging to {self.session_file}")

    def update_price(self,
                     symbol: str,
                     bid: Optional[float] = None,
                     ask: Optional[float] = None,
                     volume_bid: int = 0,
                     volume_ask: int = 0):
        """
        Record a new price observation

        Args:
            symbol: Security symbol
            bid: Best bid price
            ask: Best ask price
            volume_bid: Volume at best bid
            volume_ask: Volume at best ask
        """
        timestamp = datetime.now().isoformat()

        # Calculate mid price and spread
        mid = None
        spread = None
        if bid is not None and ask is not None:
            mid = (bid + ask) / 2.0
            spread = ask - bid

        price_point = PricePoint(
            timestamp=timestamp,
            symbol=symbol,
            bid=bid,
            ask=ask,
            mid=mid,
            spread=spread,
            volume_bid=volume_bid,
            volume_ask=volume_ask
        )

        with self.lock:
            self.price_history[symbol].append(price_point)
            self.last_update[symbol] = datetime.now()

        # Write to disk
        self._write_to_file(price_point)

    def update_from_orderbook(self, symbol: str, orderbook_data: Dict):
        """
        Update price from orderbook API response

        Args:
            symbol: Security symbol
            orderbook_data: Orderbook data from API (with 'bids' and 'asks')
        """
        bid = None
        ask = None
        volume_bid = 0
        volume_ask = 0

        # Extract best bid
        if orderbook_data.get('bids') and len(orderbook_data['bids']) > 0:
            best_bid = orderbook_data['bids'][0]
            bid = best_bid.get('price')
            volume_bid = best_bid.get('size', 0)

        # Extract best ask
        if orderbook_data.get('asks') and len(orderbook_data['asks']) > 0:
            best_ask = orderbook_data['asks'][0]
            ask = best_ask.get('price')
            volume_ask = best_ask.get('size', 0)

        self.update_price(symbol, bid, ask, volume_bid, volume_ask)

    def set_trading_status(self, symbol: str, is_halted: bool):
        """
        Update trading status for a symbol

        Args:
            symbol: Security symbol
            is_halted: True if trading is halted, False otherwise
        """
        with self.lock:
            old_status = self.trading_halted.get(symbol, False)
            self.trading_halted[symbol] = is_halted

            if old_status != is_halted:
                status_msg = "HALTED" if is_halted else "ACTIVE"
                print(f"[PRICE_TRACKER] {symbol} trading status: {status_msg}")

    def is_trading_active(self, symbol: str) -> bool:
        """
        Check if trading is active for a symbol

        Args:
            symbol: Security symbol

        Returns:
            True if trading is active, False if halted
        """
        with self.lock:
            return not self.trading_halted.get(symbol, False)

    def get_price_history(self, symbol: str, limit: Optional[int] = None) -> List[PricePoint]:
        """
        Get price history for a symbol

        Args:
            symbol: Security symbol
            limit: Maximum number of points to return (most recent first)

        Returns:
            List of PricePoint objects
        """
        with self.lock:
            history = list(self.price_history[symbol])
            if limit:
                history = history[-limit:]
            return history

    def get_mid_prices(self, symbol: str, limit: Optional[int] = None) -> np.ndarray:
        """
        Get mid prices as numpy array for analysis

        Args:
            symbol: Security symbol
            limit: Maximum number of points

        Returns:
            Numpy array of mid prices
        """
        history = self.get_price_history(symbol, limit)
        mid_prices = [p.mid for p in history if p.mid is not None]
        return np.array(mid_prices)

    def get_statistics(self, symbol: str, window: Optional[int] = None) -> Optional[PriceStats]:
        """
        Calculate statistical metrics for a symbol

        Args:
            symbol: Security symbol
            window: Lookback window (None = use all available data)

        Returns:
            PriceStats object or None if insufficient data
        """
        mid_prices = self.get_mid_prices(symbol, window)

        if len(mid_prices) < 2:
            return None

        current_price = mid_prices[-1]
        mean = np.mean(mid_prices)
        std = np.std(mid_prices)

        # Z-score for mean reversion (how many std devs from mean)
        z_score = (current_price - mean) / std if std > 0 else 0.0

        # Linear regression slope for trend detection
        if len(mid_prices) >= 2:
            x = np.arange(len(mid_prices))
            coeffs = np.polyfit(x, mid_prices, 1)
            trend_slope = coeffs[0]  # Slope of linear fit
        else:
            trend_slope = 0.0

        # Volatility (std as % of mean)
        volatility = (std / mean * 100) if mean > 0 else 0.0

        return PriceStats(
            symbol=symbol,
            count=len(mid_prices),
            mean=float(mean),
            std=float(std),
            min=float(np.min(mid_prices)),
            max=float(np.max(mid_prices)),
            current=float(current_price),
            z_score=float(z_score),
            trend_slope=float(trend_slope),
            volatility=float(volatility)
        )

    def detect_mean_reversion_signal(self,
                                     symbol: str,
                                     z_threshold: float = 2.0,
                                     window: Optional[int] = None) -> Tuple[str, float]:
        """
        Detect mean reversion trading signal

        Args:
            symbol: Security symbol
            z_threshold: Z-score threshold for signal (typically 1.5-2.5)
            window: Lookback window for statistics

        Returns:
            Tuple of (signal, z_score) where signal is "BUY", "SELL", or "HOLD"
        """
        stats = self.get_statistics(symbol, window)

        if stats is None:
            return ("HOLD", 0.0)

        # Mean reversion logic:
        # - If price is significantly below mean (z < -threshold), expect reversion up -> BUY
        # - If price is significantly above mean (z > threshold), expect reversion down -> SELL
        if stats.z_score < -z_threshold:
            return ("BUY", stats.z_score)
        elif stats.z_score > z_threshold:
            return ("SELL", stats.z_score)
        else:
            return ("HOLD", stats.z_score)

    def detect_trend_signal(self,
                           symbol: str,
                           slope_threshold: float = 0.01,
                           window: Optional[int] = None) -> Tuple[str, float]:
        """
        Detect trend following trading signal

        Args:
            symbol: Security symbol
            slope_threshold: Minimum slope to consider a trend
            window: Lookback window for statistics

        Returns:
            Tuple of (signal, slope) where signal is "BUY", "SELL", or "HOLD"
        """
        stats = self.get_statistics(symbol, window)

        if stats is None:
            return ("HOLD", 0.0)

        # Trend following logic:
        # - Positive slope -> uptrend -> BUY
        # - Negative slope -> downtrend -> SELL
        if stats.trend_slope > slope_threshold:
            return ("BUY", stats.trend_slope)
        elif stats.trend_slope < -slope_threshold:
            return ("SELL", stats.trend_slope)
        else:
            return ("HOLD", stats.trend_slope)

    def get_all_symbols(self) -> List[str]:
        """
        Get list of all tracked symbols

        Returns:
            List of symbol strings
        """
        with self.lock:
            return list(self.price_history.keys())

    def get_summary(self) -> Dict:
        """
        Get summary of tracked data

        Returns:
            Dictionary with summary statistics
        """
        with self.lock:
            summary = {
                "total_symbols": len(self.price_history),
                "lookback_periods": self.lookback_periods,
                "session_file": self.session_file,
                "symbols": {}
            }

            for symbol, history in self.price_history.items():
                summary["symbols"][symbol] = {
                    "data_points": len(history),
                    "trading_active": not self.trading_halted.get(symbol, False),
                    "last_update": self.last_update.get(symbol, datetime.now()).isoformat()
                }

            return summary

    def _write_to_file(self, price_point: PricePoint):
        """Write price point to disk (JSONL format)"""
        try:
            with open(self.session_file, 'a') as f:
                f.write(json.dumps(asdict(price_point)) + '\n')
        except Exception as e:
            print(f"[PRICE_TRACKER ERROR] Failed to write to file: {e}")

    @staticmethod
    def load_from_file(filepath: str) -> Dict[str, List[PricePoint]]:
        """
        Load price history from log file

        Args:
            filepath: Path to JSONL log file

        Returns:
            Dict of symbol -> List[PricePoint]
        """
        history: Dict[str, List[PricePoint]] = defaultdict(list)

        try:
            with open(filepath, 'r') as f:
                for line in f:
                    data = json.loads(line)
                    price_point = PricePoint(**data)
                    history[price_point.symbol].append(price_point)

            total_points = sum(len(v) for v in history.values())
            print(f"[PRICE_TRACKER] Loaded {total_points} price points from {filepath}")
            return dict(history)

        except Exception as e:
            print(f"[PRICE_TRACKER ERROR] Failed to load {filepath}: {e}")
            return {}

    def export_for_analysis(self, output_path: str):
        """
        Export price history to CSV for external analysis

        Args:
            output_path: Path to output CSV file
        """
        import csv

        with self.lock:
            with open(output_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'symbol', 'bid', 'ask', 'mid', 'spread'])

                for symbol, history in self.price_history.items():
                    for point in history:
                        writer.writerow([
                            point.timestamp,
                            point.symbol,
                            point.bid,
                            point.ask,
                            point.mid,
                            point.spread
                        ])

        print(f"[PRICE_TRACKER] Exported to {output_path}")


# Example usage and testing
if __name__ == "__main__":
    # Create tracker
    tracker = PriceTracker(lookback_periods=100)

    # Simulate some price updates
    print("\n=== Simulating price updates ===")
    symbols = ["AAA", "BBB", "CCC", "ETF"]

    # Generate fake price data with trends
    import random
    base_prices = {"AAA": 100.0, "BBB": 50.0, "CCC": 75.0, "ETF": 75.0}

    for i in range(50):
        for symbol in symbols:
            # Add some random walk
            base_prices[symbol] += random.gauss(0, 0.5)

            bid = base_prices[symbol] - random.uniform(0.01, 0.1)
            ask = base_prices[symbol] + random.uniform(0.01, 0.1)

            tracker.update_price(symbol, bid, ask)

    # Test statistics
    print("\n=== Price Statistics ===")
    for symbol in symbols:
        stats = tracker.get_statistics(symbol)
        if stats:
            print(f"\n{symbol}:")
            print(f"  Current: ${stats.current:.2f}")
            print(f"  Mean: ${stats.mean:.2f}")
            print(f"  Std: ${stats.std:.2f}")
            print(f"  Z-score: {stats.z_score:.2f}")
            print(f"  Trend slope: {stats.trend_slope:.4f}")
            print(f"  Volatility: {stats.volatility:.2f}%")

    # Test trading signals
    print("\n=== Mean Reversion Signals ===")
    for symbol in symbols:
        signal, z = tracker.detect_mean_reversion_signal(symbol, z_threshold=1.5)
        print(f"{symbol}: {signal} (z={z:.2f})")

    print("\n=== Trend Following Signals ===")
    for symbol in symbols:
        signal, slope = tracker.detect_trend_signal(symbol, slope_threshold=0.01)
        print(f"{symbol}: {signal} (slope={slope:.4f})")

    # Test trading halt
    print("\n=== Testing Trading Halt ===")
    tracker.set_trading_status("AAA", True)
    print(f"AAA trading active: {tracker.is_trading_active('AAA')}")
    print(f"BBB trading active: {tracker.is_trading_active('BBB')}")

    # Summary
    print("\n=== Summary ===")
    summary = tracker.get_summary()
    print(json.dumps(summary, indent=2))

    # Export
    print("\n=== Export ===")
    tracker.export_for_analysis("test_prices.csv")
