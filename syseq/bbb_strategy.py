#!/usr/bin/env python3
"""
BBB (Beacon Bioenergy) - Oil Price Inverse Correlation Strategy

Strategy: Trade based on oil price changes with lag anticipation
- BBB inversely correlated with oil
- Price response is delayed and smoothed
- Trade immediately when oil price changes, anticipate BBB movement
"""

from typing import List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime


@dataclass
class Signal:
    """Trading signal for a security"""
    symbol: str
    direction: str  # "buy", "sell", or "hold"
    strength: float  # 0-1, confidence in the signal
    price_target: Optional[float]
    quantity: int
    reason: str  # Explanation for the signal


class BBBStrategy:
    """
    BBB (Beacon Bioenergy) - Oil Price Inverse Correlation Strategy

    Every two days, a synthetic oil price is broadcast.
    BBB's fair value is inversely correlated with oil prices, with a lag.
    Price responses are smoothed over a short time window.
    """

    def __init__(self, lag_periods: int = 3):
        self.last_oil_price: Optional[float] = None
        self.oil_price_history: List[Tuple[datetime, float]] = []
        self.lag_periods = lag_periods  # Expected lag in time periods
        self.position = 0

    def update_oil_price(self, new_oil_price: float, timestamp: datetime):
        """Update oil price history"""
        self.oil_price_history.append((timestamp, new_oil_price))

        # Keep only recent history (last 10 updates)
        if len(self.oil_price_history) > 10:
            self.oil_price_history = self.oil_price_history[-10:]

        self.last_oil_price = new_oil_price

    def generate_signal(
        self,
        oil_price: float,
        current_bbb_price: float,
        timestamp: datetime,
        position: int = 0
    ) -> Optional[Signal]:
        """
        Generate signal based on oil price change

        Args:
            oil_price: New oil price
            current_bbb_price: Current BBB price
            timestamp: Current timestamp
            position: Current BBB position

        Returns:
            Signal if action needed
        """
        # Update price history
        self.update_oil_price(oil_price, timestamp)

        if len(self.oil_price_history) < 2:
            return None

        # Calculate oil price change
        prev_oil = self.oil_price_history[-2][1]
        oil_change = (oil_price - prev_oil) / prev_oil

        # BBB is INVERSELY correlated with oil
        # If oil UP → BBB should go DOWN
        # If oil DOWN → BBB should go UP
        expected_bbb_change = -oil_change  # Inverse relationship

        # Calculate signal strength based on magnitude of oil change
        strength = min(0.9, abs(oil_change) * 10)  # Scale oil change to strength

        if expected_bbb_change > 0.02:  # Expect BBB to rise > 2%
            # Oil dropped significantly → BBB should rise
            quantity = min(100, int(abs(oil_change) * 500))

            return Signal(
                symbol="BBB",
                direction="buy",
                strength=strength,
                price_target=current_bbb_price * (1 + expected_bbb_change * 0.8),
                quantity=quantity,
                reason=f"Oil price dropped {oil_change*100:.1f}%, BBB should rise (inverse correlation)"
            )

        elif expected_bbb_change < -0.02:  # Expect BBB to fall > 2%
            # Oil rose significantly → BBB should fall
            quantity = min(100, int(abs(oil_change) * 500))

            return Signal(
                symbol="BBB",
                direction="sell",
                strength=strength,
                price_target=current_bbb_price * (1 + expected_bbb_change * 0.8),
                quantity=quantity,
                reason=f"Oil price rose {oil_change*100:.1f}%, BBB should fall (inverse correlation)"
            )

        return None