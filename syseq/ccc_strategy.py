#!/usr/bin/env python3
"""
CCC (Continental Cargo Corp.) - GTI Momentum Strategy

Strategy: Trade based on GTI trends
- Higher GTI → CCC rises
- Sustained growth → continue long
- Disruptions → short
"""

from typing import List, Optional, Dict, Tuple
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


class CCCStrategy:
    """
    CCC (Continental Cargo Corp.) - GTI Momentum Strategy

    Every two days, a Global Throughput Index (GTI) is released.
    Higher GTI values indicate increased logistics activity.
    CCC's fair value rises with sustained GTI growth and declines with disruptions.
    """

    def __init__(self):
        self.gti_history: List[Tuple[datetime, float]] = []
        self.position = 0

    def update_gti(self, gti_value: float, timestamp: datetime):
        """Update GTI history"""
        self.gti_history.append((timestamp, gti_value))

        # Keep only recent history (last 10 updates)
        if len(self.gti_history) > 10:
            self.gti_history = self.gti_history[-10:]

    def calculate_trend(self) -> Dict[str, float]:
        """
        Calculate GTI trend metrics

        Returns:
            Dict with trend, momentum, volatility
        """
        if len(self.gti_history) < 3:
            return {"trend": 0, "momentum": 0, "volatility": 0}

        # Get recent GTI values
        recent_gtis = [gti for _, gti in self.gti_history[-5:]]

        # Calculate trend (simple linear regression slope)
        n = len(recent_gtis)
        x = list(range(n))
        x_mean = sum(x) / n
        y_mean = sum(recent_gtis) / n

        numerator = sum((x[i] - x_mean) * (recent_gtis[i] - y_mean) for i in range(n))
        denominator = sum((x[i] - x_mean) ** 2 for i in range(n))

        trend = numerator / denominator if denominator != 0 else 0

        # Calculate momentum (rate of change)
        if len(self.gti_history) >= 2:
            prev_gti = self.gti_history[-2][1]
            curr_gti = self.gti_history[-1][1]
            momentum = (curr_gti - prev_gti) / prev_gti if prev_gti != 0 else 0
        else:
            momentum = 0

        # Calculate volatility (std dev of changes)
        if len(recent_gtis) >= 2:
            changes = [(recent_gtis[i] - recent_gtis[i-1]) / recent_gtis[i-1]
                      for i in range(1, len(recent_gtis)) if recent_gtis[i-1] != 0]
            volatility = (sum(c**2 for c in changes) / len(changes)) ** 0.5 if changes else 0
        else:
            volatility = 0

        return {
            "trend": trend,
            "momentum": momentum,
            "volatility": volatility
        }

    def generate_signal(
        self,
        gti_value: float,
        current_ccc_price: float,
        timestamp: datetime,
        position: int = 0
    ) -> Optional[Signal]:
        """
        Generate signal based on GTI trend

        Args:
            gti_value: New GTI value
            current_ccc_price: Current CCC price
            timestamp: Current timestamp
            position: Current CCC position

        Returns:
            Signal if action needed
        """
        # Update GTI history
        self.update_gti(gti_value, timestamp)

        # Calculate trend metrics
        metrics = self.calculate_trend()
        trend = metrics["trend"]
        momentum = metrics["momentum"]

        # Strong uptrend + positive momentum → Buy
        if trend > 0.5 and momentum > 0.03:
            strength = min(0.9, abs(trend) * 0.5 + abs(momentum) * 5)
            quantity = min(100, int(abs(momentum) * 500))

            return Signal(
                symbol="CCC",
                direction="buy",
                strength=strength,
                price_target=current_ccc_price * (1 + momentum * 0.8),
                quantity=quantity,
                reason=f"GTI uptrend (trend={trend:.2f}, momentum={momentum*100:.1f}%)"
            )

        # Strong downtrend + negative momentum → Sell
        elif trend < -0.5 and momentum < -0.03:
            strength = min(0.9, abs(trend) * 0.5 + abs(momentum) * 5)
            quantity = min(100, int(abs(momentum) * 500))

            return Signal(
                symbol="CCC",
                direction="sell",
                strength=strength,
                price_target=current_ccc_price * (1 + momentum * 0.8),
                quantity=quantity,
                reason=f"GTI downtrend (trend={trend:.2f}, momentum={momentum*100:.1f}%)"
            )

        # Consolidation or reversal → Hold or reduce position
        elif abs(trend) < 0.2 and abs(position) > 0:
            return Signal(
                symbol="CCC",
                direction="sell" if position > 0 else "buy",
                strength=0.3,
                price_target=current_ccc_price,
                quantity=min(abs(position), 30),
                reason=f"GTI consolidating, reducing position (trend={trend:.2f})"
            )

        return None