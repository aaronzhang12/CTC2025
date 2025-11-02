#!/usr/bin/env python3
"""
AAA (Aurora Aerospace Applications) - Procurement Report Strategy

Strategy: Parse procurement reports and trade based on:
- Whether AAA is mentioned
- Contract magnitude indicators
- Sentiment analysis
"""

import re
from typing import Dict, Optional
from dataclasses import dataclass


@dataclass
class Signal:
    """Trading signal for a security"""
    symbol: str
    direction: str  # "buy", "sell", or "hold"
    strength: float  # 0-1, confidence in the signal
    price_target: Optional[float]
    quantity: int
    reason: str  # Explanation for the signal


class AAAStrategy:
    """
    AAA (Aurora Aerospace Applications) - Procurement Report Strategy

    Once per trading day, a classified procurement report is released.
    AAA's fair value adjusts sharply based on whether it is named and contract magnitude.
    """

    def __init__(self):
        self.last_report_time = None
        self.position = 0

        # Keywords indicating AAA involvement
        self.positive_keywords = [
            "AAA", "Aurora Aerospace", "Aurora",
            "selected", "awarded", "chosen", "winner",
            "major contract", "significant deal", "billion",
            "approved", "secured"
        ]

        self.negative_keywords = [
            "rejected", "declined", "lost", "unsuccessful",
            "competitor", "alternative supplier", "not selected"
        ]

        # Contract size indicators
        self.magnitude_keywords = {
            "billion": 1000,
            "major": 500,
            "significant": 300,
            "substantial": 200,
            "large": 100,
            "moderate": 50,
            "small": 20
        }

    def extract_numerical_magnitude(self, text: str) -> float:
        """
        Extract numerical magnitude from news text using fast regex patterns
        Returns percentage change expected (0.0 to 1.0 scale)

        Speed: <1ms (much faster than LLM API which takes 300-1300ms)
        """
        text_upper = text.upper()

        # Pattern 1: Direct percentage: "5%", "10 percent", "rises 8%"
        pct_match = re.search(r'(\d+\.?\d*)\s*%|(\d+\.?\d*)\s*PERCENT', text_upper)
        if pct_match:
            pct = float(pct_match.group(1) or pct_match.group(2))
            return pct / 100.0  # Convert to decimal

        # Pattern 2: Dollar amounts: "$2.5B", "$500M", "5 billion dollars"
        dollar_match = re.search(r'\$\s*(\d+\.?\d*)\s*([BM])|(\d+\.?\d*)\s*(BILLION|MILLION)\s*DOLLAR', text_upper)
        if dollar_match:
            value = float(dollar_match.group(1) or dollar_match.group(3))
            unit = (dollar_match.group(2) or dollar_match.group(4) or "").upper()

            # Scale: $1B contract ≈ 5-10% price impact, $1M ≈ 0.1%
            if 'B' in unit:
                return min(0.15, value * 0.05)  # Cap at 15%
            elif 'M' in unit:
                return min(0.05, value * 0.001)  # Cap at 5%

        # Pattern 3: "increase/decrease by X" or "up/down X points"
        change_match = re.search(r'(INCREASE|DECREASE|UP|DOWN|RISE|FALL).*?(\d+\.?\d*)', text_upper)
        if change_match:
            direction = change_match.group(1)
            value = float(change_match.group(2))

            # Assume it's a percentage if < 100, otherwise points
            if value < 100:
                return value / 100.0
            else:
                # Convert points to approximate percentage (context-dependent)
                return min(0.1, value / 1000)

        # Pattern 4: Words indicating magnitude with numbers nearby
        mag_match = re.search(r'(MAJOR|SIGNIFICANT|SUBSTANTIAL|LARGE).*?(\d+)', text_upper)
        if mag_match:
            magnitude_word = mag_match.group(1)
            number = float(mag_match.group(2))

            # Scale based on magnitude word
            base_impact = {
                'MAJOR': 0.08,
                'SIGNIFICANT': 0.05,
                'SUBSTANTIAL': 0.04,
                'LARGE': 0.03
            }.get(magnitude_word, 0.02)

            return min(0.15, base_impact * (1 + number / 100))

        # Default: look for any number that might indicate magnitude
        any_number = re.search(r'(\d+\.?\d*)', text)
        if any_number:
            num = float(any_number.group(1))
            if num < 100:
                return num / 100.0  # Assume percentage
            else:
                return min(0.05, num / 1000)  # Assume dollar value in millions

        return 0.0  # No numerical indication found

    def parse_procurement_report(self, report_text: str) -> Dict[str, any]:
        """
        Parse procurement report for AAA-relevant information

        Args:
            report_text: The procurement report text

        Returns:
            Dict with parsed information
        """
        report_text_upper = report_text.upper()

        # Check if AAA is mentioned
        aaa_mentioned = any(kw.upper() in report_text_upper for kw in
                           ["AAA", "AURORA AEROSPACE", "AURORA"])

        # Calculate sentiment score
        positive_count = sum(1 for kw in self.positive_keywords
                           if kw.upper() in report_text_upper)
        negative_count = sum(1 for kw in self.negative_keywords
                           if kw.upper() in report_text_upper)

        # Estimate contract magnitude using keywords (legacy method)
        magnitude = 0
        for keyword, value in self.magnitude_keywords.items():
            if keyword.upper() in report_text_upper:
                magnitude = max(magnitude, value)

        # Extract numerical magnitude from text (NEW: fast regex-based)
        numerical_magnitude = self.extract_numerical_magnitude(report_text)

        # Overall sentiment: -1 (very negative) to +1 (very positive)
        if positive_count + negative_count > 0:
            sentiment = (positive_count - negative_count) / (positive_count + negative_count)
        else:
            sentiment = 0

        return {
            "aaa_mentioned": aaa_mentioned,
            "sentiment": sentiment,
            "magnitude": magnitude,
            "numerical_magnitude": numerical_magnitude,  # NEW: actual % change expected
            "positive_signals": positive_count,
            "negative_signals": negative_count,
            "raw_text": report_text
        }

    def generate_signal(
        self,
        report: Dict[str, any],
        current_price: float,
        position: int = 0
    ) -> Optional[Signal]:
        """
        Generate trading signal based on procurement report

        Args:
            report: Parsed procurement report
            current_price: Current AAA price
            position: Current position in AAA

        Returns:
            Signal if action needed, None otherwise
        """
        if not report["aaa_mentioned"]:
            # AAA not mentioned - neutral/slightly negative
            if position > 0:
                return Signal(
                    symbol="AAA",
                    direction="sell",
                    strength=0.3,
                    price_target=current_price * 0.98,  # Expect 2% decline
                    quantity=min(abs(position), 50),
                    reason="AAA not mentioned in procurement report"
                )
            return None

        # AAA is mentioned - trade based on sentiment and magnitude
        sentiment = report["sentiment"]
        magnitude = report["magnitude"]
        numerical_magnitude = report.get("numerical_magnitude", 0)

        # Use numerical magnitude if available (more accurate), otherwise use keyword magnitude
        expected_move = numerical_magnitude if numerical_magnitude > 0 else (magnitude / 1000)

        if sentiment > 0.3 and (numerical_magnitude > 0.02 or magnitude > 100):
            # Strong positive signal
            strength = min(0.9, sentiment + expected_move)
            quantity = min(100, int(expected_move * 1000))  # Scale by expected % move

            # Calculate price target based on numerical magnitude
            price_target = current_price * (1 + expected_move) if expected_move > 0 else current_price * 1.05

            return Signal(
                symbol="AAA",
                direction="buy",
                strength=strength,
                price_target=price_target,
                quantity=quantity,
                reason=f"Positive report (sentiment={sentiment:.2f}, expected_move={expected_move*100:.1f}%)"
            )

        elif sentiment < -0.3:
            # Negative signal
            strength = min(0.9, abs(sentiment))
            quantity = min(100, 50 + int(abs(sentiment) * 50))

            # Calculate price target for negative news
            price_target = current_price * (1 - expected_move) if expected_move > 0 else current_price * 0.95

            return Signal(
                symbol="AAA",
                direction="sell",
                strength=strength,
                price_target=price_target,
                quantity=quantity,
                reason=f"Negative report (sentiment={sentiment:.2f}, expected_move={-expected_move*100:.1f}%)"
            )

        return None