#!/usr/bin/env python3
"""
ETF Arbitrage Strategy for Cornell Trading Competition

The ETF is composed of 1 unit each of AAA, BBB, and CCC.
This strategy exploits mispricings between the ETF and its components.
"""

from typing import Optional, Dict, List, Any
from dataclasses import dataclass


@dataclass
class OrderBookSnapshot:
    """Snapshot of bid/ask prices for a symbol"""
    symbol: str
    best_bid: Optional[float]
    best_ask: Optional[float]
    bid_size: int = 0
    ask_size: int = 0

    @property
    def mid_price(self) -> Optional[float]:
        """Calculate mid price if both bid and ask exist"""
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2
        return None

    @property
    def spread(self) -> Optional[float]:
        """Calculate bid-ask spread"""
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None


@dataclass
class ArbitrageOpportunity:
    """Represents an ETF arbitrage opportunity"""
    direction: str  # "buy_etf" or "sell_etf"
    etf_price: float
    basket_price: float
    mispricing: float
    quantity: int
    expected_profit: float

    def __repr__(self):
        return (f"ArbitrageOpportunity({self.direction}, "
                f"mispricing=${self.mispricing:.2f}, "
                f"qty={self.quantity}, profit=${self.expected_profit:.2f})")


class ETFArbitrage:
    """
    ETF Arbitrage Strategy

    Monitors the relationship: ETF = AAA + BBB + CCC
    When ETF is mispriced relative to components, executes arbitrage trades.
    """

    COMPONENTS = ["AAA", "BBB", "CCC"]
    ETF_SYMBOL = "ETF"

    def __init__(
        self,
        threshold: float = 0.05,
        max_position: int = 500,
        min_profit: float = 0.10
    ):
        """
        Initialize ETF arbitrage strategy

        Args:
            threshold: Minimum mispricing (in $) to trigger arbitrage
            max_position: Maximum position size per security (competition limit)
            min_profit: Minimum expected profit per share to execute
        """
        self.threshold = threshold
        self.max_position = max_position
        self.min_profit = min_profit

        # Track current positions
        self.positions: Dict[str, int] = {
            "AAA": 0,
            "BBB": 0,
            "CCC": 0,
            "ETF": 0
        }

    def update_positions(self, positions: Dict[str, int]) -> None:
        """Update current position tracking"""
        self.positions.update(positions)

    def calculate_basket_value(
        self,
        order_books: Dict[str, OrderBookSnapshot],
        side: str = "mid"
    ) -> Optional[float]:
        """
        Calculate the theoretical value of the ETF basket (AAA + BBB + CCC)

        Args:
            order_books: Dict mapping symbol to OrderBookSnapshot
            side: "mid", "bid" (for selling), or "ask" (for buying)

        Returns:
            Sum of component prices, or None if any price is missing
        """
        total = 0.0

        for symbol in self.COMPONENTS:
            if symbol not in order_books:
                return None

            ob = order_books[symbol]

            if side == "mid":
                price = ob.mid_price
            elif side == "bid":
                price = ob.best_bid
            elif side == "ask":
                price = ob.best_ask
            else:
                raise ValueError(f"Invalid side: {side}")

            if price is None:
                return None

            total += price

        return total

    def detect_arbitrage(
        self,
        order_books: Dict[str, OrderBookSnapshot]
    ) -> Optional[ArbitrageOpportunity]:
        """
        Detect ETF arbitrage opportunities

        Returns:
            ArbitrageOpportunity if found, None otherwise
        """
        if self.ETF_SYMBOL not in order_books:
            return None

        etf_ob = order_books[self.ETF_SYMBOL]

        # Check if we have valid prices
        if etf_ob.best_bid is None or etf_ob.best_ask is None:
            return None

        # Scenario 1: ETF is OVERPRICED (sell ETF, buy components)
        # We can sell ETF at its bid and buy components at their asks
        etf_sell_price = etf_ob.best_bid
        basket_buy_price = self.calculate_basket_value(order_books, side="ask")

        if basket_buy_price is not None:
            overpriced_mispricing = etf_sell_price - basket_buy_price

            if overpriced_mispricing > self.threshold:
                # Calculate max quantity we can trade (considering liquidity)
                qty = self._calculate_max_quantity("sell_etf", order_books)

                if qty > 0:
                    expected_profit = overpriced_mispricing * qty

                    if overpriced_mispricing >= self.min_profit:
                        return ArbitrageOpportunity(
                            direction="sell_etf",
                            etf_price=etf_sell_price,
                            basket_price=basket_buy_price,
                            mispricing=overpriced_mispricing,
                            quantity=qty,
                            expected_profit=expected_profit
                        )

        # Scenario 2: ETF is UNDERPRICED (buy ETF, sell components)
        # We can buy ETF at its ask and sell components at their bids
        etf_buy_price = etf_ob.best_ask
        basket_sell_price = self.calculate_basket_value(order_books, side="bid")

        if basket_sell_price is not None:
            underpriced_mispricing = basket_sell_price - etf_buy_price

            if underpriced_mispricing > self.threshold:
                # Calculate max quantity we can trade (considering liquidity)
                qty = self._calculate_max_quantity("buy_etf", order_books)

                if qty > 0:
                    expected_profit = underpriced_mispricing * qty

                    if underpriced_mispricing >= self.min_profit:
                        return ArbitrageOpportunity(
                            direction="buy_etf",
                            etf_price=etf_buy_price,
                            basket_price=basket_sell_price,
                            mispricing=underpriced_mispricing,
                            quantity=qty,
                            expected_profit=expected_profit
                        )

        return None

    def _calculate_max_quantity(
        self,
        direction: str,
        order_books: Dict[str, OrderBookSnapshot]
    ) -> int:
        """
        Calculate maximum safe quantity to trade given position limits and liquidity

        Args:
            direction: "buy_etf" or "sell_etf"
            order_books: Current order book snapshots for all symbols

        Returns:
            Maximum quantity to trade
        """
        # First, check position limits
        if direction == "buy_etf":
            # Buying ETF means: +ETF, -AAA, -BBB, -CCC
            max_qty_positions = min(
                self.max_position - self.positions["ETF"],    # Can't exceed +500 ETF
                self.positions["AAA"] + self.max_position,     # Can't go below -500 AAA
                self.positions["BBB"] + self.max_position,     # Can't go below -500 BBB
                self.positions["CCC"] + self.max_position      # Can't go below -500 CCC
            )

            # Check available liquidity
            # We need to BUY ETF (check ask_size) and SELL components (check bid_size)
            etf_liquidity = order_books.get(self.ETF_SYMBOL)
            etf_available = etf_liquidity.ask_size if etf_liquidity else 0

            component_liquidity = min(
                order_books.get("AAA").bid_size if "AAA" in order_books else 0,
                order_books.get("BBB").bid_size if "BBB" in order_books else 0,
                order_books.get("CCC").bid_size if "CCC" in order_books else 0
            )

            max_qty_liquidity = min(etf_available, component_liquidity)

        else:  # sell_etf
            # Selling ETF means: -ETF, +AAA, +BBB, +CCC
            max_qty_positions = min(
                self.positions["ETF"] + self.max_position,     # Can't go below -500 ETF
                self.max_position - self.positions["AAA"],     # Can't exceed +500 AAA
                self.max_position - self.positions["BBB"],     # Can't exceed +500 BBB
                self.max_position - self.positions["CCC"]      # Can't exceed +500 CCC
            )

            # Check available liquidity
            # We need to SELL ETF (check bid_size) and BUY components (check ask_size)
            etf_liquidity = order_books.get(self.ETF_SYMBOL)
            etf_available = etf_liquidity.bid_size if etf_liquidity else 0

            component_liquidity = min(
                order_books.get("AAA").ask_size if "AAA" in order_books else 0,
                order_books.get("BBB").ask_size if "BBB" in order_books else 0,
                order_books.get("CCC").ask_size if "CCC" in order_books else 0
            )

            max_qty_liquidity = min(etf_available, component_liquidity)

        # Take minimum of position limits and available liquidity
        max_qty = min(max_qty_positions, max_qty_liquidity)

        # Conservative: cap at 50 to maintain flexibility and reduce risk
        return max(0, min(max_qty, 50))

    def generate_arbitrage_orders(
        self,
        opportunity: ArbitrageOpportunity
    ) -> List[Dict[str, Any]]:
        """
        Generate the orders needed to execute an arbitrage

        Args:
            opportunity: The detected arbitrage opportunity

        Returns:
            List of order dictionaries ready for submission
        """
        orders = []
        qty = opportunity.quantity

        if opportunity.direction == "buy_etf":
            # Buy ETF, Sell components
            orders.append({
                "symbol": "ETF",
                "side": "buy",
                "order_type": "limit",
                "quantity": qty,
                "price": opportunity.etf_price
            })

            for symbol in self.COMPONENTS:
                orders.append({
                    "symbol": symbol,
                    "side": "sell",
                    "order_type": "limit",
                    "quantity": qty,
                    "price": None  # Will need to fill from order book
                })

        else:  # sell_etf
            # Sell ETF, Buy components
            orders.append({
                "symbol": "ETF",
                "side": "sell",
                "order_type": "limit",
                "quantity": qty,
                "price": opportunity.etf_price
            })

            for symbol in self.COMPONENTS:
                orders.append({
                    "symbol": symbol,
                    "side": "buy",
                    "order_type": "limit",
                    "quantity": qty,
                    "price": None  # Will need to fill from order book
                })

        return orders

    def get_status(self) -> str:
        """Get current strategy status"""
        return (
            f"ETF Arbitrage Status:\n"
            f"  Positions: {self.positions}\n"
            f"  Threshold: ${self.threshold:.2f}\n"
            f"  Min Profit: ${self.min_profit:.2f}"
        )