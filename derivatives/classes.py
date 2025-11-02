"""
Base classes for the Derivatives Trading Competition.
Includes Product and Trade data classes, and the AbstractTradingStrategy class.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


class Trade:
    """Represents a completed trade in the marketplace."""

    def __init__(self, product_id: str, quantity: float, price: float,
                 round_traded: int, buyer_id: str, seller_id: str):
        self.product_id = product_id
        self.quantity = quantity
        self.price = price
        self.round_traded = round_traded
        self.buyer_id = buyer_id
        self.seller_id = seller_id


@dataclass
class Product:
    """
    Naming convention for product id:
    Settlement, Future or Call/Put Option, Settlement (Expiry) Round, Price
    Settlement = S or P => Sum or Product

    Examples:
    - Future: S,F,5
    - Call Option: S,C,5,55
    - Put Option: S,P,5,45
    """
    product_id: str


class AbstractTradingStrategy(ABC):
    """
    Abstract trading strategy that students must implement.

    Students will subclass this and implement the required methods.
    The autograder will pass live game objects at runtime via dependency injection.
    """

    @abstractmethod
    def on_game_start(self, config: Dict[str, Any]) -> None:
        """
        Called once at the beginning of each game.

        Args:
            config: Game configuration including:
                - seed: Random seed for reproducibility
                - num_rounds: Total number of rounds in the game
                - team_name: Your team's identifier
                - dice_sides: Number of sides on the dice
        """
        pass

    @abstractmethod
    def make_market(
        self,
        *,
        marketplace: Any,
        training_rolls: Any,
        my_trades: Any,
        current_rolls: Any,
        round_info: Any
    ) -> Dict[str, Tuple[float, float]]:
        """
        Make trading decisions for the current sub-round.

        This is the main method where students implement their trading logic.

        Args:
            marketplace: Live marketplace object with methods like:
                - get_products() -> List[Product]: Get all tradeable products
                - get_die_num_faces() -> int: Get number of dice faces
            training_rolls: Historical dice rolls for learning (10,000)
            my_trades: Your current trading positions and history (List[Trade])
            current_rolls: Dice rolls in the current round so far
            round_info: Information about current round state:
                - current_sub_round: Current sub-round number
                - num_sub_rounds: Total sub-rounds in this round
                - round_id: Identifier for this round

        Returns:
            Dict mapping product_id -> (bid_price, ask_price)
            Example: {"S,F,6": (95.5, 104.5), "S,C,100,2": (2.0, 8.0)}

            Empty dict {} means no quotes for any products
        """
        pass

    @abstractmethod
    def on_round_end(self, result: Dict[str, Any]) -> None:
        """
        Called at the end of each round with settlement results.

        Args:
            result: Round results including:
                - dice_rolls: Final dice rolls for the round
                - settlements: Settlement values for each product
                - your_pnl: Your profit/loss for this round
                - your_trades: Summary of your trades this round
        """
        pass

    @abstractmethod
    def on_game_end(self, summary: Dict[str, Any]) -> None:
        """
        Called at the end of the entire game.

        Args:
            summary: Final game summary including:
                - total_pnl: Your total profit/loss across all rounds
                - final_score: Your final performance score
                - num_trades: Total number of trades you made
                - performance_metrics: Additional performance statistics
        """
        pass