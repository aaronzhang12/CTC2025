# strategy.py
"""
Monte Carlo strategy with dynamic crossing (Gradescope & backtester compatible).

Key compatibility tweak:
- Robust product ID access via _pid(product) that tries .product_id, then .id, then str(product).
"""

from __future__ import annotations
import math
import re
from typing import Any, Dict, Optional, Tuple


import numpy as np

# Base class import: backtester vs Gradescope compatibility
try:
    from base_classes import AbstractTradingStrategy  # your backtester
except Exception:  # Gradescope/autograder
    from autograder.sdk.strategy_interface import AbstractTradingStrategy


def _pid(product: Any) -> str:
    """Return a robust product identifier (supports .product_id on backtester and .id on Gradescope)."""
    pid = getattr(product, "product_id", None)
    if pid is None:
        pid = getattr(product, "id", None)
    return str(pid) if pid is not None else str(product)


class MyStrategy(AbstractTradingStrategy):
    """
    Bootstrap Monte Carlo on observed rolls (training + current), memory-safe via chunking.
    Adds: (a) σ-scaled crossing so we get fills vs passive bots,
          (b) quiet-streak watchdog to auto-boost aggressiveness,
          (c) robust product parsing (works with 'S,F,expiry' & 'S,C,expiry,K').
    """

    def __init__(
        self,
        spread: float = 3.0,
        num_simulations: int = 1200,
        tilt_frac: float = 0.45,
        sigma_frac: float = 0.01,        # fraction of std(sim_sums) used to cross mid
        cross_every_n_sub: int = 1,      # make a marketable side each subround
        quiet_streak_to_boost: int = 1,  # boost after N quiet subrounds
        boost_mult: float = 1.5,         # multiplier on sigma_frac under quiet
        dynamic_spread_mult: float = 0.3,  # tighter spreads for DynamicFutures
        dynamic_max_position: int = 5,    # max position in DynamicFutures
    ):
        self.spread = float(spread)
        self.num_simulations = int(num_simulations)
        self.tilt_frac = float(tilt_frac)
        self.sigma_frac = float(sigma_frac)
        self.cross_every_n_sub = int(cross_every_n_sub)
        self.quiet_streak_to_boost = int(quiet_streak_to_boost)
        self.boost_mult = float(boost_mult)
        self.dynamic_spread_mult = float(dynamic_spread_mult)
        self.dynamic_max_position = int(dynamic_max_position)

        self._tilt_phase = 0
        self._rng = None

        # per-product state
        self._last_trade_count: Dict[str, int] = {}
        self._quiet_streak: Dict[str, int] = {}
        self._last_seen_subround: Dict[str, int] = {}
        self._net_inventory: Dict[str, float] = {}  # buys +, sells -

    # ---------- lifecycle ----------

    def on_game_start(self, config: Dict[str, Any]) -> None:
        seed = 42
        self._rng = np.random.default_rng(seed)
        self._tilt_phase = int(self._rng.integers(0, 2))
        self._last_trade_count.clear()
        self._quiet_streak.clear()
        self._last_seen_subround.clear()
        self._net_inventory.clear()

    def on_round_end(self, result: Dict[str, Any]) -> None:
        self._last_trade_count.clear()
        self._quiet_streak.clear()
        self._last_seen_subround.clear()
        self._net_inventory.clear()

    def on_game_end(self, summary: Dict[str, Any]) -> None:
        pass

    # ---------- quoting ----------

    def make_market(
        self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
        current_rolls: Any, round_info: Any
    ) -> Dict[str, Tuple[float, float]]:

        base = np.array(list(training_rolls) + list(current_rolls), dtype=np.int32)
        if base.size == 0:
            return {}

        _, _, remaining, current_sum = self._round_totals(round_info, current_rolls)
        rng = self._rng or np.random.default_rng()

        # Update from MyTradesView (your backtester) or other iterables (Gradescope)
        self._update_inventory_and_counts(my_trades, round_info)

        quotes: Dict[str, Tuple[float, float]] = {}
        tick = 1.0   # engine doesn’t enforce ticks; keep a sane positive floor
        min_price = tick

        for product in marketplace.get_products():
            try:
                pid = _pid(product)
                kind, strike, expiry = self._extract_kind_strike_expiry_from_pid(pid)
                if kind not in ("F", "C", "P", "D"):
                    continue
                if kind in ("C", "P") and strike is None:
                    # Skip malformed option IDs (defensive against template mismatches)
                    continue

                # Monte Carlo of terminal sums with chunking
                # For DynamicFutures, we need to simulate a different number of rolls
                if kind == "D":
                    # DynamicFuture settles to sum of first 2000 * expiry rolls
                    total_rolls_needed = 2000 * int(expiry)
                    current_rolls_count = len(current_rolls)

                    # If we have enough rolls, use actual data
                    if current_rolls_count >= total_rolls_needed:
                        # Settlement is known, use actual sum
                        fair = float(np.sum(list(current_rolls)[:total_rolls_needed]))
                        sigma = 0.0  # No uncertainty post-settlement
                    else:
                        # Need to simulate remaining rolls
                        already_summed = float(np.sum(list(current_rolls)[:min(current_rolls_count, total_rolls_needed)]))
                        rolls_to_simulate = total_rolls_needed - current_rolls_count

                        sim_sums = np.full(self.num_simulations, already_summed, dtype=np.float64)
                        rem = rolls_to_simulate
                        CHUNK = 2048
                        while rem > 0:
                            c = CHUNK if rem >= CHUNK else rem
                            draws = rng.choice(base, size=(self.num_simulations, c), replace=True)
                            sim_sums += draws.sum(axis=1)
                            rem -= c

                        fair = float(np.mean(sim_sums))
                        sigma = float(np.std(sim_sums))
                    intrinsic = 0.0
                else:
                    # Regular futures and options: simulate to end of round
                    sim_sums = np.full(self.num_simulations, current_sum, dtype=np.float64)
                    rem = int(remaining)
                    CHUNK = 2048
                    while rem > 0:
                        c = CHUNK if rem >= CHUNK else rem
                        draws = rng.choice(base, size=(self.num_simulations, c), replace=True)
                        sim_sums += draws.sum(axis=1)
                        rem -= c

                    # Fair values
                    if kind == "F":
                        fair = float(np.mean(sim_sums))
                        intrinsic = 0.0
                    elif kind == "C":
                        K = float(strike)
                        intrinsic_vec = np.maximum(0.0, sim_sums - K)
                        fair = float(np.mean(intrinsic_vec))
                        intrinsic = max(0.0, float(np.mean(sim_sums)) - K)
                    else:  # P
                        K = float(strike)
                        intrinsic_vec = np.maximum(0.0, K - sim_sums)
                        fair = float(np.mean(intrinsic_vec))
                        intrinsic = max(0.0, K - float(np.mean(sim_sums)))

                    sigma = float(np.std(sim_sums))

                cross_eps = max(tick, self.sigma_frac * sigma)

                # Base inside quotes - tighter spreads for DynamicFutures
                if kind == "D":
                    base_spread = self.spread * self.dynamic_spread_mult
                else:
                    base_spread = self.spread
                spread = self._clamp_spread(base_spread, min_spread=tick, max_spread=3_000.0)
                bid = max(min_price, fair - spread / 2.0)
                ask = fair + spread / 2.0

                # Inside-mid tilt
                bid, ask = self._apply_tilt(
                    bid, ask, spread=spread, round_info=round_info,
                    tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac
                )

                # Marketable-side crossing (inventory-aware)
                s_idx = int(round_info.get("current_sub_round", 1))
                quiet = self._quiet_streak.get(pid, 0)
                boost = self.boost_mult if quiet >= self.quiet_streak_to_boost else 1.0
                do_cross = (self.cross_every_n_sub <= 1) or (s_idx % self.cross_every_n_sub == 0)

                # Position management for DynamicFutures
                inv = self._net_inventory.get(pid, 0.0)
                if kind == "D":
                    # Don't quote if we're at max position
                    if abs(inv) >= self.dynamic_max_position:
                        # Only quote one side to reduce position
                        if inv > 0:
                            # Long, only offer to sell
                            bid = max(min_price, fair - spread * 2)  # Very wide bid
                        else:
                            # Short, only offer to buy
                            ask = fair + spread * 2  # Very wide ask

                if round_info.get("confirmed_final_sum") is None and do_cross:
                    prefer_sell = (inv > 0) or ((s_idx + self._tilt_phase) % 2 == 0)
                    if prefer_sell:
                        # make ask marketable vs our own fair
                        ask = min(ask, fair - 0.5 * cross_eps * boost)
                    else:
                        # make bid marketable vs our own fair
                        bid = max(bid, fair + 0.5 * cross_eps * boost)

                # Option sanity: bid at least intrinsic, and ask > bid
                if kind in ("C", "P"):
                    bid = max(bid, intrinsic)
                    ask = max(ask, bid + tick)

                # Ensure positivity & ordering
                bid = max(min_price, bid)
                ask = max(bid + tick, ask)

                quotes[pid] = (float(bid), float(ask))

            except Exception:
                # Skip any problematic product robustly
                continue

        return quotes

    # ---------- helpers ----------

    @staticmethod
    def _round_totals(round_info: Dict[str, Any], current_rolls: Any) -> Tuple[int, int, int, float]:
        n_sub = int(round_info.get("num_sub_rounds", 10))
        rps = int(round_info.get("rolls_per_subround", 2000))
        N_total = n_sub * rps
        seen = len(current_rolls)
        remaining = max(0, N_total - seen)
        current_sum = float(np.sum(current_rolls)) if seen else 0.0
        return N_total, seen, remaining, current_sum

    @staticmethod
    def _clamp_spread(spread: float, *, min_spread: float, max_spread: float) -> float:
        if not math.isfinite(spread):
            return max_spread
        return max(min_spread, min(max_spread, float(spread)))

    @staticmethod
    def _apply_tilt(
        bid: float, ask: float, *, spread: float, round_info: Dict[str, Any],
        tilt_phase: int, tilt_frac: float = 0.45
    ) -> Tuple[float, float]:
        if round_info.get("confirmed_final_sum") is not None:
            return bid, ask
        tilt = min(tilt_frac * spread, (ask - bid) * 0.49)
        s_idx = int(round_info.get("current_sub_round", 1))
        if ((s_idx + tilt_phase) % 2) == 1:
            bid = bid + tilt   # aggressive buyer
        else:
            ask = ask - tilt   # aggressive seller
        if bid >= ask:
            mid = 0.5 * (bid + ask)
            bid = mid - 1e-2
            ask = mid + 1e-2
        return bid, ask

    def _update_inventory_and_counts(self, my_trades: Any, round_info: Dict[str, Any]) -> None:
        """
        Compatible with backtester’s MyTradesView:
          - Iterate over my_trades._positions[pid].trades to aggregate counts & inventory.
        Also works if `my_trades` were a simple iterable of Trade objects.
        """
        s_idx = int(round_info.get("current_sub_round", 1))
        counts_by_pid: Dict[str, int] = {}
        inv_by_pid: Dict[str, float] = {}

        # Case A: MyTradesView (backtester)
        if hasattr(my_trades, "_positions"):
            for pid, pos in my_trades._positions.items():  # type: ignore[attr-defined]
                for t in getattr(pos, "trades", []):
                    counts_by_pid[pid] = counts_by_pid.get(pid, 0) + 1
                    qty = float(getattr(t, "quantity", 0.0))
                    buyer_id = getattr(t, "buyer_id", "")
                    seller_id = getattr(t, "seller_id", "")
                    team_id = getattr(my_trades, "team_id", None)
                    if team_id and buyer_id == team_id:
                        inv_by_pid[pid] = inv_by_pid.get(pid, 0.0) + qty
                    elif team_id and seller_id == team_id:
                        inv_by_pid[pid] = inv_by_pid.get(pid, 0.0) - qty

        # Case B: Iterable of trades (Gradescope, other engines)
        elif my_trades is not None:
            try:
                for t in my_trades:
                    pid = getattr(t, "product_id", None)
                    if pid is None:
                        pid = getattr(t, "id", None)
                    if pid is None:
                        continue
                    counts_by_pid[pid] = counts_by_pid.get(pid, 0) + 1
                    qty = float(getattr(t, "quantity", 0.0))
                    # best-effort side inference
                    side = str(getattr(t, "side", "")).lower()
                    if side.startswith("b"):
                        inv_by_pid[pid] = inv_by_pid.get(pid, 0.0) + qty
                    elif side.startswith("s"):
                        inv_by_pid[pid] = inv_by_pid.get(pid, 0.0) - qty
            except TypeError:
                # Not iterable and not MyTradesView → ignore safely
                pass

        # Update quiet streaks & last seen subrounds
        for pid, cnt in counts_by_pid.items():
            last_cnt = self._last_trade_count.get(pid, 0)
            last_s = self._last_seen_subround.get(pid, 0)
            if cnt > last_cnt and s_idx >= last_s:
                self._quiet_streak[pid] = 0
            else:
                self._quiet_streak[pid] = self._quiet_streak.get(pid, 0) + 1
            self._last_trade_count[pid] = cnt
            self._last_seen_subround[pid] = s_idx

        # Products with no trades this subround: increment quiet streak too
        for pid in list(self._last_trade_count.keys()):
            if self._last_seen_subround.get(pid, 0) != s_idx:
                self._quiet_streak[pid] = self._quiet_streak.get(pid, 0) + 1
                self._last_seen_subround[pid] = s_idx

        # Inventory
        for pid, inv in inv_by_pid.items():
            self._net_inventory[pid] = inv

    @staticmethod
    def _extract_kind_strike_expiry_from_pid(pid: str) -> Tuple[str, Optional[float], Optional[int]]:
        """
        Works with:
          - "S,F,expiry"
          - "S,C,strike,expiry"
          - "S,P,strike,expiry"
          - "S,D,expiry"  (DynamicFuture)
        Returns: (kind, strike, expiry)
        Fallbacks are conservative.
        """
        parts = [p.strip() for p in str(pid).split(",")]
        if len(parts) >= 2 and parts[1] in ("F", "C", "P", "D"):
            k = parts[1]
            K = None
            expiry = None

            if k == "F":
                # "S,F,expiry"
                if len(parts) >= 3:
                    try:
                        expiry = int(parts[2])
                    except Exception:
                        expiry = None
            elif k == "D":
                # "S,D,expiry"
                if len(parts) >= 3:
                    try:
                        expiry = int(parts[2])
                    except Exception:
                        expiry = None
            elif k in ("C", "P"):
                # "S,C,strike,expiry" or "S,P,strike,expiry"
                if len(parts) >= 4:
                    try:
                        K = float(parts[2])
                        expiry = int(parts[3])
                    except Exception:
                        K = None
                        expiry = None
                else:
                    # last float in string, if any
                    m = re.findall(r"(\d+(?:\.\d+)?)", pid)
                    if m:
                        try:
                            K = float(m[-1])
                        except Exception:
                            K = None
            return k, K, expiry
        # default to future if unknown
        return "F", None, None