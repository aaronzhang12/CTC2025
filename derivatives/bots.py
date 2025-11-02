# bots.py
from typing import Any, Dict, Tuple
import math
import numpy as np
from classes import AbstractTradingStrategy

# =========
# Utilities
# =========

def Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def bachelier_call(mu: float, sigma: float, K: float) -> float:
    if sigma <= 1e-12:
        return max(0.0, mu - K)
    d = (mu - K) / sigma
    phi = math.exp(-0.5 * d * d) / math.sqrt(2 * math.pi)
    return sigma * phi + (mu - K) * Phi(d)

def bachelier_put(mu: float, sigma: float, K: float) -> float:
    if sigma <= 1e-12:
        return max(0.0, K - mu)
    d = (mu - K) / sigma
    phi = math.exp(-0.5 * d * d) / math.sqrt(2 * math.pi)
    return sigma * phi + (K - mu) * Phi(-d)

def _round_totals(round_info: Dict[str, Any], current_rolls: Any) -> Tuple[int, int, int, float]:
    n_sub = int(round_info.get("num_sub_rounds", 10))
    rps = int(round_info.get("rolls_per_subround", 2000))
    N_total = n_sub * rps
    seen = len(current_rolls)
    remaining = max(0, N_total - seen)
    current_sum = float(np.sum(current_rolls)) if seen else 0.0
    return N_total, seen, remaining, current_sum

def _clamp_spread(spread: float, *, min_spread: float = 6.0, max_spread: float = 2.0e4) -> float:
    if not math.isfinite(spread):
        return max_spread
    return max(min_spread, min(max_spread, float(spread)))

def _apply_tilt(bid: float, ask: float, *, spread: float, round_info: Dict[str, Any],
                tilt_phase: int, tilt_frac: float = 0.45) -> Tuple[float, float]:
    if round_info.get("confirmed_final_sum") is not None:
        return bid, ask
    tilt = min(tilt_frac * spread, (ask - bid) * 0.49)
    s_idx = int(round_info.get("current_sub_round", 1))
    if ((s_idx + tilt_phase) % 2) == 1:
        bid = bid + tilt
    else:
        ask = ask - tilt
    if bid >= ask:
        mid = 0.5 * (bid + ask)
        bid = mid - 0.01
        ask = mid + 0.01
    return bid, ask

# RNG helper: tolerate seed=None
def _rng_from_config_seed(config: Dict[str, Any]) -> np.random.Generator:
    seed_raw = config.get("seed", None)
    team_hash = (hash(config.get("team_name", "")) & 0xFFFFFFFF)
    if seed_raw is None:
        return np.random.default_rng()  # OS entropy
    try:
        base = int(seed_raw)
    except (TypeError, ValueError):
        base = 0
    return np.random.default_rng(base ^ team_hash)

# ---------
# Moments
# ---------

def sample_skew_kurtosis(x: np.ndarray) -> Tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 2:
        return 0.0, 0.0
    m = np.mean(x)
    c = x - m
    m2 = np.mean(c**2)
    if m2 <= 1e-18:
        return 0.0, 0.0
    m3 = np.mean(c**3)
    m4 = np.mean(c**4)
    skew = m3 / (m2 ** 1.5)
    kurt = m4 / (m2 ** 2) - 3.0
    return float(skew), float(kurt)

def _silverman_bandwidth(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = max(1, x.size)
    std = np.std(x, ddof=1) if n > 1 else 0.0
    return 1.06 * std * (n ** (-1/5))

def jittered_bootstrap_sums(base_rolls: np.ndarray,
                            n_paths: int,
                            remaining: int,
                            *,
                            dice_min: float = 1.0,
                            dice_max: float = 10_000.0,
                            rng: np.random.Generator | None = None) -> np.ndarray:
    if remaining <= 0 or n_paths <= 0:
        return np.zeros(n_paths, dtype=np.float64)
    rng = rng or np.random.default_rng()
    base_rolls = np.asarray(base_rolls, dtype=np.float64)
    if base_rolls.size == 0:
        return np.zeros(n_paths, dtype=np.float64)
    h = _silverman_bandwidth(base_rolls)
    h = max(h, 0.5)
    idx = rng.integers(0, base_rolls.size, size=(n_paths, remaining))
    draws = base_rolls[idx] + rng.normal(loc=0.0, scale=h, size=(n_paths, remaining))
    draws = np.clip(draws, dice_min, dice_max)
    return draws.sum(axis=1)

# ==========================
# Baseline / Reference bots
# ==========================

class Baseline_TightFuturesMM(AbstractTradingStrategy):
    def __init__(self, spread: float = 4.0, inv_skew: float = 0.2, tilt_frac: float = 0.45):
        self.spread = float(spread)
        self.inv_skew = float(inv_skew)
        self.sides = 10_000
        self.tilt_frac = float(tilt_frac)
        self._tilt_phase = 0
        self._rng = None

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self.sides = config.get("dice_sides", 10_000)
        self._rng = np.random.default_rng()
        self._tilt_phase = int(self._rng.integers(0, 2))

    def make_market(self, *, marketplace, training_rolls, my_trades, current_rolls, round_info):
        all_rolls = np.array(list(training_rolls) + list(current_rolls))
        mean_roll = float(np.mean(all_rolls)) if all_rolls.size else (self.sides + 1) / 2.0

        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
        fut_id = f"S,F,{round_info.get('num_sub_rounds', 10)}"

        fair = current_sum + remaining * mean_roll

        pos = 0
        p = my_trades.get_position(fut_id)
        if p:
            pos = int(p.position)
        fair_adj = fair + self.inv_skew * pos

        spread = _clamp_spread(self.spread, min_spread=4.0, max_spread=5_000.0)
        bid = max(0.1, fair_adj - spread / 2.0)
        ask = fair_adj + spread / 2.0
        bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                               tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
        return {fut_id: (bid, ask)}

    def on_round_end(self, result): pass
    def on_game_end(self, summary): pass


class Baseline_BachelierOptionsMM(AbstractTradingStrategy):
    def __init__(self, base_spread: float = 8.0, early_widen: float = 1.5, tilt_frac: float = 0.45):
        self.base_spread = float(base_spread)
        self.early_widen = float(early_widen)
        self.sides = 10_000
        self.tilt_frac = float(tilt_frac)
        self._tilt_phase = 0
        self._rng = None

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self.sides = config.get("dice_sides", 10_000)
        self._rng = np.random.default_rng()
        self._tilt_phase = int(self._rng.integers(0, 2))

    def make_market(self, *, marketplace, training_rolls, my_trades, current_rolls, round_info):
        products = marketplace.get_products()
        all_rolls = np.array(list(training_rolls) + list(current_rolls))
        if all_rolls.size > 1:
            mean_roll = float(np.mean(all_rolls))
            var_roll = float(np.var(all_rolls, ddof=1))
        else:
            mean_roll = (self.sides + 1) / 2.0
            var_roll = (self.sides**2 - 1) / 12.0

        _, seen, remaining, current_sum = _round_totals(round_info, current_rolls)
        mu = current_sum + remaining * mean_roll
        sigma = math.sqrt(max(0.0, remaining * var_roll))
        fut_id = f"S,F,{round_info.get('num_sub_rounds', 10)}"

        quotes: Dict[str, Tuple[float, float]] = {}

        confirmed = round_info.get("confirmed_final_sum")
        if confirmed is not None:
            quotes[fut_id] = (max(0.1, float(confirmed) - 0.5), float(confirmed) + 0.5)
            for p in products:
                parts = p.id.split(",")
                kind = parts[1]
                if kind not in ("C", "P"):
                    continue
                strike = float(parts[3])
                intrinsic = max(0.0, (float(confirmed) - strike) if kind == "C" else (strike - float(confirmed)))
                quotes[p.id] = (max(0.1, intrinsic - 0.5), intrinsic + 0.5)
            return quotes

        widen = self.early_widen if seen < 4000 else 1.0

        fut_fair = mu
        spread_fut = _clamp_spread(self.base_spread * widen, min_spread=4.0, max_spread=5_000.0)
        bid = max(0.1, fut_fair - spread_fut / 2.0)
        ask = fut_fair + spread_fut / 2.0
        bid, ask = _apply_tilt(bid, ask, spread=spread_fut, round_info=round_info,
                               tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
        quotes[fut_id] = (bid, ask)

        spread_opt = _clamp_spread(self.base_spread * widen, min_spread=4.0, max_spread=5_000.0)
        for p in products:
            parts = p.id.split(",")
            kind = parts[1]
            if kind not in ("C", "P"):
                continue
            strike = float(parts[3])
            fair = bachelier_call(mu, sigma, strike) if kind == "C" else bachelier_put(mu, sigma, strike)
            b = max(0.1, fair - spread_opt / 2.0)
            a = fair + spread_opt / 2.0
            b, a = _apply_tilt(b, a, spread=spread_opt, round_info=round_info,
                               tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
            quotes[p.id] = (b, a)

        return quotes

    def on_round_end(self, result): pass
    def on_game_end(self, summary): pass


class VarianceAwareStrategy(AbstractTradingStrategy):
    def __init__(self, base_spread: float = 2.0, vol_mult: float = 0.15, tilt_frac: float = 0.45):
        self.base_spread = float(base_spread)
        self.volatility_multiplier = float(vol_mult)
        self.dice_sides = 10000
        self.tilt_frac = float(tilt_frac)
        self._tilt_phase = 0
        self._rng = None

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self.dice_sides = config.get("dice_sides", 10000)
        self._rng = np.random.default_rng()
        self._tilt_phase = int(self._rng.integers(0, 2))

    def make_market(self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
                    current_rolls: Any, round_info: Any) -> Dict[str, Tuple[float, float]]:

        all_rolls = np.array(list(training_rolls) + list(current_rolls))
        if all_rolls.size < 2:
            _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
            mu = current_sum + remaining * ((self.dice_sides + 1) / 2.0)
            spread = _clamp_spread(self.base_spread, min_spread=6.0, max_spread=2_000.0)
            fut_id = f"S,F,{round_info.get('num_sub_rounds', 10)}"
            bid = max(0.1, mu - spread/2)
            ask = mu + spread/2
            bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                                   tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
            return {fut_id: (bid, ask)}

        mean_roll = float(np.mean(all_rolls))
        var_roll = float(np.var(all_rolls, ddof=1))
        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)

        mu = current_sum + remaining * mean_roll
        sigma = math.sqrt(max(0.0, remaining * var_roll))

        quotes: Dict[str, Tuple[float, float]] = {}
        for product in marketplace.get_products():
            try:
                parts = product.id.split(",")
                kind = parts[1]

                if kind == "F":
                    fair = mu
                    raw_spread = self.base_spread + self.volatility_multiplier * sigma
                    spread = _clamp_spread(raw_spread, min_spread=6.0, max_spread=5_000.0)
                    bid = fair - spread / 2.0
                    ask = fair + spread / 2.0
                    bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                                           tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
                    quotes[product.id] = (max(0.1, bid), ask)

                elif kind in ("C", "P"):
                    strike = float(parts[3])
                    fair = bachelier_call(mu, sigma, strike) if kind == "C" else bachelier_put(mu, sigma, strike)
                    raw_spread = self.base_spread + 1.5 * self.volatility_multiplier * sigma
                    spread = _clamp_spread(raw_spread, min_spread=6.0, max_spread=5_000.0)
                    bid = fair - spread / 2.0
                    ask = fair + spread / 2.0
                    bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                                           tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
                    quotes[product.id] = (max(0.1, bid), ask)

            except Exception:
                continue

        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class MonteCarloStrategy(AbstractTradingStrategy):
    def __init__(self, spread: float = 5.0, num_simulations: int = 1500, tilt_frac: float = 0.35):
        self.spread = float(spread)
        self.num_simulations = int(num_simulations)
        self.tilt_frac = float(tilt_frac)
        self._tilt_phase = 0
        self._rng = None

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self._rng = np.random.default_rng()
        self._tilt_phase = int(self._rng.integers(0, 2))

    def make_market(self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
                    current_rolls: Any, round_info: Any) -> Dict[str, Tuple[float, float]]:

        base = np.array(list(training_rolls) + list(current_rolls), dtype=np.int32)
        if base.size == 0:
            return {}

        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)

        rng = self._rng or np.random.default_rng()
        quotes: Dict[str, Tuple[float, float]] = {}

        for product in marketplace.get_products():
            try:
                parts = product.id.split(",")
                kind = parts[1]
                if kind not in ("F", "C", "P"):
                    continue

                strike = float(parts[3]) if kind in ("C", "P") else None

                sim_sums = np.full(self.num_simulations, current_sum, dtype=np.float64)
                rem = int(remaining)
                CHUNK = 2048
                while rem > 0:
                    c = CHUNK if rem >= CHUNK else rem
                    draws = rng.choice(base, size=(self.num_simulations, c), replace=True)
                    sim_sums += draws.sum(axis=1)
                    rem -= c

                if kind == "F":
                    fair = float(np.mean(sim_sums))
                elif kind == "C":
                    fair = float(np.mean(np.maximum(0.0, sim_sums - strike)))
                else:
                    fair = float(np.mean(np.maximum(0.0, strike - sim_sums)))

                spread = _clamp_spread(self.spread, min_spread=4.0, max_spread=3_000.0)
                bid = max(0.1, fair - spread / 2.0)
                ask = fair + spread / 2.0
                bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                                       tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
                quotes[product.id] = (bid, ask)

            except Exception:
                continue

        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class InventoryDrivenStrategy(AbstractTradingStrategy):
    def __init__(self, base_spread: float = 2.0, skew_intensity: float = 0.5,
                 risk_aversion: float = 0.2, tilt_frac: float = 0.45):
        self.base_spread = float(base_spread)
        self.skew_intensity = float(skew_intensity)
        self.risk_aversion = float(risk_aversion)
        self.tilt_frac = float(tilt_frac)
        self._tilt_phase = 0
        self._rng = None

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self._rng = np.random.default_rng()
        self._tilt_phase = int(self._rng.integers(0, 2))

    def make_market(self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
                    current_rolls: Any, round_info: Any) -> Dict[str, Tuple[float, float]]:

        all_rolls = np.array(list(training_rolls) + list(current_rolls))
        if all_rolls.size == 0:
            return {}

        mean_roll = float(np.mean(all_rolls))
        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
        fair = current_sum + remaining * mean_roll

        quotes: Dict[str, Tuple[float, float]] = {}
        for product in marketplace.get_products():
            parts = product.id.split(",")
            kind = parts[1]
            if kind != "F":
                continue

            pos = 0
            p = my_trades.get_position(product.id)
            if p:
                pos = int(p.position)

            skew = -pos * self.skew_intensity * math.tanh(abs(pos))
            adj = fair + skew
            spread = _clamp_spread(self.base_spread + abs(pos) * self.risk_aversion,
                                   min_spread=6.0, max_spread=3_000.0)
            bid = max(0.1, adj - spread / 2.0)
            ask = adj + spread / 2.0
            bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                                   tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
            quotes[product.id] = (bid, ask)

        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class BayesianUpdatingStrategy(AbstractTradingStrategy):
    def __init__(self, prior_weight: float = 100.0, base_spread: float = 2.0,
                 vol_mult: float = 0.5, tilt_frac: float = 0.45):
        self.dice_sides = 10000
        self.prior_weight = float(prior_weight)
        self.prior_mean = (self.dice_sides + 1) / 2.0
        self.prior_var = ((self.dice_sides**2) - 1) / 12.0
        self.base_spread = float(base_spread)
        self.volatility_multiplier = float(vol_mult)
        self.tilt_frac = float(tilt_frac)
        self._tilt_phase = 0
        self._rng = None

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self.dice_sides = config.get("dice_sides", 10000)
        self.prior_mean = (self.dice_sides + 1) / 2.0
        self.prior_var = ((self.dice_sides**2) - 1) / 12.0
        self._rng = _rng_from_config_seed(config)
        self._tilt_phase = int(self._rng.integers(0, 2))

    def make_market(self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
                    current_rolls: Any, round_info: Any) -> Dict[str, Tuple[float, float]]:

        all_rolls = np.array(list(training_rolls) + list(current_rolls))
        n = all_rolls.size

        if n > 1:
            empirical_mean = float(np.mean(all_rolls))
            empirical_var = float(np.var(all_rolls, ddof=1))
            w = self.prior_weight + n
            post_mean = (self.prior_mean * self.prior_weight + empirical_mean * n) / w
            post_var = (self.prior_var * self.prior_weight + empirical_var * n) / w
        else:
            post_mean = self.prior_mean
            post_var = self.prior_var

        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
        mu = current_sum + remaining * post_mean
        sigma = math.sqrt(max(0.0, remaining * post_var))

        quotes: Dict[str, Tuple[float, float]] = {}
        for product in marketplace.get_products():
            try:
                parts = product.id.split(",")
                kind = parts[1]
                if kind == "F":
                    fair = mu
                    raw_spread = self.base_spread + self.volatility_multiplier * sigma
                    spread = _clamp_spread(raw_spread, min_spread=6.0, max_spread=5_000.0)
                    bid = max(0.1, fair - spread / 2.0)
                    ask = fair + spread / 2.0
                    bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                                           tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
                    quotes[product.id] = (bid, ask)
                elif kind in ("C", "P"):
                    strike = float(parts[3])
                    fair = bachelier_call(mu, sigma, strike) if kind == "C" else bachelier_put(mu, sigma, strike)
                    raw_spread = self.base_spread + 1.5 * self.volatility_multiplier * sigma
                    spread = _clamp_spread(raw_spread, min_spread=6.0, max_spread=5_000.0)
                    bid = max(0.1, fair - spread / 2.0)
                    ask = fair + spread / 2.0
                    bid, ask = _apply_tilt(bid, ask, spread=spread, round_info=round_info,
                                           tilt_phase=self._tilt_phase, tilt_frac=self.tilt_frac)
                    quotes[product.id] = (bid, ask)
            except Exception:
                continue

        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class KdePricingStrategy(AbstractTradingStrategy):
    def __init__(self, spread: float = 4.0, num_simulations: int = 1500):
        self.spread = float(spread)
        self.num_simulations = int(num_simulations)
        self._rng = None
        self.dice_sides = 10_000

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self._rng = _rng_from_config_seed(config)
        self.dice_sides = int(config.get("dice_sides", 10_000))

    def make_market(self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
                    current_rolls: Any, round_info: Any) -> Dict[str, Tuple[float, float]]:
        all_rolls = np.array(list(training_rolls) + list(current_rolls), dtype=np.float64)
        if all_rolls.size < 10:
            return {}

        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)

        if remaining == 0:
            simulated_sums = np.array([current_sum], dtype=np.float64)
        else:
            add = jittered_bootstrap_sums(
                base_rolls=all_rolls,
                n_paths=self.num_simulations,
                remaining=remaining,
                dice_min=1.0,
                dice_max=float(self.dice_sides),
                rng=self._rng
            )
            simulated_sums = current_sum + add

        quotes: Dict[str, Tuple[float, float]] = {}
        for product in marketplace.get_products():
            try:
                parts = product.id.split(",")
                kind = parts[1]

                if kind == "F":
                    fair_value = float(np.mean(simulated_sums))
                elif kind == "C":
                    strike = float(parts[3])
                    fair_value = float(np.mean(np.maximum(0.0, simulated_sums - strike)))
                elif kind == "P":
                    strike = float(parts[3])
                    fair_value = float(np.mean(np.maximum(0.0, strike - simulated_sums)))
                else:
                    continue

                spread = _clamp_spread(self.spread + 0.05 * float(np.std(simulated_sums)))
                bid = max(0.1, fair_value - spread / 2)
                ask = fair_value + spread / 2
                quotes[product.id] = (bid, ask)

            except Exception:
                continue
        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class HigherMomentsOptionStrategy(AbstractTradingStrategy):
    def __init__(self, base_spread: float = 6.0, skew_mult: float = 10.0, kurt_mult: float = 5.0):
        self.base_spread = float(base_spread)
        self.skew_multiplier = float(skew_mult)
        self.kurt_multiplier = float(kurt_mult)
        self.dice_sides = 10000

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self.dice_sides = config.get("dice_sides", 10000)

    def make_market(self, *, marketplace, training_rolls, my_trades, current_rolls, round_info):
        all_rolls = np.array(list(training_rolls) + list(current_rolls))
        if all_rolls.size < 4:
            return {}

        mean_roll = float(np.mean(all_rolls))
        var_roll = float(np.var(all_rolls, ddof=1))
        skew_roll, kurt_roll = sample_skew_kurtosis(all_rolls)

        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
        mu = current_sum + remaining * mean_roll
        sigma = math.sqrt(max(0.0, remaining * var_roll))
        
        quotes: Dict[str, Tuple[float, float]] = {}
        for p in marketplace.get_products():
            try:
                parts = p.id.split(",")
                kind = parts[1]

                if kind == "F":
                    fair = mu
                    spread = _clamp_spread(self.base_spread + 0.1 * sigma)
                    quotes[p.id] = (max(0.1, fair - spread / 2), fair + spread / 2)
                elif kind in ("C", "P"):
                    strike = float(parts[3])
                    base_fair = bachelier_call(mu, sigma, strike) if kind == "C" else bachelier_put(mu, sigma, strike)
                    
                    skew_adj = self.skew_multiplier * skew_roll * (1 if kind == "C" else -1)
                    kurt_adj = self.kurt_multiplier * max(0.0, kurt_roll)
                    
                    moneyness = (mu - strike) / sigma if sigma > 0 else 0.0
                    otm_factor = math.exp(-0.5 * moneyness**2)
                    
                    fair = base_fair + (skew_adj + kurt_adj) * otm_factor
                    
                    spread = _clamp_spread((self.base_spread * 1.5) + 0.15 * sigma)
                    quotes[p.id] = (max(0.1, fair - spread / 2), fair + spread / 2)
            except Exception:
                continue
        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class MomentumTrendFollower(AbstractTradingStrategy):
    def __init__(self, base_spread: float = 10.0, trend_strength: float = 0.75):
        self.base_spread = float(base_spread)
        self.trend_strength = float(trend_strength)
        self.training_mean = 0.0

    def on_game_start(self, config: Dict[str, Any]) -> None: pass

    def make_market(self, *, marketplace, training_rolls, my_trades, current_rolls, round_info):
        if isinstance(training_rolls, np.ndarray) and training_rolls.size == 0:
            return {}
        if not isinstance(training_rolls, np.ndarray) and len(training_rolls) == 0:
            return {}

        self.training_mean = float(np.mean(training_rolls))
        
        current_mean = float(np.mean(current_rolls)) if current_rolls else self.training_mean
        trend_signal = current_mean - self.training_mean
        projected_mean = self.training_mean + self.trend_strength * trend_signal

        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
        fair_value = current_sum + remaining * projected_mean
        
        all_rolls_list = list(training_rolls) + list(current_rolls)
        sigma_rem = math.sqrt(max(0, remaining * np.var(all_rolls_list))) if len(all_rolls_list) > 1 else 0.0

        quotes: Dict[str, Tuple[float, float]] = {}
        for p in marketplace.get_products():
            if "S,F," in p.id:
                spread = _clamp_spread(self.base_spread + 0.2 * sigma_rem)
                quotes[p.id] = (max(0.1, fair_value - spread / 2), fair_value + spread / 2)
        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: self.training_mean = 0.0
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class VolatilityArbitrageur(AbstractTradingStrategy):
    def __init__(self, base_spread: float = 8.0, vol_premium: float = 1.05):
        self.base_spread = float(base_spread)
        self.vol_premium = float(vol_premium)

    def on_game_start(self, config: Dict[str, Any]) -> None: pass

    def make_market(self, *, marketplace, training_rolls, my_trades, current_rolls, round_info):
        all_rolls = np.array(list(training_rolls) + list(current_rolls))
        if all_rolls.size < 2:
            return {}

        mean_roll, var_roll = float(np.mean(all_rolls)), float(np.var(all_rolls, ddof=1))
        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
        
        mu = current_sum + remaining * mean_roll
        sigma = math.sqrt(max(0.0, remaining * var_roll))
        
        quotes: Dict[str, Tuple[float, float]] = {}
        for p in marketplace.get_products():
            try:
                parts = p.id.split(",")
                kind = parts[1]
                if kind not in ("C", "P"):
                    continue
                
                strike = float(parts[3])
                stat_fair = bachelier_call(mu, sigma, strike) if kind == "C" else bachelier_put(mu, sigma, strike)
                
                market_sigma = sigma * self.vol_premium
                market_fair = bachelier_call(mu, market_sigma, strike) if kind == "C" else bachelier_put(mu, market_sigma, strike)
                
                spread = _clamp_spread(self.base_spread + 0.1 * market_sigma)
                bid = max(0.1, market_fair - spread / 2)
                ask = market_fair + spread / 2

                if stat_fair > ask:
                    bid = ask - 0.01
                elif stat_fair < bid:
                    ask = bid + 0.01
                
                quotes[p.id] = (bid, ask)
            except Exception:
                continue
        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass


class ChaosMonkeyStrategy(AbstractTradingStrategy):
    def __init__(self):
        self._rng = None
        self._mode = "normal"
        self._base_strat = VarianceAwareStrategy()

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self._rng = _rng_from_config_seed(config)
        self._base_strat.on_game_start(config)

    def _select_mode_for_round(self):
        self._mode = self._rng.choice(
            ["normal", "aggressor", "vacuum", "crash"],
            p=[0.6, 0.15, 0.15, 0.10]
        )

    def make_market(self, *, marketplace, training_rolls, my_trades, current_rolls, round_info):
        if round_info.get("current_sub_round") == 1:
            self._select_mode_for_round()

        if self._mode == "normal":
            return self._base_strat.make_market(
                marketplace=marketplace, training_rolls=training_rolls, my_trades=my_trades,
                current_rolls=current_rolls, round_info=round_info
            )
        
        all_rolls = list(training_rolls) + list(current_rolls)
        mean_roll = float(np.mean(all_rolls)) if all_rolls else 5000.5
        _, _, remaining, current_sum = _round_totals(round_info, current_rolls)
        fair = current_sum + remaining * mean_roll

        quotes: Dict[str, Tuple[float, float]] = {}
        fut_id = f"S,F,{round_info.get('num_sub_rounds', 10)}"

        if self._mode == "aggressor":
            skew = 100 * int(self._rng.choice([-1, 1]))
            spread = 500.0
            quotes[fut_id] = (max(0.1, fair + skew - spread/2), fair + skew + spread/2)
        elif self._mode == "vacuum":
            spread = 20000.0
            quotes[fut_id] = (max(0.1, fair - spread/2), fair + spread/2)
        elif self._mode == "crash":
            crash_price = fair * 0.95
            spread = 50.0
            quotes[fut_id] = (max(0.1, crash_price - spread/2), crash_price + spread/2)
            
        return quotes

    def on_round_end(self, result: Dict[str, Any]) -> None: pass
    def on_game_end(self, summary: Dict[str, Any]) -> None: pass
