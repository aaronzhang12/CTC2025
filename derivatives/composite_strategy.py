# composite_strategy.py
from __future__ import annotations
from typing import Any, Dict, Tuple, Optional, List, Callable
import math
import re
import numpy as np

try:
    from classes import AbstractTradingStrategy  # local backtester base
except Exception:
    from autograder.sdk.strategy_interface import AbstractTradingStrategy  # Gradescope base


# ------------------------------- Utilities -------------------------------

def _pid(product: Any) -> str:
    pid = getattr(product, "product_id", None)
    if pid is None:
        pid = getattr(product, "id", None)
    return str(pid) if pid is not None else str(product)


def _Phi(x: float) -> float:
    # Numerically safe CDF for moderate x (Bachelier inputs here are not extreme)
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bachelier_call(mu: float, sigma: float, K: float) -> float:
    if sigma <= 1e-12:
        return max(0.0, mu - K)
    d = (mu - K) / sigma
    # guard overflow in exp(-0.5 d^2)
    if abs(d) > 50:  # exp(-0.5*2500) -> 0 effectively
        core = (mu - K) * (1.0 if d > 0 else 0.0)
        return max(0.0, core)
    phi = math.exp(-0.5 * d * d) / math.sqrt(2 * math.pi)
    return sigma * phi + (mu - K) * _Phi(d)


def _bachelier_put(mu: float, sigma: float, K: float) -> float:
    if sigma <= 1e-12:
        return max(0.0, K - mu)
    d = (mu - K) / sigma
    if abs(d) > 50:
        core = (K - mu) * (1.0 if d < 0 else 0.0)
        return max(0.0, core)
    phi = math.exp(-0.5 * d * d) / math.sqrt(2 * math.pi)
    return sigma * phi + (K - mu) * _Phi(-d)


def _safe_var(x: np.ndarray) -> float:
    if x.size <= 1:
        return 0.0
    v = float(np.var(x, ddof=1))
    return max(1e-12, v)


# --------------------------- Composite Strategy --------------------------

class CompositeMixtureStrategy(AbstractTradingStrategy):
    """
    Composite strategy that blends several distribution "experts" for the per-roll
    distribution, converts to the final-sum moments, then prices with Bachelier.

    Performance/robustness fixes:
      - KDE reference set capped (<=128) and evaluation set capped (<=480) → no O(n^2) blowups.
      - Stable log-sum-exp for weights; hard guards on exp/erf regions.
      - No attribute/method name collisions.
      - Safe final-quote mode to ensure liquidation.
    """

    def __init__(
        self,
        base_spread: float = 6.0,
        tilt_frac: float = 0.40,
        sigma_frac: float = 0.0015,
        cross_every_n_sub: int = 1,
        quiet_streak_to_boost: int = 1,
        boost_mult: float = 1.6,
        inv_skew_fut: float = 0.10,
        inv_skew_opt: float = 0.02,
        hist_bins: int = 64,
        spike_threshold: float = 0.08,
        hollow_mid_ratio: float = 0.40,
        near_max_mass: float = 0.02,
        kde_bandwidth_scale: float = 1.06,
        # inventory & risk rails
        max_pos_per_product: float = 5_000.0,
        # expert weighting compute budget
        max_eval_points: int = 480,
        max_kde_ref: int = 128,
    ):
        # quoting parameters
        self.base_spread = float(base_spread)
        self.tilt_frac = float(tilt_frac)
        self.sigma_frac = float(sigma_frac)
        self.cross_every_n_sub = int(cross_every_n_sub)
        self.quiet_streak_to_boost = int(quiet_streak_to_boost)
        self.boost_mult = float(boost_mult)
        self.inv_skew_fut = float(inv_skew_fut)
        self.inv_skew_opt = float(inv_skew_opt)

        # diagnostics / experts config
        self.hist_bins = int(hist_bins)
        self.spike_threshold = float(spike_threshold)
        self.hollow_mid_ratio = float(hollow_mid_ratio)
        self.near_max_mass = float(near_max_mass)
        self.kde_bandwidth_scale = float(kde_bandwidth_scale)

        # risk rails
        self.max_pos_per_product = float(max_pos_per_product)

        # budgets for heavy calcs
        self.max_eval_points = int(max_eval_points)
        self.max_kde_ref = int(max_kde_ref)

        # runtime state
        self._rng: Optional[np.random.Generator] = None
        self._tilt_phase = 0

        self._last_trade_count: Dict[str, int] = {}
        self._quiet_streak: Dict[str, int] = {}
        self._last_seen_subround: Dict[str, int] = {}
        self._net_inventory: Dict[str, float] = {}

        self._sides = 10_000  # default dice faces (overridden if marketplace exposes)

    # -------------------------- Lifecycle Hooks --------------------------

    def on_game_start(self, config: Dict[str, Any]) -> None:
        # Seed from upstream if available, else OS entropy
        seed_val = config.get("seed", None)
        if seed_val is None:
            self._rng = np.random.default_rng()
        else:
            try:
                seed = int(seed_val) ^ (hash(config.get("team_name", "")) & 0xFFFFFFFF)
            except Exception:
                seed = int(seed_val)
            self._rng = np.random.default_rng(seed)

        self._tilt_phase = int(self._rng.integers(0, 2))
        self._last_trade_count.clear()
        self._quiet_streak.clear()
        self._last_seen_subround.clear()
        self._net_inventory.clear()
        self._sides = int(config.get("dice_sides", self._sides))

    def on_round_end(self, result: Dict[str, Any]) -> None:
        self._last_trade_count.clear()
        self._quiet_streak.clear()
        self._last_seen_subround.clear()
        self._net_inventory.clear()

    def on_game_end(self, summary: Dict[str, Any]) -> None:
        pass

    # ---------------------------- Core Logic -----------------------------

    def make_market(
        self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
        current_rolls: Any, round_info: Any
    ) -> Dict[str, Tuple[float, float]]:

        rolls = np.asarray(list(training_rolls) + list(current_rolls), dtype=np.float64)
        if rolls.size == 0:
            return {}

        # If marketplace exposes die faces, cache it
        try:
            self._sides = max(2, int(marketplace.get_die_num_faces()))
        except Exception:
            pass

        # Confirmed final sum => lock quotes around intrinsic/final
        if round_info.get("confirmed_final_sum") is not None:
            final_sum = float(round_info["confirmed_final_sum"])
            return self._make_quotes_when_confirmed(marketplace, final_sum)

        # Diagnostics & experts
        diag = self._compute_diagnostics(rolls)
        experts = self._build_experts(rolls, diag)
        weights = self._expert_weights(rolls, experts, diag)
        mu_roll, var_roll = self._mix_moments(experts, weights)

        # Project to sum-of-rolls
        _, _, remaining, current_sum = self._round_totals(round_info, current_rolls)
        mu_sum = current_sum + remaining * mu_roll
        sigma_sum = math.sqrt(max(1e-12, remaining * var_roll))

        # inventory & recent activity
        self._update_inventory_and_counts(my_trades, round_info)

        # Quoting
        quotes: Dict[str, Tuple[float, float]] = {}
        tick = 1.0
        cross_eps = max(tick, self.sigma_frac * sigma_sum)

        for product in marketplace.get_products():
            try:
                pid = _pid(product)
                kind, strike = self._parse_kind_strike(pid)
                if kind not in ("F", "C", "P"):
                    continue
                if kind in ("C", "P") and strike is None:
                    continue

                # Fair values
                if kind == "F":
                    fair = mu_sum
                    intrinsic = 0.0
                elif kind == "C":
                    K = float(strike)
                    fair = _bachelier_call(mu_sum, sigma_sum, K)
                    intrinsic = max(0.0, mu_sum - K)
                else:  # "P"
                    K = float(strike)
                    fair = _bachelier_put(mu_sum, sigma_sum, K)
                    intrinsic = max(0.0, K - mu_sum)

                # Guard non-finite fair (shouldn't happen, but be safe)
                if not math.isfinite(fair):
                    fair = float(mu_sum)

                # Inventory skew
                inv = self._net_inventory.get(pid, 0.0)
                inv = max(-self.max_pos_per_product, min(self.max_pos_per_product, inv))
                if kind == "F":
                    fair += self.inv_skew_fut * inv
                else:
                    fair += self.inv_skew_opt * inv

                # Base quotes
                spread = self._clamp_spread(self.base_spread, min_spread=tick, max_spread=5_000.0)
                bid = max(tick, fair - spread / 2.0)
                ask = fair + spread / 2.0

                # Tilt (only before final)
                bid, ask = self._apply_tilt(bid, ask, spread, round_info)

                # Edge-gated crossing cadence
                s_idx = int(round_info.get("current_sub_round", 1))
                quiet = self._quiet_streak.get(pid, 0)
                boost = self.boost_mult if quiet >= self.quiet_streak_to_boost else 1.0
                do_cross = (self.cross_every_n_sub <= 1) or (s_idx % self.cross_every_n_sub == 0)
                if do_cross:
                    prefer_sell = (inv > 0) or ((s_idx + self._tilt_phase) % 2 == 0)
                    if prefer_sell:
                        ask = min(ask, fair - 0.5 * cross_eps * boost)
                    else:
                        bid = max(bid, fair + 0.5 * cross_eps * boost)

                # Options never below intrinsic and keep 1-tick separation
                if kind in ("C", "P"):
                    bid = max(bid, intrinsic)
                    ask = max(ask, bid + tick)

                # Enforce tick & ordering
                bid = max(tick, bid)
                ask = max(bid + tick, ask)

                quotes[pid] = (float(bid), float(ask))

            except Exception:
                # Be robust to any parsing/pricing error on a product
                continue

        return quotes

    # --------------------------- Expert System ---------------------------

    def _compute_diagnostics(self, x: np.ndarray) -> Dict[str, float]:
        """Lightweight shape diagnostics to steer expert weights."""
        diag: Dict[str, float] = {}
        if x.size == 0:
            return diag

        # Use a capped sample for diagnostics if extremely large
        xx = x
        if x.size > 4000:
            rng = self._rng or np.random.default_rng()
            idx = rng.choice(x.size, size=4000, replace=False)
            xx = x[idx]

        # Histogram-based features
        try:
            bins = min(self.hist_bins, max(4, int(np.sqrt(xx.size))))
            hist, _ = np.histogram(xx, bins=bins, density=True)
            hist = np.asarray(hist, dtype=np.float64)
            if hist.size > 0:
                max_bin = float(np.max(hist))
                mean_bin = float(np.mean(hist))
                diag["max_bin"] = max_bin
                diag["mean_bin"] = mean_bin
                diag["spiky"] = 1.0 if (max_bin > self.spike_threshold) else 0.0
        except Exception:
            diag["max_bin"] = 0.0
            diag["mean_bin"] = 0.0
            diag["spiky"] = 0.0

        # Center hollow detection: compare mass near mid to tails
        try:
            m = float(np.mean(xx))
            s = float(np.std(xx)) + 1e-12
            near_mid = np.logical_and(xx >= m - 0.25*s, xx <= m + 0.25*s).sum() / max(1, xx.size)
            near_tail = np.logical_or(xx <= m - 1.0*s, xx >= m + 1.0*s).sum() / max(1, xx.size)
            diag["hollow"] = 1.0 if (near_mid < self.hollow_mid_ratio * max(1e-6, near_tail)) else 0.0
        except Exception:
            diag["hollow"] = 0.0

        # Simple range diagnostics
        diag["min"] = float(np.min(xx))
        diag["max"] = float(np.max(xx))
        diag["mean"] = float(np.mean(xx))
        diag["std"] = float(np.std(xx))

        return diag

    def _build_experts(self, x: np.ndarray, diag: Dict[str, float]) -> List[Dict[str, Any]]:
        """
        Build a roster of per-roll distribution experts.
        Each expert dict exposes:
          - name: str
          - mu: float (per-roll mean)
          - var: float (per-roll variance)
          - logpdf: Callable[[np.ndarray], np.ndarray]  (for weighting; expects 1D input)
        """
        experts: List[Dict[str, Any]] = []

        # 1) Uniform across die faces (agnostic baseline)
        sides = max(2, int(self._sides))
        mu_u = (1.0 + sides) / 2.0
        var_u = ((sides ** 2) - 1.0) / 12.0
        inv_width = 1.0 / max(1e-12, (sides - 1.0))
        def logpdf_uniform(xx: np.ndarray) -> np.ndarray:
            # Continuous approx over [1, sides]; outside gets a large negative (not -inf)
            inside = (xx >= 1.0) & (xx <= sides)
            out = np.full(xx.shape[0], -40.0, dtype=np.float64)  # ~e-18 weight
            out[inside] = math.log(inv_width)
            return out
        experts.append({"name": "uniform", "mu": mu_u, "var": var_u, "logpdf": logpdf_uniform})

        # 2) Gaussian fit (captures central tendency)
        mu_n = float(np.mean(x))
        var_n = _safe_var(x)
        def logpdf_normal(xx: np.ndarray) -> np.ndarray:
            s2 = max(1e-12, var_n)
            return -0.5 * (np.log(2.0 * math.pi * s2) + ((xx - mu_n) ** 2) / s2)
        experts.append({"name": "normal", "mu": mu_n, "var": var_n, "logpdf": logpdf_normal})

        # 3) Trimmed/Winsor robust Gaussian
        if x.size >= 10:
            lo_q, hi_q = np.percentile(x, [1.5, 98.5])
        else:
            lo_q, hi_q = (np.min(x), np.max(x))
        x_w = np.clip(x, lo_q, hi_q)
        mu_r = float(np.mean(x_w))
        var_r = _safe_var(x_w)
        def logpdf_robust(xx: np.ndarray) -> np.ndarray:
            s2 = max(1e-12, var_r)
            return -0.5 * (np.log(2.0 * math.pi * s2) + ((xx - mu_r) ** 2) / s2)
        experts.append({"name": "robust", "mu": mu_r, "var": var_r, "logpdf": logpdf_robust})

        # 4) KDE (handles multi-modality & spikes) — capped for performance
        rng = self._rng or np.random.default_rng()

        # KDE reference set (columns)
        if x.size > self.max_kde_ref:
            idx_ref = rng.choice(x.size, size=self.max_kde_ref, replace=False)
            x_ref = np.asarray(x[idx_ref], dtype=np.float64)
        else:
            x_ref = np.asarray(x, dtype=np.float64)

        # Bandwidth (Scott’s rule), with floor
        std_ref = float(np.std(x_ref)) + 1e-12
        bw = self.kde_bandwidth_scale * (1.06 * std_ref * (max(5, x_ref.size) ** (-1/5)))
        bw = max(1e-6, float(bw))

        # Precompute per-ref constants
        log_norm = -math.log(math.sqrt(2.0 * math.pi)) - math.log(bw)

        def logpdf_kde(xx: np.ndarray) -> np.ndarray:
            # Evaluate only on the provided xx (which we'll cap upstream)
            # z shape: (len(xx), len(x_ref)) — but xx will be capped to <= max_eval_points
            z = (xx.reshape(-1, 1) - x_ref.reshape(1, -1)) / bw
            # log(mean(phi(z))) with stabilization
            log_phi = -0.5 * (z ** 2) + log_norm
            m = np.max(log_phi, axis=1, keepdims=True)
            # Add tiny epsilon inside log to avoid log(0) if all underflow
            stabilized = m + np.log(np.mean(np.exp(log_phi - m), axis=1) + 1e-300)
            return stabilized.flatten()

        mu_k = float(np.mean(x))  # Use full data for moments
        var_k = _safe_var(x)
        experts.append({"name": "kde", "mu": mu_k, "var": var_k, "logpdf": logpdf_kde})

        return experts

    def _expert_weights(self, x: np.ndarray, experts: List[Dict[str, Any]], diag: Dict[str, float]) -> np.ndarray:
        """
        Mixture weights via pseudo-Bayesian model averaging on (a capped subsample of) the observed rolls.
        Stabilized with log-sum-exp; with diagnostic-driven priors.
        """
        if len(experts) == 0:
            return np.array([1.0], dtype=np.float64)

        # Evaluation subset to keep the KDE/lightlikelihood cheap
        if x.size > self.max_eval_points:
            rng = self._rng or np.random.default_rng()
            idx = rng.choice(x.size, size=self.max_eval_points, replace=False)
            eval_x = np.asarray(x[idx], dtype=np.float64)
        else:
            eval_x = np.asarray(x, dtype=np.float64)

        # Priors (favor robust/KDE if spiky; favor normal if not hollow)
        priors = []
        for e in experts:
            p = 1.0
            if e["name"] == "kde" and diag.get("spiky", 0.0) >= 0.5:
                p *= 1.75
            if e["name"] == "robust" and diag.get("spiky", 0.0) >= 0.5:
                p *= 1.35
            if e["name"] == "normal" and diag.get("hollow", 0.0) >= 0.5:
                p *= 0.65
            priors.append(p)
        priors = np.array(priors, dtype=np.float64)
        priors /= max(1e-12, priors.sum())

        # Likelihoods on the capped eval set
        loglikes = []
        for e in experts:
            try:
                ll = float(np.sum(e["logpdf"](eval_x)))
                if not math.isfinite(ll):
                    ll = -1e6
            except Exception:
                ll = -1e6
            loglikes.append(ll)
        loglikes = np.array(loglikes, dtype=np.float64)

        # Posterior proportional to prior * exp(loglike - max)
        m = float(np.max(loglikes))
        w = priors * np.exp(np.clip(loglikes - m, -700.0, 700.0))  # clip exp argument
        w_sum = float(np.sum(w))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            w = np.ones(len(experts), dtype=np.float64)
            w_sum = float(np.sum(w))
        weights = w / w_sum
        return weights

    def _mix_moments(self, experts: List[Dict[str, Any]], weights: np.ndarray) -> Tuple[float, float]:
        """Combine experts' per-roll moments into mixture mean and variance."""
        mus = np.array([e["mu"] for e in experts], dtype=np.float64)
        vars_ = np.array([e["var"] for e in experts], dtype=np.float64)

        mu_mix = float(np.sum(weights * mus))
        # law of total variance: Var = E[Var] + Var[E]
        var_mix = float(np.sum(weights * (vars_ + (mus - mu_mix) ** 2)))
        var_mix = max(1e-12, var_mix)
        return mu_mix, var_mix

    # --------------------------- Helper Methods --------------------------

    @staticmethod
    def _round_totals(round_info: Dict[str, Any], current_rolls: Any) -> Tuple[int, int, int, float]:
        n_sub = int(round_info.get("num_sub_rounds", 10))
        rps = int(round_info.get("rolls_per_subround", 2000))
        N_total = n_sub * rps
        seen = len(current_rolls)
        remaining = max(0, N_total - seen)
        current_sum = float(np.sum(current_rolls)) if seen else 0.0
        return N_total, seen, remaining, current_sum

    def _make_quotes_when_confirmed(self, marketplace: Any, final_sum: float) -> Dict[str, Tuple[float, float]]:
        """
        Once the final sum is confirmed, quote intrinsically fair values with a
        minimal tick spread, ensuring no arbitrage and safe liquidation.
        """
        quotes: Dict[str, Tuple[float, float]] = {}
        tick = 1.0
        for product in marketplace.get_products():
            pid = _pid(product)
            kind, strike = self._parse_kind_strike(pid)
            if kind == "F":
                mid = float(final_sum)
                bid = max(tick, mid - 0.5)  # 1-tick spread total
                ask = bid + tick
            elif kind in ("C", "P") and strike is not None:
                K = float(strike)
                intrinsic = max(0.0, final_sum - K) if kind == "C" else max(0.0, K - final_sum)
                bid = max(tick, intrinsic)  # can't be below intrinsic
                ask = bid + tick
            else:
                continue
            quotes[pid] = (float(bid), float(ask))
        return quotes

    @staticmethod
    def _clamp_spread(spread: float, *, min_spread: float, max_spread: float) -> float:
        if not math.isfinite(spread):
            return max_spread
        return max(min_spread, min(max_spread, float(spread)))

    def _apply_tilt(self, bid: float, ask: float, spread: float, round_info: Dict[str, Any]) -> Tuple[float, float]:
        if round_info.get("confirmed_final_sum") is not None:
            return bid, ask
        tilt = min(self.tilt_frac * spread, (ask - bid) * 0.49)
        s_idx = int(round_info.get("current_sub_round", 1))
        if ((s_idx + self._tilt_phase) % 2) == 1:
            bid = bid + tilt
        else:
            ask = ask - tilt
        if bid >= ask:
            mid = 0.5 * (bid + ask)
            bid = max(1.0, mid - 0.5)
            ask = bid + 1.0
        return bid, ask

    def _update_inventory_and_counts(self, my_trades: Any, round_info: Dict[str, Any]) -> None:
        s_idx = int(round_info.get("current_sub_round", 1))
        counts_by_pid: Dict[str, int] = {}
        inv_by_pid: Dict[str, float] = {}

        # Backtester-style API
        if hasattr(my_trades, "_positions"):
            try:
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
            except Exception:
                pass
        else:
            # Generic iterable of trades
            try:
                for t in my_trades or []:
                    pid = getattr(t, "product_id", None)
                    if pid is None:
                        pid = getattr(t, "id", None)
                    if pid is None:
                        continue
                    counts_by_pid[pid] = counts_by_pid.get(pid, 0) + 1
                    qty = float(getattr(t, "quantity", 0.0))
                    side = str(getattr(t, "side", "")).lower()
                    if side.startswith("b"):
                        inv_by_pid[pid] = inv_by_pid.get(pid, 0.0) + qty
                    elif side.startswith("s"):
                        inv_by_pid[pid] = inv_by_pid.get(pid, 0.0) - qty
            except TypeError:
                pass

        # Update quiet streak counters
        for pid, cnt in counts_by_pid.items():
            last_cnt = self._last_trade_count.get(pid, 0)
            last_s = self._last_seen_subround.get(pid, 0)
            if cnt > last_cnt and s_idx >= last_s:
                self._quiet_streak[pid] = 0
            else:
                self._quiet_streak[pid] = self._quiet_streak.get(pid, 0) + 1
            self._last_trade_count[pid] = cnt
            self._last_seen_subround[pid] = s_idx

        for pid in list(self._last_trade_count.keys()):
            if self._last_seen_subround.get(pid, 0) != s_idx:
                self._quiet_streak[pid] = self._quiet_streak.get(pid, 0) + 1
                self._last_seen_subround[pid] = s_idx

        for pid, inv in inv_by_pid.items():
            self._net_inventory[pid] = inv

    @staticmethod
    def _parse_kind_strike(pid: str) -> Tuple[str, Optional[float]]:
        """
        Accepts several product id shapes, e.g.:
          "Game,F" or "Game,C,whatever,100000" or "... P K=100000"
        Falls back to scanning for the last number as strike for options.
        """
        parts = [p.strip() for p in str(pid).split(",")]
        # Look for explicit marker in the second field
        if len(parts) >= 2 and parts[1] in ("F", "C", "P"):
            k = parts[1]
            if k == "F":
                return "F", None
            # Try 4th field as strike
            K = None
            if len(parts) >= 4:
                try:
                    K = float(parts[3])
                except Exception:
                    K = None
            # Otherwise search for trailing number
            if K is None:
                m = re.findall(r"(\d+(?:\.\d+)?)", pid)
                if m:
                    try:
                        K = float(m[-1])
                    except Exception:
                        K = None
            return k, K

        # Fallback: detect by presence of 'C'/'P' token and numeric strike
        up = pid.upper()
        if " C " in f" {up} " or up.endswith("C") or ",C" in up:
            m = re.findall(r"(\d+(?:\.\d+)?)", pid)
            return "C", float(m[-1]) if m else None
        if " P " in f" {up} " or up.endswith("P") or ",P" in up:
            m = re.findall(r"(\d+(?:\.\d+)?)", pid)
            return "P", float(m[-1]) if m else None

        # Otherwise treat as future
        return "F", None