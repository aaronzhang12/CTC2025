# strategy_stable.py
from __future__ import annotations
import math, re, random
from typing import Any, Dict, Tuple, Optional, List
import numpy as np

try:
    from classes import AbstractTradingStrategy  # local backtester
except Exception:
    from autograder.sdk.strategy_interface import AbstractTradingStrategy  # Gradescope


def _pid(product: Any) -> str:
    pid = getattr(product, "product_id", None)
    if pid is None:
        pid = getattr(product, "id", None)
    return str(pid) if pid is not None else str(product)

def Phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

class StableEnsembleStrategy(AbstractTradingStrategy):
    def __init__(self,
                 sims: int = 1200,
                 base_spread: float = 4.0,
                 sigma_cross_frac: float = 0.008,
                 early_widen: float = 1.25,
                 max_products: int = 13,
                 delta_cap: float = 35.0,
                 eta: float = 0.35,
                 min_weight: float = 0.12,
                 tox_step: float = 0.6,
                 ):
        self.sims = int(sims)
        self.base_spread = float(base_spread)
        self.sigma_cross_frac = float(sigma_cross_frac)
        self.early_widen = float(early_widen)
        self.max_products = int(max_products)
        self.delta_cap = float(delta_cap)
        self.eta = float(eta)
        self.min_weight = float(min_weight)
        self.tox_step = float(tox_step)

        self._rng = None
        self._tilt_seed = 0
        self._exp_weights = np.array([0.5, 0.3, 0.2], dtype=float)  # MC, Bayesian, Anchor
        self._prev_seen = 0
        self._prev_sum = 0.0
        self._net_delta = 0.0
        self._pos_by_pid: Dict[str, int] = {}
        self._last_mu = None  # type: Optional[float]

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self._rng = np.random.default_rng()
        self._tilt_seed = int(self._rng.integers(0, 1_000_000))
        self._exp_weights[:] = np.array([0.5, 0.3, 0.2], dtype=float)
        self._prev_seen = 0
        self._prev_sum = 0.0
        self._net_delta = 0.0
        self._pos_by_pid.clear()
        self._last_mu = None

    def on_round_end(self, result: Dict[str, Any]) -> None:
        self._exp_weights[:] = np.array([0.5, 0.3, 0.2], dtype=float)
        self._prev_seen = 0
        self._prev_sum = 0.0
        self._net_delta = 0.0
        self._pos_by_pid.clear()
        self._last_mu = None

    def on_game_end(self, summary: Dict[str, Any]) -> None:
        pass

    def make_market(self, *, marketplace: Any, training_rolls: Any, my_trades: Any,
                    current_rolls: Any, round_info: Any) -> Dict[str, Tuple[float, float]]:

        products = marketplace.get_products()
        tick = 1.0
        min_price = tick

        n_sub = int(round_info.get("num_sub_rounds", 10))
        rps = int(round_info.get("rolls_per_subround", 2000))
        N_total = n_sub * rps
        seen = len(current_rolls)
        remaining = max(0, N_total - seen)
        current_sum = float(np.sum(current_rolls)) if seen else 0.0

        tr = np.array(training_rolls, dtype=np.float64)
        cur = np.array(current_rolls, dtype=np.float64)
        base = np.concatenate([tr, cur]) if tr.size or cur.size else np.array([], dtype=np.float64)

        try:
            num_faces = marketplace.get_die_num_faces()
        except Exception:
            num_faces = 10000
        default_mean = (num_faces + 1) / 2.0
        default_var = (num_faces**2 - 1)/12.0

        if base.size >= 2:
            m_roll_emp = float(np.mean(base))
            v_roll_emp = float(np.var(base, ddof=1))
        else:
            m_roll_emp = default_mean
            v_roll_emp = default_var

        mu_mc, sig_mc = self._mc_terminal_stats(current_sum, remaining, base, self.sims)

        prior_w = min(20000.0, 0.6 * tr.size + 5.0)
        post_mean_roll = (default_mean * prior_w + m_roll_emp * base.size) / max(1.0, (prior_w + base.size))
        post_var_roll  = (default_var  * prior_w + v_roll_emp * base.size) / max(1.0, (prior_w + base.size))
        mu_bayes  = current_sum + remaining * post_mean_roll
        sig_bayes = math.sqrt(max(0.0, remaining * post_var_roll))

        if tr.size >= 2:
            m_tr  = float(np.mean(tr))
            v_tr  = float(np.var(tr, ddof=1))
        else:
            m_tr, v_tr = default_mean, default_var
        mu_anchor  = current_sum + remaining * m_tr
        sig_anchor = math.sqrt(max(0.0, remaining * v_tr))

        chunk_size = max(0, seen - self._prev_seen)
        chunk_sum  = max(0.0, current_sum - self._prev_sum)
        if chunk_size > 0:
            scores = np.array([
                self._loglik(chunk_sum, chunk_size * m_roll_emp,  chunk_size * v_roll_emp),
                self._loglik(chunk_sum, chunk_size * post_mean_roll, chunk_size * post_var_roll),
                self._loglik(chunk_sum, chunk_size * m_tr, chunk_size * v_tr),
            ], dtype=float)
            scores -= float(np.max(scores))
            vol = max(1e-6, sig_mc + sig_bayes + sig_anchor)
            caution = np.array([-0.01, +0.01, +0.02]) * (1.0 + 0.3 * (vol > 5e6))
            self._exp_weights *= np.exp(self.eta * (scores + caution))
            self._exp_weights /= float(np.sum(self._exp_weights))

        w = np.maximum(self.min_weight, self._exp_weights)
        w = w / np.sum(w)
        mu = w[0]*mu_mc + w[1]*mu_bayes + w[2]*mu_anchor
        means = np.array([mu_mc, mu_bayes, mu_anchor], dtype=float)
        vars_  = np.array([sig_mc**2, sig_bayes**2, sig_anchor**2], dtype=float)
        sig2 = np.sum(w*vars_) + np.sum(w*(means - mu)**2)
        sigma = math.sqrt(max(1e-12, sig2))

        self._update_positions_from_trades(my_trades)
        tox = 0.0
        if self._last_mu is not None:
            move = mu - self._last_mu
            if self._net_delta * move < -0.5 * max(1.0, sigma / max(1, n_sub)):
                tox = +1.0
            elif self._net_delta * move > +0.5 * max(1.0, sigma / max(1, n_sub)):
                tox = -1.0
        self._last_mu = mu

        cross_prob = 0.65 * max(0.1, 1.0 - self.tox_step * max(0.0, tox))
        widen_mult = (self.early_widen if seen < 4000 else 1.0) * (1.0 + 0.35 * max(0.0, tox))

        fut_id = f"S,F,{n_sub}"
        strikes = []
        for p in products:
            pid = _pid(p)
            parts = pid.split(",")
            if len(parts) == 4 and parts[1] in ("C", "P"):
                try:
                    K = float(parts[3])
                    strikes.append((pid, parts[1], K))
                except Exception:
                    continue

        if sigma > 0:
            lo = mu - 2.0 * sigma
            hi = mu + 2.0 * sigma
        else:
            lo = mu - 1e6
            hi = mu + 1e6
        strikes.sort(key=lambda t: abs(t[2]-mu))
        chosen = [t for t in strikes if lo <= t[2] <= hi][:max(1, self.max_products-1)]

        spread_fut = max(tick, self.base_spread * widen_mult)
        spread_opt = max(tick, self.base_spread * 1.2 * widen_mult)

        confirmed = round_info.get("confirmed_final_sum")
        quotes: Dict[str, Tuple[float, float]] = {}
        if confirmed is not None:
            c = float(confirmed)
            quotes[fut_id] = (max(min_price, c - 0.5), c + 0.5)
            for pid, kind, K in chosen:
                intrinsic = max(0.0, (c - K) if kind=="C" else (K - c))
                quotes[pid] = (max(min_price, intrinsic - 0.5), intrinsic + 0.5)
            self._prev_seen = seen
            self._prev_sum = current_sum
            return quotes

        fut_fair = mu
        fut_skew = 20.0 * self._net_delta
        fut_bid = max(min_price, fut_fair + fut_skew - spread_fut/2)
        fut_ask = fut_fair + fut_skew + spread_fut/2
        fut_bid, fut_ask = self._apply_randomized_cross(fut_bid, fut_ask, sigma, round_info, cross_prob)
        quotes[fut_id] = (fut_bid, fut_ask)

        def option_delta(kind: str, K: float) -> float:
            if sigma <= 1e-9:
                p_itm = 1.0 if (mu > K) else 0.0 if mu < K else 0.5
            else:
                d = (mu - K) / sigma
                p_itm = Phi(d)
            return p_itm if kind=="C" else (p_itm - 1.0)

        delta_room = max(0.0, self.delta_cap - abs(self._net_delta))
        opt_allowed = delta_room > 0.25

        for pid, kind, K in chosen:
            fair = self._bachelier(mu, sigma, K, kind)
            intrinsic = max(0.0, (mu - K) if kind=="C" else (K - mu))

            bid = max(min_price, fair - spread_opt/2)
            ask = fair + spread_opt/2
            bid = max(bid, intrinsic)
            if ask <= bid: ask = bid + tick

            cp = cross_prob * (0.6 + 0.4 * max(0.0, 1.0 - abs(self._net_delta)/max(1.0, self.delta_cap)))
            bid, ask = self._apply_randomized_cross(bid, ask, sigma, round_info, cp)

            dlt = option_delta(kind, K)
            if abs(self._net_delta + dlt) > self.delta_cap:
                mid = 0.5*(bid+ask)
                widen = 0.5*max(spread_opt, 2.0)
                bid = max(min_price, mid - widen*1.1)
                ask = mid + widen*1.1

            if opt_allowed:
                quotes[pid] = (bid, ask)

        self._prev_seen = seen
        self._prev_sum = current_sum

        return quotes

    def _mc_terminal_stats(self, current_sum: float, remaining: int, base: np.ndarray, sims: int) -> Tuple[float, float]:
        if base.size == 0:
            return current_sum, 1.0
        rng = self._rng or np.random.default_rng()
        sim = np.full(sims, current_sum, dtype=np.float64)
        rem = int(remaining)
        CHUNK = 2048
        while rem > 0:
            c = CHUNK if rem >= CHUNK else rem
            draws = rng.choice(base, size=(sims, c), replace=True)
            sim += draws.sum(axis=1)
            rem -= c
        mu = float(np.mean(sim))
        sigma = float(np.std(sim))
        return mu, sigma

    @staticmethod
    def _loglik(x: float, mu: float, var: float) -> float:
        var = max(1e-6, var)
        return -0.5*((x-mu)**2/var + math.log(var))

    def _apply_randomized_cross(self, bid: float, ask: float, sigma: float,
                                round_info: Dict[str, Any], cross_prob: float) -> Tuple[float,float]:
        if round_info.get("confirmed_final_sum") is not None:
            return bid, ask
        s_idx = int(round_info.get("current_sub_round", 1))
        seed = self._tilt_seed + 131 * s_idx
        rng = random.Random(seed)
        if rng.random() < cross_prob:
            prefer_sell = (rng.random() < 0.5 + 0.25 * (1.0 if self._net_delta > 0 else -1.0 if self._net_delta < 0 else 0.0))
            eps = max(1.0, self.sigma_cross_frac * max(1.0, sigma))
            if prefer_sell:
                ask = min(ask, bid + 0.25*eps)
            else:
                bid = max(bid, ask - 0.25*eps)
            if bid >= ask:
                mid = 0.5*(bid+ask)
                bid, ask = mid-0.01, mid+0.01
        return bid, ask

    def _bachelier(self, mu: float, sigma: float, K: float, kind: str) -> float:
        if sigma <= 1e-12:
            return max(0.0, (mu - K) if kind=="C" else (K - mu))
        d = (mu - K) / sigma
        phi = math.exp(-0.5 * d*d) / math.sqrt(2*math.pi)
        if kind == "C":
            return sigma * phi + (mu - K) * Phi(d)
        else:
            return sigma * phi + (K - mu) * Phi(-d)

    def _update_positions_from_trades(self, my_trades: Any) -> None:
        if hasattr(my_trades, "_positions"):
            self._pos_by_pid.clear()
            for pid, pos in my_trades._positions.items():
                qty = 0
                for t in getattr(pos, "trades", []):
                    if getattr(t, "buyer_id", None) == getattr(my_trades, "team_id", None):
                        qty += int(getattr(t, "quantity", 0))
                    elif getattr(t, "seller_id", None) == getattr(my_trades, "team_id", None):
                        qty -= int(getattr(t, "quantity", 0))
                self._pos_by_pid[pid] = qty

        net_delta = 0.0
        for pid, qty in self._pos_by_pid.items():
            parts = pid.split(",")
            if len(parts) >= 2 and parts[1] == "F":
                net_delta += qty
            elif len(parts) == 4 and parts[1] in ("C","P"):
                dlt_unit = 0.5 if parts[1]=="C" else -0.5
                net_delta += qty * dlt_unit
        self._net_delta = net_delta
