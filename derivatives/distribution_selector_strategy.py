# strategy.py
from __future__ import annotations
import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Tuple
import numpy as np

#from autograder.sdk.strategy_interface import AbstractTradingStrategy
from classes import AbstractTradingStrategy

# -------------------------
# Numerics / special funcs
# -------------------------
SQRT2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)

def phi(z: float) -> float:
    return math.exp(-0.5 * z * z) / SQRT_2PI

def Phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / SQRT2))

def softmax(scores: List[float]) -> np.ndarray:
    m = max(scores)
    exps = np.exp(np.array(scores, dtype=float) - m)
    Z = float(exps.sum())
    return exps / (Z if Z > 0 else 1.0)

def safe_div(a: float, b: float, default: float = 0.0) -> float:
    return a / b if b != 0 else default

# -------------------------
# Bachelier pricing (fast)
# -------------------------
def bachelier(m: float, s: float, K: float) -> Tuple[float, float, float, float]:
    s = max(1e-9, float(s))
    d = (m - K) / s
    Nd = Phi(d)
    nd = phi(d)
    call = max(0.0, (m - K) * Nd + s * nd)
    put  = max(0.0, (K - m) * (1.0 - Nd) + s * nd)
    dC = Nd
    dP = Nd - 1.0
    return call, put, dC, dP

# -------------------------
# Helpers
# -------------------------
def counts_to_vec(counts: Dict[int, int], d: int) -> np.ndarray:
    v = np.zeros(d, dtype=np.float64)
    for i, c in counts.items():
        if 1 <= i <= d:
            v[i - 1] += c
    return v

def normalize(w: np.ndarray) -> np.ndarray:
    w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    s = float(w.sum())
    return (w / s) if s > 0 else np.ones_like(w) / w.size

def pmf_mean_var(p: np.ndarray) -> Tuple[float, float]:
    d = p.size
    faces = np.arange(1, d + 1, dtype=np.float64)
    mu = float(np.dot(faces, p))
    var = float(np.dot(p, (faces - mu) ** 2))
    return mu, var

# ---------- Binning (anti-sparsity overfit) ----------
def make_bins(d: int, M: int = 200) -> List[Tuple[int, int]]:
    """Return M bins covering faces 1..d as closed intervals [lo, hi]."""
    M = max(20, min(M, d))
    edges = np.linspace(1, d + 1, M + 1).astype(int)
    bins: List[Tuple[int, int]] = []
    for j in range(M):
        lo = int(edges[j])
        hi = int(edges[j + 1] - 1)
        lo = max(1, min(lo, d))
        hi = max(lo, min(hi, d))
        bins.append((lo, hi))
    return bins

def bin_sums(vec: np.ndarray, bins: List[Tuple[int, int]]) -> np.ndarray:
    out = np.zeros(len(bins), dtype=np.float64)
    for k, (lo, hi) in enumerate(bins):
        out[k] = float(vec[lo - 1:hi].sum())
    return out

def loglik_binned(p_face: np.ndarray, c_face: np.ndarray, bins: List[Tuple[int, int]]) -> float:
    eps = 1e-15
    p_bin = bin_sums(p_face, bins)
    p_bin = normalize(p_bin)
    c_bin = bin_sums(c_face, bins)
    # only bins with counts matter
    mask = c_bin > 0
    return float(np.dot(c_bin[mask], np.log(np.maximum(p_bin[mask], eps))))

# -------------------------
# Candidate PMFs (fast fits)
# -------------------------
def model_uniform(d: int) -> Tuple[str, np.ndarray, int]:
    return "uniform", np.ones(d, dtype=np.float64) / d, 0

def model_dirichlet(counts: Dict[int, int], d: int, total_obs: float) -> Tuple[str, np.ndarray, int]:
    # α scales with sparsity: α ≈ c * (N/d)
    c = 3.0
    alpha = max(0.25, c * (total_obs / max(1.0, d)))
    den = total_obs + d * alpha
    p = np.array([(counts.get(i, 0) + alpha) / den for i in range(1, d + 1)], dtype=np.float64)
    return f"dirichlet(α≈{alpha:.2f})", p, d  # AIC penalizes heavily; binned LL tempers it

def model_exp_linear(counts: Dict[int, int], d: int) -> Tuple[str, np.ndarray, int]:
    total = max(1, sum(counts.values()))
    mu_hat = sum(i * counts.get(i, 0) for i in range(1, d + 1)) / total
    faces = np.arange(1, d + 1, dtype=np.float64)

    def mean_for(alpha: float) -> float:
        p = softmax([alpha * float(i) for i in range(1, d + 1)])
        return float(np.dot(faces, p))

    lo, hi = -8.0, 8.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if mean_for(mid) < mu_hat:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    p = softmax([alpha * float(i) for i in range(1, d + 1)])
    return f"exp_linear(α={alpha:.3f})", np.asarray(p, dtype=np.float64), 1

def model_power_tilt(counts: Dict[int, int], d: int) -> Tuple[str, np.ndarray, int]:
    total = max(1, sum(counts.values()))
    mu_hat = sum(i * counts.get(i, 0) for i in range(1, d + 1)) / total
    faces = np.arange(1, d + 1, dtype=np.float64)

    def pmf_for(gamma: float) -> np.ndarray:
        w = np.power(faces, float(gamma))
        return normalize(w)

    def mean_for(gamma: float) -> float:
        p = pmf_for(gamma)
        return float(np.dot(faces, p))

    lo, hi = -6.0, 8.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if mean_for(mid) < mu_hat:
            lo = mid
        else:
            hi = mid
    gamma = 0.5 * (lo + hi)
    return f"power_tilt(γ={gamma:.3f})", pmf_for(gamma), 1

def build_quadratic_for_beta(d: int, beta: float) -> np.ndarray:
    faces = np.arange(1, d + 1, dtype=np.float64)
    c = (d + 1.0) / 2.0
    x2 = ((faces - c) / d) ** 2
    return normalize(np.exp(beta * x2))

def model_center_band(d: int, width_frac: float, ratio: float, center_frac: float) -> Tuple[str, np.ndarray, int]:
    w = max(1, int(round(width_frac * d)))
    center = int(round(center_frac * d))
    lo = max(1, center - w // 2); hi = min(d, lo + w - 1)
    mask = np.zeros(d, dtype=np.float64)
    mask[lo - 1:hi] = 1.0
    n_hi = int(mask.sum()); n_lo = d - n_hi
    if n_hi == 0 or ratio <= 0:
        return "center_band", np.ones(d) / d, 2
    c_low = 1.0 / (n_lo + ratio * n_hi)
    c_high = ratio * c_low
    p = np.where(mask > 0, c_high, c_low)
    return f"center_band(w={width_frac:.2f},r={ratio:.1f})", p, 2

def model_uniform_plus_tail(d: int, counts: Dict[int, int], tau_frac: float) -> Tuple[str, np.ndarray, int]:
    thr = max(1, int(math.floor(tau_frac * d)))
    base = np.ones(d, dtype=np.float64) / d
    tail_mask = np.zeros(d, dtype=np.float64)
    tail_mask[thr - 1:] = 1.0
    n_tail = max(1, int(tail_mask.sum()))
    tail_p = tail_mask / n_tail
    total = max(1, sum(counts.values()))
    emp_tail = sum(c for i, c in counts.items() if i >= thr) / total
    base_tail = n_tail / d
    w = (emp_tail - base_tail) / max(1e-9, (1.0 - base_tail))
    w = float(np.clip(w, 0.0, 0.95))
    p = (1.0 - w) * base + w * tail_p
    return f"uniform+tail@{tau_frac:.2f}", p, 1

def model_residue_heap(d: int, counts: Dict[int, int], period: int = 100, residues: Tuple[int, ...] = (0,)) -> Tuple[str, np.ndarray, int]:
    base = np.ones(d, dtype=np.float64) / d
    mask = np.fromiter(((i % period in residues) for i in range(1, d + 1)), dtype=np.int8)
    mcount = int(mask.sum())
    if mcount == 0:
        return "residue_heap", base, 1
    heap_p = mask.astype(np.float64) / mcount
    total = max(1, sum(counts.values()))
    emp_heap = sum(c for i, c in counts.items() if (i % period) in residues) / total
    base_heap = mcount / d
    w = (emp_heap - base_heap) / max(1e-9, (1.0 - base_heap))
    w = float(np.clip(w, 0.0, 0.95))
    p = (1.0 - w) * base + w * heap_p
    return f"heap_mod{period}_{residues}", p, 1

def model_topk_spikes_plus_uniform(d: int, counts: Dict[int, int], k: int = 3) -> Tuple[str, np.ndarray, int]:
    base = np.ones(d, dtype=np.float64) / d
    if not counts:
        return "topk_spikes", base, 1
    items = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:max(1, k)]
    idx = [min(max(1, i), d) for i, _ in items]
    spike = np.zeros(d, dtype=np.float64)
    weights = np.array([c for _, c in items], dtype=np.float64)
    weights = weights / max(1.0, weights.sum())
    for j, w in zip(idx, weights):
        spike[j - 1] += w
    base_mass = len(idx) / d
    total = max(1, sum(counts.values()))
    emp_mass = sum(counts.get(j, 0) for j in idx) / total
    w = (emp_mass - base_mass) / max(1e-9, (1.0 - base_mass))
    w = float(np.clip(w, 0.0, 0.95))
    p = (1.0 - w) * base + w * spike
    return f"uniform+{k}spikes", p, 1

# -------------------------
# Strategy
# -------------------------
class MyStrategy(AbstractTradingStrategy):
    """
    Robust distribution selector with binning + uniform blending, Bachelier pricing,
    delta-aware quoting, and guardrails to revert toward simple mean when evidence is weak.
    """

    def __init__(self):
        # Quote controls
        self.min_tick = 0.1
        self.fut_base_spread = 6.0
        self.opt_base_spread = 8.0
        # uncertainty add-ons (smaller than before to avoid needless crossings)
        self.fut_uncert_scale = 0.0025
        self.opt_uncert_scale = 0.0075
        # inventory skew
        self.skew_strength_fut = 0.40
        self.skew_strength_opt = 0.40

        # Binning / blending
        self.num_bins = 200           # likelihood scored over these bins
        self.lr_scale = 200.0         # larger -> more conservative toward uniform
        self.z_guard = 0.75           # clamp center to within z*s of naive mean

        # internals
        self.team_name = "Unknown"
        self.dice_sides = 10_000

    def on_game_start(self, config: Dict[str, Any]) -> None:
        self.team_name = config.get("team_name", "Unknown")
        self.dice_sides = int(config.get("dice_sides", 10_000))

    def on_round_end(self, result: Dict[str, Any]) -> None:
        pass

    def on_game_end(self, summary: Dict[str, Any]) -> None:
        pass

    def make_market(
        self,
        *,
        marketplace: Any,
        training_rolls: Iterable[int],
        my_trades: Any,
        current_rolls: Iterable[int],
        round_info: Dict[str, Any],
    ) -> Dict[str, Tuple[float, float]]:

        d = int(marketplace.get_die_num_faces())
        products = marketplace.get_products()

        # timing / scale
        s_idx = int(round_info.get("current_sub_round", 1))
        expiry = int(round_info.get("expiry_sub_round", 10))
        rolls_per = int(round_info.get("rolls_per_subround", 2000))
        total_live = int(round_info.get("num_sub_rounds", expiry)) * rolls_per

        # data
        tr = list(training_rolls) if training_rolls is not None else []
        cr = list(current_rolls) if current_rolls is not None else []
        all_rolls = tr + cr
        counts = Counter(all_rolls)
        cvec = counts_to_vec(counts, d)
        total_obs = float(len(all_rolls))
        obs_sum = float(sum(cr))
        n_obs = int(len(cr))
        n_rem = max(0, total_live - n_obs)

        # ---------- 1) Candidate PMFs ----------
        models: List[Tuple[str, np.ndarray, int]] = []
        name, p, k = model_uniform(d);                                  models.append((name, p, k))
        name, p, k = model_dirichlet(counts, d, total_obs);             models.append((name, p, k))
        name, p, k = model_exp_linear(counts, d);                       models.append((name, p, k))
        name, p, k = model_power_tilt(counts, d);                       models.append((name, p, k))

        # Discrete normal-ish (centered) from sample moments
        # (safe even when tails weird; binning will decide)
        if total_obs > 1:
            mu = sum(i * c for i, c in counts.items()) / total_obs
            var = sum(((i - mu) ** 2) * c for i, c in counts.items()) / max(1.0, total_obs - 1.0)
            sigma = max(1.0, math.sqrt(max(1e-9, var)))
            faces = np.arange(1, d + 1, dtype=np.float64)
            p_norm = normalize(np.exp(-0.5 * ((faces - mu) / sigma) ** 2))
            models.append((f"discrete_normal", p_norm, 2))

        # U / ∩ via quadratic grid
        for b in (-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2):
            models.append((f"quad_beta={b:.1f}", build_quadratic_for_beta(d, b), 1))

        # trapezoid / flat-top (center at empirical median if available)
        bins_for_median = make_bins(d, M=200)
        cum = np.cumsum(cvec)
        med_idx = int(np.searchsorted(cum, 0.5 * cum[-1])) + 1 if cum[-1] > 0 else (d + 1) // 2
        center_frac = float(np.clip(med_idx / d, 0.05, 0.95))
        for w_frac in (0.20, 0.30, 0.40):
            for ratio in (1.5, 2.0):
                models.append(model_center_band(d, w_frac, ratio, center_frac))

        # artifacts: tail/topcode + residue heaps + local spikes
        for tau in (0.85, 0.90, 0.95):
            models.append(model_uniform_plus_tail(d, counts, tau))
        models.append(model_residue_heap(d, counts, period=100, residues=(0,)))
        for ksp in (1, 3):
            models.append(model_topk_spikes_plus_uniform(d, counts, ksp))

        # ---------- 2) Score by binned AIC ----------
        bins = make_bins(d, M=self.num_bins)
        best = ("uniform", np.ones(d) / d, 0, -1e300, float("inf"))
        ll_unif = loglik_binned(np.ones(d) / d, cvec, bins)
        for (nm, pmf, kpar) in models:
            # epsilon floor (no cross-family mixing)
            eps = 1e-15
            p = (1.0 - eps * d) * pmf + eps
            ll = loglik_binned(p, cvec, bins)
            AIC = -2.0 * ll + 2.0 * kpar
            if AIC < best[4]:
                best = (nm, p, kpar, ll, AIC)
        best_name, best_p, best_k, best_ll, best_AIC = best

        # ---------- 3) Confidence blend to uniform ----------
        # LR-type improvement over uniform (binned)
        delta_L = max(0.0, 2.0 * (best_ll - ll_unif))  # like 2ΔLL
        # map to confidence weight w in [0,1]
        w = 1.0 - math.exp(-delta_L / max(1.0, self.lr_scale))
        p_blend = normalize((1.0 - w) * (np.ones(d) / d) + w * best_p)

        # ---------- 4) Build (m, s) with guardrails ----------
        mu_roll, var_roll = pmf_mean_var(p_blend)
        # empirical mean/var per roll (naive)
        if total_obs > 0:
            emp_mean = float(np.mean(all_rolls))
            emp_var = float(np.var(all_rolls, ddof=1)) if total_obs > 1 else ((d**2 - 1) / 12.0)
        else:
            emp_mean = (1.0 + d) / 2.0
            emp_var = (d**2 - 1) / 12.0

        # blend model and empirical variance (variance is fragile -> be conservative)
        var_roll = 0.5 * var_roll + 0.5 * emp_var
        s_rem = math.sqrt(max(1e-9, var_roll) * n_rem)

        # model center for remaining sum
        m_model = obs_sum + mu_roll * n_rem
        # naive "mean only" center for remaining sum
        m_naive = (emp_mean * total_live)

        # clamp model toward naive if it deviates too far
        diff = m_model - m_naive
        limit = self.z_guard * s_rem
        if abs(diff) > limit:
            m = m_naive + math.copysign(limit, diff)
        else:
            m = m_model
        s = s_rem  # Bachelier uses remaining uncertainty only

        # ---------- 5) Portfolio delta snapshot ----------
        portfolio_delta = 0.0
        id_to_pos: Dict[str, int] = {}
        if my_trades is not None:
            for prod in products:
                pos = my_trades.get_position(prod.id)
                id_to_pos[prod.id] = 0 if (pos is None) else int(pos.position)

        for prod in products:
            parts = prod.id.split(",")
            if len(parts) == 3 and parts[1] == "F":
                portfolio_delta += id_to_pos.get(prod.id, 0)
            elif len(parts) == 4:
                kind = parts[1]
                K = float(parts[3])
                dN = (m - K) / max(1e-9, s)
                delta = Phi(dN) if kind == "C" else (Phi(dN) - 1.0)
                portfolio_delta += id_to_pos.get(prod.id, 0) * delta

        need_to_sell_delta = portfolio_delta > 0.0
        need_to_buy_delta  = portfolio_delta < 0.0

        # ---------- 6) Spreads / skew ----------
        progress = safe_div(n_obs, total_live, 0.0)           # 0..1
        progress_scale = 0.5 + 0.5 * progress
        fut_spread = max(self.min_tick, self.fut_base_spread * progress_scale + self.fut_uncert_scale * s)
        opt_spread = max(self.min_tick, self.opt_base_spread * progress_scale + self.opt_uncert_scale * s)

        quotes: Dict[str, Tuple[float, float]] = {}

        for prod in products:
            parts = prod.id.split(",")

            if len(parts) == 3 and parts[1] == "F":
                center = float(m)
                half = fut_spread / 2.0
                if s_idx == 1:
                    bid, ask = center - half, center + half
                else:
                    if need_to_sell_delta:
                        ask_half = half * (1.0 - self.skew_strength_fut)
                        bid_half = half * (1.0 + self.skew_strength_fut)
                    elif need_to_buy_delta:
                        bid_half = half * (1.0 - self.skew_strength_fut)
                        ask_half = half * (1.0 + self.skew_strength_fut)
                    else:
                        bid_half = ask_half = half
                    bid, ask = center - bid_half, center + ask_half
                bid = max(self.min_tick, float(bid))
                ask = max(bid + self.min_tick, float(ask))
                quotes[prod.id] = (bid, ask)

            elif len(parts) == 4 and parts[1] in ("C", "P"):
                kind = parts[1]
                K = float(parts[3])
                call_px, put_px, _, _ = bachelier(m, s, K)
                center = call_px if kind == "C" else put_px
                half = opt_spread / 2.0
                if s_idx == 1:
                    bid, ask = center - half, center + half
                else:
                    if need_to_sell_delta:
                        # sell calls (tighter ask), buy puts (tighter bid)
                        if kind == "C":
                            ask_half = half * (1.0 - self.skew_strength_opt)
                            bid_half = half * (1.0 + self.skew_strength_opt)
                        else:
                            bid_half = half * (1.0 - self.skew_strength_opt)
                            ask_half = half * (1.0 + self.skew_strength_opt)
                    elif need_to_buy_delta:
                        # buy calls (tighter bid), sell puts (tighter ask)
                        if kind == "C":
                            bid_half = half * (1.0 - self.skew_strength_opt)
                            ask_half = half * (1.0 + self.skew_strength_opt)
                        else:
                            ask_half = half * (1.0 - self.skew_strength_opt)
                            bid_half = half * (1.0 + self.skew_strength_opt)
                    else:
                        bid_half = ask_half = half
                    bid, ask = center - bid_half, center + ask_half
                bid = max(self.min_tick, float(bid))
                ask = max(bid + self.min_tick, float(ask))
                quotes[prod.id] = (bid, ask)

        # (Optional) debug:
        # if s_idx == 1:
        #     print(f"[{self.team_name}] best={best_name}, w={w:.2f}, mu={mu_roll:.1f}, s_rem={s:.1f}, m={m:.1f}")

        return quotes
