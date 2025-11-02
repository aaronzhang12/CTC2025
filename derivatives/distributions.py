# ========================
# Distribution generators
# ========================
import numpy as np
from typing import Dict

def _clip_int(arr: np.ndarray, lo: int, hi: int) -> np.ndarray:
    x = np.clip(arr.round(), lo, hi)
    return x.astype(int)

def _sample_from_pmf(n: int, p: np.ndarray) -> np.ndarray:
    """Sample n rolls from faces 1..len(p) with probabilities p (p sums to 1)."""
    faces = np.arange(1, len(p) + 1, dtype=int)
    return np.random.choice(faces, size=n, p=p)

def dist_uniform(n: int, sides: int) -> np.ndarray:
    return np.random.randint(1, sides + 1, size=n, dtype=int)

def dist_beta(n: int, sides: int, a: float, b: float) -> np.ndarray:
    x = np.random.beta(a, b, size=n)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)

def dist_triangular(n: int, sides: int, mode_frac: float) -> np.ndarray:
    a, b, c = 0.0, 1.0, mode_frac
    x = np.random.triangular(a, c, b, size=n)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)

def dist_truncnorm(n: int, sides: int, mean_frac: float, std_frac: float) -> np.ndarray:
    mu = mean_frac
    sigma = std_frac
    x = np.random.normal(mu, sigma, size=n)
    x = np.clip(x, 0.0, 1.0)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)

def dist_pareto_heavy(n: int, sides: int, alpha: float = 1.75) -> np.ndarray:
    x = (np.random.pareto(alpha, size=n) + 1.0)  # heavy right tail
    x = x / np.max(x)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)

def dist_bimodal_beta(n: int, sides: int, a1=2, b1=8, a2=8, b2=2, mix=0.5) -> np.ndarray:
    k = np.random.binomial(1, mix, size=n)
    x1 = np.random.beta(a1, b1, size=n)
    x2 = np.random.beta(a2, b2, size=n)
    x  = np.where(k == 1, x1, x2)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)

def dist_step_spiky(n: int, sides: int) -> np.ndarray:
    k = np.random.choice([0, 1, 2], p=[0.4, 0.2, 0.4], size=n)
    out = np.empty(n, dtype=int)
    low  = np.random.randint(1, int(0.2*sides)+1, size=(k == 0).sum())
    mid  = np.random.choice([int(0.35*sides), int(0.5*sides), int(0.65*sides)], size=(k == 1).sum())
    high = np.random.randint(int(0.8*sides), sides+1, size=(k == 2).sum())
    out[k == 0] = low
    out[k == 1] = mid
    out[k == 2] = high
    return out

# =======================================================
# NEW Distributions to add more variety to the backtest
# =======================================================

def dist_power_law(n: int, sides: int, a: float = 5.0) -> np.ndarray:
    """
    Tests handling of extreme but not impossible outliers (less extreme than Pareto).
    Generates many low values and a few high values.
    `a` > 1: more low values.
    """
    x = np.random.power(a, size=n)
    vals = 1 + (1 - x) * (sides - 1) # Invert to get a left skew (many high vals)
    return _clip_int(vals, 1, sides)

def dist_hollow_out(n: int, sides: int, gap_frac: float = 0.5) -> np.ndarray:
    """
    Tests models on a distribution with no central tendency. Rolls are either
    very low or very high, but almost never in the middle.
    This can break simple mean/variance models.
    """
    low_high_split = np.random.binomial(1, 0.5, size=n)
    low_max = int((sides * (1 - gap_frac)) / 2)
    high_min = sides - low_max

    low_rolls = np.random.randint(1, low_max + 1, size=n)
    high_rolls = np.random.randint(high_min, sides + 1, size=n)

    return np.where(low_high_split == 0, low_rolls, high_rolls)

def dist_uniform_with_spike(n: int, sides: int, p_spike: float = 0.15) -> np.ndarray:
    """
    Tests if a strategy over-fits to a single, frequently occurring outlier.
    Most rolls are uniform, but a certain percentage are fixed at a high value.
    """
    is_spike = np.random.binomial(1, p_spike, size=n)
    spike_value = int(0.9 * sides)
    uniform_rolls = np.random.randint(1, sides + 1, size=n)
    return np.where(is_spike == 1, spike_value, uniform_rolls)

def dist_lognormal(n: int, sides: int, sigma: float = 1.0) -> np.ndarray:
    """
    A common distribution in finance, heavily right-skewed.
    Generates a long tail of high-value rolls, which can dramatically
    affect the sum. A good test for risk management.
    """
    x = np.random.lognormal(mean=0, sigma=sigma, size=n)
    # Normalize to [0, 1] to map to sides
    x = (x - np.min(x)) / (np.max(x) - np.min(x))
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)

# extra distributions for testing
def dist_trapezoid_center(
    n: int, sides: int,
    core_lo_frac: float = 0.35,
    core_hi_frac: float = 0.65,
    core_weight: float = 0.8,
) -> np.ndarray:
    """
    Flat-top ('trapezoid'): heavy, nearly-uniform center with lighter tails.
    Stresses ATM spread tightening & strike spacing when variance is high but tails are light.
    """
    core_lo = max(0.0, min(core_lo_frac, core_hi_frac))
    core_hi = min(1.0, max(core_lo_frac, core_hi_frac))
    u_core = np.random.binomial(1, core_weight, size=n).astype(bool)

    # sample core
    x_core = np.random.uniform(core_lo, core_hi, size=u_core.sum()) if u_core.any() else np.array([], dtype=float)

    # sample tails proportionally to their widths
    lo_len = core_lo
    hi_len = 1.0 - core_hi
    tail_size = (~u_core).sum()
    if tail_size > 0 and (lo_len + hi_len) > 0:
        take_hi = np.random.binomial(1, hi_len / (lo_len + hi_len), size=tail_size).astype(bool)
        x_tail = np.empty(tail_size, dtype=float)
        lo_ct = np.count_nonzero(~take_hi)
        hi_ct = np.count_nonzero(take_hi)
        if lo_ct:
            x_tail[~take_hi] = np.random.uniform(0.0, core_lo, size=lo_ct)
        if hi_ct:
            x_tail[take_hi] = np.random.uniform(core_hi, 1.0, size=hi_ct)
    else:
        x_tail = np.random.uniform(0.0, 1.0, size=tail_size)

    x = np.empty(n, dtype=float)
    x[u_core] = x_core
    x[~u_core] = x_tail
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)


def dist_beta_u(n: int, sides: int, a: float = 0.5, b: float = 0.5) -> np.ndarray:
    """
    U-shaped (fat tails on both ends). Differs from your bimodal/step: continuous mass near 1 and F.
    Hammers wing pricing & smile.
    """
    x = np.random.beta(a, b, size=n)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)


def dist_exponential_tilt(n: int, sides: int, k: float = 3.0, direction: str = "right") -> np.ndarray:
    """
    Monotone PMF ~ exp(k x) on [0,1] (truncated exponential in value-space).
    direction='right' -> density increases toward F (positive skew).
    direction='left'  -> density increases toward 1 (negative skew).
    More curved than your linear tilt / power.
    """
    if abs(k) < 1e-6:
        x = np.random.uniform(0.0, 1.0, size=n)
    else:
        u = np.random.uniform(0.0, 1.0, size=n)
        x = np.log1p(u * (np.exp(k) - 1.0)) / k
    if direction == "left":
        x = 1.0 - x
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)


def dist_contaminated_center(
    n: int, sides: int,
    mean_frac: float = 0.5,
    std_frac: float = 0.03,
    eps_noise: float = 0.05
) -> np.ndarray:
    """
    Contaminated normal: tight center + rare uniform outliers.
    Catches strategies that overtrust a 'nice' core and ignore 5% wide noise.
    """
    z = np.random.binomial(1, 1.0 - eps_noise, size=n).astype(bool)
    core = np.clip(np.random.normal(mean_frac, std_frac, size=z.sum()), 0.0, 1.0) if z.any() else np.array([], float)
    noise = np.random.uniform(0.0, 1.0, size=(~z).sum()) if (~z).any() else np.array([], float)
    x = np.empty(n, dtype=float)
    x[z] = core
    x[~z] = noise
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)


def dist_residue_heaped(
    n: int, sides: int,
    period: int = 100,
    residues: tuple = (0,),
    heap_prob: float = 0.6
) -> np.ndarray:
    """
    'Heaping'/aliasing: values congruent to specific residues mod `period` occur more often.
    Mimics reporting/rounding artifacts; variance looks odd vs. shape.
    """
    all_vals = np.arange(1, sides + 1)
    mask = np.isin(all_vals % period, residues)
    heap_vals = all_vals[mask]
    rest_vals = all_vals[~mask]
    if heap_vals.size == 0 or heap_prob <= 0:
        return np.random.choice(all_vals, size=n)
    if rest_vals.size == 0 or heap_prob >= 1:
        return np.random.choice(heap_vals, size=n)

    take_heap = np.random.binomial(1, heap_prob, size=n).astype(bool)
    out = np.empty(n, dtype=int)
    out[take_heap] = np.random.choice(heap_vals, size=take_heap.sum())
    out[~take_heap] = np.random.choice(rest_vals, size=(~take_heap).sum())
    return out


def dist_ladder_bins(
    n: int, sides: int,
    bins: int = 10,
    gamma: float = 2.0
) -> np.ndarray:
    """
    'Ladder' PMF: piecewise-uniform bins with increasing weights (w_i ∝ (i+1)^gamma).
    Creates a smooth monotone with kinks at bin edges; tests interpolation/calibration.
    """
    bins = max(2, int(bins))
    edges = np.linspace(0.0, 1.0, bins + 1)
    w = (np.arange(bins) + 1.0) ** gamma
    p = w / w.sum()
    # sample which bin
    idx = np.random.choice(np.arange(bins), size=n, p=p)
    # uniform within chosen bin
    lo = edges[idx]
    hi = edges[idx + 1]
    x = lo + (hi - lo) * np.random.uniform(size=n)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)


def dist_topcoded_right(
    n: int, sides: int,
    mean_frac: float = 0.7,
    std_frac: float = 0.25,
    tau_frac: float = 0.9
) -> np.ndarray:
    """
    Right top-coding: sample from a broad normal-ish base then clamp at tau,
    creating an artificial pile at a high fixed value (censoring artifact).
    Useful to see if wing quotes respond to point mass at ~0.9*F.
    """
    x = np.clip(np.random.normal(mean_frac, std_frac, size=n), 0.0, 1.0)
    x = np.minimum(x, tau_frac)
    vals = 1 + x * (sides - 1)
    return _clip_int(vals, 1, sides)

# ---------- Exp-quadratic (U or ∩ shaped, numerically stable) ----------
def pmf_exp_quadratic(sides: int, alpha: float = 0.0, beta: float = +6.0) -> np.ndarray:
    """
    p(i) ∝ exp( alpha * x + beta * x^2 ), where x in [-1, +1] is a scaled face index.
    beta > 0 → U-shaped; beta < 0 → hump-shaped. Safe for large sides.
    """
    i = np.arange(1, sides + 1, dtype=float)
    x = (2.0 * (i - 1) / max(1, sides - 1)) - 1.0  # map 1..d → [-1,1]
    z = alpha * x + beta * (x ** 2)
    z -= z.max()  # stabilize exp
    w = np.exp(z)
    p = w / w.sum()
    return p

def dist_exp_quadratic(n: int, sides: int, alpha: float = 0.0, beta: float = +6.0) -> np.ndarray:
    return _sample_from_pmf(n, pmf_exp_quadratic(sides, alpha=alpha, beta=beta))

# ---------- Geometric tilt ----------
def pmf_geometric_tilt(sides: int, r: float = 1.0015) -> np.ndarray:
    """
    p(i) ∝ r^(i-1).  r>1 tilts to high faces; r<1 tilts to low faces.
    Uses a log-space shift to avoid overflow at large sides.
    """
    i0 = np.arange(sides, dtype=float)  # 0..d-1
    log_r = np.log(max(r, 1e-12))
    z = log_r * i0
    z -= z.max()
    w = np.exp(z)
    p = w / w.sum()
    return p

def dist_geometric_tilt(n: int, sides: int, r: float = 1.0015) -> np.ndarray:
    return _sample_from_pmf(n, pmf_geometric_tilt(sides, r=r))

# ---------- Power tilt ----------
def pmf_power_tilt(sides: int, gamma: float = +2.0) -> np.ndarray:
    """
    p(i) ∝ i^gamma. gamma>0 tilts to high faces; gamma<0 to low faces.
    """
    i = np.arange(1, sides + 1, dtype=float)
    w = np.power(i, gamma)
    p = w / w.sum()
    return p

def dist_power_tilt(n: int, sides: int, gamma: float = +2.0) -> np.ndarray:
    return _sample_from_pmf(n, pmf_power_tilt(sides, gamma=gamma))

# ---------- Dirichlet-smoothed from counts (posterior mean PMF) ----------
def pmf_dirichlet_smoothed_from_counts(
    sides: int, counts: Dict[int, int], alpha: float = 1.0
) -> np.ndarray:
    """
    counts: dict mapping {face(1..sides): observed_count}.
    Returns posterior-mean probabilities under Dirichlet(alpha).
    """
    v = np.array([counts.get(i, 0) + alpha for i in range(1, sides + 1)], dtype=float)
    p = v / v.sum()
    return p

def dist_dirichlet_smoothed_from_counts(
    n: int, sides: int, counts: Dict[int, int], alpha: float = 1.0
) -> np.ndarray:
    return _sample_from_pmf(n, pmf_dirichlet_smoothed_from_counts(sides, counts, alpha))