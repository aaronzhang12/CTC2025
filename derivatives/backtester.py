#!/usr/bin/env python3
# backtester.py
#
# CTC Derivatives Case — Multi-Strategy Backtester & Matching Engine
# NOTE: Overall standings now use weighted ranks (students only):
#   score = 0.75 * sum_rounds(PnL_rank) + 0.25 * sum_rounds(TradeCount_rank)
# Lower is better.

from __future__ import annotations

import csv
import math
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple, Callable

import numpy as np

from classes import AbstractTradingStrategy, Product, Trade
from bots import (
    Baseline_TightFuturesMM,
    Baseline_BachelierOptionsMM,
    VarianceAwareStrategy,
    MonteCarloStrategy,
    InventoryDrivenStrategy,
    BayesianUpdatingStrategy,
    KdePricingStrategy,
    HigherMomentsOptionStrategy,
    MomentumTrendFollower,
    VolatilityArbitrageur,
    ChaosMonkeyStrategy
)

# IMPORTANT: avoid shadowing two different "MyStrategy" classes
from MonteCarloStrategy import MyStrategy as MCStudentStrategy           # Student Monte Carlo
from composite_strategy import CompositeMixtureStrategy
from stable_ensemble import StableEnsembleStrategy
from distribution_selector_strategy import MyStrategy as DistSelectorStrategy                  # Distribution selector

from distributions import (
    dist_uniform,
    dist_beta,
    dist_triangular,
    dist_truncnorm,
    dist_pareto_heavy,
    dist_bimodal_beta,
    dist_step_spiky,
    dist_power_law,
    dist_hollow_out,
    dist_uniform_with_spike,
    dist_lognormal,
    dist_trapezoid_center,
    dist_beta_u,
    dist_exponential_tilt,
    dist_contaminated_center,
    dist_residue_heaped,
    dist_ladder_bins,
    dist_topcoded_right,
    dist_exp_quadratic,
    dist_geometric_tilt,
    dist_power_tilt
)

# =========================
# Data / Positions / Views
# =========================

class Position:
    def __init__(self, product_id: str):
        self.product_id = product_id
        self.trades: List[Trade] = []
        self._owner_id: Optional[str] = None

    @property
    def position(self) -> int:
        qty = 0
        for t in self.trades:
            if t.product_id != self.product_id:
                continue
            if t.buyer_id == self._owner_id:
                qty += int(t.quantity)
            elif t.seller_id == self._owner_id:
                qty -= int(t.quantity)
        return qty

    @property
    def average_price(self) -> Optional[float]:
        if not self.trades:
            return None
        prices = [tr.price for tr in self.trades]
        return sum(prices) / len(prices) if prices else None

    def attach_owner(self, owner_id: str) -> None:
        self._owner_id = owner_id


class MyTradesView:
    def __init__(self, team_id: str, product_ids: Iterable[str]):
        self.team_id = team_id
        self._positions: Dict[str, Position] = {pid: Position(pid) for pid in product_ids}
        for pos in self._positions.values():
            pos.attach_owner(team_id)

    def ingest_trade(self, trade: Trade) -> None:
        if trade.product_id not in self._positions:
            self._positions[trade.product_id] = Position(trade.product_id)
            self._positions[trade.product_id].attach_owner(self.team_id)
        self._positions[trade.product_id].trades.append(trade)

    def get_position(self, product_id: str) -> Optional[Position]:
        return self._positions.get(product_id)

    def get_summary(self) -> Dict[str, Any]:
        open_positions = {pid: pos.position for pid, pos in self._positions.items() if pos.position != 0}
        return {"open_positions": open_positions, "num_products": len(self._positions)}


class Marketplace:
    def __init__(self, products: List[Product], dice_sides: int):
        self._products = products
        self._dice_sides = dice_sides

    def get_products(self) -> List[Product]:
        # Strategies should use product.id; our Product supports both id and product_id.
        return list(self._products)

    def get_die_num_faces(self) -> int:
        return self._dice_sides


def get_round_distributions(sides: int, num_rounds: int) -> List[Tuple[str, Callable[[int, int], np.ndarray]]]:
    base = [
        ("Uniform", lambda n, s: dist_uniform(n, s)),
        ("RightSkew_Beta(2,8)", lambda n, s: dist_beta(n, s, 2, 8)),
        ("LeftSkew_Beta(8,2)", lambda n, s: dist_beta(n, s, 8, 2)),
        ("Triangular(mode=0.7)", lambda n, s: dist_triangular(n, s, 0.7)),
        ("TruncNorm(mu=0.45,s=0.18)", lambda n, s: dist_truncnorm(n, s, 0.45, 0.18)),
        ("Pareto(alpha=1.75)", lambda n, s: dist_pareto_heavy(n, s, alpha=1.75)),
        ("BimodalBeta", lambda n, s: dist_bimodal_beta(n, s)),
        ("StepSpiky", lambda n, s: dist_step_spiky(n, s)),

        ("Norm(low_mu, low_var)", lambda n, s: dist_truncnorm(n, s, 0.2, 0.05)),
        ("Norm(mid_mu, high_var)", lambda n, s: dist_truncnorm(n, s, 0.5, 0.25)),
        ("Norm(high_mu, mid_var)", lambda n, s: dist_truncnorm(n, s, 0.8, 0.15)),
        ("PowerLaw(a=5)", lambda n, s: dist_power_law(n, s, 5)),
        ("HollowedOut(gap=0.5)", lambda n, s: dist_hollow_out(n, s, 0.5)),
        ("UniformWithSpike(p=0.15)", lambda n, s: dist_uniform_with_spike(n, s, 0.15)),
        ("LogNormal(sigma=1.0)", lambda n, s: dist_lognormal(n, s, 1.0)),

        ("TrapezoidCenter(0.35–0.65, w=0.8)", lambda n, s: dist_trapezoid_center(n, s, 0.35, 0.65, 0.8)),
        ("BetaU(a=b=0.5)",                lambda n, s: dist_beta_u(n, s, 0.5, 0.5)),
        ("ExpTiltRight(k=3)",             lambda n, s: dist_exponential_tilt(n, s, k=3.0, direction="right")),
        ("ExpTiltLeft(k=3)",              lambda n, s: dist_exponential_tilt(n, s, k=3.0, direction="left")),
        ("ContaminatedCenter(eps=0.05)",  lambda n, s: dist_contaminated_center(n, s, 0.5, 0.03, 0.05)),
        ("ResidueHeaped(p=100,res={0})",  lambda n, s: dist_residue_heaped(n, s, period=100, residues=(0,), heap_prob=0.6)),
        ("LadderBins(bins=10,γ=2)",       lambda n, s: dist_ladder_bins(n, s, bins=10, gamma=2.0)),
        ("TopcodedRight(τ=0.9)",          lambda n, s: dist_topcoded_right(n, s, mean_frac=0.7, std_frac=0.25, tau_frac=0.9)),

        ("ExpQuadratic(U, β=+8)",      lambda n, s: dist_exp_quadratic(n, s, alpha=0.0, beta=+8.0)),
        ("ExpQuadratic(∩, β=-8)",      lambda n, s: dist_exp_quadratic(n, s, alpha=0.0, beta=-8.0)),
        ("GeometricTilt(r=1.0015)",    lambda n, s: dist_geometric_tilt(n, s, r=1.0015)),
        ("GeometricTilt(r=0.9985)",    lambda n, s: dist_geometric_tilt(n, s, r=0.9985)),
        ("PowerTilt(γ=+2)",            lambda n, s: dist_power_tilt(n, s, gamma=+2.0)),
        ("PowerTilt(γ=-1)",            lambda n, s: dist_power_tilt(n, s, gamma=-1.0)),
    ]
    out: List[Tuple[str, Callable[[int, int], np.ndarray]]] = []
    i = 0
    while len(out) < num_rounds:
        out.append(base[i % len(base)])
        i += 1
    return out[:num_rounds]

# ===================
# Product construction
# ===================

def build_products_for_round(*, expiry_subround: int, strikes: List[int]) -> List[Product]:
    products: List[Product] = [Product(f"S,F,{expiry_subround}")]
    for k in strikes:
        k_i = int(k)
        products.append(Product(f"S,C,{expiry_subround},{k_i}"))
        products.append(Product(f"S,P,{expiry_subround},{k_i}"))
    return products

# ======================
# Matching / PnL helpers
# ======================

def is_option(product_id: str) -> bool:
    parts = product_id.split(",")
    return len(parts) == 4 and parts[1] in ("C", "P")

def is_future(product_id: str) -> bool:
    parts = product_id.split(",")
    return len(parts) == 3 and parts[1] == "F"

def parse_product(product_id: str) -> Tuple[str, str, int, Optional[int]]:
    parts = product_id.split(",")
    if parts[1] == "F":
        return parts[0], parts[1], int(parts[2]), None
    return parts[0], parts[1], int(parts[2]), int(parts[3])

def option_payoff(kind: str, strike: int, settlement_value: float) -> float:
    if kind == "C":
        return max(0.0, settlement_value - strike)
    return max(0.0, strike - settlement_value)

# =======================
# Team context / PnL book
# =======================

class TeamContext:
    def __init__(self, team_id: str, strategy: AbstractTradingStrategy, is_bot: bool = True):
        self.team_id = team_id
        self.strategy = strategy
        self.is_bot = is_bot
        self.my_trades_view: Optional[MyTradesView] = None
        self.trade_count = 0
        self.pnl_by_round: Dict[int, float] = {}
        self._cash_flow: float = 0.0
        self._fut_legs: List[Tuple[str, float, int]] = []  # (pid, price, sign)

    def reset_for_round(self, product_ids: Iterable[str]) -> None:
        self.my_trades_view = MyTradesView(self.team_id, product_ids)
        self.trade_count = 0
        self._cash_flow = 0.0
        self._fut_legs.clear()

    def record_trade(self, t: Trade) -> None:
        assert self.my_trades_view is not None
        self.my_trades_view.ingest_trade(t)
        self.trade_count += 1
        if is_option(t.product_id):
            if t.buyer_id == self.team_id:
                self._cash_flow -= t.price * t.quantity
            elif t.seller_id == self.team_id:
                self._cash_flow += t.price * t.quantity
        elif is_future(t.product_id):
            sign = +1 if t.buyer_id == self.team_id else (-1 if t.seller_id == self.team_id else 0)
            if sign != 0:
                self._fut_legs.append((t.product_id, t.price, sign))

    def settle_round(self, round_id: int, settlement_value: float) -> float:
        pnl = self._cash_flow
        assert self.my_trades_view is not None
        for pos in self.my_trades_view._positions.values():
            for tr in pos.trades:
                if is_option(tr.product_id):
                    _, kind, _, strike = parse_product(tr.product_id)
                    payoff = option_payoff(kind, strike, settlement_value) * tr.quantity
                    if tr.buyer_id == self.team_id:
                        pnl += payoff
                    elif tr.seller_id == self.team_id:
                        pnl -= payoff
        for pid, px, sign in self._fut_legs:
            pnl += sign * (settlement_value - px)
        self.pnl_by_round[round_id] = pnl
        return pnl

# ================
# Core game engine
# ================

class Engine:
    def __init__(
        self,
        *,
        dice_sides: int = 10_000,
        num_rounds: int = 8,
        subrounds: int = 10,
        rolls_per_subround: int = 2_000,
        training_rolls_per_round: int = 10_000,
        strikes_count: int = 9,
        rng_seed: Optional[int] = None,
        log_trades_csv: str = "trades_log.csv",
        log_round_summary_csv: str = "round_summary.csv",
        log_quotes_csv: Optional[str] = "quotes_log.csv",
        distributions: Optional[List[Tuple[str, Callable[[int, int], np.ndarray]]]] = None,
    ):
        self.dice_sides = dice_sides
        self.num_rounds = num_rounds
        self.subrounds = subrounds
        self.rolls_per_subround = rolls_per_subround
        self.training_rolls_per_round = training_rolls_per_round
        self.strikes_count = strikes_count

        # RNG seeding: deterministic if seed is provided, truly random otherwise
        self.rng_seed = rng_seed
        if rng_seed is None:
            random.seed()          # OS entropy / system time
            np.random.seed(None)   # OS entropy
        else:
            random.seed(rng_seed)
            np.random.seed(rng_seed)

        if distributions is not None:
            self.round_distributions = distributions
            self.num_rounds = len(distributions)
        else:
            self.round_distributions = get_round_distributions(dice_sides, num_rounds)

        self.log_trades_csv = log_trades_csv
        self.log_round_summary_csv = log_round_summary_csv
        self.log_quotes_csv = log_quotes_csv

        self._teams: List[TeamContext] = []
        self._products: List[Product] = []
        self._quotes_log_rows: List[List[Any]] = []
        self._trades_log_rows: List[List[Any]] = []
        self._round_summary_rows: List[List[Any]] = []

        # overall rank accumulation for students
        self._students: List[str] = []  # filled in run()
        self._overall_rank_sums: Dict[str, Dict[str, int]] = {}  # tid -> {sum_pnl, sum_trades, rounds}
        self._all_teams_ids: List[str] = []  # filled in run()
        self._overall_students: Dict[str, Dict[str, int]] = {}  # tid -> {sum_pnl, sum_trades, rounds, final_score}
        self._overall_all: Dict[str, Dict[str, int]] = {}  # tid -> {sum_pnl, sum_trades, rounds}

    def register_team(self, team: TeamContext) -> None:
        self._teams.append(team)

    def _flush_csvs(self) -> None:
        if self.log_trades_csv:
            with open(self.log_trades_csv, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["round", "subround", "product_id", "price", "buyer_id", "seller_id"])
                wr.writerows(self._trades_log_rows)
        if self.log_round_summary_csv:
            with open(self.log_round_summary_csv, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["round", "team", "is_bot", "pnl", "trades",
                             "pnl_rank_students", "trade_rank_students"])
                wr.writerows(self._round_summary_rows)
        if self.log_quotes_csv and self._quotes_log_rows:
            with open(self.log_quotes_csv, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["round", "subround", "team", "product_id", "bid", "ask"])
                wr.writerows(self._quotes_log_rows)

    def run(self) -> None:
        print("Starting CTC Derivatives Backtester...")
        print(f"Config: Rounds={self.num_rounds}, Subrounds={self.subrounds}, "
              f"Sides={self.dice_sides}, Seed={self.rng_seed}")

        game_cfg = {
            "seed": self.rng_seed,
            "num_rounds": self.num_rounds,
            "team_names": [t.team_id for t in self._teams],
            "dice_sides": self.dice_sides,
        }
        for t in self._teams:
            t.strategy.on_game_start({**game_cfg, "team_name": t.team_id})

        # init student list & accumulators
        self._students = [t.team_id for t in self._teams if not t.is_bot]
        self._overall_rank_sums = {tid: {"sum_pnl": 0, "sum_trades": 0, "rounds": 0} for tid in self._students}
        self._all_teams_ids = [t.team_id for t in self._teams]

        def _zero():
            return {"sum_pnl": 0, "sum_trades": 0, "rounds": 0, "final_score": 0}
        self._overall_students = {tid: _zero() for tid in self._students}
        self._overall_all = {tid: _zero() for tid in self._all_teams_ids}

        for r_idx in range(1, self.num_rounds + 1):
            self._run_one_round(r_idx)

        print("\nAll rounds complete.")
        self._print_overall_standings()
        self._flush_csvs()
        print("CSV logs written:",
              self.log_trades_csv,
              self.log_round_summary_csv,
              (self.log_quotes_csv or "(quotes log disabled)"))

    def _run_one_round(self, round_id: int) -> None:
        print(f"\n=== Round {round_id}/{self.num_rounds}: {self.round_distributions[round_id-1][0]} ===")
        _, sampler = self.round_distributions[round_id - 1]

        total_live = self.subrounds * self.rolls_per_subround
        all_subrolls = sampler(total_live, self.dice_sides)
        training_rolls = sampler(self.training_rolls_per_round, self.dice_sides)

        settlement_value = int(np.sum(all_subrolls))

        mu_roll = float(np.mean(training_rolls))
        var_roll = float(np.var(training_rolls, ddof=1)) if len(training_rolls) > 1 else ((self.dice_sides**2 - 1)/12.0)
        sum_mu = mu_roll * total_live
        sum_std = math.sqrt(var_roll * total_live)

        ks = np.linspace(sum_mu - 3 * sum_std, sum_mu + 3 * sum_std, self.strikes_count)
        strikes = [max(1, min(int(k), self.dice_sides * total_live)) for k in ks]
        self._products = build_products_for_round(expiry_subround=self.subrounds, strikes=strikes)
        product_ids = [p.id for p in self._products]  # use .id for compatibility

        for team in self._teams:
            team.reset_for_round(product_ids)

        revealed: List[int] = []
        for s_idx in range(1, self.subrounds + 1):
            new_rolls = all_subrolls[(s_idx - 1) * self.rolls_per_subround: s_idx * self.rolls_per_subround]
            revealed.extend(new_rolls)

            round_info = {
                "round_id": round_id,
                "current_sub_round": s_idx,
                "num_sub_rounds": self.subrounds,
                "expiry_sub_round": self.subrounds,
                "rolls_per_subround": self.rolls_per_subround,
                "confirmed_final_sum": settlement_value if s_idx == self.subrounds else None,
            }

            quotes_by_team: Dict[str, Dict[str, Tuple[float, float]]] = {}
            s_time = time.time()
            for team in self._teams:
                try:
                    q = team.strategy.make_market(
                        marketplace=Marketplace(self._products, self.dice_sides),
                        training_rolls=training_rolls,
                        my_trades=team.my_trades_view,
                        current_rolls=revealed,
                        round_info=round_info,
                    )
                except Exception as e:
                    print(f"[WARN] Strategy {team.team_id} error in make_market(): {e}")
                    q = {}

                s_count = self.strikes_count
                max_markets = 2 * s_count + 1
                valid: Dict[str, Tuple[float, float]] = {}
                for pid, val in q.items():
                    if pid not in product_ids:
                        continue
                    if (not isinstance(val, (tuple, list))) or len(val) != 2:
                        continue
                    bid, ask = val
                    if not (isinstance(bid, (int, float)) and isinstance(ask, (int, float))):
                        continue
                    if not (math.isfinite(bid) and math.isfinite(ask)):
                        continue
                    if bid >= ask:
                        continue
                    if pid in valid:
                        continue
                    valid[pid] = (float(bid), float(ask))
                    if len(valid) >= max_markets:
                        break
                quotes_by_team[team.team_id] = valid

                if self.log_quotes_csv:
                    for pid, (b, a) in valid.items():
                        self._quotes_log_rows.append([round_id, s_idx, team.team_id, pid, b, a])

            if s_idx in (1, self.subrounds):
                print(f"  Subround {s_idx:>2}/{self.subrounds}: quotes collected in {time.time() - s_time:.3f}s")

            # Match per product
            for pid in product_ids:
                book: List[Tuple[str, float, float]] = []
                for team_id, qmap in quotes_by_team.items():
                    if pid in qmap:
                        b, a = qmap[pid]
                        book.append((team_id, b, a))
                if not book:
                    continue

                bids = sorted([(t, b) for (t, b, a) in book], key=lambda x: (-x[1], x[0]))
                asks = sorted([(t, a) for (t, b, a) in book], key=lambda x: (x[1], x[0]))
                used_buyers: set = set()
                used_sellers: set = set()
                bi = 0; ai = 0
                while bi < len(bids) and ai < len(asks):
                    buyer, bid_px = bids[bi]
                    seller, ask_px = asks[ai]
                    if buyer == seller:
                        if bi <= ai: bi += 1
                        else: ai += 1
                        continue
                    if buyer in used_buyers: bi += 1; continue
                    if seller in used_sellers: ai += 1; continue
                    if bid_px >= ask_px:
                        px = 0.5 * (bid_px + ask_px)
                        t = Trade(product_id=pid, quantity=1.0, price=px,
                                  round_traded=round_id, buyer_id=buyer, seller_id=seller)
                        self._trades_log_rows.append([round_id, s_idx, pid, f"{px:.6f}", buyer, seller])
                        for team in self._teams:
                            if team.team_id in (buyer, seller):
                                team.record_trade(t)
                        used_buyers.add(buyer); used_sellers.add(seller)
                        bi += 1; ai += 1
                    else:
                        break

        # Settle
        total_pnl = 0.0
        perf: List[Tuple[str, float, int, bool]] = []
        for team in self._teams:
            pnl = team.settle_round(round_id, settlement_value)
            total_pnl += pnl
            perf.append((team.team_id, pnl, team.trade_count, team.is_bot))

        if abs(total_pnl) > 1e-6:
            print(f"[WARN] Round {round_id} not perfectly zero-sum (sum={total_pnl:.6f}) (float tol).")
        else:
            print(f"  ✓ Round {round_id} zero-sum within tolerance (|sum|={abs(total_pnl):.2e})")

        # ----- rank helpers -----
        def _rank_tables(perf_rows: List[Tuple[str, float, int, bool]]):
            # rows are (team_id, pnl, trade_count, is_bot)
            pnl_sorted = sorted(perf_rows, key=lambda x: (-x[1], x[0]))
            vol_sorted = sorted(perf_rows, key=lambda x: (-x[2], x[0]))
            pnl_rank = {tid: i + 1 for i, (tid, _, __, ___) in enumerate(pnl_sorted)}
            trade_rank = {tid: i + 1 for i, (tid, _, __, ___) in enumerate(vol_sorted)}
            return pnl_rank, trade_rank

        # ranks among students-only
        students_perf = [p for p in perf if not p[3]]
        if students_perf:
            pnl_rank_s, trade_rank_s = _rank_tables(students_perf)
            for tid in self._students:
                if tid in pnl_rank_s and tid in trade_rank_s:
                    rec = self._overall_students[tid]
                    rec["sum_pnl"] += pnl_rank_s[tid]
                    rec["sum_trades"] += trade_rank_s[tid]
                    rec["rounds"] += 1
        else:
            pnl_rank_s, trade_rank_s = {}, {}

        # ranks among ALL teams (students + bots), informational
        pnl_rank_all, trade_rank_all = _rank_tables(perf)
        for tid in self._all_teams_ids:
            if tid in pnl_rank_all and tid in trade_rank_all:
                rec = self._overall_all[tid]
                rec["sum_pnl"] += pnl_rank_all[tid]
                rec["sum_trades"] += trade_rank_all[tid]
                rec["rounds"] += 1

        # Round summary CSV (keep student ranks as before)
        for tid, pnl, trcount, is_bot in perf:
            self._round_summary_rows.append([
                round_id, tid, int(is_bot), f"{pnl:.6f}", trcount,
                pnl_rank_s.get(tid, ""), trade_rank_s.get(tid, ""),
            ])

        print(f"  Settlement S_T = {settlement_value}")
        print("  Strategy Performance (this round):")
        for tid, pnl, trcount, is_bot in sorted(perf, key=lambda x: (-x[1], x[0])):
            tag = "👤" if not is_bot else "🤖"
            print(f"   {tag} {tid}: PnL={pnl:,.2f} ({trcount} trades)")

    def _print_overall_standings(self) -> None:
        def _rows_from(accum: Dict[str, Dict[str, int]]) -> List[Tuple[str, float, int, int, int]]:
            rows = []
            for tid, rec in accum.items():
                r = rec["rounds"]
                if r > 0:
                    score_sum = 0.75 * rec["sum_pnl"] + 0.25 * rec["sum_trades"]
                    score_avg = score_sum / r
                    rows.append((tid, score_avg, rec["sum_pnl"], rec["sum_trades"], r))
            return rows

        # Lookup icon for team (student vs bot)
        tag = {t.team_id: ("👤" if not t.is_bot else "🤖") for t in self._teams}

        # Students-only leaderboard
        print("\nOverall Performance (75% PnL Rank + 25% Trade Count Rank):")
        stud_rows = _rows_from(self._overall_students)
        if not stud_rows:
            print("  (no student teams registered)")
        else:
            stud_rows.sort(key=lambda x: (x[1], x[0]))  # by score avg ascending
            for i, (tid, score, sump, sumt, rounds) in enumerate(stud_rows, start=1):
                print(f"#{i} {tag.get(tid,'👤')} {tid}: {score:.2f}")

        # All teams leaderboard (students + bots), informational
        print("\nAll Teams (students + bots) — same metric (lower is better):")
        all_rows = _rows_from(self._overall_all)
        all_rows.sort(key=lambda x: (x[1], x[0]))
        for i, (tid, score, sump, sumt, rounds) in enumerate(all_rows, start=1):
            print(f"#{i} {tag.get(tid,'🤖')} {tid}: {score:.2f}  "
                  f"(ΣPnL_rank={sump}, ΣTrade_rank={sumt}, rounds={rounds})")


# ==========
# Run script
# ==========

def main():
    engine = Engine(
        dice_sides=10_000,
        num_rounds=28,                 # ignored if `distributions` is provided
        subrounds=10,
        rolls_per_subround=2_000,
        training_rolls_per_round=10_000,
        strikes_count=9,
        rng_seed=None,  # <- truly random each run
        log_trades_csv="trades_log.csv",
        log_round_summary_csv="round_summary.csv",
        log_quotes_csv="quotes_log.csv",
    )

    teams: List[TeamContext] = [
        TeamContext("STUDENT_MyTradingStrategy", MCStudentStrategy(), is_bot=False),
        TeamContext("STUDENT_Composite", CompositeMixtureStrategy(), is_bot=False),
        TeamContext("STUDENT_StableEnsemble", StableEnsembleStrategy(), is_bot=False),
        TeamContext("DistributionSelector", DistSelectorStrategy(), is_bot=False),

        TeamContext("Bot_MarketMaker_Bach", Baseline_BachelierOptionsMM(base_spread=6.0), is_bot=True),
        TeamContext("BOT_TightFut", Baseline_TightFuturesMM(spread=4.0), is_bot=True),
        TeamContext("BOT_TightFut2", Baseline_TightFuturesMM(spread=6.0), is_bot=True),
        TeamContext("BOT_BachWide", Baseline_BachelierOptionsMM(base_spread=12.0), is_bot=True),
        TeamContext("BOT_VARIANCE_Aware", VarianceAwareStrategy(), is_bot=True),
        TeamContext("BOT_MONTE_Carlo", MonteCarloStrategy(), is_bot=True),
        TeamContext("BOT_INVENTORY_Driven", InventoryDrivenStrategy(), is_bot=True),
        TeamContext("BOT_BAYESIAN_Updating", BayesianUpdatingStrategy(), is_bot=True),

        TeamContext("BOT_ADV_KDE", KdePricingStrategy(), is_bot=True),
        TeamContext("BOT_ADV_Moments", HigherMomentsOptionStrategy(), is_bot=True),
        TeamContext("BOT_ADV_Momentum", MomentumTrendFollower(), is_bot=True),
        TeamContext("BOT_ADV_VolArb", VolatilityArbitrageur(), is_bot=True),
        TeamContext("BOT_ADV_ChaosMonkey", ChaosMonkeyStrategy(), is_bot=True)
    ]
    for t in teams:
        engine.register_team(t)

    engine.run()

if __name__ == "__main__":
    main()
