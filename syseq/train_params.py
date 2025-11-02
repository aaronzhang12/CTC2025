#!/usr/bin/env python3
"""
CTC - Fast Parameter Trainer (AAA mean reversion, BBB trend)
Reads a PriceTracker CSV export and emits trained_params.json.

Expected CSV columns (case-insensitive best-effort):
  - timestamp (string or datetime)
  - symbol (e.g., AAA, BBB)
  - mid  (preferred)  OR bid and ask (we'll compute mid)
We pivot by [timestamp, symbol] → mid price per symbol.

Usage:
  python train_params.py --csv prices_YYYYMMDD_HHMMSS.csv
  # optional: output path
  python train_params.py --csv prices.csv --out trained_params.json
"""

import os
import json
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd


# ----------------------------
# Utils
# ----------------------------
def _col(df, *names) -> Optional[str]:
    low = {c.lower(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    return None

def load_price_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Standardize columns
    c_sym = _col(df, "symbol")
    if not c_sym:
        raise ValueError("CSV must include a 'symbol' column")
    c_ts = _col(df, "timestamp", "time", "datetime")
    if not c_ts:
        # fabricate a monotonic time if missing
        df["_t"] = np.arange(len(df))
        c_ts = "_t"
    c_mid = _col(df, "mid", "mid_price")
    if not c_mid:
        c_bid = _col(df, "bid", "best_bid")
        c_ask = _col(df, "ask", "best_ask")
        if not (c_bid and c_ask):
            raise ValueError("Need either 'mid' or both 'bid' and 'ask' columns")
        df["__mid"] = (df[c_bid].astype(float) + df[c_ask].astype(float)) / 2.0
        c_mid = "__mid"
    out = df[[c_ts, c_sym, c_mid]].copy()
    out.columns = ["timestamp", "symbol", "mid"]
    # Ensure numeric mid
    out["mid"] = out["mid"].astype(float)
    return out

def pivot_prices(df: pd.DataFrame, syms: List[str]) -> pd.DataFrame:
    sub = df[df["symbol"].isin(syms)].copy()
    piv = sub.pivot(index="timestamp", columns="symbol", values="mid").sort_index()
    piv = piv.ffill().dropna(how="any")
    return piv

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def ewm_std(series: pd.Series, span: int) -> pd.Series:
    # std of returns (bps) to scale z
    ret = series.pct_change().fillna(0.0)
    vol = ret.ewm(span=span, adjust=False).std()
    # scale back to price std approximation
    return (vol * series.shift(1)).fillna(method="bfill")


# ----------------------------
# AAA Mean-Reversion backtest
# ----------------------------
@dataclass
class AAAMRParams:
    ma_span: int
    z_jump: float
    stretch_k: float
    exit_frac: float      # take fraction back to MA
    time_stop: int        # bars

def backtest_aaa_mr(px: pd.Series, p: AAAMRParams) -> Tuple[float, int]:
    """
    Simple event → fade model:
      - detect jump by z on price change vs ewm std
      - wait until price stretches k * std away from MA (in jump dir)
      - enter opposite for fade; exit when price closes exit_frac towards MA or time_stop
    """
    ma = ema(px, p.ma_span)
    sdev = ewm_std(px, max(10, p.ma_span // 2))
    ret = px.diff()

    pnl = 0.0
    trades = 0
    pos = 0  # we open flat, single-position model
    entry_px = 0.0
    target_px = 0.0
    timer = 0

    # state: 0 idle, +1 post-up-jump watch, -1 post-down-jump watch
    state = 0

    for t in range(2, len(px)):
        # update "jump" state
        z = 0.0
        if sdev.iloc[t-1] > 0:
            z = (ret.iloc[t-1]) / (sdev.iloc[t-1] if sdev.iloc[t-1] != 0 else 1.0)

        # detect jump (only when flat)
        if pos == 0:
            if z >= p.z_jump:
                state = +1
            elif z <= -p.z_jump:
                state = -1

        # consider entries only when flat
        if pos == 0 and state != 0:
            stretch = px.iloc[t] - ma.iloc[t]
            # stretch must be in the same direction of the jump
            if state == +1 and stretch >= p.stretch_k * (sdev.iloc[t] or 1.0):
                # enter SHORT → fade back to MA
                pos = -1
                entry_px = px.iloc[t]
                # exit at fraction back toward MA
                target_px = entry_px - p.exit_frac * (entry_px - ma.iloc[t])
                timer = p.time_stop
                trades += 1
                state = 0
            elif state == -1 and -stretch >= p.stretch_k * (sdev.iloc[t] or 1.0):
                # enter LONG
                pos = +1
                entry_px = px.iloc[t]
                target_px = entry_px - p.exit_frac * (entry_px - ma.iloc[t])  # toward MA
                timer = p.time_stop
                trades += 1
                state = 0

        # manage open position
        if pos != 0:
            timer -= 1
            cur = px.iloc[t]
            if pos < 0:
                # short: take profit if <= target, else time stop
                if cur <= target_px or timer <= 0:
                    pnl += (entry_px - cur)
                    pos = 0
            else:
                # long
                if cur >= target_px or timer <= 0:
                    pnl += (cur - entry_px)
                    pos = 0

    return pnl, trades


# ----------------------------
# BBB Trend backtest
# ----------------------------
@dataclass
class BBBTrendParams:
    fast: int
    slow: int
    diff_bps: float   # min diff in bps of price for entry/hold

def backtest_bbb_trend(px: pd.Series, p: BBBTrendParams) -> Tuple[float, int]:
    if p.fast >= p.slow:
        return -np.inf, 0
    ema_f = ema(px, p.fast)
    ema_s = ema(px, p.slow)
    diff = ema_f - ema_s
    bps = 10000.0 * diff / px  # basis points of edge

    pnl = 0.0
    trades = 0
    pos = 0  # +1 long, -1 short
    entry = 0.0

    for t in range(1, len(px)):
        # entry logic
        if pos == 0:
            if ema_f.iloc[t] > ema_s.iloc[t] and bps.iloc[t] >= p.diff_bps:
                pos = +1; entry = px.iloc[t]; trades += 1
            elif ema_f.iloc[t] < ema_s.iloc[t] and -bps.iloc[t] >= p.diff_bps:
                pos = -1; entry = px.iloc[t]; trades += 1
        else:
            # exit on cross back
            if pos > 0 and ema_f.iloc[t] <= ema_s.iloc[t]:
                pnl += px.iloc[t] - entry
                pos = 0
            elif pos < 0 and ema_f.iloc[t] >= ema_s.iloc[t]:
                pnl += entry - px.iloc[t]
                pos = 0

    # close at end (flat)
    if pos > 0:
        pnl += px.iloc[-1] - entry
    elif pos < 0:
        pnl += entry - px.iloc[-1]

    return pnl, trades


# ----------------------------
# Grid search & export
# ----------------------------
def train(df_csv: str, out_json: str) -> Dict[str, dict]:
    raw = load_price_csv(df_csv)
    piv = pivot_prices(raw, ["AAA", "BBB"])
    if not {"AAA", "BBB"}.issubset(set(piv.columns)):
        raise ValueError("CSV must contain prices for AAA and BBB")

    # AAA grid
    aaa_grid = [
        AAAMRParams(ma_span=span, z_jump=z, stretch_k=k, exit_frac=ef, time_stop=ts)
        for span in (30, 50, 80)
        for z in (2.0, 2.5, 3.0)
        for k in (1.0, 1.25, 1.5)
        for ef in (0.5, 0.7, 0.8)
        for ts in (30, 60, 90)
    ]
    best_aaa = None
    best_aaa_score = -1e18
    for p in aaa_grid:
        pnl, n = backtest_aaa_mr(piv["AAA"], p)
        score = pnl - 0.0 * n  # no penalty, or add small cost if you want
        if score > best_aaa_score:
            best_aaa_score = score
            best_aaa = p

    # BBB grid (keep small for speed)
    bbb_grid = [
        BBBTrendParams(fast=f, slow=s, diff_bps=db)
        for f in (10, 15, 20)
        for s in (60, 90, 120)
        for db in (1.0, 1.5, 2.0)  # bps
        if f < s
    ]
    best_bbb = None
    best_bbb_score = -1e18
    for p in bbb_grid:
        pnl, n = backtest_bbb_trend(piv["BBB"], p)
        score = pnl - 0.0 * n
        if score > best_bbb_score:
            best_bbb_score = score
            best_bbb = p

    params = {
        "AAA": {
            "strategy": "mean_reversion_jump_fade",
            "ma_span": best_aaa.ma_span,
            "z_jump": best_aaa.z_jump,
            "stretch_k": best_aaa.stretch_k,
            "exit_frac": best_aaa.exit_frac,
            "time_stop_bars": best_aaa.time_stop,
            "order_size": 5,
            "max_position": 300
        },
        "BBB": {
            "strategy": "ema_trend_follow",
            "fast": best_bbb.fast,
            "slow": best_bbb.slow,
            "diff_bps": best_bbb.diff_bps,
            "order_size": 5,
            "max_position": 200
        },
        "risk": {
            "global_pos_limit": 500,
            "cooldown_s": 0.4
        },
        "meta": {
            "source_csv": os.path.basename(df_csv),
            "aaa_cv_score": best_aaa_score,
            "bbb_cv_score": best_bbb_score
        }
    }

    with open(out_json, "w") as f:
        json.dump(params, f, indent=2)
    print(f"[OK] Wrote {out_json}")
    print(json.dumps(params, indent=2))
    return params


def parse_args():
    ap = argparse.ArgumentParser(description="CTC parameter trainer (AAA & BBB)")
    ap.add_argument("--csv", required=True, help="Path to PriceTracker CSV export")
    ap.add_argument("--out", default="trained_params.json", help="Output JSON path")
    return ap.parse_args()

def main():
    args = parse_args()
    train(args.csv, args.out)

if __name__ == "__main__":
    main()
