#!/usr/bin/env python3
"""
CTC - Live Trader for AAA (MR) and BBB (Trend) using trained_params.json
Uses only your public API: /symbols, /orderbook/{sym}, /positions, /orders, /orders/all, /trades

Usage:
  # .env must have CTC_API_URL and CTC_API_KEY
  python trade_aaa_bbb.py --params trained_params.json --loop
  # single pass (debug)
  python trade_aaa_bbb.py --params trained_params.json --once
"""

import os
import time
import json
import argparse
from collections import deque
from dataclasses import dataclass
from typing import Any, Optional, Dict, List

import requests
from dotenv import load_dotenv


# ----------------------------
# API helpers (matches your template)
# ----------------------------
def hdr(api_key: str) -> Dict[str, str]:
    return {"X-API-Key": api_key, "Content-Type": "application/json"}

def api_get(url: str, path: str, api_key: str, params: Optional[dict]=None) -> Any:
    r = requests.get(f"{url}{path}", headers=hdr(api_key), params=params, timeout=10)
    if not (200 <= r.status_code < 300):
        raise RuntimeError(f"GET {path} -> {r.status_code} {r.text}")
    return r.json()

def api_post(url: str, path: str, api_key: str, body: dict) -> Any:
    r = requests.post(f"{url}{path}", headers=hdr(api_key), data=json.dumps(body), timeout=10)
    if not (200 <= r.status_code < 300):
        try:
            detail = r.json().get("detail", "")
        except Exception:
            detail = r.text
        raise RuntimeError(f"POST {path} -> {r.status_code}: {detail}")
    return r.json()

def api_delete(url: str, path: str, api_key: str) -> Any:
    r = requests.delete(f"{url}{path}", headers=hdr(api_key), timeout=10)
    if not (200 <= r.status_code < 300):
        raise RuntimeError(f"DELETE {path} -> {r.status_code} {r.text}")
    try:
        return r.json()
    except Exception:
        return {}


# ----------------------------
# Market wrappers
# ----------------------------
@dataclass
class Book:
    bid: Optional[float]
    ask: Optional[float]
    bid_size: int
    ask_size: int
    @property
    def mid(self) -> Optional[float]:
        if self.bid is None or self.ask is None:
            return None
        return 0.5*(self.bid + self.ask)
    @property
    def spread(self) -> Optional[float]:
        if self.bid is None or self.ask is None:
            return None
        return self.ask - self.bid

def get_book(base: str, key: str, sym: str) -> Optional[Book]:
    try:
        d = api_get(base, f"/api/v1/orderbook/{sym}", key)
        bids = d.get("bids", [])
        asks = d.get("asks", [])
        bid = float(bids[0]["price"]) if bids else None
        ask = float(asks[0]["price"]) if asks else None
        bid_sz = int(bids[0]["quantity"]) if bids else 0
        ask_sz = int(asks[0]["quantity"]) if asks else 0
        return Book(bid, ask, bid_sz, ask_sz)
    except Exception as e:
        print(f"[WARN] book {sym} failed: {e}")
        return None

def get_positions(base: str, key: str) -> Dict[str, int]:
    try:
        d = api_get(base, "/api/v1/positions", key)
        pos = {p["symbol"].upper(): int(p.get("quantity", 0)) for p in d.get("positions", [])}
        for s in ("AAA", "BBB"):
            pos.setdefault(s, 0)
        return pos
    except Exception as e:
        print(f"[WARN] positions failed: {e}")
        return {"AAA": 0, "BBB": 0}

def cancel_all(base: str, key: str, symbol: Optional[str] = None):
    path = "/api/v1/orders/all"
    if symbol:
        # inline query string for DELETE
        api_delete(base, f"{path}?symbol={symbol}", key)
    else:
        api_delete(base, path, key)

def place_market(base: str, key: str, sym: str, side: str, qty: int) -> Optional[str]:
    try:
        res = api_post(base, "/api/v1/orders", key, {
            "symbol": sym, "side": side, "order_type": "market", "quantity": qty, "price": None
        })
        print(f"[OK] {side.upper():4} {sym} x{qty} @ MKT  id={res.get('order_id')}")
        return res.get("order_id")
    except Exception as e:
        print(f"[ERR] MKT {side} {sym} x{qty} failed: {e}")
        return None


# ----------------------------
# Streaming stats (EMA & vol)
# ----------------------------
class StreamEMA:
    def __init__(self, span: int):
        self.alpha = 2.0 / (span + 1.0)
        self.val = None
    def update(self, x: float) -> float:
        self.val = x if self.val is None else (self.alpha * x + (1-self.alpha) * self.val)
        return self.val

class StreamVol:
    def __init__(self, span: int):
        self.alpha = 2.0 / (span + 1.0)
        self.mean = None
        self.var = 0.0
    def update(self, x: float) -> float:
        if self.mean is None:
            self.mean = x; self.var = 0.0
        else:
            delta = x - self.mean
            self.mean += self.alpha * delta
            self.var = (1 - self.alpha) * (self.var + self.alpha * delta * delta)
        return max(1e-9, self.var) ** 0.5


# ----------------------------
# AAA Mean-Reversion live
# ----------------------------
@dataclass
class AAAMRConf:
    ma_span: int
    z_jump: float
    stretch_k: float
    exit_frac: float
    time_stop_bars: int
    order_size: int
    max_position: int

class AAAEngine:
    def __init__(self, conf: AAAMRConf):
        self.conf = conf
        self.ma = StreamEMA(conf.ma_span)
        self.vol = StreamVol(max(10, conf.ma_span // 2))
        self.last_price = None
        self.state = 0   # 0 idle, +1 jumped up, -1 jumped down
        self.pos = 0
        self.entry = 0.0
        self.target = 0.0
        self.timer = 0

    def step(self, px: float, book: Book) -> Optional[Dict]:
        """
        Returns an order dict: {"side": "buy"/"sell", "qty": int} or None
        """
        m = self.ma.update(px)
        s = self.vol.update(px)
        order = None

        # jump detection (based on price change vs vol)
        if self.last_price is not None and s > 0:
            z = (px - self.last_price) / s
            if self.pos == 0:
                if z >= self.conf.z_jump:  self.state = +1
                elif z <= -self.conf.z_jump: self.state = -1
        self.last_price = px

        # entry logic (fade after stretch in jump direction)
        if self.pos == 0 and self.state != 0:
            stretch = px - m
            if self.state == +1 and stretch >= self.conf.stretch_k * s:
                # short
                self.pos = -1
                self.entry = px
                self.target = self.entry - self.conf.exit_frac * (self.entry - m)
                self.timer = self.conf.time_stop_bars
                order = {"side": "sell", "qty": self.conf.order_size}
                self.state = 0
            elif self.state == -1 and -stretch >= self.conf.stretch_k * s:
                # long
                self.pos = +1
                self.entry = px
                self.target = self.entry - self.conf.exit_frac * (self.entry - m)
                self.timer = self.conf.time_stop_bars
                order = {"side": "buy", "qty": self.conf.order_size}
                self.state = 0

        # exit management (if position open)
        if self.pos != 0:
            self.timer -= 1
            if (self.pos < 0 and px <= self.target) or (self.pos > 0 and px >= self.target) or self.timer <= 0:
                # exit
                side = "buy" if self.pos < 0 else "sell"
                qty = self.conf.order_size
                self.pos = 0
                return {"side": side, "qty": qty}

        return order


# ----------------------------
# BBB Trend live
# ----------------------------
@dataclass
class BBBTrendConf:
    fast: int
    slow: int
    diff_bps: float
    order_size: int
    max_position: int

class BBBEngine:
    def __init__(self, conf: BBBTrendConf):
        self.conf = conf
        self.ema_f = StreamEMA(conf.fast)
        self.ema_s = StreamEMA(conf.slow)
        self.pos = 0  # +1 long, -1 short

    def step(self, px: float, book: Book) -> Optional[Dict]:
        ef = self.ema_f.update(px)
        es = self.ema_s.update(px)
        if ef is None or es is None:
            return None
        diff_bps = 10000.0 * (ef - es) / max(px, 1e-9)

        # entries
        if self.pos == 0:
            if ef > es and diff_bps >= self.conf.diff_bps:
                self.pos = +1
                return {"side": "buy", "qty": self.conf.order_size}
            elif ef < es and -diff_bps >= self.conf.diff_bps:
                self.pos = -1
                return {"side": "sell", "qty": self.conf.order_size}
        else:
            # exits on cross back
            if self.pos > 0 and ef <= es:
                self.pos = 0
                return {"side": "sell", "qty": self.conf.order_size}
            if self.pos < 0 and ef >= es:
                self.pos = 0
                return {"side": "buy", "qty": self.conf.order_size}
        return None


# ----------------------------
# Orchestrator
# ----------------------------
def within_limits(cur_pos: int, change: int, max_pos: int, global_limit: int) -> bool:
    nxt = cur_pos + change
    return abs(nxt) <= max_pos and abs(nxt) <= global_limit

def run(params_path: str, once: bool, sleep_s: float):
    load_dotenv()
    base = (os.environ.get("CTC_API_URL") or "").rstrip("/")
    key  = os.environ.get("CTC_API_KEY")
    if not base or not key:
        raise SystemExit("Set CTC_API_URL and CTC_API_KEY in your .env")

    # load params
    with open(params_path, "r") as f:
        P = json.load(f)

    aaa = AAAEngine(AAAMRConf(**P["AAA"]))
    bbb = BBBEngine(BBBTrendConf(**P["BBB"]))
    global_limit = int(P["risk"]["global_pos_limit"])
    cooldown = float(P["risk"].get("cooldown_s", 0.4))

    print("="*64)
    print("CTC AAA/BBB Trader - LIVE")
    print(f"Params: {params_path}")
    print("="*64)

    iter_no = 0
    while True:
        iter_no += 1
        try:
            bkA = get_book(base, key, "AAA")
            bkB = get_book(base, key, "BBB")
            if not (bkA and bkB and bkA.mid and bkB.mid):
                print("[INFO] missing books; retry")
                time.sleep(sleep_s)
                if once: break
                continue

            pos = get_positions(base, key)  # {AAA, BBB}
            print(f"[BOOK] AAA {bkA.bid:.2f}/{bkA.ask:.2f} mid {bkA.mid:.2f} | "
                  f"BBB {bkB.bid:.2f}/{bkB.ask:.2f} mid {bkB.mid:.2f}  [pos {pos}]")

            # AAA step
            sigA = aaa.step(bkA.mid, bkA)
            if sigA:
                delta = sigA["qty"] if sigA["side"] == "buy" else -sigA["qty"]
                if within_limits(pos["AAA"], delta, P["AAA"]["max_position"], global_limit):
                    place_market(base, key, "AAA", sigA["side"], sigA["qty"])
                    pos["AAA"] += delta
                else:
                    print("[RISK] AAA limit hit; skip")

            # BBB step
            sigB = bbb.step(bkB.mid, bkB)
            if sigB:
                delta = sigB["qty"] if sigB["side"] == "buy" else -sigB["qty"]
                if within_limits(pos["BBB"], delta, P["BBB"]["max_position"], global_limit):
                    place_market(base, key, "BBB", sigB["side"], sigB["qty"])
                    pos["BBB"] += delta
                else:
                    print("[RISK] BBB limit hit; skip")

            time.sleep(cooldown if not once else 0.05)

        except KeyboardInterrupt:
            print("\n[INFO] stopping…")
            break
        except Exception as e:
            print(f"[ERROR] loop: {e}")
            time.sleep(0.4)

        if once:
            break


# ----------------------------
# CLI
# ----------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="CTC AAA/BBB Live Trader")
    ap.add_argument("--params", default="trained_params.json", help="Path to trained JSON params")
    ap.add_argument("--once", action="store_true", help="Run one iteration then exit")
    ap.add_argument("--loop", action="store_true", help="Run continuously")
    ap.add_argument("--sleep", type=float, default=0.4, help="Sleep between polls (sec)")
    return ap.parse_args()

def main():
    args = parse_args()
    run(args.params, once=args.once and not args.loop, sleep_s=args.sleep)

if __name__ == "__main__":
    main()
