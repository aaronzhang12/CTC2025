#!/usr/bin/env python3
"""
Cornell Trading Competition - Main Trading Bot
Implements ETF arbitrage and other strategies
"""

import os
import time
import json
import argparse
from typing import Any, Optional, Dict, List
import requests
from dotenv import load_dotenv

from etf_arbitrage import ETFArbitrage, OrderBookSnapshot, ArbitrageOpportunity


# ----------------------------
# API Helpers (from template)
# ----------------------------
def build_headers(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key, "Content-Type": "application/json"}


def _raise_for_api_error(resp: requests.Response) -> None:
    if 200 <= resp.status_code < 300:
        return
    try:
        data = resp.json()
        detail = data.get("detail") if isinstance(data, dict) else None
    except Exception:
        detail = None
    msg = f"HTTP {resp.status_code}"
    if detail:
        msg += f": {detail}"
    raise RuntimeError(msg)


def api_get(base_url: str, path: str, api_key: str, params: Optional[dict[str, Any]] = None) -> Any:
    url = f"{base_url}{path}"
    resp = requests.get(url, headers=build_headers(api_key), params=params, timeout=15)
    _raise_for_api_error(resp)
    return resp.json()


def api_post(base_url: str, path: str, api_key: str, body: dict[str, Any]) -> Any:
    url = f"{base_url}{path}"
    resp = requests.post(url, headers=build_headers(api_key), data=json.dumps(body), timeout=10)
    if not (200 <= resp.status_code < 300):
        try:
            err = resp.json().get("detail", "")
        except Exception:
            err = resp.text
        raise RuntimeError(f"HTTP {resp.status_code}: {err}")
    return resp.json()


def api_delete(base_url: str, path: str, api_key: str) -> Any:
    """DELETE request helper"""
    url = f"{base_url}{path}"
    resp = requests.delete(url, headers=build_headers(api_key), timeout=10)
    _raise_for_api_error(resp)
    return resp.json()


# ----------------------------
# Market Data Functions
# ----------------------------
def get_order_book(base_url: str, api_key: str, symbol: str) -> Optional[OrderBookSnapshot]:
    """
    Fetch order book for a symbol and return best bid/ask

    Returns:
        OrderBookSnapshot with best prices, or None if unavailable
    """
    try:
        data = api_get(base_url, f"/api/v1/orderbook/{symbol}", api_key)

        bids = data.get("bids", [])
        asks = data.get("asks", [])

        best_bid = float(bids[0]["price"]) if bids else None
        best_ask = float(asks[0]["price"]) if asks else None
        bid_size = int(bids[0]["quantity"]) if bids else 0
        ask_size = int(asks[0]["quantity"]) if asks else 0

        return OrderBookSnapshot(
            symbol=symbol,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_size=bid_size,
            ask_size=ask_size
        )

    except Exception as e:
        print(f"[WARN] Failed to fetch order book for {symbol}: {e}")
        return None


def get_all_order_books(base_url: str, api_key: str, symbols: List[str]) -> Dict[str, OrderBookSnapshot]:
    """Fetch order books for all symbols"""
    order_books = {}

    for symbol in symbols:
        ob = get_order_book(base_url, api_key, symbol)
        if ob:
            order_books[symbol] = ob

    return order_books


def get_positions(base_url: str, api_key: str) -> Dict[str, int]:
    """
    Fetch current positions for all symbols

    Returns:
        Dict mapping symbol to position quantity
    """
    try:
        data = api_get(base_url, "/api/v1/positions", api_key)
        positions = {}

        for pos in data.get("positions", []):
            symbol = pos.get("symbol")
            quantity = pos.get("quantity", 0)
            positions[symbol] = quantity

        # Ensure all symbols are present
        for symbol in ["AAA", "BBB", "CCC", "ETF"]:
            if symbol not in positions:
                positions[symbol] = 0

        return positions

    except Exception as e:
        print(f"[WARN] Failed to fetch positions: {e}")
        return {"AAA": 0, "BBB": 0, "CCC": 0, "ETF": 0}


# ----------------------------
# Order Execution
# ----------------------------
def place_order(api_url: str, api_key: str, order: dict[str, Any]) -> Optional[dict]:
    """
    Send a single order to the API

    Returns:
        Order response dict if successful, None if failed
    """
    try:
        res = api_post(api_url, "/api/v1/orders", api_key, order)
        print(
            f"[OK] {order['side'].upper():4} {order['symbol']:5} "
            f"{order['quantity']:>3} @ {order.get('price', 'MKT')} ({order['order_type']})"
        )
        return res
    except Exception as e:
        print(f"[ERR] Failed order for {order['symbol']}: {e}")
        return None


def place_orders_batch(api_url: str, api_key: str, orders: List[dict[str, Any]]) -> None:
    """Execute multiple orders"""
    for order in orders:
        place_order(api_url, api_key, order)
        time.sleep(0.05)  # Small delay to avoid rate limiting


def cancel_all_orders(base_url: str, api_key: str) -> None:
    """Cancel all open orders"""
    try:
        data = api_get(base_url, "/api/v1/orders/open", api_key)
        orders = data.get("orders", [])

        for order in orders:
            order_id = order.get("order_id")
            try:
                api_delete(base_url, f"/api/v1/orders/{order_id}", api_key)
                print(f"[OK] Cancelled order {order_id}")
            except Exception as e:
                print(f"[WARN] Failed to cancel order {order_id}: {e}")

    except Exception as e:
        print(f"[WARN] Failed to fetch open orders: {e}")


# ----------------------------
# Main Trading Logic
# ----------------------------
def execute_arbitrage_trade(
    api_url: str,
    api_key: str,
    opportunity: ArbitrageOpportunity,
    order_books: Dict[str, OrderBookSnapshot]
) -> None:
    """
    Execute an ETF arbitrage trade atomically

    Args:
        api_url: API base URL
        api_key: API key
        opportunity: The arbitrage opportunity
        order_books: Current order books for price information
    """
    qty = opportunity.quantity

    print(f"\n{'='*60}")
    print(f"ARBITRAGE DETECTED: {opportunity}")

    # Show available liquidity for this trade
    if opportunity.direction == "buy_etf":
        print(f"Trade: BUY {qty} ETF @ {opportunity.etf_price}, "
              f"SELL {qty} AAA+BBB+CCC @ {opportunity.basket_price:.2f}")
        print(f"Liquidity: ETF_ask={order_books['ETF'].ask_size} "
              f"AAA_bid={order_books.get('AAA').bid_size if 'AAA' in order_books else 0} "
              f"BBB_bid={order_books.get('BBB').bid_size if 'BBB' in order_books else 0} "
              f"CCC_bid={order_books.get('CCC').bid_size if 'CCC' in order_books else 0}")
    else:
        print(f"Trade: SELL {qty} ETF @ {opportunity.etf_price}, "
              f"BUY {qty} AAA+BBB+CCC @ {opportunity.basket_price:.2f}")
        print(f"Liquidity: ETF_bid={order_books['ETF'].bid_size} "
              f"AAA_ask={order_books.get('AAA').ask_size if 'AAA' in order_books else 0} "
              f"BBB_ask={order_books.get('BBB').ask_size if 'BBB' in order_books else 0} "
              f"CCC_ask={order_books.get('CCC').ask_size if 'CCC' in order_books else 0}")
    print(f"{'='*60}")

    orders = []

    if opportunity.direction == "buy_etf":
        # Buy ETF at ask, Sell components at bid
        orders.append({
            "symbol": "ETF",
            "side": "buy",
            "order_type": "limit",
            "quantity": qty,
            "price": opportunity.etf_price
        })

        for symbol in ["AAA", "BBB", "CCC"]:
            if symbol in order_books and order_books[symbol].best_bid:
                orders.append({
                    "symbol": symbol,
                    "side": "sell",
                    "order_type": "limit",
                    "quantity": qty,
                    "price": order_books[symbol].best_bid
                })

    else:  # sell_etf
        # Sell ETF at bid, Buy components at ask
        orders.append({
            "symbol": "ETF",
            "side": "sell",
            "order_type": "limit",
            "quantity": qty,
            "price": opportunity.etf_price
        })

        for symbol in ["AAA", "BBB", "CCC"]:
            if symbol in order_books and order_books[symbol].best_ask:
                orders.append({
                    "symbol": symbol,
                    "side": "buy",
                    "order_type": "limit",
                    "quantity": qty,
                    "price": order_books[symbol].best_ask
                })

    # DRY RUN MODE - Print orders instead of executing
    print("\n[DRY RUN] Orders that would be placed:")
    for i, order in enumerate(orders, 1):
        print(f"  {i}. {order['side'].upper():4} {order['quantity']:>3} {order['symbol']:5} "
              f"@ ${order['price']:.2f} ({order['order_type']})")
    
    cancel_all_orders(api_url, api_key)

    # UNCOMMENT BELOW TO ENABLE LIVE TRADING
    # place_orders_batch(api_url, api_key, orders)

    print(f"{'='*60}\n")


def trading_loop(
    api_url: str,
    api_key: str,
    symbols: List[str],
    loop: bool = True,
    sleep_time: float = 0.5
):
    """
    Main trading loop

    Args:
        api_url: API base URL
        api_key: API authentication key
        symbols: List of symbols to trade
        loop: If True, run continuously; if False, run once
        sleep_time: Seconds to sleep between iterations
    """
    # Initialize ETF arbitrage strategy
    arb_strategy = ETFArbitrage(
        threshold=0.05,      # Minimum $0.05 mispricing
        max_position=500,    # Competition limit
        min_profit=0.10      # Minimum $0.10 profit per share
    )

    print("\n" + "="*60)
    print("CORNELL TRADING COMPETITION - BOT STARTED")
    print("="*60)
    print("*** DRY RUN MODE - NO ACTUAL TRADING ***")
    print(arb_strategy.get_status())
    print("="*60 + "\n")

    iteration = 0

    while True:
        iteration += 1
        print(f"\n--- Iteration {iteration} ---")

        try:
            # 1. Fetch current positions
            positions = get_positions(api_url, api_key)
            arb_strategy.update_positions(positions)
            print(f"Positions: {positions}")

            # 2. Fetch all order books
            order_books = get_all_order_books(api_url, api_key, symbols)

            # Display current prices with liquidity
            for symbol, ob in order_books.items():
                if ob.best_bid and ob.best_ask:
                    spread = ob.spread if ob.spread else 0
                    print(f"{symbol}: Bid={ob.best_bid:.2f}({ob.bid_size}) "
                          f"Ask={ob.best_ask:.2f}({ob.ask_size}) "
                          f"Mid={ob.mid_price:.2f} Spread=${spread:.2f}")

            # Sanity check: Calculate expected ETF value
            if all(s in order_books for s in ["AAA", "BBB", "CCC", "ETF"]):
                basket_mid = arb_strategy.calculate_basket_value(order_books)
                etf_mid = order_books["ETF"].mid_price
                if basket_mid and etf_mid:
                    etf_deviation = etf_mid - basket_mid
                    etf_deviation_pct = (etf_deviation / basket_mid) * 100
                    print(f"\n[SANITY] Basket={basket_mid:.2f} ETF={etf_mid:.2f} "
                          f"Deviation=${etf_deviation:.2f} ({etf_deviation_pct:.2f}%)")

            # 3. Check for ETF arbitrage
            opportunity = arb_strategy.detect_arbitrage(order_books)

            if opportunity:
                execute_arbitrage_trade(api_url, api_key, opportunity, order_books)
            else:
                print("[INFO] No arbitrage opportunity detected")

            # 4. TODO: Add other strategies here
            # - BBB oil price lag strategy
            # - AAA procurement report strategy
            # - CCC GTI strategy

        except KeyboardInterrupt:
            print("\n[INFO] Shutting down...")
            break

        except Exception as e:
            print(f"[ERROR] Iteration {iteration} failed: {e}")

        # Check if we should continue
        if not loop:
            break

        time.sleep(sleep_time)

    print("\n" + "="*60)
    print("BOT STOPPED (DRY RUN MODE)")
    print("To enable live trading, uncomment line 276 in bot.py")
    print("="*60)


# ----------------------------
# Entry point
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Cornell Trading Competition Bot")
    parser.add_argument("--api-url", default=os.environ.get("CTC_API_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.environ.get("CTC_API_KEY") or os.environ.get("X_API_KEY"))
    parser.add_argument("--symbols", default="AAA,BBB,CCC,ETF", help="Comma-separated list of symbols")
    parser.add_argument("--loop", action="store_true", help="Continuously run (default: single iteration)")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep time between iterations (seconds)")
    return parser.parse_args()


def main():
    # Load api from dotenv
    load_dotenv()
    args = parse_args()

    api_key = os.environ.get("CTC_API_KEY")
    api_url = os.environ.get("CTC_API_URL")
    if not api_key or not api_url:
        print("API key and URL are required.")
        return 1

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]

    trading_loop(api_url, api_key, symbols, loop=args.loop, sleep_time=args.sleep)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())