#!/usr/bin/env python3
"""
Test script for the comprehensive strategy
Demonstrates news parsing speed and trading decisions
"""

import time
from strategy_full import ComprehensiveStrategy, OrderBookSnapshot


def test_news_parsing_speed():
    """Test the speed of news parsing vs theoretical LLM times"""
    strategy = ComprehensiveStrategy()
    
    test_news = [
        "AAA awarded $2.5B major defense contract for F-35 production ramp",
        "Oil prices surge 8% as OPEC announces sharp supply cuts, Brent crude up $6",
        "GTI index up 6 points as congestion eases at major ports, throughput at record high",
        "AAA contract protest sustained by GAO, production delayed, significant setback",
        "Crude oil falls 5% on inventory build and weakening demand, WTI down to $72",
        "Strike disrupts major shipping lanes, GTI down 4 points, severe bottlenecks reported",
        "AAA wins sole-source $500M IDIQ ceiling increase, milestone C approved",
        "Oil supply disruption in Middle East, prices spike 12%, refineries at capacity",
        "Continental Cargo reports record volumes, lanes expanded, on-time delivery improves",
        "Defense budget cut rumors, AAA expansion plans may be deferred"
    ]
    
    print("=" * 70)
    print("NEWS PARSING SPEED TEST")
    print("=" * 70)
    print(f"Testing {len(test_news)} news items...")
    print()
    
    total_time = 0.0
    results = []
    
    for i, news in enumerate(test_news, 1):
        start = time.perf_counter()
        deltas = strategy.news_parser.parse_news(news)
        elapsed = time.perf_counter() - start
        total_time += elapsed
        results.append((news, deltas, elapsed))
    
    avg_time = total_time / len(test_news) * 1000  # Convert to ms
    
    print(f"Total time: {total_time*1000:.2f}ms")
    print(f"Average per news item: {avg_time:.3f}ms")
    print(f"\nComparison to LLM API:")
    print(f"  Our method: {avg_time:.3f}ms")
    print(f"  LLM API (typical): 300-1300ms")
    print(f"  SPEEDUP: {300/avg_time:.0f}x - {1300/avg_time:.0f}x FASTER")
    print()
    
    print("-" * 70)
    print("DETAILED RESULTS:")
    print("-" * 70)
    
    for i, (news, deltas, elapsed) in enumerate(results, 1):
        print(f"\n{i}. News ({elapsed*1000:.3f}ms):")
        print(f"   {news[:80]}...")
        print(f"   Predicted changes:")
        for symbol, delta in deltas.items():
            if abs(delta) > 0.001:
                print(f"     {symbol}: {delta*100:+.2f}%")


def test_etf_arbitrage():
    """Test ETF arbitrage detection"""
    strategy = ComprehensiveStrategy(
        max_position=500,
        arb_threshold=0.05
    )
    
    print("\n" + "=" * 70)
    print("ETF ARBITRAGE DETECTION TEST")
    print("=" * 70)
    
    # Scenario 1: ETF overpriced
    print("\nScenario 1: ETF Overpriced")
    print("-" * 70)
    order_books1 = {
        "AAA": OrderBookSnapshot("AAA", 100.0, 100.2, 100, 100),
        "BBB": OrderBookSnapshot("BBB", 50.0, 50.1, 100, 100),
        "CCC": OrderBookSnapshot("CCC", 75.0, 75.15, 100, 100),
        "ETF": OrderBookSnapshot("ETF", 225.5, 226.0, 50, 50),  # Sum should be ~225.35
    }
    
    fair_etf = strategy.calculate_etf_fair_value(order_books1)
    print(f"ETF fair value (mid): ${fair_etf:.2f}")
    print(f"ETF bid: ${order_books1['ETF'].best_bid:.2f}")
    print(f"ETF ask: ${order_books1['ETF'].best_ask:.2f}")
    print(f"Mispricing: ${order_books1['ETF'].best_bid - fair_etf:.3f} (ETF overvalued)")
    
    arb_opp = strategy.detect_etf_arbitrage(order_books1, time.time())
    if arb_opp:
        print(f"\n✓ ARBITRAGE DETECTED!")
        print(f"  Direction: {arb_opp['direction']}")
        print(f"  Edge: ${arb_opp['edge']:.3f}")
        print(f"  Quantity: {arb_opp['quantity']}")
        print(f"  Expected profit: ${arb_opp['edge'] * arb_opp['quantity']:.2f}")
    
    # Scenario 2: ETF underpriced
    print("\n\nScenario 2: ETF Underpriced")
    print("-" * 70)
    order_books2 = {
        "AAA": OrderBookSnapshot("AAA", 100.0, 100.2, 100, 100),
        "BBB": OrderBookSnapshot("BBB", 50.0, 50.1, 100, 100),
        "CCC": OrderBookSnapshot("CCC", 75.0, 75.15, 100, 100),
        "ETF": OrderBookSnapshot("ETF", 224.8, 225.0, 50, 50),  # Sum should be ~225.35
    }
    
    fair_etf = strategy.calculate_etf_fair_value(order_books2)
    print(f"ETF fair value (mid): ${fair_etf:.2f}")
    print(f"ETF bid: ${order_books2['ETF'].best_bid:.2f}")
    print(f"ETF ask: ${order_books2['ETF'].best_ask:.2f}")
    print(f"Mispricing: ${fair_etf - order_books2['ETF'].best_ask:.3f} (ETF undervalued)")
    
    arb_opp = strategy.detect_etf_arbitrage(order_books2, time.time())
    if arb_opp:
        print(f"\n✓ ARBITRAGE DETECTED!")
        print(f"  Direction: {arb_opp['direction']}")
        print(f"  Edge: ${arb_opp['edge']:.3f}")
        print(f"  Quantity: {arb_opp['quantity']}")
        print(f"  Expected profit: ${arb_opp['edge'] * arb_opp['quantity']:.2f}")


def test_news_trading_integration():
    """Test news processing + trading decision integration"""
    strategy = ComprehensiveStrategy(
        max_position=500,
        arb_threshold=0.05,
        news_decay_halflife=300.0
    )
    
    print("\n" + "=" * 70)
    print("NEWS + TRADING INTEGRATION TEST")
    print("=" * 70)
    
    # Process breaking news
    breaking_news = "AAA awarded $2.5B major defense contract, production ramp confirmed"
    print(f"\nBREAKING NEWS: {breaking_news}")
    
    current_time = time.time()
    strategy.process_news(breaking_news, current_time)
    
    deltas = strategy.news_parser.parse_news(breaking_news)
    print(f"\nNews impact:")
    for symbol, delta in deltas.items():
        if abs(delta) > 0.001:
            print(f"  {symbol}: {delta*100:+.2f}%")
    
    # Create order books
    order_books = {
        "AAA": OrderBookSnapshot("AAA", 100.0, 100.2, 100, 100),
        "BBB": OrderBookSnapshot("BBB", 50.0, 50.1, 100, 100),
        "CCC": OrderBookSnapshot("CCC", 75.0, 75.15, 100, 100),
        "ETF": OrderBookSnapshot("ETF", 225.2, 225.5, 50, 50),
    }
    
    print(f"\nGenerating trading decisions...")
    decisions = strategy.get_trading_decision(order_books, current_time)
    
    print(f"\nGenerated {len(decisions)} decisions:")
    for i, decision in enumerate(decisions, 1):
        print(f"\n  Decision {i}:")
        print(f"    Type: {decision['type']}")
        if decision['type'] == 'market_making':
            print(f"    Symbol: {decision['symbol']}")
            print(f"    Bid: ${decision['bid']:.2f}, Ask: ${decision['ask']:.2f}")
    
    # Test decay over time
    print(f"\n\nTesting news decay over time...")
    for seconds in [0, 60, 300, 600, 1200]:
        future_time = current_time + seconds
        adjusted_fair = strategy.get_news_adjusted_fair("AAA", 100.0, future_time)
        age_minutes = seconds / 60
        print(f"  After {age_minutes:.0f} min: AAA fair = ${adjusted_fair:.2f} "
              f"({(adjusted_fair/100 - 1)*100:+.2f}%)")


def test_mean_reversion():
    """Test mean reversion detection"""
    strategy = ComprehensiveStrategy(mean_reversion_z=2.0)
    
    print("\n" + "=" * 70)
    print("MEAN REVERSION TEST")
    print("=" * 70)
    
    # Simulate price series with a spike
    symbol = "AAA"
    prices = [100, 101, 99, 100, 102, 101, 100, 99, 98, 100,
              101, 100, 99, 101, 100, 115, 114, 113]  # Spike at end
    
    print(f"\nSimulating {len(prices)} price updates for {symbol}...")
    
    for i, price in enumerate(prices):
        strategy.price_tracker.update(symbol, price)
        
        if i >= 10:  # After warmup period
            z_score = strategy.price_tracker.get_z_score(symbol, price)
            signal = strategy.price_tracker.is_mean_reverting(symbol, price, 2.0)
            
            if signal or abs(z_score) > 1.5:
                print(f"  Price ${price:.2f}: z-score={z_score:+.2f} "
                      f"{'→ ' + signal.upper() + ' SIGNAL' if signal else ''}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("COMPREHENSIVE STRATEGY TEST SUITE")
    print("=" * 70)
    
    # Run all tests
    test_news_parsing_speed()
    test_etf_arbitrage()
    test_news_trading_integration()
    test_mean_reversion()
    
    print("\n" + "=" * 70)
    print("ALL TESTS COMPLETED")
    print("=" * 70)
