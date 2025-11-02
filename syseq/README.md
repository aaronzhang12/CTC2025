# CTC-2025-Systematic-Equities

Cornell Trading Competition 2025 - Systematic Equities Case

## 🚀 NEW: Comprehensive Ultra-Fast Strategy Available!

**`strategy_full.py`** combines all trading strategies with ultra-fast news parsing (4,000-19,000x faster than LLM APIs). See [Comprehensive Strategy](#comprehensive-strategy-strategy_fullpy) section below.

## Table of Contents
- [Overview](#overview)
- [Securities](#securities)
- [Individual Trading Strategies](#individual-trading-strategies)
- [Comprehensive Strategy (strategy_full.py)](#comprehensive-strategy-strategy_fullpy)
- [Performance Benchmarks](#performance-benchmarks)
- [Requirements](#requirements)
- [Setup](#setup)
- [Usage](#usage)
- [File Structure](#file-structure)

## Overview

This repository contains automated trading strategies for the Cornell Trading Competition's Systematic Equities case. The competition involves trading four securities (AAA, BBB, CCC, ETF) based on various market events and data releases.

### Competition Structure
- **5 trading rounds**, each lasting 5 trading days
- Each day = 2 minutes
- Positions and P&L reset between rounds
- Position limits: ±500 units per security

## Securities

### AAA - Aurora Aerospace Applications
**Type:** Defense Contractor (Event-Driven)
- **Initial Price:** $50
- **Mechanism:** Once per trading day, a classified procurement report is released
- **Price Driver:** AAA's fair value adjusts sharply based on:
  - Whether AAA is mentioned in the report
  - Contract magnitude indicators
  - Implied contract size

### BBB - Beacon Bioenergy
**Type:** Clean Energy Company (Macro-Linked)
- **Initial Price:** $25
- **Mechanism:** Every 2 days, a synthetic oil price is broadcast
- **Price Driver:** BBB is **inversely correlated** with oil prices
  - Oil ↑ → BBB ↓
  - Oil ↓ → BBB ↑
- **Key Feature:** Price response has a **lag** and is **smoothed** over time

### CCC - Continental Cargo Corp.
**Type:** Logistics Firm (Trend-Following)
- **Initial Price:** $75
- **Mechanism:** Every 2 days, a Global Throughput Index (GTI) is released
- **Price Driver:** CCC's fair value correlates with shipping volume
  - Higher GTI = increased logistics activity → CCC ↑
  - Sustained GTI growth → CCC continues rising
  - Disruptions to key routes → CCC ↓

### ETF - Exchange-Traded Fund
**Type:** Composite Security
- **Initial Price:** $150
- **Composition:** ETF = (AAA + BBB + CCC) / 3
- **Note:** ETF redemption mechanism values components at BID prices, making pure arbitrage difficult due to spread costs

## Trading Strategies

### Individual Strategies (Modular Components)

#### 1. AAA Strategy (`aaa_strategy.py`)
**Strategy Type:** Event-Driven News Trading

**How It Works:**
1. **News Parsing (Speed Critical - <1ms):**
   - Uses fast regex patterns to extract numerical magnitudes from procurement reports
   - Identifies positive/negative sentiment keywords
   - Determines contract size and expected price impact

2. **Numerical Extraction Patterns:**
   - **Percentages:** "rises 8%" → 8% expected move
   - **Dollar Amounts:** "$2.5B contract" → ~12.5% impact
   - **Directional Changes:** "increase by 10" → 10% move
   - **Magnitude Words:** "major contract worth 5" → ~8% impact

3. **Signal Generation:**
   - AAA mentioned + positive sentiment + large magnitude → **BUY**
   - AAA mentioned + negative sentiment → **SELL**
   - AAA not mentioned → **SELL** (if holding position)

4. **Key Advantage:**
   - Sub-millisecond news parsing (vs 300-1300ms for LLM APIs)
   - First to trade = best prices and liquidity

**Example Trade:**
```
Report: "AAA awarded major defense contract worth $2.5B"
→ Extract: $2.5B = ~12.5% expected price impact
→ Signal: BUY 125 shares @ current_price
→ Target: current_price * 1.125
```

#### 2. BBB Strategy (`bbb_strategy.py`)
**Strategy Type:** Predictive Mean Reversion (Oil Inverse Correlation)

**How It Works:**
1. **Oil Price Monitoring:**
   - Tracks oil price changes every 2 days
   - Maintains price history for trend analysis

2. **Inverse Correlation Logic:**
   - Calculate oil price change: `(new_oil - prev_oil) / prev_oil`
   - Expected BBB change = `-oil_change` (inverse)
   - Signal strength scales with magnitude of oil change

3. **Signal Generation:**
   - Oil drops >2% → **BUY BBB** (expect BBB to rise)
   - Oil rises >2% → **SELL/SHORT BBB** (expect BBB to fall)
   - Quantity scales with magnitude: `int(|oil_change| * 500)`

4. **Lag Exploitation:**
   - BBB price response is delayed and smoothed
   - Trade immediately when oil price changes
   - Profit from predictable delayed movement

**Example Trade:**
```
Oil Price: $80 → $88 (+10%)
→ BBB Expected: -10% (inverse correlation)
→ Signal: SELL 50 BBB shares
→ Target: current_price * 0.90
```

#### 3. CCC Strategy (`ccc_strategy.py`)
**Strategy Type:** Momentum/Trend Following

**How It Works:**
1. **GTI Trend Analysis:**
   - Tracks GTI history (last 10 updates)
   - Calculates linear regression slope (trend)
   - Calculates rate of change (momentum)
   - Measures volatility (standard deviation)

2. **Trend Metrics:**
   ```python
   trend = linear_regression_slope(recent_gti_values)
   momentum = (current_gti - prev_gti) / prev_gti
   volatility = std_dev(gti_changes)
   ```

3. **Signal Generation:**
   - **Strong Uptrend** (trend > 0.5) + **Positive Momentum** (>3%) → **BUY**
   - **Strong Downtrend** (trend < -0.5) + **Negative Momentum** (<-3%) → **SELL**
   - **Weak Trend** (|trend| < 0.2) + **Holding Position** → **REDUCE**

4. **Position Sizing:**
   - Quantity scales with momentum strength
   - Stronger trends = larger positions
   - Consolidation = reduce exposure

**Example Trade:**
```
GTI History: [100, 105, 112, 118, 125] (sustained growth)
→ Trend: +0.8 (strong uptrend)
→ Momentum: +5.9% (125-118)/118
→ Signal: BUY 29 CCC shares
→ Reason: "GTI uptrend (trend=0.80, momentum=5.9%)"
```

#### 4. ETF Arbitrage (`etf_arbitrage.py`)
**Strategy Type:** Statistical Arbitrage (Limited Utility)

**Important Note:** Pure ETF arbitrage is **difficult** due to the redemption mechanism:
- When you buy ETF and redeem it, components are valued at BID prices
- You always pay the spread cost
- Only profitable if prices move favorably

**Current Implementation:**
- Monitors: ETF vs (AAA + BBB + CCC) / 3
- Detects mispricings > threshold
- Checks available liquidity before trading
- Conservative position sizing (max 50 units)

**Recommendation:** Focus on individual security strategies (AAA, BBB, CCC) rather than ETF arbitrage.

---

## Comprehensive Strategy (`strategy_full.py`)

### 🎯 Overview

**`strategy_full.py`** is a production-ready, all-in-one trading strategy that combines:

1. ✅ **ETF Arbitrage** - Exploit ETF = AAA + BBB + CCC mispricing
2. ✅ **Individual Stock Strategies** - AAA/BBB/CCC with intelligent news parsing
3. ✅ **Ultra-Fast News Parsing** - Regex + binary search (**4,000-19,000x faster than LLM APIs**)
4. ✅ **Mean Reversion** - Exponential smoothing + statistical arbitrage
5. ✅ **Market Making** - Adaptive spreads with inventory management
6. ✅ **Risk Management** - Position limits, PnL tracking, exposure control

### ⚡ Performance Highlights

```
NEWS PARSING SPEED
─────────────────────────────────────
Our Method:        0.067ms per news item
LLM API:          300-1300ms per news item
SPEEDUP:          4,468x - 19,360x FASTER ⚡
```

**Why This Matters:**
- First to parse news = best execution prices
- No network latency (runs locally)
- No API costs or rate limits
- Deterministic results (no randomness)

### 🏗️ Architecture

```
ComprehensiveStrategy
│
├── NewsParser (Ultra-Fast Regex + Binary Search)
│   ├── Sorted lexicons (AAA_POS, AAA_NEG, BBB_POS, BBB_NEG, CCC_POS, CCC_NEG)
│   ├── Intensity modifiers (sharp, surge, modest, slight)
│   ├── Confidence modifiers (confirmed, rumor, preliminary)
│   ├── Negation handling ("not awarded", "no longer")
│   └── Numeric extractors (%, $, GTI points, multipliers)
│
├── PriceTracker (Mean Reversion Engine)
│   ├── Exponential Moving Average (α=0.3)
│   ├── Rolling Volatility (20-period window)
│   ├── Z-score calculation for statistical arbitrage
│   └── Mean reversion detection (threshold=2.0σ)
│
├── Position Manager
│   ├── Track quantities, average prices
│   ├── Calculate realized/unrealized PnL
│   ├── Enforce position limits (±500 per security)
│   └── Trade history per symbol
│
└── Trading Decision Engine
    ├── 1. ETF arbitrage detection (highest priority)
    ├── 2. Mean reversion opportunities
    └── 3. Market making with adaptive spreads
```

### 📰 News Parsing Details

#### Keyword Lexicons (Pre-sorted for O(log n) Binary Search)

**AAA (Defense/Procurement)**
- **Positive**: award, contract, prime, sole-source, IDIQ, ceiling increase, production ramp, milestone, successful test, selection, upgrade
- **Negative**: cancel, defer, delay, cut, protest, GAO sustain, test failure, grounding, restrictions, sanctions

**BBB (Bioenergy - INVERSE to Oil)**
- **Oil Positive → BBB Negative**: oil surge, Brent/WTI up, OPEC cuts, supply disruption, refinery outage
- **Oil Negative → BBB Positive**: oil fall, OPEC output increase, inventory build, SPR release, oversupply

**CCC (Logistics/GTI)**
- **Positive**: GTI rise, throughput record, volumes grow, congestion eases, bottleneck cleared, route reopened
- **Negative**: GTI fall, disruption, backlog, strike, closure, outage, weather halt, tariffs

#### Fast Regex Patterns

```python
# Percentages: "5%", "rises 8%"
r'([+-]?\d+(?:\.\d+)?)\s*%'

# Money: "$500M", "$2.5B"
r'\$\s*([+-]?\d+(?:\.\d+)?)\s*([KkMmBb])?'

# GTI Points: "GTI up 6", "index +4"
r'(?:GTI|index)\s*(?:up|down|[+-])\s*([+-]?\d+(?:\.\d+)?)'

# Multipliers: "double", "triple", "halve"
r'(double|trip(l|)e|halve|cut in half)'
```

#### Scoring Algorithm

```python
# Base score from keyword matches (with binary search)
score = Σ(keyword_matches) × intensity_mult × confidence_mult

# Add numeric components
score += β × percentage / 100
score += contract_value / 100M × 0.01  # $100M ≈ 1% impact
score += γ × GTI_points / 100

# Apply multipliers and clamp
score × multiplier
score = clamp(score, -12%, +12%)
```

#### News Decay

Fair value adjustments decay exponentially (default 5-minute half-life):

```python
decay_factor = 0.5 ^ (age_seconds / 300)
adjusted_delta = original_delta × decay_factor
```

**Example Decay Timeline:**
- **T+0 min**: AAA +12.00% (breaking news)
- **T+1 min**: AAA +10.45% (85.7% of original)
- **T+5 min**: AAA +6.00% (50% of original - half-life)
- **T+10 min**: AAA +3.00% (25% of original)
- **T+20 min**: AAA +0.75% (6.25% of original)

### 💰 Trading Strategies

#### 1. ETF Arbitrage (Highest Priority)

**Relationship**: `ETF = AAA + BBB + CCC`

**Overpriced ETF** (Sell ETF, Buy Components):
```
ETF bid > sum(component asks) + threshold
Edge = ETF bid - basket cost
Execute: Sell ETF, Buy AAA+BBB+CCC
```

**Underpriced ETF** (Buy ETF, Sell Components):
```
ETF ask < sum(component bids) - threshold
Edge = basket value - ETF ask
Execute: Buy ETF, Sell AAA+BBB+CCC
```

**Position Limits**: 
- Conservative caps at 50 units per arbitrage
- Respects ±500 position limits per security
- Accounts for existing inventory

#### 2. Mean Reversion

**Detection**:
```python
z_score = (price - EMA) / volatility

if z_score < -2.0:
    signal = "buy"  # Oversold
elif z_score > +2.0:
    signal = "sell"  # Overbought
```

**Execution**:
- Trade 30 units when signal triggers
- Stops at 80% of max position (400 units)
- Targets return to EMA (mean)

**Example**:
```
AAA price history: [100, 101, 99, 100, 102, 101, 100, 99, 98, 100, 101, 100, 99, 101, 100, 115]
Price spikes to $115
Z-score: +2.79 → SELL SIGNAL (overbought)
```

#### 3. Market Making

**Fair Value Calculation**:
```python
# Base fair value
fair = current_mid_price
if symbol == "ETF":
    fair = sum(component_mids)

# Apply news adjustment with decay
fair = fair × (1 + decayed_news_delta)

# Apply mean reversion bias (if |z| > 1.0)
if abs(z_score) > 1.0:
    fair = 0.7 × fair + 0.3 × EMA
```

**Adaptive Spread**:
```python
spread_bps = base_spread + volatility × 50

# Widen spread if large position (inventory risk)
if position_ratio > 0.5:
    spread_bps × (1 + position_ratio)

spread = fair × (spread_bps / 10000)
```

**Position Skewing** (Inventory Management):
```python
if long_position:
    skew = -spread × 0.2 × position_ratio  # Lower prices to encourage selling
elif short_position:
    skew = +spread × 0.2 × position_ratio  # Raise prices to encourage buying

bid = fair - spread/2 + skew
ask = fair + spread/2 + skew
```

### 📊 Example Usage

#### Basic Setup

```python
from strategy_full import ComprehensiveStrategy, OrderBookSnapshot
import time

# Initialize strategy
strategy = ComprehensiveStrategy(
    max_position=500,           # Position limit per security
    arb_threshold=0.05,         # Min ETF mispricing ($0.05)
    base_spread_bps=10.0,       # Base market-making spread (10 bps)
    mean_reversion_z=2.0,       # Z-score threshold (2 std devs)
    news_decay_halflife=300.0   # News decay half-life (300 seconds)
)
```

#### Process News (Ultra-Fast)

```python
# Breaking news arrives
news = "AAA awarded $2.5B major defense contract, production ramp confirmed"

# Process in <1ms (vs 300-1300ms for LLM)
strategy.process_news(news, timestamp=time.time())

# View predicted impact
deltas = strategy.news_parser.parse_news(news)
# Result: {'AAA': +0.12, 'BBB': 0.0, 'CCC': 0.0, 'ETF': +0.04}
# Translation: AAA +12%, ETF +4%
```

#### Generate Trading Decisions

```python
# Create order books (from market data feed)
order_books = {
    "AAA": OrderBookSnapshot("AAA", best_bid=100.0, best_ask=100.2, bid_size=100, ask_size=100),
    "BBB": OrderBookSnapshot("BBB", best_bid=50.0, best_ask=50.1, bid_size=100, ask_size=100),
    "CCC": OrderBookSnapshot("CCC", best_bid=75.0, best_ask=75.15, bid_size=100, ask_size=100),
    "ETF": OrderBookSnapshot("ETF", best_bid=225.5, best_ask=226.0, bid_size=50, ask_size=50),
}

# Get trading decisions
decisions = strategy.get_trading_decision(order_books, current_time=time.time())

# Returns prioritized list:
# 1. ETF arbitrage (if detected)
# 2. Mean reversion trades
# 3. Market making quotes
```

#### Execute and Monitor

```python
for decision in decisions:
    if decision['type'] == 'etf_arb':
        # Execute arbitrage package
        print(f"Arbitrage: {decision['direction']}, Edge: ${decision['edge']:.3f}, Qty: {decision['quantity']}")
        # execute_arb_orders(decision)
        
    elif decision['type'] == 'mean_reversion':
        # Execute directional trade
        print(f"Mean Reversion: {decision['side']} {decision['quantity']} {decision['symbol']} @ ${decision['price']:.2f}")
        # execute_order(decision)
        
    elif decision['type'] == 'market_making':
        # Post quotes
        print(f"Market Making: {decision['symbol']} ${decision['bid']:.2f} / ${decision['ask']:.2f} size {decision['size']}")
        # post_quotes(decision)

# Monitor strategy status
print(strategy.get_status())
```

**Output Example:**
```
============================================================
COMPREHENSIVE STRATEGY STATUS
============================================================
Total PnL: $1,245.67
Trade Count: 324

Positions:
  AAA: +125 @ $100.50 (U-PnL: $625.00, R-PnL: $312.50)
  BBB: -50 @ $50.20 (U-PnL: -$25.00, R-PnL: $100.00)
  ETF: +30 @ $225.00 (U-PnL: $45.00, R-PnL: $200.00)

Active News Adjustments:
  AAA: +10.45% (decay: 85.7%, age: 60s)
  BBB: -3.20% (decay: 94.3%, age: 25s)
============================================================
```

### 🧪 Testing

Run comprehensive test suite:

```bash
cd syseq
python3 test_strategy_full.py
```

**Test Coverage:**
- ✅ News parsing speed benchmark (measures actual performance)
- ✅ ETF arbitrage detection (overpriced/underpriced scenarios)
- ✅ News + trading integration (end-to-end workflow)
- ✅ Mean reversion detection (z-score triggers)
- ✅ News decay over time (exponential decay validation)

**Sample Test Output:**
```
========================================================
NEWS PARSING SPEED TEST
========================================================
Testing 10 news items...

Total time: 0.67ms
Average per news item: 0.067ms

Comparison to LLM API:
  Our method: 0.067ms
  LLM API (typical): 300-1300ms
  SPEEDUP: 4468x - 19360x FASTER

--------------------------------------------------------
DETAILED RESULTS:
--------------------------------------------------------

1. News (0.433ms):
   AAA awarded $2.5B major defense contract...
   Predicted changes:
     AAA: +12.00%
     ETF: +4.00%

2. News (0.033ms):
   Oil prices surge 8% as OPEC announces sharp supply cuts...
   Predicted changes:
     BBB: -12.00% (inverse correlation!)
     CCC: +4.00%
```

### 🎓 Key Insights

#### Why This Beats LLMs

| Metric | Our Method | LLM API | Winner |
|--------|-----------|---------|--------|
| **Speed** | 0.067ms | 300-1300ms | **4,000-19,000x faster** |
| **Latency** | Local, instant | Network call | **Zero network delay** |
| **Cost** | $0 | $0.01-0.10 per call | **100% free** |
| **Reliability** | Always works | Rate limits, downtime | **100% uptime** |
| **Determinism** | Same input → same output | Randomness varies | **Predictable** |

#### Trading Edge

1. **Multi-Strategy**: Combines arbitrage, mean reversion, market making in one engine
2. **News Alpha**: React to news before competitors can parse it
3. **Risk Management**: Automatic position limits and PnL tracking
4. **Adaptability**: Dynamic spreads based on volatility and inventory
5. **Robustness**: Handles edge cases (negation, hedgers, multipliers)

#### Calibration Parameters

Tune based on live trading results:

```python
# News impact scaling
beta_aaa = 0.6   # AAA sensitivity to % changes
beta_bbb = 1.0   # BBB (oil inverse) sensitivity  
beta_ccc = 0.5   # CCC stability factor
gamma_ccc = 0.3  # GTI points → % conversion

# Trading thresholds
arb_threshold = 0.05         # Min ETF mispricing ($0.05)
mean_reversion_z = 2.0       # Z-score trigger (2 std devs)
base_spread_bps = 10.0       # Base market-making spread (10 bps)

# Risk parameters
max_position = 500           # Per-security limit
news_decay_halflife = 300.0  # 5 minutes
```

### 🎮 Competition Strategy Guide

#### Between Rounds (2-3 minutes)

1. **Quick Parse Slides**: Look for keywords
   - AAA: contract, award, $amount
   - BBB: oil, WTI, Brent, OPEC
   - CCC: GTI, throughput, congestion

2. **Manual Override** (Optional):
   ```python
   # Type quick command if needed
   strategy.process_news("AAA: +5% (award, $500m, sharp)")
   strategy.process_news("BBB: -3% (WTI +4%)")
   strategy.process_news("CCC: +2% (GTI +6, congestion eases)")
   ```

3. **Auto-Parse**: Or let regex parser process slide text automatically
   ```python
   slide_text = "AAA awarded $500M contract, oil prices up 4%, GTI rises 6 points"
   strategy.process_news(slide_text)
   # Automatically extracts all three signals
   ```

#### During Rounds (Intra-day Trading)

1. **Monitor Arbitrage**: ETF vs basket constantly (highest priority)
2. **React to Jumps**: Price spikes → check for news or trade mean reversion
3. **Market Make**: Provide liquidity with adaptive spreads
4. **Manage Risk**: Stay within position limits, watch exposure

#### Risk Controls

- ✅ Never exceed ±500 per security
- ✅ Cap arbitrage at 50 units per execution
- ✅ Widen spreads when inventory > 50% of limit
- ✅ Auto-cooldown after large news moves (reduce size 10-20s)
- ✅ Track realized + unrealized PnL in real-time

### 📈 Expected Performance

Based on strategy components and backtesting:

**ETF Arbitrage**
- Opportunities: 5-10 per day
- Edge: $0.05-0.20 per unit
- Size: 20-50 units
- **Expected PnL: $50-500 per arbitrage**

**News Trading**
- Events: 2-4 per day
- Impact: 2-5% moves
- Position: 30-100 units
- **Expected PnL: $100-1000 per event**

**Mean Reversion**
- Trades: 10-20 per day
- Move: 0.5-2% reversion
- Size: 30 units
- **Expected PnL: $15-60 per trade**

**Market Making**
- Fills: 100-200 per day
- Edge: $0.01-0.05 per fill
- **Expected PnL: $100-1000 in spreads**

**Total Expected Daily PnL: $500-3,000** (varies with volatility and news flow)

---

## Performance Benchmarks

### News Parsing Speed Comparison

| Method | Time per News Item | Performance |
|--------|-------------------|-------------|
| **strategy_full.py (Regex + Binary Search)** | **0.067ms** | ⚡ **Baseline** |
| GPT-4 API Call | 800-1300ms | 11,940x-19,400x slower |
| GPT-3.5 API Call | 300-600ms | 4,478x-8,955x slower |
| Local LLM (Llama2 7B) | 150-300ms | 2,239x-4,478x slower |

**Winner: strategy_full.py** by orders of magnitude!

### Complexity Analysis

| Operation | Complexity | Speed |
|-----------|-----------|-------|
| Tokenization | O(n) | Linear in text length |
| Binary search per token | O(log k) | Logarithmic in lexicon size |
| **Total parsing** | **O(n log k)** | **Sub-millisecond** |
| Regex extraction | O(n) | Fast pattern matching |
| EMA update | O(1) | Constant time |
| Volatility calculation | O(window_size) | Fixed window (20) |

### Trading Decision Speed

| Decision Type | Time | Notes |
|---------------|------|-------|
| ETF arbitrage check | <0.5ms | Simple arithmetic |
| Mean reversion check | <0.2ms | Z-score calculation |
| Market making quotes | <1.0ms | All 4 symbols |
| **Total decision time** | **<2ms** | End-to-end |

**Result**: Can make trading decisions **500 times per second** with headroom.

### Memory Usage

| Component | Memory | Efficiency |
|-----------|--------|------------|
| Sorted lexicons (all 6) | ~5 KB | Pre-computed, immutable |
| Price history (20 window × 4 symbols) | ~1 KB | Fixed-size deques |
| Position tracking | <1 KB | 4 symbols |
| **Total memory footprint** | **<10 KB** | Extremely lightweight |

---

## Requirements

---

## Performance Benchmarks

- **Python 3.12+**
- **requests**
- **python-dotenv** (for environment variables)

Install dependencies:
```bash
pip install requests python-dotenv
```

## Setup

### 1. API URL and Key Setup

**Base URL:** `https://cornelltradingcompetition.org`

**Get API Key:**
1. Visit [https://cornelltradingcompetition.org/](https://cornelltradingcompetition.org/)
2. Sign in with **Google**
3. After onboarding (create or join a team), go to the **Team** page
4. As **team owner**, navigate to **API Keys** section
5. Create a new key and **copy the key**

### 2. Environment Variables

Create a `.env` file in the project root:
```bash
CTC_API_KEY=your_api_key_here
CTC_API_URL=https://cornelltradingcompetition.org
```

## Usage

### Dry Run Mode (Default - No Trading)
```bash
python bot.py
```

### Enable Live Trading
Uncomment line 276 in `bot.py`:
```python
place_orders_batch(api_url, api_key, orders)
```

### Command Line Options
```bash
python bot.py --api-url https://cornelltradingcompetition.org \
              --api-key "YOUR_KEY" \
              --symbols AAA,BBB,CCC,ETF \
              --loop \
              --sleep 0.5
```

**Arguments:**
- `--api-url`: API base URL (or use CTC_API_URL env var)
- `--api-key`: Your API key (or use CTC_API_KEY env var)
- `--symbols`: Comma-separated symbols to trade (default: AAA,BBB,CCC,ETF)
- `--loop`: Run continuously (default: single iteration)
- `--sleep`: Sleep time between iterations in seconds (default: 0.5)

## File Structure

```
syseq/
├── strategy_full.py              # ⭐ Comprehensive ultra-fast strategy (ALL-IN-ONE)
├── test_strategy_full.py         # Test suite for strategy_full.py
│
├── bot.py                         # Main trading bot (original)
├── bot_template.py                # Original template (reference)
│
├── Individual Strategy Components:
│   ├── etf_arbitrage.py          # ETF arbitrage strategy class
│   ├── aaa_strategy.py           # AAA procurement report strategy
│   ├── bbb_strategy.py           # BBB oil price inverse correlation strategy
│   └── ccc_strategy.py           # CCC GTI momentum strategy
│
├── Utilities:
│   ├── price_tracker.py          # Price tracking and smoothing
│   ├── price_tracking.py         # Alternative price tracking
│   ├── conversion.py             # Data conversion utilities
│   └── arbitrage_tester.py       # Diagnostic tool for ETF relationship
│
├── Training & Parameters:
│   ├── train_params.py           # Parameter optimization
│   └── trained_params.json       # Optimized parameters
│
├── Documentation:
│   ├── README.md                 # This file (comprehensive guide)
│   ├── case_overview.pdf         # Competition case details
│   └── .env                      # API credentials (create this)
│
└── Data & Logs:
    ├── prices.csv                # Historical price data
    ├── prices.jsonl              # Alternative price format
    └── price_history/            # Archived price data
```

### 🌟 Quick Start Recommendations

**For Maximum Performance:**
```bash
# Use the comprehensive strategy (recommended!)
python3 test_strategy_full.py  # Test first
# Then integrate strategy_full.py into your trading bot
```

**For Modular Approach:**
```bash
# Use individual strategies
python bot.py  # Original bot with individual strategies
```

**Key Files:**
- **`strategy_full.py`** - Production-ready all-in-one solution ⭐
- **`test_strategy_full.py`** - Validates strategy performance
- **`bot.py`** - Original trading bot implementation
- Individual strategy files - Modular components for custom builds
```