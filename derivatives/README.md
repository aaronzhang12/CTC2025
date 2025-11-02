# Derivatives Case - Cornell Trading Competition

## Overview
This case involves trading derivative contracts (European calls, puts, and futures) based on dice roll distributions. The goal is to maximize both PnL and market engagement by submitting competitive bid-ask spreads.

## Game Structure

### Rounds
- **n rounds** per game (unknown in advance)
- Each round has **10 subrounds**
- **2,000 dice rolls** per subround = **20,000 total dice** per round
- Distribution changes between rounds but stays constant within a round

### Training Data
- **10,000 historical dice rolls** provided before each round
- Use this to estimate the distribution and strategy

### Underlying Value
- The underlying is the **sum of all 20,000 dice** rolled in the round
- All derivatives settle based on this value at the end of round (after subround 10)

## Instruments

### Products Available
1. **Futures (F)**: Agreement to buy/sell at predetermined price
   - Example ID: `S,F,5` (Sum-based Future, expires round 5)

2. **European Call Options (C)**: Right to buy at strike price
   - Example ID: `S,C,5,55` (Sum-based Call, expires round 5, strike 55)

3. **European Put Options (P)**: Right to sell at strike price
   - Example ID: `S,P,5,45` (Sum-based Put, expires round 5, strike 45)

### Trading Rules
- **1 market per instrument** per subround (max 2s+1 markets if s strikes)
- Markets must be well-formed: **bid < ask**
- Execution at **mid-price**: (bid + ask) / 2 between matched markets
- Markets match against other teams or bots

## Scoring Formula

```
Final Score = (3/4) × (1/10 × Σ p_r) + (1/4) × (1/10 × Σ m_r)
```

Where:
- **p_r**: PnL rank in round r (1 = best, N = worst)
- **m_r**: Market engagement rank in round r (1 = most trades, N = least)

**Goal**: Minimize both ranks by maximizing PnL and trade volume

## Files

### `strategy.py` (Required Submission)
Main trading strategy implementing `AbstractTradingStrategy`. This is what you submit to Gradescope.

**Required Methods:**
- `on_game_start(config)`: Initialize strategy with game configuration
- `make_market(...)`: Submit bid-ask spreads for each subround (< 2 seconds)
- `on_round_end(result)`: Process round settlement results
- `on_game_end(summary)`: Final cleanup

### `base_classes.py`
Contains:
- `AbstractTradingStrategy`: Abstract base class for strategies
- `Product`: Data class for derivative products
- `Trade`: Data class for completed trades

## Submission Details

### Gradescope
- **Course ID**: 1157932
- **Entry Code**: X2WYR4

### Deadlines
1. **Early Deadline**: October 12, 2025, 11:59 PM
   - Feedback provided on October 13, 2025, 1:00 PM
   - Use for sanity check

2. **Final Deadline**: October 15, 2025, 11:59 PM
   - No feedback provided
   - Most recent submission before this deadline will be used

### Performance Requirements
- `make_market()`: **< 2 seconds** per round
- `on_game_start()`, `on_round_end()`, `on_game_end()`: **< 1 second** each

## Strategy Development Tips

1. **Distribution Estimation**
   - Analyze 10,000 training rolls to estimate mean, variance, and distribution
   - Use Central Limit Theorem: sum of 20,000 dice approaches normal distribution

2. **Fair Value Calculation**
   - **Future**: Expected underlying value
   - **Call**: E[max(0, S - K)] where S = underlying, K = strike
   - **Put**: E[max(0, K - S)]

3. **Bid-Ask Spreads**
   - Tighter spreads = more trades (higher market engagement)
   - Wider spreads = more profit per trade
   - Balance both for optimal score

4. **Adaptive Pricing**
   - Update estimates as more dice are rolled each subround
   - Incorporate current_rolls sum to reduce uncertainty
   - Narrow spreads as round progresses and uncertainty decreases

5. **Risk Management**
   - Monitor positions from my_trades
   - Consider delta hedging strategies
   - Avoid excessive exposure to any single strike

## Example Market Submission

```python
{
    "S,F,6": (95.5, 104.5),      # Future
    "S,C,6,100": (2.0, 8.0),     # Call with strike 100
    "S,P,6,90": (1.5, 6.5)       # Put with strike 90
}
```

## Key Constraints

- ~150 competitors in teams of 4
- Additional bots for market making
- 10,000 training samples, 20,000 live samples
- Sum-based settlement only (Settlement = S)

## Competition Day
Additional information may be provided during the competition to allow strategy improvements.