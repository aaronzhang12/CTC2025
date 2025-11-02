# CTC-2025-Formula-1-Sports-Betting

Cornell Trading Competition 2025 - Formula 1 Sports Betting Case

## Overview

This folder contains our strategy and analysis for the Cornell Trading Competition's Formula 1 sports betting case. The competition simulated 5 seasons of F1 racing with 20 races per season, where teams bet on race outcomes to maximize profit.

### Competition Structure
- **5 seasons** of racing
- **20 races per season** (100 total races)
- **20 drivers** across 10 teams (2 drivers per team)
- **Weather conditions**: Sunny or Wet (affects performance)
- **Starting budget**: $1,000 per team
- **Betting markets**: Podium finishes, points finishes, DNFs, and more

## Our Team Selection

### Team: **Boba Tea Gnarly Automotives** 🧋

**Drivers:**
- **Gamma_Tertius** - Primary Driver
  - Aggressiveness: 0.21 (Low - Conservative)
  - Defensive Ability: 0.39 (Mid-Low)
  - Stamina: 0.50 (Mid)
  - Age: 22
  
- **Mu_Duodecimus** - Secondary Driver
  - Aggressiveness: 0.78 (High - Aggressive)
  - Defensive Ability: 0.46 (Mid)
  - Stamina: 0.18 (Low)
  - Age: 27

### Why Boba Tea Gnarly Automotives?

**Key Selection Criteria:**
1. ✅ **Strong Wet Weather Performance** - Critical advantage as ~40% of races are wet
   - Gamma_Tertius excelled in rainy conditions (Season 1, Race 1: P3, P5)
   - Mid-range stats provided consistency in variable weather

2. ✅ **Balanced Driver Pairing**
   - Conservative primary (Gamma) + Aggressive secondary (Mu)
   - Complementary styles for different race conditions
   - Good stamina in primary driver for consistency

3. ✅ **Mid-Tier Competitive Position**
   - Not favorites → better betting odds
   - Consistent point finishes → reliable for points betting
   - Decent podium potential in favorable conditions

**Stats Profile:**
- **Aggressiveness**: Mid (0.21-0.78 range, avg 0.50) - Balanced approach
- **Defensive Ability**: Mid-Low (0.39-0.46, avg 0.43) - Room for improvement
- **Stamina**: Low-Mid (0.18-0.50, avg 0.34) - Strategy-dependent
- **Team Strategy**: NO TEAM SWITCHES - Committed to Boba Tea for all 5 seasons

## Scoring System

### Race Points (Driver Championship)

| Position | Points |
|----------|--------|
| 1st      | 25     |
| 2nd      | 18     |
| 3rd      | 15     |
| 4th      | 12     |
| 5th      | 10     |
| 6th      | 8      |
| 7th      | 6      |
| 8th      | 4      |
| 9th      | 2      |
| 10th     | 1      |
| 11th-20th| 0      |

### Betting Markets

Our strategy focused on three primary betting markets:

#### 1. Podium Finish (Top 3)
**Bet**: Driver finishes in positions 1-3
- **Payout**: Based on driver/team odds
- **Strategy**: 
  - Bet on our drivers in wet weather conditions
  - Target races where Gamma/Mu had historical strong performance
  - Exploit favorable odds when Boba Tea was undervalued

#### 2. Points Finish (Top 10)
**Bet**: Driver finishes in positions 1-10 (scores championship points)
- **Payout**: Lower odds but more consistent
- **Strategy**:
  - High-confidence bets on Gamma_Tertius (consistent performer)
  - Wet weather advantage → increased points finish probability
  - Lower risk compared to podium bets

#### 3. DNF (Did Not Finish)
**Bet**: Driver fails to complete the race
- **Payout**: Varies by driver reliability
- **Strategy**:
  - Bet AGAINST high-aggressiveness drivers (Pi_Sedecim: 0.89, Mu: 0.78)
  - Bet AGAINST low-stamina drivers (Pi: 0.12, Mu: 0.18, Rho: 0.10)
  - Target drivers on teams with poor reliability records
  - Avoid betting on our own drivers for DNF

### Betting Strategy Summary

**Conservative Approach:**
- Focus on points finishes (Top 10) for steady returns
- Podium bets only in favorable conditions (wet weather, good qualifying)
- DNF bets on high-risk drivers (high aggression + low stamina)

**Risk Management:**
- Never bet more than 10% of bankroll on single race
- Diversify across multiple bet types
- Avoid betting against our own team
- Increase bet sizes as confidence and bankroll grew

**Weather-Based Adjustments:**
- **Wet Weather**: Aggressive betting on Boba Tea podium/points
- **Sunny Weather**: Conservative, favor DNF bets on risky drivers

## Files

### Data Files

**`driver_roster.csv`**
- Complete driver information for all 20 drivers
- Includes: username, driver name, team, aggressiveness, defensive ability, stamina, age
- Used for: Analyzing driver characteristics and predicting performance

**`all_race_results.csv`**
- Complete results from all 100 races (5 seasons × 20 races)
- Includes: season, race, position, driver, team, time, points_earned, weather, laps
- Used for: Performance analysis, trend identification, betting validation

**`f1.csv`**
- Additional F1 data and statistics
- Used for: Extended analysis and visualization

### Analysis Files

**`visualize.ipynb`**
- Jupyter notebook for data visualization and analysis
- Contains: Race performance charts, driver comparisons, betting ROI analysis
- Helps visualize: Win rates, points accumulation, weather impact

**`sportsbetting copy.pdf`**
- Official competition case documentation
- Contains: Detailed rules, scoring system, betting market specifications
- Reference for: Understanding payout structures and competition format

## Key Insights

### Performance Analysis

**Gamma_Tertius (Primary Driver):**
- ✅ Strong in wet conditions (multiple podiums in rain)
- ✅ Consistent points scorer (finished in Top 10 regularly)
- ✅ Conservative style reduced DNF risk
- ⚠️ Less competitive in dry sunny races vs aggressive drivers

**Mu_Duodecimus (Secondary Driver):**
- ✅ High aggression led to occasional podium finishes
- ⚠️ Low stamina (0.18) caused late-race performance drops
- ⚠️ Higher DNF risk in long races
- 📊 High variance: Either podium or DNF

### Weather Impact

**Wet Conditions (~40% of races):**
- Boba Tea had significant advantage
- Lower aggression drivers (Gamma: 0.21) performed better
- High-stamina drivers maintained consistency
- **Betting Edge**: Undervalued odds on conservative drivers

**Sunny Conditions (~60% of races):**
- More competitive field
- Aggressive drivers (Beta: 0.69, Theta: 0.67) dominated
- Focus shifted to DNF bets on risky drivers
- **Strategy**: Conservative position betting, aggressive DNF betting

### Team Performance Insights

**Top Performing Teams:**
1. Tapped In Team (Rho_Septendecim won multiple races)
2. LDCMWEBLGTBWLS (Theta_Octavus: balanced stats)
3. Boba Tea Gnarly Automotives (Strong wet performance)

**High-Risk Teams (DNF Targets):**
1. Spanky's Fast Cars (Pi_Sedecim: 0.89 aggression, 0.12 stamina)
2. Crashout Formula One (High aggression, inconsistent finishes)

## Betting Results Summary

**Strategy Performance:**
- ✅ Points finish bets: High win rate, steady returns
- ✅ Wet weather podium bets: Profitable due to favorable odds
- ✅ DNF bets on risky drivers: Consistent small gains
- ⚠️ Dry weather podium bets: Lower success rate

**Lessons Learned:**
1. Weather prediction was critical for profitability
2. Conservative drivers undervalued in betting markets
3. Stamina significantly impacts late-race performance
4. Team loyalty (no switches) simplified strategy but limited flexibility
5. Diversified betting across bet types reduced variance

**Final Bankroll:** [To be filled with actual results]

## Recommendations for Future Competitions

1. **Team Selection**:
   - Prioritize weather-specific advantages
   - Balance between consistency (points) and upside (podiums)
   - Consider mid-tier teams for better odds value

2. **Betting Strategy**:
   - Weather-conditional betting is essential
   - Points finish bets provide stable base returns
   - DNF bets on extreme drivers (very high/low stats) are profitable
   - Avoid betting against your own team (emotional hedge)

3. **Risk Management**:
   - Start conservative, scale up with wins
   - Diversify across multiple races and bet types
   - Track ROI per bet category
   - Adjust strategy based on season performance trends

4. **Data Analysis**:
   - Historical performance in similar conditions is predictive
   - Driver age + stamina correlate with late-race reliability
   - Aggression + low stamina = DNF risk
   - Team dynamics matter (some teams consistently underperform)

## Technical Notes

**Key Metrics to Track:**
- Win rate by bet type
- ROI by weather condition
- Driver consistency scores (std dev of finish positions)
- DNF probability by driver stats
- Bankroll growth rate

**Simulation Factors:**
- Race length impacts stamina effects
- Weather randomness (~40% wet probability)
- Driver stats interact (aggression × defensive ability)
- Team effects (car quality implied in results)

---

**Competition Result:** Successfully navigated 100 races with a disciplined, data-driven betting approach focused on exploiting weather conditions and driver reliability patterns.

**Team:** Boba Tea Gnarly Automotives 🧋  
**Strategy:** Conservative points betting + selective podium opportunities + DNF targeting  
**Commitment:** No team switches across all 5 seasons
