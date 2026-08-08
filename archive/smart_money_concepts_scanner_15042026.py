"""
SMART MONEY CONCEPTS (SMC) SCANNER - COMPLETE WITH EXITS & TARGETS
===================================================================
Based on LuxAlgo's SMC TradingView Indicator

NEW FEATURES:
✅ EXIT SIGNALS - Tells you when to take profits
✅ PROFIT TARGETS - Multiple target levels for each trade
✅ STOP LOSS - Exact stop loss levels
✅ RISK/REWARD - Calculated ratios for each setup
✅ POSITION SIZING - Shares to buy based on risk

EXIT CONDITIONS:
- Price enters Premium Zone
- Bearish Order Block hit
- Bearish FVG formed
- Equal Highs liquidity grabbed
- Structure reversal (CHoCH)

PROFIT TARGETS:
- Target 1: Next Bullish OB (25% position)
- Target 2: Next FVG Top (25% position)
- Target 3: Premium Zone (25% position)
- Target 4: Equal Highs / Swing High (25% position)

Author: Professional Trading System
Version: 3.0 SMC - COMPLETE
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import os
from termcolor import colored

warnings.filterwarnings('ignore')

# ==========================================================
# SMART MONEY CONCEPTS SETTINGS
# ==========================================================

# Structure Detection
SWING_LENGTH = 25
INTERNAL_LENGTH = 5
MIN_STRUCTURE_STRENGTH = 40

# Order Blocks
SHOW_ORDER_BLOCKS = True
MAX_ORDER_BLOCKS = 5
OB_MITIGATION_METHOD = 'HIGHLOW'

# Fair Value Gaps
SHOW_FVG = True
FVG_AUTO_THRESHOLD = True
MIN_FVG_SIZE_ATR = 0.3

# Equal Highs/Lows
SHOW_EQUAL_HIGHS_LOWS = True
EQ_CONFIRMATION_BARS = 3
EQ_THRESHOLD_ATR = 0.15

# Premium/Discount Zones
SHOW_PREMIUM_DISCOUNT = True

# EXIT SETTINGS (NEW)
ENABLE_EXIT_SIGNALS = True
EXIT_ON_PREMIUM = True          # Exit when entering premium zone
EXIT_ON_BEARISH_OB = True       # Exit when bearish OB forms
EXIT_ON_CHOCH = True            # Exit on structure reversal
PROFIT_TARGET_COUNT = 4         # Number of targets to calculate

# Position Sizing
ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01           # 1% risk per trade
MAX_RISK_PER_TRADE = 0.02       # Maximum 2% risk

# Filters
MIN_VOLUME = 300000
MIN_PRICE = 5.0
MIN_MARKET_CAP = 1_000_000_000

# Email Configuration
ENABLE_EMAIL = True
EMAIL_FROM = "roshanraviraj89@gmail.com"
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"
EMAIL_TO = ["roshanraviraj89@gmail.com", "roshanraviraj@yahoo.com"]
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Symbols
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]

# Display
SHOW_PROGRESS = True
SHOW_DEBUG = False

# Log Settings
LOG_RETENTION_DAYS = 7

# ==========================================================
# DATA STRUCTURES
# ==========================================================

class MarketStructure:
    def __init__(self):
        self.swing_high = None
        self.swing_low = None
        self.internal_high = None
        self.internal_low = None
        self.trend = 0
        
class OrderBlock:
    def __init__(self, high, low, time_idx, bias):
        self.high = high
        self.low = low
        self.time = time_idx
        self.bias = bias
        self.mitigated = False

class FairValueGap:
    def __init__(self, top, bottom, bias, time_idx):
        self.top = top
        self.bottom = bottom
        self.bias = bias
        self.time = time_idx
        self.filled = False

class ProfitTargets:
    """NEW: Profit target structure"""
    def __init__(self):
        self.target_1 = None
        self.target_1_desc = ""
        self.target_2 = None
        self.target_2_desc = ""
        self.target_3 = None
        self.target_3_desc = ""
        self.target_4 = None
        self.target_4_desc = ""
        self.stop_loss = None
        self.entry_price = None
        self.risk_reward_1 = 0
        self.risk_reward_2 = 0
        self.risk_reward_3 = 0
        self.risk_reward_4 = 0

class SMCSignal:
    def __init__(self):
        # Structure
        self.swing_bos_bull = False
        self.swing_bos_bear = False
        self.swing_choch_bull = False
        self.swing_choch_bear = False
        self.internal_bos_bull = False
        self.internal_bos_bear = False
        
        # Order Blocks
        self.bullish_ob = []
        self.bearish_ob = []
        
        # Fair Value Gaps
        self.bullish_fvg = []
        self.bearish_fvg = []
        
        # Equal Highs/Lows
        self.equal_highs = False
        self.equal_lows = False
        
        # Zones
        self.in_premium = False
        self.in_discount = False
        self.in_equilibrium = False
        
        # Overall signal
        self.signal = 'NEUTRAL'
        self.strength = 0
        self.confidence = 0
        
        # NEW: Exit and targets
        self.exit_signal = False
        self.exit_reason = []
        self.profit_targets = ProfitTargets()

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def ensure_logs_directory():
    if not os.path.exists('logs'):
        os.makedirs('logs')

def cleanup_old_logs():
    import glob
    try:
        cutoff_date = datetime.now() - timedelta(days=LOG_RETENTION_DAYS)
        for filepath in glob.glob('logs/smc_*.txt') + glob.glob('logs/smc_*.csv'):
            file_time = datetime.fromtimestamp(os.path.getctime(filepath))
            if file_time < cutoff_date:
                os.remove(filepath)
    except:
        pass

def normalize_dataframe(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.loc[:, ~df.columns.duplicated()]

def load_symbols():
    symbols = []
    for file in SYMBOLS_CSV_FILES:
        try:
            df = pd.read_csv(file)
            if 'symbol' in df.columns:
                symbols.extend(df["symbol"].dropna().tolist())
            elif 'Symbol' in df.columns:
                symbols.extend(df["Symbol"].dropna().tolist())
            print(f"✓ Loaded {len(df)} symbols from {file}")
        except FileNotFoundError:
            print(f"⚠️  Warning: {file} not found, skipping...")
    return list(set(symbols))

# ==========================================================
# TECHNICAL INDICATORS
# ==========================================================

def calculate_atr(df, period=14):
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    
    return atr

# ==========================================================
# SMART MONEY CONCEPTS - STRUCTURE DETECTION
# ==========================================================

def detect_swing_points(df, length):
    swing_highs = []
    swing_lows = []
    
    for i in range(length, len(df) - length):
        if df['High'].iloc[i] == df['High'].iloc[i-length:i+length+1].max():
            swing_highs.append(i)
        if df['Low'].iloc[i] == df['Low'].iloc[i-length:i+length+1].min():
            swing_lows.append(i)
    
    return swing_highs, swing_lows

def detect_market_structure(df, length=25):
    structure = MarketStructure()
    
    swing_highs, swing_lows = detect_swing_points(df, length)
    
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return None
    
    last_swing_high_idx = swing_highs[-1]
    last_swing_low_idx = swing_lows[-1]
    
    last_swing_high = df['High'].iloc[last_swing_high_idx]
    last_swing_low = df['Low'].iloc[last_swing_low_idx]
    
    structure.swing_high = last_swing_high
    structure.swing_low = last_swing_low
    
    current_close = df['Close'].iloc[-1]
    current_high = df['High'].iloc[-1]
    current_low = df['Low'].iloc[-1]
    
    smc_signal = SMCSignal()
    
    if len(swing_highs) >= 2:
        prev_swing_high = df['High'].iloc[swing_highs[-2]]
        
        if current_high > prev_swing_high * 0.998:
            smc_signal.swing_bos_bull = True
            structure.trend = 1
        elif current_close > last_swing_high * 0.995:
            smc_signal.swing_choch_bull = True
            structure.trend = 1
    
    if len(swing_lows) >= 2:
        prev_swing_low = df['Low'].iloc[swing_lows[-2]]
        
        if current_low < prev_swing_low * 1.002:
            smc_signal.swing_bos_bear = True
            structure.trend = -1
        elif current_close < last_swing_low * 1.005:
            smc_signal.swing_choch_bear = True
            structure.trend = -1
    
    return structure, smc_signal

def detect_order_blocks(df, structure, max_blocks=5):
    bullish_obs = []
    bearish_obs = []
    
    swing_highs, swing_lows = detect_swing_points(df, SWING_LENGTH)
    
    for swing_low_idx in swing_lows[-max_blocks:]:
        if swing_low_idx < 10:
            continue
        
        for i in range(swing_low_idx - 1, swing_low_idx - 10, -1):
            if i < 0:
                break
            
            candle_bearish = df['Close'].iloc[i] < df['Open'].iloc[i]
            
            if candle_bearish:
                ob = OrderBlock(
                    high=df['High'].iloc[i],
                    low=df['Low'].iloc[i],
                    time_idx=i,
                    bias=1
                )
                bullish_obs.append(ob)
                break
    
    for swing_high_idx in swing_highs[-max_blocks:]:
        if swing_high_idx < 10:
            continue
        
        for i in range(swing_high_idx - 1, swing_high_idx - 10, -1):
            if i < 0:
                break
            
            candle_bullish = df['Close'].iloc[i] > df['Open'].iloc[i]
            
            if candle_bullish:
                ob = OrderBlock(
                    high=df['High'].iloc[i],
                    low=df['Low'].iloc[i],
                    time_idx=i,
                    bias=-1
                )
                bearish_obs.append(ob)
                break
    
    current_close = df['Close'].iloc[-1]
    current_high = df['High'].iloc[-1]
    current_low = df['Low'].iloc[-1]
    
    for ob in bullish_obs:
        if OB_MITIGATION_METHOD == 'CLOSE':
            ob.mitigated = current_close >= ob.low and current_close <= ob.high
        else:
            ob.mitigated = current_low <= ob.high and current_high >= ob.low
    
    for ob in bearish_obs:
        if OB_MITIGATION_METHOD == 'CLOSE':
            ob.mitigated = current_close >= ob.low and current_close <= ob.high
        else:
            ob.mitigated = current_low <= ob.high and current_high >= ob.low
    
    return bullish_obs, bearish_obs

def detect_fair_value_gaps(df, atr):
    bullish_fvgs = []
    bearish_fvgs = []
    
    if len(df) < 3:
        return bullish_fvgs, bearish_fvgs
    
    candle_0 = df.iloc[-1]
    candle_1 = df.iloc[-2]
    candle_2 = df.iloc[-3]
    
    min_gap_size = atr.iloc[-1] * MIN_FVG_SIZE_ATR if FVG_AUTO_THRESHOLD else 0
    
    if candle_0['Low'] > candle_2['High']:
        gap_size = candle_0['Low'] - candle_2['High']
        
        if gap_size >= min_gap_size:
            fvg = FairValueGap(
                top=candle_0['Low'],
                bottom=candle_2['High'],
                bias=1,
                time_idx=len(df) - 1
            )
            bullish_fvgs.append(fvg)
    
    if candle_0['High'] < candle_2['Low']:
        gap_size = candle_2['Low'] - candle_0['High']
        
        if gap_size >= min_gap_size:
            fvg = FairValueGap(
                top=candle_2['Low'],
                bottom=candle_0['High'],
                bias=-1,
                time_idx=len(df) - 1
            )
            bearish_fvgs.append(fvg)
    
    current_high = df['High'].iloc[-1]
    current_low = df['Low'].iloc[-1]
    
    for fvg in bullish_fvgs:
        fvg.filled = current_low <= fvg.bottom
    
    for fvg in bearish_fvgs:
        fvg.filled = current_high >= fvg.top
    
    return bullish_fvgs, bearish_fvgs

def detect_equal_highs_lows(df, atr, confirmation_bars=3):
    equal_highs = False
    equal_lows = False
    
    swing_highs, swing_lows = detect_swing_points(df, EQ_CONFIRMATION_BARS)
    
    threshold = atr.iloc[-1] * EQ_THRESHOLD_ATR
    
    if len(swing_highs) >= 2:
        last_high = df['High'].iloc[swing_highs[-1]]
        prev_high = df['High'].iloc[swing_highs[-2]]
        
        if abs(last_high - prev_high) <= threshold:
            equal_highs = True
    
    if len(swing_lows) >= 2:
        last_low = df['Low'].iloc[swing_lows[-1]]
        prev_low = df['Low'].iloc[swing_lows[-2]]
        
        if abs(last_low - prev_low) <= threshold:
            equal_lows = True
    
    return equal_highs, equal_lows

def detect_premium_discount_zones(df, structure):
    if structure is None or structure.swing_high is None or structure.swing_low is None:
        return False, False, False
    
    current_close = df['Close'].iloc[-1]
    
    range_size = structure.swing_high - structure.swing_low
    
    if range_size == 0:
        return False, False, False
    
    premium_level = structure.swing_high - (range_size * 0.25)
    discount_level = structure.swing_low + (range_size * 0.25)
    
    in_premium = current_close >= premium_level
    in_discount = current_close <= discount_level
    in_equilibrium = not in_premium and not in_discount
    
    return in_premium, in_discount, in_equilibrium

# ==========================================================
# NEW: EXIT SIGNAL DETECTION
# ==========================================================

def detect_exit_signals(df, smc_signal, structure, current_positions=None):
    """
    NEW: Detect when to EXIT a position
    
    Exit conditions:
    1. Price enters Premium Zone (from discount/equilibrium)
    2. Bearish Order Block forms
    3. Bearish CHoCH (structure reversal)
    4. Equal Highs liquidity grabbed
    5. Bearish FVG formed
    """
    
    if not ENABLE_EXIT_SIGNALS:
        return False, []
    
    exit_reasons = []
    should_exit = False
    
    # Exit 1: Entered Premium Zone
    if EXIT_ON_PREMIUM and smc_signal.in_premium:
        exit_reasons.append("PREMIUM ZONE - Take profits")
        should_exit = True
    
    # Exit 2: Bearish Order Block formed
    if EXIT_ON_BEARISH_OB:
        active_bearish_ob = [ob for ob in smc_signal.bearish_ob if not ob.mitigated]
        if len(active_bearish_ob) > 0:
            exit_reasons.append(f"BEARISH OB - Institutional selling ({len(active_bearish_ob)} zones)")
            should_exit = True
    
    # Exit 3: Structure reversal (CHoCH)
    if EXIT_ON_CHOCH and smc_signal.swing_choch_bear:
        exit_reasons.append("BEARISH CHoCH - Trend reversal")
        should_exit = True
    
    # Exit 4: Equal Highs liquidity grab
    if smc_signal.equal_highs:
        current_high = df['High'].iloc[-1]
        if structure and structure.swing_high:
            if current_high >= structure.swing_high * 0.998:
                exit_reasons.append("EQUAL HIGHS - Liquidity grabbed")
                should_exit = True
    
    # Exit 5: Bearish FVG
    recent_bear_fvg = [fvg for fvg in smc_signal.bearish_fvg if not fvg.filled]
    if len(recent_bear_fvg) > 0:
        exit_reasons.append("BEARISH FVG - Imbalance down")
        should_exit = True
    
    return should_exit, exit_reasons

# ==========================================================
# NEW: PROFIT TARGET CALCULATION
# ==========================================================

def calculate_profit_targets(df, smc_signal, structure):
    """
    NEW: Calculate 4 profit targets for each BUY signal
    
    Target 1: Next Bullish OB high (conservative)
    Target 2: Next FVG top (moderate)
    Target 3: Premium Zone start (aggressive)
    Target 4: Swing High / Equal Highs (max target)
    """
    
    targets = ProfitTargets()
    
    current_price = df['Close'].iloc[-1]
    targets.entry_price = current_price
    
    # Calculate stop loss (last swing low or discount zone low)
    if structure and structure.swing_low:
        targets.stop_loss = structure.swing_low * 0.998  # Slightly below swing low
    else:
        atr = calculate_atr(df)
        targets.stop_loss = current_price - (atr.iloc[-1] * 2)
    
    risk = current_price - targets.stop_loss
    
    # Target 1: Next Bullish OB high
    active_bull_ob = [ob for ob in smc_signal.bullish_ob if not ob.mitigated]
    if active_bull_ob:
        highest_ob = max(active_bull_ob, key=lambda x: x.high)
        targets.target_1 = highest_ob.high
        targets.target_1_desc = "Bullish OB"
    else:
        # Fallback: 1.5 ATR
        atr = calculate_atr(df)
        targets.target_1 = current_price + (atr.iloc[-1] * 1.5)
        targets.target_1_desc = "1.5 ATR"
    
    # Target 2: FVG top
    unfilled_fvg = [fvg for fvg in smc_signal.bullish_fvg if not fvg.filled]
    if unfilled_fvg:
        highest_fvg = max(unfilled_fvg, key=lambda x: x.top)
        targets.target_2 = highest_fvg.top
        targets.target_2_desc = "FVG Fill"
    else:
        # Fallback: 2.5 ATR
        atr = calculate_atr(df)
        targets.target_2 = current_price + (atr.iloc[-1] * 2.5)
        targets.target_2_desc = "2.5 ATR"
    
    # Target 3: Premium Zone
    if structure and structure.swing_high and structure.swing_low:
        range_size = structure.swing_high - structure.swing_low
        premium_level = structure.swing_high - (range_size * 0.25)
        targets.target_3 = premium_level
        targets.target_3_desc = "Premium Zone"
    else:
        # Fallback: 3.5 ATR
        atr = calculate_atr(df)
        targets.target_3 = current_price + (atr.iloc[-1] * 3.5)
        targets.target_3_desc = "3.5 ATR"
    
    # Target 4: Swing High / Equal Highs
    if structure and structure.swing_high:
        targets.target_4 = structure.swing_high
        if smc_signal.equal_highs:
            targets.target_4_desc = "Equal Highs (Liquidity)"
        else:
            targets.target_4_desc = "Swing High"
    else:
        # Fallback: 5 ATR
        atr = calculate_atr(df)
        targets.target_4 = current_price + (atr.iloc[-1] * 5)
        targets.target_4_desc = "5 ATR"
    
    # Calculate Risk/Reward ratios
    if risk > 0:
        targets.risk_reward_1 = (targets.target_1 - current_price) / risk
        targets.risk_reward_2 = (targets.target_2 - current_price) / risk
        targets.risk_reward_3 = (targets.target_3 - current_price) / risk
        targets.risk_reward_4 = (targets.target_4 - current_price) / risk
    
    return targets

def calculate_position_size(entry_price, stop_loss, account_size=ACCOUNT_SIZE, risk_pct=RISK_PER_TRADE):
    """
    NEW: Calculate position size based on risk
    """
    risk_per_share = abs(entry_price - stop_loss)
    
    if risk_per_share == 0:
        return 0, 0
    
    risk_amount = account_size * risk_pct
    shares = int(risk_amount / risk_per_share)
    position_value = shares * entry_price
    
    # Don't exceed 2% risk
    max_risk_amount = account_size * MAX_RISK_PER_TRADE
    if risk_per_share * shares > max_risk_amount:
        shares = int(max_risk_amount / risk_per_share)
        position_value = shares * entry_price
    
    return shares, position_value

# ==========================================================
# SIGNAL SCORING
# ==========================================================

def calculate_smc_score(smc_signal, structure):
    score = 0
    
    if smc_signal.swing_bos_bull or smc_signal.internal_bos_bull:
        score += 35
    elif smc_signal.swing_choch_bull:
        score += 28
    elif smc_signal.swing_bos_bear or smc_signal.internal_bos_bear:
        score += 5
    elif smc_signal.swing_choch_bear:
        score += 8
    else:
        score += 15
    
    active_bullish_ob = sum(1 for ob in smc_signal.bullish_ob if not ob.mitigated)
    active_bearish_ob = sum(1 for ob in smc_signal.bearish_ob if not ob.mitigated)
    
    if active_bullish_ob > 0:
        score += min(25, 15 + active_bullish_ob * 5)
    elif active_bearish_ob > 0:
        score += 8
    else:
        score += 10
    
    unfilled_bull_fvg = sum(1 for fvg in smc_signal.bullish_fvg if not fvg.filled)
    unfilled_bear_fvg = sum(1 for fvg in smc_signal.bearish_fvg if not fvg.filled)
    
    if unfilled_bull_fvg > 0:
        score += min(20, 10 + unfilled_bull_fvg * 5)
    elif unfilled_bear_fvg > 0:
        score += 5
    else:
        score += 8
    
    if smc_signal.in_discount:
        score += 20
    elif smc_signal.in_premium:
        score += 5
    elif smc_signal.in_equilibrium:
        score += 10
    
    if score >= 70:
        smc_signal.signal = 'STRONG BUY'
        smc_signal.confidence = 90
    elif score >= 55:
        smc_signal.signal = 'BUY'
        smc_signal.confidence = 75
    elif score >= 40:
        smc_signal.signal = 'WATCH'
        smc_signal.confidence = 60
    elif score >= 30:
        smc_signal.signal = 'NEUTRAL'
        smc_signal.confidence = 45
    else:
        smc_signal.signal = 'AVOID'
        smc_signal.confidence = 25
    
    smc_signal.strength = score
    
    return smc_signal

# ==========================================================
# MAIN SCANNER
# ==========================================================

def scan_symbol(symbol, df):
    try:
        atr = calculate_atr(df)
        
        structure_result = detect_market_structure(df, SWING_LENGTH)
        
        if structure_result is None:
            return None
        
        structure, smc_signal = structure_result
        
        if SHOW_ORDER_BLOCKS:
            bullish_obs, bearish_obs = detect_order_blocks(df, structure, MAX_ORDER_BLOCKS)
            smc_signal.bullish_ob = bullish_obs
            smc_signal.bearish_ob = bearish_obs
        
        if SHOW_FVG:
            bullish_fvgs, bearish_fvgs = detect_fair_value_gaps(df, atr)
            smc_signal.bullish_fvg = bullish_fvgs
            smc_signal.bearish_fvg = bearish_fvgs
        
        if SHOW_EQUAL_HIGHS_LOWS:
            equal_highs, equal_lows = detect_equal_highs_lows(df, atr, EQ_CONFIRMATION_BARS)
            smc_signal.equal_highs = equal_highs
            smc_signal.equal_lows = equal_lows
        
        if SHOW_PREMIUM_DISCOUNT:
            in_premium, in_discount, in_equilibrium = detect_premium_discount_zones(df, structure)
            smc_signal.in_premium = in_premium
            smc_signal.in_discount = in_discount
            smc_signal.in_equilibrium = in_equilibrium
        
        smc_signal = calculate_smc_score(smc_signal, structure)
        
        # NEW: Detect exit signals
        should_exit, exit_reasons = detect_exit_signals(df, smc_signal, structure)
        smc_signal.exit_signal = should_exit
        smc_signal.exit_reason = exit_reasons
        
        # NEW: Calculate profit targets for BUY signals
        if smc_signal.signal in ['STRONG BUY', 'BUY']:
            smc_signal.profit_targets = calculate_profit_targets(df, smc_signal, structure)
        
        current_price = df['Close'].iloc[-1]
        current_volume = df['Volume'].iloc[-1]
        avg_volume = df['Volume'].tail(20).mean()
        
        # NEW: Calculate position size
        shares = 0
        position_value = 0
        if smc_signal.signal in ['STRONG BUY', 'BUY'] and smc_signal.profit_targets.stop_loss:
            shares, position_value = calculate_position_size(
                current_price,
                smc_signal.profit_targets.stop_loss
            )
        
        signal_data = {
            'symbol': symbol,
            'signal': smc_signal.signal,
            'strength': smc_signal.strength,
            'confidence': smc_signal.confidence,
            'price': current_price,
            'volume': current_volume,
            'avg_volume': avg_volume,
            'volume_ratio': current_volume / avg_volume if avg_volume > 0 else 0,
            
            # Structure
            'swing_bos_bull': smc_signal.swing_bos_bull,
            'swing_bos_bear': smc_signal.swing_bos_bear,
            'swing_choch_bull': smc_signal.swing_choch_bull,
            'swing_choch_bear': smc_signal.swing_choch_bear,
            
            # Order Blocks
            'bullish_ob_count': len([ob for ob in smc_signal.bullish_ob if not ob.mitigated]),
            'bearish_ob_count': len([ob for ob in smc_signal.bearish_ob if not ob.mitigated]),
            
            # FVG
            'bullish_fvg_count': len([fvg for fvg in smc_signal.bullish_fvg if not fvg.filled]),
            'bearish_fvg_count': len([fvg for fvg in smc_signal.bearish_fvg if not fvg.filled]),
            
            # Zones
            'in_premium': smc_signal.in_premium,
            'in_discount': smc_signal.in_discount,
            'in_equilibrium': smc_signal.in_equilibrium,
            
            # Equal Highs/Lows
            'equal_highs': smc_signal.equal_highs,
            'equal_lows': smc_signal.equal_lows,
            
            # NEW: Exit signals
            'exit_signal': smc_signal.exit_signal,
            'exit_reasons': smc_signal.exit_reason,
            
            # NEW: Profit targets
            'target_1': smc_signal.profit_targets.target_1,
            'target_1_desc': smc_signal.profit_targets.target_1_desc,
            'target_2': smc_signal.profit_targets.target_2,
            'target_2_desc': smc_signal.profit_targets.target_2_desc,
            'target_3': smc_signal.profit_targets.target_3,
            'target_3_desc': smc_signal.profit_targets.target_3_desc,
            'target_4': smc_signal.profit_targets.target_4,
            'target_4_desc': smc_signal.profit_targets.target_4_desc,
            'stop_loss': smc_signal.profit_targets.stop_loss,
            'rr_1': smc_signal.profit_targets.risk_reward_1,
            'rr_2': smc_signal.profit_targets.risk_reward_2,
            'rr_3': smc_signal.profit_targets.risk_reward_3,
            'rr_4': smc_signal.profit_targets.risk_reward_4,
            
            # Position sizing
            'shares': shares,
            'position_value': position_value,
            
            'date': df.index[-1]
        }
        
        return signal_data
        
    except Exception as e:
        if SHOW_DEBUG:
            print(f"    DEBUG: {symbol} - Error: {str(e)}")
        return None

def scan_all_symbols(symbols):
    print(f"\n{'='*80}")
    print("🎯 SMC SCANNER v3.0 - WITH EXITS & PROFIT TARGETS")
    print(f"Scanning {len(symbols)} symbols...")
    print(f"{'='*80}\n")
    
    all_signals = []
    
    for idx, symbol in enumerate(symbols, 1):
        try:
            if SHOW_PROGRESS:
                print(f"[{idx}/{len(symbols)}] Scanning {symbol:8}...", end=" ")
            
            df = yf.download(symbol, period="6mo", interval="1d", progress=False, auto_adjust=True)
            
            if df.empty or len(df) < 100:
                if SHOW_PROGRESS:
                    print(colored("⚠️ Insufficient data", "yellow"))
                continue
            
            df = normalize_dataframe(df)
            
            latest_price = df['Close'].iloc[-1]
            avg_volume = df['Volume'].tail(20).mean()
            
            if latest_price < MIN_PRICE or avg_volume < MIN_VOLUME:
                if SHOW_PROGRESS:
                    print(colored("⚠️ Filtered", "yellow"))
                continue
            
            signal_data = scan_symbol(symbol, df)
            
            if signal_data is None:
                if SHOW_PROGRESS:
                    print(colored("⚪ No structure", "white"))
                continue
            
            if signal_data['strength'] < MIN_STRUCTURE_STRENGTH:
                if SHOW_PROGRESS:
                    print(colored(f"⚪ Weak ({signal_data['strength']}/100)", "white"))
                continue
            
            all_signals.append(signal_data)
            
            if SHOW_PROGRESS:
                signal_type = signal_data['signal']
                strength = signal_data['strength']
                
                # Show exit indicator
                exit_ind = " 🚪EXIT" if signal_data.get('exit_signal') else ""
                
                if signal_type == 'STRONG BUY':
                    print(colored(f"🔥 {signal_type} ({strength}/100){exit_ind}", "green", attrs=['bold']))
                elif signal_type == 'BUY':
                    print(colored(f"✅ {signal_type} ({strength}/100){exit_ind}", "green"))
                elif signal_type == 'WATCH':
                    print(colored(f"👀 {signal_type} ({strength}/100){exit_ind}", "cyan"))
                else:
                    print(colored(f"⚪ {signal_type} ({strength}/100){exit_ind}", "white"))
            
        except Exception as e:
            if SHOW_PROGRESS:
                print(colored(f"❌ Error: {str(e)[:40]}", "red"))
            continue
    
    return all_signals

# ==========================================================
# REPORT GENERATOR WITH TARGETS
# ==========================================================

def generate_smc_report(signals):
    report = []
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    strong_buys = [s for s in signals if s['signal'] == 'STRONG BUY']
    buys = [s for s in signals if s['signal'] == 'BUY']
    watches = [s for s in signals if s['signal'] == 'WATCH']
    exits = [s for s in signals if s.get('exit_signal', False)]
    
    strong_buys.sort(key=lambda x: x['strength'], reverse=True)
    buys.sort(key=lambda x: x['strength'], reverse=True)
    watches.sort(key=lambda x: x['strength'], reverse=True)
    
    report.append("="*80)
    report.append("🎯 SMC SCANNER v3.0 - WITH EXITS & PROFIT TARGETS")
    report.append(f"Generated: {timestamp}")
    report.append(f"Signals: {len(strong_buys)} STRONG BUY | {len(buys)} BUY | {len(watches)} WATCH")
    report.append(f"EXIT Signals: {len(exits)}")
    report.append("="*80)
    
    # EXIT SIGNALS FIRST
    if exits:
        report.append("\n🚪 EXIT SIGNALS (Take Profits Now!)")
        report.append("-"*80)
        
        for sig in exits:
            report.append(f"\n🚨 {sig['symbol']}: EXIT POSITION @ ${sig['price']:.2f}")
            report.append(f"  Reasons:")
            for reason in sig.get('exit_reasons', []):
                report.append(f"    • {reason}")
            report.append("")
    
    # STRONG BUY SIGNALS
    if strong_buys:
        report.append("\n🔥 STRONG BUY OPPORTUNITIES")
        report.append("-"*80)
        
        for sig in strong_buys:
            report.append(f"\n{'█'*80}")
            report.append(f"🎯 {sig['symbol']}: STRONG BUY @ ${sig['price']:.2f}")
            report.append(f"{'█'*80}")
            report.append(f"\n📊 SIGNAL QUALITY:")
            report.append(f"  • Strength: {sig['strength']}/100 | Confidence: {sig['confidence']}%")
            report.append(f"  • Volume: {sig['volume']:,.0f} ({sig['volume_ratio']:.1f}x avg)")
            
            report.append(f"\n🏗️  SMC STRUCTURE:")
            if sig['swing_bos_bull']:
                report.append(f"  ✅ BULLISH BOS")
            if sig['swing_choch_bull']:
                report.append(f"  ✅ BULLISH CHoCH")
            if sig['bullish_ob_count'] > 0:
                report.append(f"  📦 {sig['bullish_ob_count']} Bullish OB")
            if sig['in_discount']:
                report.append(f"  💎 DISCOUNT ZONE")
            
            # NEW: Profit targets
            report.append(f"\n🎯 PROFIT TARGETS & EXIT PLAN:")
            if sig.get('target_1'):
                report.append(f"  Target 1: ${sig['target_1']:.2f} ({sig['target_1_desc']}) - R:R {sig['rr_1']:.1f}:1 → Exit 25%")
            if sig.get('target_2'):
                report.append(f"  Target 2: ${sig['target_2']:.2f} ({sig['target_2_desc']}) - R:R {sig['rr_2']:.1f}:1 → Exit 25%")
            if sig.get('target_3'):
                report.append(f"  Target 3: ${sig['target_3']:.2f} ({sig['target_3_desc']}) - R:R {sig['rr_3']:.1f}:1 → Exit 25%")
            if sig.get('target_4'):
                report.append(f"  Target 4: ${sig['target_4']:.2f} ({sig['target_4_desc']}) - R:R {sig['rr_4']:.1f}:1 → Exit 25%")
            
            # NEW: Stop loss & position sizing
            if sig.get('stop_loss'):
                report.append(f"\n🛡️  RISK MANAGEMENT:")
                report.append(f"  Stop Loss: ${sig['stop_loss']:.2f}")
                risk = sig['price'] - sig['stop_loss']
                risk_pct = (risk / sig['price']) * 100
                report.append(f"  Risk: ${risk:.2f} ({risk_pct:.1f}%)")
                
                if sig.get('shares', 0) > 0:
                    report.append(f"\n💼 POSITION:")
                    report.append(f"  Buy {sig['shares']} shares @ ${sig['price']:.2f}")
                    report.append(f"  Position Value: ${sig['position_value']:,.0f}")
                    report.append(f"  Risk Amount: ${risk * sig['shares']:,.0f} (1% of account)")
            
            report.append("")
    
    # BUY SIGNALS (condensed)
    if buys:
        report.append("\n📈 BUY OPPORTUNITIES")
        report.append("-"*80)
        
        for sig in buys[:10]:
            report.append(f"\n{sig['symbol']}: ${sig['price']:.2f} | Strength: {sig['strength']}/100")
            if sig.get('target_1'):
                report.append(f"  Targets: ${sig['target_1']:.2f} / ${sig['target_2']:.2f} / ${sig['target_3']:.2f} / ${sig['target_4']:.2f}")
                report.append(f"  Stop: ${sig['stop_loss']:.2f} | R:R {sig['rr_1']:.1f}:1 avg")
    
    # Summary
    report.append(f"\n{'='*80}")
    report.append(f"📊 SUMMARY:")
    report.append(f"  BUY: {len(strong_buys)} STRONG | {len(buys)} BUY | {len(watches)} WATCH")
    report.append(f"  EXIT: {len(exits)} signals")
    report.append("\n💡 LEGEND:")
    report.append("  BOS = Break of Structure | CHoCH = Change of Character")
    report.append("  OB = Order Block | FVG = Fair Value Gap")
    report.append("  R:R = Risk/Reward Ratio")
    report.append("\n📝 EXIT STRATEGY:")
    report.append("  • Exit 25% at each target")
    report.append("  • Move stop to breakeven after Target 1")
    report.append("  • Trail stop after Target 2")
    report.append("="*80)
    
    return "\n".join(report), signals

# ==========================================================
# EMAIL & CSV
# ==========================================================

def send_email_notification(report_text, signals):
    if not ENABLE_EMAIL:
        return
    
    try:
        ensure_logs_directory()
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = ", ".join(EMAIL_TO)
        
        buy_count = len([s for s in signals if s['signal'] in ['STRONG BUY', 'BUY']])
        exit_count = len([s for s in signals if s.get('exit_signal')])
        
        subject = f"🎯 SMC: {buy_count} BUY, {exit_count} EXIT - {datetime.now().strftime('%Y-%m-%d')}"
        msg['Subject'] = subject
        
        body = f"""SMC Scanner v3.0 - With Exits & Targets
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY:
- BUY Signals: {buy_count}
- EXIT Signals: {exit_count}

✅ All signals include:
• 4 Profit Targets
• Stop Loss Levels
• Risk/Reward Ratios
• Position Sizing

Full report attached.
"""
        
        msg.attach(MIMEText(body, 'plain'))
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filepath = os.path.join('logs', f'smc_report_v3_{timestamp}.txt')
        
        with open(report_filepath, 'w') as f:
            f.write(report_text)
        
        with open(report_filepath, 'rb') as f:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename={os.path.basename(report_filepath)}')
            msg.attach(part)
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        server.quit()
        
        print(f"✅ Email sent")
        print(f"✅ Report: {report_filepath}")
        
    except Exception as e:
        print(f"❌ Email failed: {str(e)}")

def save_to_csv(signals):
    ensure_logs_directory()
    
    if not signals:
        return
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    df = pd.DataFrame(signals)
    csv_file = os.path.join('logs', f'smc_signals_v3_{timestamp}.csv')
    df.to_csv(csv_file, index=False)
    
    print(f"✅ CSV: {csv_file}")

# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("🎯 SMC SCANNER v3.0 - WITH EXITS & PROFIT TARGETS")
    print("="*80)
    print("\n✅ NEW FEATURES:")
    print("  • EXIT SIGNALS - Know when to take profits")
    print("  • 4 PROFIT TARGETS per trade")
    print("  • STOP LOSS calculations")
    print("  • RISK/REWARD ratios")
    print("  • POSITION SIZING based on risk")
    print("\n📊 SMC FEATURES:")
    print("  • Market Structure (BOS & CHoCH)")
    print("  • Order Blocks")
    print("  • Fair Value Gaps")
    print("  • Equal Highs/Lows")
    print("  • Premium/Discount Zones")
    print("\n" + "="*80 + "\n")
    
    ensure_logs_directory()
    cleanup_old_logs()
    
    symbols = load_symbols()
    
    if not symbols:
        print("❌ No symbols loaded")
        exit()
    
    print(f"✓ Loaded {len(symbols)} symbols\n")
    
    signals = scan_all_symbols(symbols)
    report_text, all_signals = generate_smc_report(signals)
    
    print("\n" + report_text)
    
    save_to_csv(all_signals)
    send_email_notification(report_text, all_signals)
    
    print(f"\n✅ SMC scan complete! Found {len(all_signals)} signals!\n")
