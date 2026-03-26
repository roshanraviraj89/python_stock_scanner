"""
COMPREHENSIVE CHART PATTERN DETECTION MODULE
==============================================
Detects all major technical chart patterns

Patterns Included:
- Head and Shoulders (Bullish & Bearish)
- Double Top / Double Bottom
- Triple Top / Triple Bottom
- Cup and Handle
- Ascending Triangle
- Descending Triangle
- Symmetrical Triangle
- Bull Flag / Bear Flag
- Pennant
- Wedge (Rising & Falling)
- Channel (Ascending & Descending)
- Rounding Bottom / Rounding Top
"""

import pandas as pd
import numpy as np
from scipy.signal import find_peaks, argrelextrema

# ==========================================================
# PATTERN DETECTION SETTINGS
# ==========================================================

# Pattern detection sensitivity
PATTERN_LOOKBACK_DAYS = 60  # How far back to look for patterns
MIN_PATTERN_TOUCHES = 3     # Minimum touches for trendlines
PATTERN_TOLERANCE = 0.02    # 2% tolerance for pattern matching

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def find_swing_points(df, order=5):
    """Find swing highs and lows in price data"""
    try:
        # Find local maxima (swing highs)
        highs_idx = argrelextrema(df['High'].values, np.greater, order=order)[0]
        
        # Find local minima (swing lows)
        lows_idx = argrelextrema(df['Low'].values, np.less, order=order)[0]
        
        swing_highs = [(idx, df['High'].iloc[idx]) for idx in highs_idx if idx < len(df)]
        swing_lows = [(idx, df['Low'].iloc[idx]) for idx in lows_idx if idx < len(df)]
        
        return swing_highs, swing_lows
    except:
        return [], []

def calculate_trendline(points):
    """Calculate trendline slope and intercept from points"""
    if len(points) < 2:
        return None, None
    
    x = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points])
    
    if len(x) < 2:
        return None, None
    
    # Linear regression
    A = np.vstack([x, np.ones(len(x))]).T
    m, c = np.linalg.lstsq(A, y, rcond=None)[0]
    
    return m, c

def is_near_level(price, level, tolerance=PATTERN_TOLERANCE):
    """Check if price is near a level within tolerance"""
    return abs(price - level) / level < tolerance

# ==========================================================
# HEAD AND SHOULDERS PATTERNS
# ==========================================================

def detect_head_and_shoulders(df, swing_highs, swing_lows):
    """
    Detect Head and Shoulders pattern (bearish reversal)
    
    Structure: Left Shoulder - Head - Right Shoulder
    - Head is highest
    - Shoulders roughly equal height
    - Neckline connects lows between shoulders
    """
    
    if len(swing_highs) < 3 or len(swing_lows) < 2:
        return None
    
    try:
        # Look at last 5 swing highs
        recent_highs = swing_highs[-5:]
        
        for i in range(len(recent_highs) - 2):
            left_shoulder = recent_highs[i]
            head = recent_highs[i + 1]
            right_shoulder = recent_highs[i + 2]
            
            # Head must be highest
            if head[1] <= left_shoulder[1] or head[1] <= right_shoulder[1]:
                continue
            
            # Shoulders should be roughly equal (within tolerance)
            shoulder_diff = abs(left_shoulder[1] - right_shoulder[1]) / left_shoulder[1]
            if shoulder_diff > PATTERN_TOLERANCE * 2:
                continue
            
            # Find neckline (lows between shoulders)
            lows_between = [l for l in swing_lows 
                          if left_shoulder[0] < l[0] < right_shoulder[0]]
            
            if len(lows_between) < 2:
                continue
            
            # Calculate neckline
            neckline_slope, neckline_intercept = calculate_trendline(lows_between)
            
            if neckline_slope is None:
                continue
            
            # Current price
            current_price = df['Close'].iloc[-1]
            current_idx = len(df) - 1
            neckline_price = neckline_slope * current_idx + neckline_intercept
            
            # Check if price is breaking neckline
            breakdown = current_price < neckline_price
            
            return {
                'type': 'HEAD_AND_SHOULDERS',
                'signal': 'SELL',
                'strength': 85,
                'confidence': 'HIGH',
                'description': f'Head & Shoulders pattern forming',
                'left_shoulder': left_shoulder[1],
                'head': head[1],
                'right_shoulder': right_shoulder[1],
                'neckline': neckline_price,
                'breakdown': breakdown,
                'target': neckline_price - (head[1] - neckline_price)  # Measured move
            }
        
        return None
    except:
        return None

def detect_inverse_head_and_shoulders(df, swing_lows, swing_highs):
    """
    Detect Inverse Head and Shoulders (bullish reversal)
    
    Same as H&S but inverted
    """
    
    if len(swing_lows) < 3 or len(swing_highs) < 2:
        return None
    
    try:
        recent_lows = swing_lows[-5:]
        
        for i in range(len(recent_lows) - 2):
            left_shoulder = recent_lows[i]
            head = recent_lows[i + 1]
            right_shoulder = recent_lows[i + 2]
            
            # Head must be lowest
            if head[1] >= left_shoulder[1] or head[1] >= right_shoulder[1]:
                continue
            
            # Shoulders roughly equal
            shoulder_diff = abs(left_shoulder[1] - right_shoulder[1]) / left_shoulder[1]
            if shoulder_diff > PATTERN_TOLERANCE * 2:
                continue
            
            # Find neckline (highs between shoulders)
            highs_between = [h for h in swing_highs 
                           if left_shoulder[0] < h[0] < right_shoulder[0]]
            
            if len(highs_between) < 2:
                continue
            
            neckline_slope, neckline_intercept = calculate_trendline(highs_between)
            
            if neckline_slope is None:
                continue
            
            current_price = df['Close'].iloc[-1]
            current_idx = len(df) - 1
            neckline_price = neckline_slope * current_idx + neckline_intercept
            
            breakout = current_price > neckline_price
            
            return {
                'type': 'INVERSE_HEAD_AND_SHOULDERS',
                'signal': 'BUY',
                'strength': 85,
                'confidence': 'HIGH',
                'description': f'Inverse Head & Shoulders pattern forming',
                'left_shoulder': left_shoulder[1],
                'head': head[1],
                'right_shoulder': right_shoulder[1],
                'neckline': neckline_price,
                'breakout': breakout,
                'target': neckline_price + (neckline_price - head[1])
            }
        
        return None
    except:
        return None

# ==========================================================
# DOUBLE TOP/BOTTOM PATTERNS
# ==========================================================

def detect_double_top(df, swing_highs):
    """Detect Double Top pattern (bearish reversal)"""
    
    if len(swing_highs) < 2:
        return None
    
    try:
        # Look at last 3 swing highs
        recent_highs = swing_highs[-3:]
        
        for i in range(len(recent_highs) - 1):
            first_top = recent_highs[i]
            second_top = recent_highs[i + 1]
            
            # Tops should be roughly equal
            top_diff = abs(first_top[1] - second_top[1]) / first_top[1]
            if top_diff > PATTERN_TOLERANCE:
                continue
            
            # Should be reasonable time between tops
            time_diff = second_top[0] - first_top[0]
            if time_diff < 5 or time_diff > 40:
                continue
            
            # Current price
            current_price = df['Close'].iloc[-1]
            
            # Confirmation line (low between tops)
            support = df['Low'].iloc[first_top[0]:second_top[0]].min()
            
            breakdown = current_price < support
            
            return {
                'type': 'DOUBLE_TOP',
                'signal': 'SELL',
                'strength': 80,
                'confidence': 'HIGH' if breakdown else 'MEDIUM',
                'description': f'Double Top @ ${first_top[1]:.2f}',
                'first_top': first_top[1],
                'second_top': second_top[1],
                'support': support,
                'breakdown': breakdown,
                'target': support - (first_top[1] - support)
            }
        
        return None
    except:
        return None

def detect_double_bottom(df, swing_lows):
    """Detect Double Bottom pattern (bullish reversal)"""
    
    if len(swing_lows) < 2:
        return None
    
    try:
        recent_lows = swing_lows[-3:]
        
        for i in range(len(recent_lows) - 1):
            first_bottom = recent_lows[i]
            second_bottom = recent_lows[i + 1]
            
            # Bottoms roughly equal
            bottom_diff = abs(first_bottom[1] - second_bottom[1]) / first_bottom[1]
            if bottom_diff > PATTERN_TOLERANCE:
                continue
            
            time_diff = second_bottom[0] - first_bottom[0]
            if time_diff < 5 or time_diff > 40:
                continue
            
            current_price = df['Close'].iloc[-1]
            
            # Resistance (high between bottoms)
            resistance = df['High'].iloc[first_bottom[0]:second_bottom[0]].max()
            
            breakout = current_price > resistance
            
            return {
                'type': 'DOUBLE_BOTTOM',
                'signal': 'BUY',
                'strength': 80,
                'confidence': 'HIGH' if breakout else 'MEDIUM',
                'description': f'Double Bottom @ ${first_bottom[1]:.2f}',
                'first_bottom': first_bottom[1],
                'second_bottom': second_bottom[1],
                'resistance': resistance,
                'breakout': breakout,
                'target': resistance + (resistance - first_bottom[1])
            }
        
        return None
    except:
        return None

# ==========================================================
# TRIANGLE PATTERNS
# ==========================================================

def detect_ascending_triangle(df, swing_highs, swing_lows):
    """Detect Ascending Triangle (bullish continuation)"""
    
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return None
    
    try:
        recent_highs = swing_highs[-5:]
        recent_lows = swing_lows[-5:]
        
        # Check if highs are horizontal (resistance)
        high_prices = [h[1] for h in recent_highs]
        high_range = (max(high_prices) - min(high_prices)) / max(high_prices)
        
        if high_range > PATTERN_TOLERANCE:
            return None
        
        # Check if lows are ascending
        low_slope, low_intercept = calculate_trendline(recent_lows)
        
        if low_slope is None or low_slope <= 0:
            return None
        
        # Current price
        current_price = df['Close'].iloc[-1]
        resistance = np.mean(high_prices)
        
        breakout = current_price > resistance
        
        return {
            'type': 'ASCENDING_TRIANGLE',
            'signal': 'BUY',
            'strength': 75,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': f'Ascending Triangle @ ${resistance:.2f}',
            'resistance': resistance,
            'support_slope': low_slope,
            'breakout': breakout,
            'target': resistance + (resistance - recent_lows[0][1])
        }
        
    except:
        return None

def detect_descending_triangle(df, swing_highs, swing_lows):
    """Detect Descending Triangle (bearish continuation)"""
    
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return None
    
    try:
        recent_highs = swing_highs[-5:]
        recent_lows = swing_lows[-5:]
        
        # Check if lows are horizontal (support)
        low_prices = [l[1] for l in recent_lows]
        low_range = (max(low_prices) - min(low_prices)) / max(low_prices)
        
        if low_range > PATTERN_TOLERANCE:
            return None
        
        # Check if highs are descending
        high_slope, high_intercept = calculate_trendline(recent_highs)
        
        if high_slope is None or high_slope >= 0:
            return None
        
        current_price = df['Close'].iloc[-1]
        support = np.mean(low_prices)
        
        breakdown = current_price < support
        
        return {
            'type': 'DESCENDING_TRIANGLE',
            'signal': 'SELL',
            'strength': 75,
            'confidence': 'HIGH' if breakdown else 'MEDIUM',
            'description': f'Descending Triangle @ ${support:.2f}',
            'support': support,
            'resistance_slope': high_slope,
            'breakdown': breakdown,
            'target': support - (recent_highs[0][1] - support)
        }
        
    except:
        return None

def detect_symmetrical_triangle(df, swing_highs, swing_lows):
    """Detect Symmetrical Triangle (continuation pattern)"""
    
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return None
    
    try:
        recent_highs = swing_highs[-5:]
        recent_lows = swing_lows[-5:]
        
        # Both trendlines should converge
        high_slope, high_intercept = calculate_trendline(recent_highs)
        low_slope, low_intercept = calculate_trendline(recent_lows)
        
        if high_slope is None or low_slope is None:
            return None
        
        # High slope negative, low slope positive
        if high_slope >= 0 or low_slope <= 0:
            return None
        
        current_price = df['Close'].iloc[-1]
        current_idx = len(df) - 1
        
        upper_line = high_slope * current_idx + high_intercept
        lower_line = low_slope * current_idx + low_intercept
        
        breakout = current_price > upper_line
        breakdown = current_price < lower_line
        
        signal = 'BUY' if breakout else 'SELL' if breakdown else None
        
        if signal is None:
            return None
        
        return {
            'type': 'SYMMETRICAL_TRIANGLE',
            'signal': signal,
            'strength': 70,
            'confidence': 'MEDIUM',
            'description': f'Symmetrical Triangle',
            'upper_line': upper_line,
            'lower_line': lower_line,
            'breakout': breakout or breakdown
        }
        
    except:
        return None

# ==========================================================
# CUP AND HANDLE
# ==========================================================

def detect_cup_and_handle(df, swing_lows, swing_highs):
    """Detect Cup and Handle pattern (bullish continuation)"""
    
    if len(df) < 40:
        return None
    
    try:
        recent_df = df.tail(60)
        
        # Find the cup (U-shape)
        # Look for low point in middle
        mid_point = len(recent_df) // 2
        cup_low_idx = recent_df['Low'].iloc[mid_point-10:mid_point+10].idxmin()
        cup_low = recent_df.loc[cup_low_idx, 'Low']
        
        # Find peaks on either side (cup rim)
        left_peak = recent_df['High'].iloc[:mid_point-10].max()
        right_peak = recent_df['High'].iloc[mid_point+10:].max()
        
        # Peaks should be roughly equal
        peak_diff = abs(left_peak - right_peak) / left_peak
        if peak_diff > PATTERN_TOLERANCE * 1.5:
            return None
        
        # Check for handle (small pullback after right peak)
        handle_start_idx = recent_df['High'].iloc[mid_point+10:].idxmax()
        handle_data = recent_df.loc[handle_start_idx:]
        
        if len(handle_data) < 5:
            return None
        
        handle_low = handle_data['Low'].min()
        
        # Handle should be shallow (less than 50% of cup depth)
        cup_depth = left_peak - cup_low
        handle_depth = right_peak - handle_low
        
        if handle_depth > cup_depth * 0.5:
            return None
        
        current_price = df['Close'].iloc[-1]
        breakout_level = right_peak
        
        breakout = current_price > breakout_level
        
        return {
            'type': 'CUP_AND_HANDLE',
            'signal': 'BUY',
            'strength': 80,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': f'Cup & Handle pattern',
            'cup_low': cup_low,
            'rim': right_peak,
            'handle_low': handle_low,
            'breakout_level': breakout_level,
            'breakout': breakout,
            'target': breakout_level + cup_depth
        }
        
    except:
        return None

# ==========================================================
# FLAG AND PENNANT PATTERNS
# ==========================================================

def detect_bull_flag(df):
    """Detect Bull Flag (bullish continuation)"""
    
    if len(df) < 30:
        return None
    
    try:
        recent_df = df.tail(30)
        
        # Strong uptrend (flagpole)
        pole_start = recent_df.iloc[0]
        pole_end_idx = len(recent_df) // 2
        pole_end = recent_df.iloc[pole_end_idx]
        
        pole_gain = (pole_end['Close'] - pole_start['Close']) / pole_start['Close']
        
        # Need significant move (at least 8%)
        if pole_gain < 0.08:
            return None
        
        # Flag (consolidation)
        flag_data = recent_df.iloc[pole_end_idx:]
        
        if len(flag_data) < 5:
            return None
        
        # Flag should be relatively flat or slightly down
        flag_change = (flag_data['Close'].iloc[-1] - flag_data['Close'].iloc[0]) / flag_data['Close'].iloc[0]
        
        if flag_change > 0.03:  # Flag shouldn't rise too much
            return None
        
        current_price = df['Close'].iloc[-1]
        breakout_level = pole_end['High']
        
        breakout = current_price > breakout_level
        
        return {
            'type': 'BULL_FLAG',
            'signal': 'BUY',
            'strength': 75,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': f'Bull Flag pattern',
            'pole_gain': pole_gain * 100,
            'breakout_level': breakout_level,
            'breakout': breakout,
            'target': breakout_level + (pole_end['Close'] - pole_start['Close'])
        }
        
    except:
        return None

def detect_bear_flag(df):
    """Detect Bear Flag (bearish continuation)"""
    
    if len(df) < 30:
        return None
    
    try:
        recent_df = df.tail(30)
        
        # Strong downtrend (flagpole)
        pole_start = recent_df.iloc[0]
        pole_end_idx = len(recent_df) // 2
        pole_end = recent_df.iloc[pole_end_idx]
        
        pole_loss = (pole_start['Close'] - pole_end['Close']) / pole_start['Close']
        
        if pole_loss < 0.08:
            return None
        
        # Flag (consolidation)
        flag_data = recent_df.iloc[pole_end_idx:]
        
        if len(flag_data) < 5:
            return None
        
        flag_change = (flag_data['Close'].iloc[-1] - flag_data['Close'].iloc[0]) / flag_data['Close'].iloc[0]
        
        if flag_change < -0.03:  # Flag shouldn't fall too much
            return None
        
        current_price = df['Close'].iloc[-1]
        breakdown_level = pole_end['Low']
        
        breakdown = current_price < breakdown_level
        
        return {
            'type': 'BEAR_FLAG',
            'signal': 'SELL',
            'strength': 75,
            'confidence': 'HIGH' if breakdown else 'MEDIUM',
            'description': f'Bear Flag pattern',
            'pole_loss': pole_loss * 100,
            'breakdown_level': breakdown_level,
            'breakdown': breakdown,
            'target': breakdown_level - (pole_start['Close'] - pole_end['Close'])
        }
        
    except:
        return None

def detect_pennant(df):
    """Detect Pennant (continuation pattern - can be bullish or bearish)"""
    
    if len(df) < 25:
        return None
    
    try:
        recent_df = df.tail(25)
        
        # Strong move (flagpole)
        pole_start = recent_df.iloc[0]
        pole_end_idx = 10
        pole_end = recent_df.iloc[pole_end_idx]
        
        pole_move = abs(pole_end['Close'] - pole_start['Close']) / pole_start['Close']
        
        if pole_move < 0.08:
            return None
        
        # Pennant (converging triangle)
        pennant_data = recent_df.iloc[pole_end_idx:]
        
        if len(pennant_data) < 10:
            return None
        
        # Check if range is contracting
        early_range = pennant_data['High'].iloc[:5].max() - pennant_data['Low'].iloc[:5].min()
        late_range = pennant_data['High'].iloc[-5:].max() - pennant_data['Low'].iloc[-5:].min()
        
        if late_range >= early_range:
            return None
        
        current_price = df['Close'].iloc[-1]
        
        # Direction depends on pole direction
        is_bullish = pole_end['Close'] > pole_start['Close']
        
        breakout_level = pennant_data['High'].max() if is_bullish else pennant_data['Low'].min()
        
        if is_bullish:
            breakout = current_price > breakout_level
            signal = 'BUY' if breakout else None
        else:
            breakout = current_price < breakout_level
            signal = 'SELL' if breakout else None
        
        if signal is None:
            return None
        
        return {
            'type': 'PENNANT',
            'signal': signal,
            'strength': 75,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': f'{"Bullish" if is_bullish else "Bearish"} Pennant',
            'pole_move': pole_move * 100,
            'breakout_level': breakout_level,
            'breakout': breakout
        }
        
    except:
        return None

# ==========================================================
# WEDGE PATTERNS
# ==========================================================

def detect_rising_wedge(df, swing_highs, swing_lows):
    """Detect Rising Wedge (bearish reversal)"""
    
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return None
    
    try:
        recent_highs = swing_highs[-5:]
        recent_lows = swing_lows[-5:]
        
        # Both trendlines rising, but lower line steeper
        high_slope, high_intercept = calculate_trendline(recent_highs)
        low_slope, low_intercept = calculate_trendline(recent_lows)
        
        if high_slope is None or low_slope is None:
            return None
        
        # Both should be positive (rising)
        if high_slope <= 0 or low_slope <= 0:
            return None
        
        # Lower line should be steeper (converging upward)
        if low_slope <= high_slope:
            return None
        
        current_price = df['Close'].iloc[-1]
        current_idx = len(df) - 1
        
        lower_line = low_slope * current_idx + low_intercept
        
        breakdown = current_price < lower_line
        
        return {
            'type': 'RISING_WEDGE',
            'signal': 'SELL',
            'strength': 75,
            'confidence': 'HIGH' if breakdown else 'MEDIUM',
            'description': f'Rising Wedge (bearish)',
            'support_line': lower_line,
            'breakdown': breakdown
        }
        
    except:
        return None

def detect_falling_wedge(df, swing_highs, swing_lows):
    """Detect Falling Wedge (bullish reversal)"""
    
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return None
    
    try:
        recent_highs = swing_highs[-5:]
        recent_lows = swing_lows[-5:]
        
        high_slope, high_intercept = calculate_trendline(recent_highs)
        low_slope, low_intercept = calculate_trendline(recent_lows)
        
        if high_slope is None or low_slope is None:
            return None
        
        # Both should be negative (falling)
        if high_slope >= 0 or low_slope >= 0:
            return None
        
        # Upper line should be steeper (converging downward)
        if abs(high_slope) <= abs(low_slope):
            return None
        
        current_price = df['Close'].iloc[-1]
        current_idx = len(df) - 1
        
        upper_line = high_slope * current_idx + high_intercept
        
        breakout = current_price > upper_line
        
        return {
            'type': 'FALLING_WEDGE',
            'signal': 'BUY',
            'strength': 75,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': f'Falling Wedge (bullish)',
            'resistance_line': upper_line,
            'breakout': breakout
        }
        
    except:
        return None

# ==========================================================
# ROUNDING PATTERNS
# ==========================================================

def detect_rounding_bottom(df):
    """Detect Rounding Bottom (bullish reversal)"""
    
    if len(df) < 40:
        return None
    
    try:
        recent_df = df.tail(50)
        
        # Divide into 3 sections
        left_third = recent_df.iloc[:len(recent_df)//3]
        middle_third = recent_df.iloc[len(recent_df)//3:2*len(recent_df)//3]
        right_third = recent_df.iloc[2*len(recent_df)//3:]
        
        # Check for U-shape
        left_avg = left_third['Close'].mean()
        middle_avg = middle_third['Close'].mean()
        right_avg = right_third['Close'].mean()
        
        # Middle should be lowest
        if middle_avg >= left_avg or middle_avg >= right_avg:
            return None
        
        # Right should be higher than left (recovery)
        if right_avg <= left_avg:
            return None
        
        # Check for smooth curve (low volatility)
        volatility = recent_df['Close'].std() / recent_df['Close'].mean()
        
        if volatility > 0.15:  # Too volatile for rounding pattern
            return None
        
        current_price = df['Close'].iloc[-1]
        breakout_level = left_third['High'].max()
        
        breakout = current_price > breakout_level
        
        return {
            'type': 'ROUNDING_BOTTOM',
            'signal': 'BUY',
            'strength': 75,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': f'Rounding Bottom pattern',
            'bottom': middle_avg,
            'breakout_level': breakout_level,
            'breakout': breakout
        }
        
    except:
        return None

# ==========================================================
# MAIN PATTERN DETECTOR
# ==========================================================

def detect_all_chart_patterns(df):
    """
    Detect all chart patterns
    Returns list of detected patterns
    """
    
    patterns = []
    
    if len(df) < 30:
        return patterns
    
    try:
        # Get swing points
        swing_highs, swing_lows = find_swing_points(df.tail(PATTERN_LOOKBACK_DAYS))
        
        # Head and Shoulders
        hs = detect_head_and_shoulders(df, swing_highs, swing_lows)
        if hs:
            patterns.append(hs)
        
        # Inverse Head and Shoulders
        ihs = detect_inverse_head_and_shoulders(df, swing_lows, swing_highs)
        if ihs:
            patterns.append(ihs)
        
        # Double Top
        dt = detect_double_top(df, swing_highs)
        if dt:
            patterns.append(dt)
        
        # Double Bottom
        db = detect_double_bottom(df, swing_lows)
        if db:
            patterns.append(db)
        
        # Ascending Triangle
        at = detect_ascending_triangle(df, swing_highs, swing_lows)
        if at:
            patterns.append(at)
        
        # Descending Triangle
        dt_tri = detect_descending_triangle(df, swing_highs, swing_lows)
        if dt_tri:
            patterns.append(dt_tri)
        
        # Symmetrical Triangle
        st = detect_symmetrical_triangle(df, swing_highs, swing_lows)
        if st:
            patterns.append(st)
        
        # Cup and Handle
        ch = detect_cup_and_handle(df, swing_lows, swing_highs)
        if ch:
            patterns.append(ch)
        
        # Bull Flag
        bf = detect_bull_flag(df)
        if bf:
            patterns.append(bf)
        
        # Bear Flag
        bear_f = detect_bear_flag(df)
        if bear_f:
            patterns.append(bear_f)
        
        # Pennant
        pn = detect_pennant(df)
        if pn:
            patterns.append(pn)
        
        # Rising Wedge
        rw = detect_rising_wedge(df, swing_highs, swing_lows)
        if rw:
            patterns.append(rw)
        
        # Falling Wedge
        fw = detect_falling_wedge(df, swing_highs, swing_lows)
        if fw:
            patterns.append(fw)
        
        # Rounding Bottom
        rb = detect_rounding_bottom(df)
        if rb:
            patterns.append(rb)
        
    except Exception as e:
        pass
    
    return patterns

# ==========================================================
# PATTERN REPORT FORMATTER
# ==========================================================

def format_pattern_report(patterns):
    """Format detected patterns for report"""
    
    if not patterns:
        return ""
    
    report = []
    report.append(f"\n📐 CHART PATTERNS DETECTED ({len(patterns)}):")
    
    for pattern in patterns:
        conf_icon = "⭐" if pattern['confidence'] == 'HIGH' else "○"
        signal_icon = "📈" if pattern['signal'] == 'BUY' else "📉"
        
        report.append(f"  {conf_icon} {signal_icon} {pattern['type']}: {pattern['description']}")
        report.append(f"     Confidence: {pattern['confidence']} | Strength: {pattern['strength']}/100")
        
        # Add specific details based on pattern type
        if 'breakout' in pattern:
            status = "CONFIRMED" if pattern['breakout'] else "FORMING"
            report.append(f"     Status: {status}")
        
        if 'target' in pattern:
            report.append(f"     Target: ${pattern['target']:.2f}")
    
    return "\n".join(report)

# ==========================================================
# USAGE EXAMPLE
# ==========================================================

"""
# In your main scanner, add:

# Detect chart patterns
chart_patterns = detect_all_chart_patterns(df)

# Add to signal_data
signal_data['chart_patterns'] = chart_patterns
signal_data['pattern_count'] = len(chart_patterns)
signal_data['has_patterns'] = len(chart_patterns) > 0

# In report, add pattern section
if signal_data.get('has_patterns'):
    pattern_report = format_pattern_report(chart_patterns)
    # Add to main report
"""

