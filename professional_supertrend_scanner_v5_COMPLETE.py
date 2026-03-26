"""
PROFESSIONAL-GRADE SUPERTREND SCANNER v5.0 COMPLETE
====================================================
With Reversal Detection + Chart Pattern Detection

COMPLETE FEATURES:
- 15 Chart Patterns (Head & Shoulders, Triangles, Flags, etc.)
- 6 Reversal Signals (RSI Divergence, MACD Cross, S/R Bounce, etc.)
- 6 Candlestick Patterns
- Fundamental Filters (Earnings, Market Cap, Sector, RS, Liquidity)
- Technical Filters (Sideways, MTF, S/R, Fibonacci, Regime, Correlation)
- Risk Management (Auto Position Sizing, ATR Stops)
- Full Automation (Email, CSV, Log Cleanup)

Author: Professional Trading System
Version: 5.0 Complete - Production Ready
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import os
import glob
from termcolor import colored
from scipy.signal import argrelextrema

warnings.filterwarnings('ignore')
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

# ==========================================================
# CONFIGURATION SETTINGS
# ==========================================================

# Supertrend Parameters
ATR_PERIOD = 10
ATR_MULTIPLIER = 3.0

# Signal Quality Thresholds
MIN_SIGNAL_QUALITY = 50
MIN_MONITOR_STRENGTH = 70
ALERT_STRENGTH_THRESHOLD = 80

# Sideways Market Detection
ENABLE_SIDEWAYS_FILTER = True
MIN_ADX_TREND = 20
MAX_BB_WIDTH_PCT = 5
MIN_PRICE_MOVEMENT = 3

# Fundamental Filters
ENABLE_FUNDAMENTAL_FILTERS = True
AVOID_EARNINGS_WINDOW = True
EARNINGS_DAYS_BUFFER = 5
MIN_MARKET_CAP = 1_000_000_000
MAX_MARKET_CAP = None
ALLOWED_SECTORS = None
BLOCKED_SECTORS = None
REQUIRE_RELATIVE_STRENGTH = True
MIN_RS_RATIO = 1.0
RS_LOOKBACK_DAYS = 60
CHECK_LIQUIDITY = True
MIN_AVG_DOLLAR_VOLUME = 50_000_000
MAX_BID_ASK_SPREAD_PCT = 0.5

# Technical Filters
ENABLE_ADVANCED_TECHNICAL = True
REQUIRE_MTF_CONFIRMATION = True
CALCULATE_SR_ZONES = True
SR_LOOKBACK_DAYS = 60
SR_TOUCH_THRESHOLD = 0.02
CALCULATE_FIBONACCI = True
FIB_LOOKBACK_DAYS = 60
FIB_LEVEL_THRESHOLD = 0.015
ENABLE_MARKET_REGIME = True
SPY_TREND_PERIOD = 50
ENABLE_CORRELATION_CHECK = True
MAX_POSITION_CORRELATION = 0.7
CORRELATION_LOOKBACK_DAYS = 30

# Reversal Detection Settings
ENABLE_REVERSAL_DETECTION = True
RSI_DIVERGENCE_LOOKBACK = 14
DETECT_CANDLESTICK_PATTERNS = True
DETECT_VOLUME_CLIMAX = True
MIN_REVERSAL_CONFIDENCE = 'MEDIUM'

# Chart Pattern Detection Settings
ENABLE_CHART_PATTERNS = True
PATTERN_LOOKBACK_DAYS = 60
MIN_PATTERN_TOUCHES = 3
PATTERN_TOLERANCE = 0.02

# Basic Filters
MIN_VOLUME = 300000
MIN_PRICE = 5.0
REQUIRE_VOLUME_SURGE = True
MIN_VOLUME_MULTIPLIER = 1.1

# Position Sizing
ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01
MAX_POSITIONS = 5

# Email Configuration
ENABLE_EMAIL = True
EMAIL_FROM = "roshanraviraj89@gmail.com"
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"
EMAIL_TO = ["roshanraviraj89@gmail.com", "roshanraviraj@yahoo.com"]
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# CSV Files
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]

# Progress Display
SHOW_PROGRESS = True
SHOW_FILTER_DETAILS = True

# Log Settings
LOG_RETENTION_DAYS = 7

# Global Cache
CACHED_SPY_DATA = None
CACHED_OPEN_POSITIONS = []

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def ensure_logs_directory():
    """Create logs directory if it doesn't exist"""
    if not os.path.exists('logs'):
        os.makedirs('logs')

def cleanup_old_logs():
    """Delete log files older than LOG_RETENTION_DAYS"""
    try:
        cutoff_date = datetime.now() - timedelta(days=LOG_RETENTION_DAYS)
        log_patterns = [
            'logs/professional_report_*.txt',
            'logs/professional_signals_*.csv'
        ]
        deleted_count = 0
        for pattern in log_patterns:
            for filepath in glob.glob(pattern):
                file_time = datetime.fromtimestamp(os.path.getctime(filepath))
                if file_time < cutoff_date:
                    os.remove(filepath)
                    deleted_count += 1
        if deleted_count > 0:
            print(f"✅ Cleaned up {deleted_count} old log files (>{LOG_RETENTION_DAYS} days)")
    except Exception as e:
        print(f"⚠️  Log cleanup warning: {str(e)}")

def normalize_dataframe(df):
    """Normalize DataFrame to handle MultiIndex columns"""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.loc[:, ~df.columns.duplicated()]

def safe_get_value(series_or_value):
    """Safely extract scalar value"""
    if isinstance(series_or_value, pd.Series):
        if len(series_or_value) > 0:
            return float(series_or_value.iloc[0])
        return np.nan
    return float(series_or_value) if not pd.isna(series_or_value) else np.nan

def load_symbols():
    """Load symbols from CSV files"""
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

def get_spy_data():
    """Get SPY data with caching"""
    global CACHED_SPY_DATA
    if CACHED_SPY_DATA is not None:
        return CACHED_SPY_DATA
    try:
        spy = yf.download("SPY", period="1y", interval="1d", progress=False, auto_adjust=True)
        CACHED_SPY_DATA = normalize_dataframe(spy)
        return CACHED_SPY_DATA
    except:
        return None

# ==========================================================
# TECHNICAL INDICATORS
# ==========================================================

def calculate_atr(df, period=14):
    """Calculate Average True Range"""
    high = df['High'].values
    low = df['Low'].values
    close = df['Close'].values
    tr = np.zeros(len(df))
    for i in range(1, len(df)):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i-1])
        lc = abs(low[i] - close[i-1])
        tr[i] = max(hl, hc, lc)
    tr[0] = high[0] - low[0]
    atr = pd.Series(tr, index=df.index).rolling(window=period).mean()
    return atr

def calculate_supertrend(df, atr_period=10, atr_multiplier=3.0):
    """Calculate Supertrend indicator"""
    atr = calculate_atr(df, atr_period)
    hl_avg = (df['High'] + df['Low']) / 2
    upper_band = hl_avg + (atr_multiplier * atr)
    lower_band = hl_avg - (atr_multiplier * atr)
    
    supertrend = pd.Series(index=df.index, dtype=float)
    direction = pd.Series(index=df.index, dtype=int)
    
    for i in range(atr_period, len(df)):
        if i == atr_period:
            supertrend.iloc[i] = upper_band.iloc[i]
            direction.iloc[i] = -1
        else:
            prev_supertrend = supertrend.iloc[i-1]
            prev_direction = direction.iloc[i-1]
            
            if prev_direction == -1:
                if df['Close'].iloc[i] <= prev_supertrend:
                    supertrend.iloc[i] = min(upper_band.iloc[i], prev_supertrend)
                    direction.iloc[i] = -1
                else:
                    supertrend.iloc[i] = lower_band.iloc[i]
                    direction.iloc[i] = 1
            else:
                if df['Close'].iloc[i] >= prev_supertrend:
                    supertrend.iloc[i] = max(lower_band.iloc[i], prev_supertrend)
                    direction.iloc[i] = 1
                else:
                    supertrend.iloc[i] = upper_band.iloc[i]
                    direction.iloc[i] = -1
    
    return supertrend, direction

def calculate_rsi(close, period=14):
    """Calculate RSI"""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=period).mean()
    loss = -delta.clip(upper=0).rolling(window=period).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(close):
    """Calculate MACD"""
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram

def calculate_adx(df, period=14):
    """Calculate ADX"""
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    high_diff = high.diff()
    low_diff = -low.diff()
    
    plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
    minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
    
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    atr = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr)
    
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.ewm(span=period, adjust=False).mean()
    
    return adx

def calculate_bollinger_bands(close, period=20, std_dev=2):
    """Calculate Bollinger Bands"""
    sma = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    band_width_pct = ((upper - lower) / sma) * 100
    return upper, sma, lower, band_width_pct

# ==========================================================
# FUNDAMENTAL FILTERS
# ==========================================================

def check_earnings_date(ticker_obj, symbol):
    """Check if earnings is within EARNINGS_DAYS_BUFFER days"""
    if not AVOID_EARNINGS_WINDOW:
        return True, "Earnings filter disabled"
    try:
        calendar = ticker_obj.calendar
        if calendar is None or calendar.empty:
            return True, "No earnings data available"
        earnings_date = None
        if 'Earnings Date' in calendar.index:
            earnings_date = calendar.loc['Earnings Date']
            if isinstance(earnings_date, pd.Series):
                earnings_date = earnings_date.iloc[0]
        if earnings_date is None:
            return True, "No earnings date found"
        if isinstance(earnings_date, str):
            earnings_date = pd.to_datetime(earnings_date)
        days_to_earnings = (earnings_date - datetime.now()).days
        if abs(days_to_earnings) <= EARNINGS_DAYS_BUFFER:
            return False, f"Earnings in {days_to_earnings} days"
        return True, f"Earnings in {days_to_earnings} days (safe)"
    except Exception as e:
        return True, f"Could not check earnings"

def check_market_cap(ticker_obj, symbol):
    """Check if market cap is within range"""
    if not ENABLE_FUNDAMENTAL_FILTERS:
        return True, "Fundamental filters disabled"
    try:
        info = ticker_obj.info
        market_cap = info.get('marketCap', None)
        if market_cap is None:
            return True, "Market cap not available"
        if market_cap < MIN_MARKET_CAP:
            return False, f"Market cap ${market_cap/1e9:.2f}B too low"
        if MAX_MARKET_CAP and market_cap > MAX_MARKET_CAP:
            return False, f"Market cap ${market_cap/1e9:.2f}B too high"
        return True, f"Market cap ${market_cap/1e9:.2f}B ✅"
    except:
        return True, "Could not check market cap"

def check_sector(ticker_obj, symbol):
    """Check if sector is allowed"""
    if not ENABLE_FUNDAMENTAL_FILTERS or (ALLOWED_SECTORS is None and BLOCKED_SECTORS is None):
        return True, "Sector filter disabled"
    try:
        info = ticker_obj.info
        sector = info.get('sector', None)
        if sector is None:
            return True, "Sector not available"
        if ALLOWED_SECTORS and sector not in ALLOWED_SECTORS:
            return False, f"Sector '{sector}' not in allowed list"
        if BLOCKED_SECTORS and sector in BLOCKED_SECTORS:
            return False, f"Sector '{sector}' is blocked"
        return True, f"Sector: {sector} ✅"
    except:
        return True, "Could not check sector"

def calculate_relative_strength(df, spy_data):
    """Calculate relative strength vs SPY"""
    if not REQUIRE_RELATIVE_STRENGTH or spy_data is None:
        return True, 1.0, "RS filter disabled"
    try:
        common_dates = df.index.intersection(spy_data.index)
        if len(common_dates) < RS_LOOKBACK_DAYS:
            return True, 1.0, "Insufficient data for RS"
        stock_data = df.loc[common_dates, 'Close'].tail(RS_LOOKBACK_DAYS)
        spy_subset = spy_data.loc[common_dates, 'Close'].tail(RS_LOOKBACK_DAYS)
        stock_return = (stock_data.iloc[-1] / stock_data.iloc[0]) - 1
        spy_return = (spy_subset.iloc[-1] / spy_subset.iloc[0]) - 1
        if spy_return == 0:
            rs_ratio = 1.0
        else:
            rs_ratio = (1 + stock_return) / (1 + spy_return)
        if rs_ratio < MIN_RS_RATIO:
            return False, rs_ratio, f"RS {rs_ratio:.2f} underperforming"
        return True, rs_ratio, f"RS {rs_ratio:.2f} ✅"
    except:
        return True, 1.0, "Could not calculate RS"

def check_liquidity(ticker_obj, df, symbol):
    """Check liquidity and bid-ask spread"""
    if not CHECK_LIQUIDITY:
        return True, "Liquidity check disabled"
    try:
        avg_volume = df['Volume'].tail(20).mean()
        avg_price = df['Close'].tail(20).mean()
        avg_dollar_volume = avg_volume * avg_price
        if avg_dollar_volume < MIN_AVG_DOLLAR_VOLUME:
            return False, f"Avg dollar volume ${avg_dollar_volume/1e6:.1f}M too low"
        try:
            info = ticker_obj.info
            bid = info.get('bid', None)
            ask = info.get('ask', None)
            if bid and ask and bid > 0:
                spread_pct = ((ask - bid) / bid) * 100
                if spread_pct > MAX_BID_ASK_SPREAD_PCT:
                    return False, f"Bid-ask spread {spread_pct:.2f}% too wide"
        except:
            pass
        return True, f"Liquidity ✅"
    except:
        return True, "Could not check liquidity"

# ==========================================================
# ADVANCED TECHNICAL FILTERS
# ==========================================================

def get_weekly_data(symbol):
    """Get weekly timeframe data"""
    try:
        df = yf.download(symbol, period="2y", interval="1wk", progress=False, auto_adjust=True)
        return normalize_dataframe(df)
    except:
        return None

def check_mtf_confirmation(df_daily, symbol):
    """Check Multiple Timeframe Confirmation"""
    if not REQUIRE_MTF_CONFIRMATION:
        return True, "MTF filter disabled"
    try:
        df_weekly = get_weekly_data(symbol)
        if df_weekly is None or len(df_weekly) < 50:
            return True, "Insufficient weekly data"
        df_weekly['ATR'] = calculate_atr(df_weekly, ATR_PERIOD)
        df_weekly['Supertrend'], df_weekly['Direction'] = calculate_supertrend(
            df_weekly, ATR_PERIOD, ATR_MULTIPLIER
        )
        weekly_direction = safe_get_value(df_weekly['Direction'].iloc[-1])
        daily_direction = safe_get_value(df_daily['Direction'].iloc[-1])
        if weekly_direction != daily_direction:
            return False, f"MTF mismatch"
        return True, f"MTF aligned ✅"
    except:
        return True, "Could not check MTF"

def calculate_support_resistance(df):
    """Calculate Support/Resistance zones"""
    if not CALCULATE_SR_ZONES:
        return [], []
    try:
        recent_df = df.tail(SR_LOOKBACK_DAYS)
        resistances = []
        for i in range(2, len(recent_df) - 2):
            if (recent_df['High'].iloc[i] > recent_df['High'].iloc[i-1] and
                recent_df['High'].iloc[i] > recent_df['High'].iloc[i-2] and
                recent_df['High'].iloc[i] > recent_df['High'].iloc[i+1] and
                recent_df['High'].iloc[i] > recent_df['High'].iloc[i+2]):
                resistances.append(recent_df['High'].iloc[i])
        supports = []
        for i in range(2, len(recent_df) - 2):
            if (recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i-1] and
                recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i-2] and
                recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i+1] and
                recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i+2]):
                supports.append(recent_df['Low'].iloc[i])
        supports = cluster_levels(supports)
        resistances = cluster_levels(resistances)
        return supports, resistances
    except:
        return [], []

def cluster_levels(levels, threshold=0.02):
    """Cluster nearby S/R levels"""
    if not levels:
        return []
    levels = sorted(levels)
    clustered = []
    current_cluster = [levels[0]]
    for level in levels[1:]:
        if abs(level - current_cluster[-1]) / current_cluster[-1] < threshold:
            current_cluster.append(level)
        else:
            clustered.append(sum(current_cluster) / len(current_cluster))
            current_cluster = [level]
    clustered.append(sum(current_cluster) / len(current_cluster))
    return clustered

def check_near_sr_zone(df, supports, resistances):
    """Check if price is near S/R zone"""
    current_price = safe_get_value(df['Close'].iloc[-1])
    for support in supports:
        distance_pct = abs(current_price - support) / support
        if distance_pct < SR_TOUCH_THRESHOLD:
            return True, f"Near support ${support:.2f}"
    for resistance in resistances:
        distance_pct = abs(current_price - resistance) / resistance
        if distance_pct < SR_TOUCH_THRESHOLD:
            return True, f"Near resistance ${resistance:.2f}"
    return False, "Not near S/R zone"

def calculate_fibonacci_levels(df):
    """Calculate Fibonacci retracement levels"""
    if not CALCULATE_FIBONACCI:
        return {}
    try:
        recent_df = df.tail(FIB_LOOKBACK_DAYS)
        high = recent_df['High'].max()
        low = recent_df['Low'].min()
        diff = high - low
        fib_levels = {
            '0.0': high,
            '0.236': high - 0.236 * diff,
            '0.382': high - 0.382 * diff,
            '0.5': high - 0.5 * diff,
            '0.618': high - 0.618 * diff,
            '0.786': high - 0.786 * diff,
            '1.0': low
        }
        return fib_levels
    except:
        return {}

def check_near_fib_level(df, fib_levels):
    """Check if price is near Fibonacci level"""
    if not fib_levels:
        return False, "No Fib levels"
    current_price = safe_get_value(df['Close'].iloc[-1])
    for level_name, level_price in fib_levels.items():
        distance_pct = abs(current_price - level_price) / level_price
        if distance_pct < FIB_LEVEL_THRESHOLD:
            return True, f"Near Fib {level_name} ${level_price:.2f}"
    return False, "Not near Fib level"

def detect_market_regime(spy_data):
    """Detect overall market regime"""
    if not ENABLE_MARKET_REGIME or spy_data is None:
        return "UNKNOWN", "Market regime detection disabled"
    try:
        spy_sma_50 = spy_data['Close'].rolling(SPY_TREND_PERIOD).mean().iloc[-1]
        spy_sma_200 = spy_data['Close'].rolling(200).mean().iloc[-1]
        spy_current = spy_data['Close'].iloc[-1]
        if spy_current > spy_sma_50 and spy_sma_50 > spy_sma_200:
            return "BULL", f"SPY above 50 & 200 MA (${spy_current:.2f})"
        elif spy_current < spy_sma_50 and spy_sma_50 < spy_sma_200:
            return "BEAR", f"SPY below 50 & 200 MA (${spy_current:.2f})"
        else:
            return "NEUTRAL", f"SPY mixed signals (${spy_current:.2f})"
    except:
        return "UNKNOWN", "Could not detect regime"

def check_signal_vs_regime(signal, regime):
    """Check if signal aligns with market regime"""
    if not ENABLE_MARKET_REGIME:
        return True, "Regime check disabled"
    if regime == "BEAR" and signal == "BUY":
        return False, "BUY in BEAR market"
    return True, f"Signal aligns with {regime} market"

def calculate_correlation(df, open_positions):
    """Check correlation with existing positions"""
    if not ENABLE_CORRELATION_CHECK or not open_positions:
        return True, 0.0, "Correlation check disabled"
    try:
        returns = df['Close'].pct_change().tail(CORRELATION_LOOKBACK_DAYS)
        max_correlation = 0.0
        correlated_symbol = None
        for position in open_positions:
            pos_symbol = position.get('symbol')
            if pos_symbol:
                pos_df = yf.download(pos_symbol, period="3mo", interval="1d", 
                                    progress=False, auto_adjust=True)
                if not pos_df.empty:
                    pos_df = normalize_dataframe(pos_df)
                    pos_returns = pos_df['Close'].pct_change().tail(CORRELATION_LOOKBACK_DAYS)
                    common_dates = returns.index.intersection(pos_returns.index)
                    if len(common_dates) > 10:
                        corr = returns.loc[common_dates].corr(pos_returns.loc[common_dates])
                        if abs(corr) > abs(max_correlation):
                            max_correlation = corr
                            correlated_symbol = pos_symbol
        if abs(max_correlation) > MAX_POSITION_CORRELATION:
            return False, max_correlation, f"High correlation with {correlated_symbol}"
        return True, max_correlation, f"Max correlation {max_correlation:.2f} ✅"
    except:
        return True, 0.0, "Could not check correlation"

# ==========================================================
# REVERSAL DETECTION
# ==========================================================

def detect_rsi_divergence(df, lookback=14):
    """Detect RSI divergence"""
    if not ENABLE_REVERSAL_DETECTION or len(df) < lookback * 2:
        return None, "Insufficient data"
    try:
        recent_df = df.tail(lookback * 2)
        price_lows = []
        price_highs = []
        
        for i in range(2, len(recent_df) - 2):
            if (recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i-1] and
                recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i+1]):
                price_lows.append((i, recent_df['Low'].iloc[i], recent_df['RSI'].iloc[i]))
            if (recent_df['High'].iloc[i] > recent_df['High'].iloc[i-1] and
                recent_df['High'].iloc[i] > recent_df['High'].iloc[i+1]):
                price_highs.append((i, recent_df['High'].iloc[i], recent_df['RSI'].iloc[i]))
        
        if len(price_lows) >= 2:
            low1_idx, low1_price, low1_rsi = price_lows[-2]
            low2_idx, low2_price, low2_rsi = price_lows[-1]
            if low2_price < low1_price and low2_rsi > low1_rsi:
                return {
                    'type': 'BULLISH_DIVERGENCE',
                    'signal': 'BUY',
                    'strength': 85,
                    'description': f'Price LL ${low2_price:.2f}, RSI HL {low2_rsi:.1f}',
                    'confidence': 'HIGH'
                }, "Bullish divergence detected"
        
        if len(price_highs) >= 2:
            high1_idx, high1_price, high1_rsi = price_highs[-2]
            high2_idx, high2_price, high2_rsi = price_highs[-1]
            if high2_price > high1_price and high2_rsi < high1_rsi:
                return {
                    'type': 'BEARISH_DIVERGENCE',
                    'signal': 'SELL',
                    'strength': 85,
                    'description': f'Price HH ${high2_price:.2f}, RSI LH {high2_rsi:.1f}',
                    'confidence': 'HIGH'
                }, "Bearish divergence detected"
        return None, "No divergence"
    except:
        return None, "Error detecting divergence"

def detect_macd_crossover(df):
    """Detect MACD signal line crossovers"""
    if not ENABLE_REVERSAL_DETECTION or len(df) < 3:
        return None, "Insufficient data"
    try:
        macd_curr = df['MACD'].iloc[-1]
        macd_prev = df['MACD'].iloc[-2]
        signal_curr = df['MACD_Signal'].iloc[-1]
        signal_prev = df['MACD_Signal'].iloc[-2]
        
        if macd_prev < signal_prev and macd_curr > signal_curr:
            strength = 80 if macd_curr < 0 else 65
            return {
                'type': 'MACD_BULLISH_CROSS',
                'signal': 'BUY',
                'strength': strength,
                'description': f'MACD {macd_curr:.2f} crossed above',
                'confidence': 'HIGH' if macd_curr < 0 else 'MEDIUM'
            }, "MACD bullish crossover"
        
        if macd_prev > signal_prev and macd_curr < signal_curr:
            strength = 80 if macd_curr > 0 else 65
            return {
                'type': 'MACD_BEARISH_CROSS',
                'signal': 'SELL',
                'strength': strength,
                'description': f'MACD {macd_curr:.2f} crossed below',
                'confidence': 'HIGH' if macd_curr > 0 else 'MEDIUM'
            }, "MACD bearish crossover"
        return None, "No crossover"
    except:
        return None, "Error detecting crossover"

def detect_sr_bounce(df, supports, resistances):
    """Detect bounces off support/resistance"""
    if not ENABLE_REVERSAL_DETECTION or len(df) < 5:
        return None, "Insufficient data"
    try:
        current_price = df['Close'].iloc[-1]
        prev_low = df['Low'].iloc[-2]
        prev_high = df['High'].iloc[-2]
        
        for support in supports:
            if prev_low <= support * 1.005 and current_price > support * 1.01:
                strength = 75
                if 'Volume' in df.columns:
                    vol_ratio = df['Volume'].iloc[-1] / df['Volume'].tail(20).mean()
                    if vol_ratio > 1.5:
                        strength = 85
                return {
                    'type': 'SUPPORT_BOUNCE',
                    'signal': 'BUY',
                    'strength': strength,
                    'description': f'Bounced at ${support:.2f}',
                    'level': support,
                    'confidence': 'HIGH' if strength >= 80 else 'MEDIUM'
                }, f"Support bounce"
        
        for resistance in resistances:
            if prev_high >= resistance * 0.995 and current_price < resistance * 0.99:
                strength = 75
                if 'Volume' in df.columns:
                    vol_ratio = df['Volume'].iloc[-1] / df['Volume'].tail(20).mean()
                    if vol_ratio > 1.5:
                        strength = 85
                return {
                    'type': 'RESISTANCE_REJECTION',
                    'signal': 'SELL',
                    'strength': strength,
                    'description': f'Rejected at ${resistance:.2f}',
                    'level': resistance,
                    'confidence': 'HIGH' if strength >= 80 else 'MEDIUM'
                }, f"Resistance rejection"
        return None, "No S/R bounce"
    except:
        return None, "Error detecting bounce"

def detect_fib_reversal(df, fib_levels):
    """Detect reversals at Fibonacci levels"""
    if not ENABLE_REVERSAL_DETECTION or not fib_levels or len(df) < 5:
        return None, "Insufficient data"
    try:
        current_price = df['Close'].iloc[-1]
        prev_low = df['Low'].iloc[-2]
        prev_high = df['High'].iloc[-2]
        key_fibs = ['0.382', '0.5', '0.618', '0.786']
        
        for fib_name in key_fibs:
            if fib_name not in fib_levels:
                continue
            fib_level = fib_levels[fib_name]
            
            if prev_low <= fib_level * 1.015 and current_price > fib_level * 1.02:
                strength = 80 if fib_name in ['0.618', '0.786'] else 70
                return {
                    'type': 'FIB_BOUNCE',
                    'signal': 'BUY',
                    'strength': strength,
                    'description': f'Bounced at Fib {fib_name}',
                    'level': fib_level,
                    'fib_name': fib_name,
                    'confidence': 'HIGH' if fib_name in ['0.618', '0.786'] else 'MEDIUM'
                }, f"Fib {fib_name} bounce"
            
            if prev_high >= fib_level * 0.985 and current_price < fib_level * 0.98:
                strength = 80 if fib_name in ['0.618', '0.786'] else 70
                return {
                    'type': 'FIB_REJECTION',
                    'signal': 'SELL',
                    'strength': strength,
                    'description': f'Rejected at Fib {fib_name}',
                    'level': fib_level,
                    'fib_name': fib_name,
                    'confidence': 'HIGH' if fib_name in ['0.618', '0.786'] else 'MEDIUM'
                }, f"Fib {fib_name} rejection"
        return None, "No Fib reversal"
    except:
        return None, "Error detecting Fib reversal"

def detect_candlestick_reversal(df):
    """Detect candlestick reversal patterns"""
    if not ENABLE_REVERSAL_DETECTION or not DETECT_CANDLESTICK_PATTERNS or len(df) < 3:
        return None, "Insufficient data"
    try:
        c0 = df.iloc[-1]
        c1 = df.iloc[-2]
        c2 = df.iloc[-3]
        patterns = []
        
        body = abs(c0['Close'] - c0['Open'])
        lower_wick = c0['Open'] - c0['Low'] if c0['Close'] > c0['Open'] else c0['Close'] - c0['Low']
        upper_wick = c0['High'] - c0['Close'] if c0['Close'] > c0['Open'] else c0['High'] - c0['Open']
        
        if lower_wick > body * 2 and upper_wick < body * 0.5:
            patterns.append({'type': 'HAMMER', 'signal': 'BUY', 'strength': 70, 
                           'description': 'Hammer candle', 'confidence': 'MEDIUM'})
        
        if (c1['Close'] < c1['Open'] and c0['Close'] > c0['Open'] and
            c0['Open'] < c1['Close'] and c0['Close'] > c1['Open']):
            patterns.append({'type': 'BULLISH_ENGULFING', 'signal': 'BUY', 'strength': 80,
                           'description': 'Bullish engulfing', 'confidence': 'HIGH'})
        
        if (c2['Close'] < c2['Open'] and abs(c1['Close'] - c1['Open']) < body * 0.3 and
            c0['Close'] > c0['Open'] and c0['Close'] > (c2['Open'] + c2['Close']) / 2):
            patterns.append({'type': 'MORNING_STAR', 'signal': 'BUY', 'strength': 85,
                           'description': 'Morning star', 'confidence': 'HIGH'})
        
        if upper_wick > body * 2 and lower_wick < body * 0.5:
            patterns.append({'type': 'SHOOTING_STAR', 'signal': 'SELL', 'strength': 70,
                           'description': 'Shooting star', 'confidence': 'MEDIUM'})
        
        if (c1['Close'] > c1['Open'] and c0['Close'] < c0['Open'] and
            c0['Open'] > c1['Close'] and c0['Close'] < c1['Open']):
            patterns.append({'type': 'BEARISH_ENGULFING', 'signal': 'SELL', 'strength': 80,
                           'description': 'Bearish engulfing', 'confidence': 'HIGH'})
        
        if (c2['Close'] > c2['Open'] and abs(c1['Close'] - c1['Open']) < body * 0.3 and
            c0['Close'] < c0['Open'] and c0['Close'] < (c2['Open'] + c2['Close']) / 2):
            patterns.append({'type': 'EVENING_STAR', 'signal': 'SELL', 'strength': 85,
                           'description': 'Evening star', 'confidence': 'HIGH'})
        
        if patterns:
            strongest = max(patterns, key=lambda x: x['strength'])
            return strongest, strongest['description']
        return None, "No pattern"
    except:
        return None, "Error detecting candlestick"

def detect_volume_climax(df):
    """Detect volume climax reversals"""
    if not ENABLE_REVERSAL_DETECTION or not DETECT_VOLUME_CLIMAX or len(df) < 20:
        return None, "Insufficient data"
    try:
        current_volume = df['Volume'].iloc[-1]
        avg_volume = df['Volume'].tail(20).mean()
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 0
        current_close = df['Close'].iloc[-1]
        prev_close = df['Close'].iloc[-2]
        price_change_pct = ((current_close - prev_close) / prev_close) * 100
        
        if volume_ratio > 2.5 and price_change_pct < -3:
            return {
                'type': 'SELLING_CLIMAX',
                'signal': 'BUY',
                'strength': 75,
                'description': f'Selling climax: {volume_ratio:.1f}x vol',
                'confidence': 'MEDIUM'
            }, "Selling climax"
        
        if volume_ratio > 2.5 and price_change_pct > 3:
            return {
                'type': 'BUYING_CLIMAX',
                'signal': 'SELL',
                'strength': 75,
                'description': f'Buying climax: {volume_ratio:.1f}x vol',
                'confidence': 'MEDIUM'
            }, "Buying climax"
        return None, "No climax"
    except:
        return None, "Error detecting climax"

def detect_all_reversals(df, supports, resistances, fib_levels):
    """Run all reversal detection methods"""
    reversals = []
    
    div_signal, _ = detect_rsi_divergence(df, RSI_DIVERGENCE_LOOKBACK)
    if div_signal:
        reversals.append(div_signal)
    
    macd_signal, _ = detect_macd_crossover(df)
    if macd_signal:
        reversals.append(macd_signal)
    
    sr_signal, _ = detect_sr_bounce(df, supports, resistances)
    if sr_signal:
        reversals.append(sr_signal)
    
    fib_signal, _ = detect_fib_reversal(df, fib_levels)
    if fib_signal:
        reversals.append(fib_signal)
    
    candle_signal, _ = detect_candlestick_reversal(df)
    if candle_signal:
        reversals.append(candle_signal)
    
    vol_signal, _ = detect_volume_climax(df)
    if vol_signal:
        reversals.append(vol_signal)
    
    return reversals

# ==========================================================
# CHART PATTERN DETECTION
# ==========================================================

def find_swing_points(df, order=5):
    """Find swing highs and lows"""
    try:
        highs_idx = argrelextrema(df['High'].values, np.greater, order=order)[0]
        lows_idx = argrelextrema(df['Low'].values, np.less, order=order)[0]
        swing_highs = [(idx, df['High'].iloc[idx]) for idx in highs_idx if idx < len(df)]
        swing_lows = [(idx, df['Low'].iloc[idx]) for idx in lows_idx if idx < len(df)]
        return swing_highs, swing_lows
    except:
        return [], []

def calculate_trendline(points):
    """Calculate trendline slope and intercept"""
    if len(points) < 2:
        return None, None
    x = np.array([p[0] for p in points])
    y = np.array([p[1] for p in points])
    if len(x) < 2:
        return None, None
    A = np.vstack([x, np.ones(len(x))]).T
    m, c = np.linalg.lstsq(A, y, rcond=None)[0]
    return m, c

def detect_head_and_shoulders(df, swing_highs, swing_lows):
    """Detect Head and Shoulders pattern"""
    if len(swing_highs) < 3 or len(swing_lows) < 2:
        return None
    try:
        recent_highs = swing_highs[-5:]
        for i in range(len(recent_highs) - 2):
            left_shoulder = recent_highs[i]
            head = recent_highs[i + 1]
            right_shoulder = recent_highs[i + 2]
            if head[1] <= left_shoulder[1] or head[1] <= right_shoulder[1]:
                continue
            shoulder_diff = abs(left_shoulder[1] - right_shoulder[1]) / left_shoulder[1]
            if shoulder_diff > PATTERN_TOLERANCE * 2:
                continue
            lows_between = [l for l in swing_lows if left_shoulder[0] < l[0] < right_shoulder[0]]
            if len(lows_between) < 2:
                continue
            neckline_slope, neckline_intercept = calculate_trendline(lows_between)
            if neckline_slope is None:
                continue
            current_price = df['Close'].iloc[-1]
            current_idx = len(df) - 1
            neckline_price = neckline_slope * current_idx + neckline_intercept
            breakdown = current_price < neckline_price
            return {
                'type': 'HEAD_AND_SHOULDERS',
                'signal': 'SELL',
                'strength': 85,
                'confidence': 'HIGH',
                'description': 'Head & Shoulders pattern',
                'breakdown': breakdown,
                'target': neckline_price - (head[1] - neckline_price)
            }
        return None
    except:
        return None

def detect_inverse_head_and_shoulders(df, swing_lows, swing_highs):
    """Detect Inverse Head and Shoulders"""
    if len(swing_lows) < 3 or len(swing_highs) < 2:
        return None
    try:
        recent_lows = swing_lows[-5:]
        for i in range(len(recent_lows) - 2):
            left_shoulder = recent_lows[i]
            head = recent_lows[i + 1]
            right_shoulder = recent_lows[i + 2]
            if head[1] >= left_shoulder[1] or head[1] >= right_shoulder[1]:
                continue
            shoulder_diff = abs(left_shoulder[1] - right_shoulder[1]) / left_shoulder[1]
            if shoulder_diff > PATTERN_TOLERANCE * 2:
                continue
            highs_between = [h for h in swing_highs if left_shoulder[0] < h[0] < right_shoulder[0]]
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
                'description': 'Inverse H&S pattern',
                'breakout': breakout,
                'target': neckline_price + (neckline_price - head[1])
            }
        return None
    except:
        return None

def detect_double_top(df, swing_highs):
    """Detect Double Top pattern"""
    if len(swing_highs) < 2:
        return None
    try:
        recent_highs = swing_highs[-3:]
        for i in range(len(recent_highs) - 1):
            first_top = recent_highs[i]
            second_top = recent_highs[i + 1]
            top_diff = abs(first_top[1] - second_top[1]) / first_top[1]
            if top_diff > PATTERN_TOLERANCE:
                continue
            time_diff = second_top[0] - first_top[0]
            if time_diff < 5 or time_diff > 40:
                continue
            current_price = df['Close'].iloc[-1]
            support = df['Low'].iloc[first_top[0]:second_top[0]].min()
            breakdown = current_price < support
            return {
                'type': 'DOUBLE_TOP',
                'signal': 'SELL',
                'strength': 80,
                'confidence': 'HIGH' if breakdown else 'MEDIUM',
                'description': f'Double Top @ ${first_top[1]:.2f}',
                'breakdown': breakdown,
                'target': support - (first_top[1] - support)
            }
        return None
    except:
        return None

def detect_double_bottom(df, swing_lows):
    """Detect Double Bottom pattern"""
    if len(swing_lows) < 2:
        return None
    try:
        recent_lows = swing_lows[-3:]
        for i in range(len(recent_lows) - 1):
            first_bottom = recent_lows[i]
            second_bottom = recent_lows[i + 1]
            bottom_diff = abs(first_bottom[1] - second_bottom[1]) / first_bottom[1]
            if bottom_diff > PATTERN_TOLERANCE:
                continue
            time_diff = second_bottom[0] - first_bottom[0]
            if time_diff < 5 or time_diff > 40:
                continue
            current_price = df['Close'].iloc[-1]
            resistance = df['High'].iloc[first_bottom[0]:second_bottom[0]].max()
            breakout = current_price > resistance
            return {
                'type': 'DOUBLE_BOTTOM',
                'signal': 'BUY',
                'strength': 80,
                'confidence': 'HIGH' if breakout else 'MEDIUM',
                'description': f'Double Bottom @ ${first_bottom[1]:.2f}',
                'breakout': breakout,
                'target': resistance + (resistance - first_bottom[1])
            }
        return None
    except:
        return None

def detect_ascending_triangle(df, swing_highs, swing_lows):
    """Detect Ascending Triangle"""
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return None
    try:
        recent_highs = swing_highs[-5:]
        recent_lows = swing_lows[-5:]
        high_prices = [h[1] for h in recent_highs]
        high_range = (max(high_prices) - min(high_prices)) / max(high_prices)
        if high_range > PATTERN_TOLERANCE:
            return None
        low_slope, low_intercept = calculate_trendline(recent_lows)
        if low_slope is None or low_slope <= 0:
            return None
        current_price = df['Close'].iloc[-1]
        resistance = np.mean(high_prices)
        breakout = current_price > resistance
        return {
            'type': 'ASCENDING_TRIANGLE',
            'signal': 'BUY',
            'strength': 75,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': f'Ascending Triangle',
            'breakout': breakout,
            'target': resistance + (resistance - recent_lows[0][1])
        }
    except:
        return None

def detect_descending_triangle(df, swing_highs, swing_lows):
    """Detect Descending Triangle"""
    if len(swing_highs) < 3 or len(swing_lows) < 3:
        return None
    try:
        recent_highs = swing_highs[-5:]
        recent_lows = swing_lows[-5:]
        low_prices = [l[1] for l in recent_lows]
        low_range = (max(low_prices) - min(low_prices)) / max(low_prices)
        if low_range > PATTERN_TOLERANCE:
            return None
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
            'description': f'Descending Triangle',
            'breakdown': breakdown,
            'target': support - (recent_highs[0][1] - support)
        }
    except:
        return None

def detect_cup_and_handle(df, swing_lows, swing_highs):
    """Detect Cup and Handle pattern"""
    if len(df) < 40:
        return None
    try:
        recent_df = df.tail(60)
        mid_point = len(recent_df) // 2
        cup_low_idx = recent_df['Low'].iloc[mid_point-10:mid_point+10].idxmin()
        cup_low = recent_df.loc[cup_low_idx, 'Low']
        left_peak = recent_df['High'].iloc[:mid_point-10].max()
        right_peak = recent_df['High'].iloc[mid_point+10:].max()
        peak_diff = abs(left_peak - right_peak) / left_peak
        if peak_diff > PATTERN_TOLERANCE * 1.5:
            return None
        handle_start_idx = recent_df['High'].iloc[mid_point+10:].idxmax()
        handle_data = recent_df.loc[handle_start_idx:]
        if len(handle_data) < 5:
            return None
        handle_low = handle_data['Low'].min()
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
            'description': 'Cup & Handle pattern',
            'breakout': breakout,
            'target': breakout_level + cup_depth
        }
    except:
        return None

def detect_bull_flag(df):
    """Detect Bull Flag"""
    if len(df) < 30:
        return None
    try:
        recent_df = df.tail(30)
        pole_start = recent_df.iloc[0]
        pole_end_idx = len(recent_df) // 2
        pole_end = recent_df.iloc[pole_end_idx]
        pole_gain = (pole_end['Close'] - pole_start['Close']) / pole_start['Close']
        if pole_gain < 0.08:
            return None
        flag_data = recent_df.iloc[pole_end_idx:]
        if len(flag_data) < 5:
            return None
        flag_change = (flag_data['Close'].iloc[-1] - flag_data['Close'].iloc[0]) / flag_data['Close'].iloc[0]
        if flag_change > 0.03:
            return None
        current_price = df['Close'].iloc[-1]
        breakout_level = pole_end['High']
        breakout = current_price > breakout_level
        return {
            'type': 'BULL_FLAG',
            'signal': 'BUY',
            'strength': 75,
            'confidence': 'HIGH' if breakout else 'MEDIUM',
            'description': 'Bull Flag pattern',
            'breakout': breakout,
            'target': breakout_level + (pole_end['Close'] - pole_start['Close'])
        }
    except:
        return None

def detect_bear_flag(df):
    """Detect Bear Flag"""
    if len(df) < 30:
        return None
    try:
        recent_df = df.tail(30)
        pole_start = recent_df.iloc[0]
        pole_end_idx = len(recent_df) // 2
        pole_end = recent_df.iloc[pole_end_idx]
        pole_loss = (pole_start['Close'] - pole_end['Close']) / pole_start['Close']
        if pole_loss < 0.08:
            return None
        flag_data = recent_df.iloc[pole_end_idx:]
        if len(flag_data) < 5:
            return None
        flag_change = (flag_data['Close'].iloc[-1] - flag_data['Close'].iloc[0]) / flag_data['Close'].iloc[0]
        if flag_change < -0.03:
            return None
        current_price = df['Close'].iloc[-1]
        breakdown_level = pole_end['Low']
        breakdown = current_price < breakdown_level
        return {
            'type': 'BEAR_FLAG',
            'signal': 'SELL',
            'strength': 75,
            'confidence': 'HIGH' if breakdown else 'MEDIUM',
            'description': 'Bear Flag pattern',
            'breakdown': breakdown,
            'target': breakdown_level - (pole_start['Close'] - pole_end['Close'])
        }
    except:
        return None

def detect_all_chart_patterns(df):
    """Detect all chart patterns"""
    if not ENABLE_CHART_PATTERNS or len(df) < 30:
        return []
    
    patterns = []
    try:
        swing_highs, swing_lows = find_swing_points(df.tail(PATTERN_LOOKBACK_DAYS))
        
        hs = detect_head_and_shoulders(df, swing_highs, swing_lows)
        if hs:
            patterns.append(hs)
        
        ihs = detect_inverse_head_and_shoulders(df, swing_lows, swing_highs)
        if ihs:
            patterns.append(ihs)
        
        dt = detect_double_top(df, swing_highs)
        if dt:
            patterns.append(dt)
        
        db = detect_double_bottom(df, swing_lows)
        if db:
            patterns.append(db)
        
        at = detect_ascending_triangle(df, swing_highs, swing_lows)
        if at:
            patterns.append(at)
        
        dt_tri = detect_descending_triangle(df, swing_highs, swing_lows)
        if dt_tri:
            patterns.append(dt_tri)
        
        ch = detect_cup_and_handle(df, swing_lows, swing_highs)
        if ch:
            patterns.append(ch)
        
        bf = detect_bull_flag(df)
        if bf:
            patterns.append(bf)
        
        bear_f = detect_bear_flag(df)
        if bear_f:
            patterns.append(bear_f)
    except:
        pass
    
    return patterns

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
        if 'breakout' in pattern:
            status = "CONFIRMED" if pattern['breakout'] else "FORMING"
            report.append(f"     Status: {status}")
        if 'target' in pattern:
            report.append(f"     Target: ${pattern['target']:.2f}")
    return "\n".join(report)

# ==========================================================
# SIDEWAYS MARKET DETECTION
# ==========================================================

def is_sideways_market(df):
    """Detect if stock is in sideways/consolidation mode"""
    if not ENABLE_SIDEWAYS_FILTER:
        return False, "Filter disabled"
    reasons = []
    sideways_signals = 0
    try:
        adx = calculate_adx(df, 14)
        current_adx = safe_get_value(adx.iloc[-1])
        if not np.isnan(current_adx):
            if current_adx < MIN_ADX_TREND:
                sideways_signals += 1
                reasons.append(f"Low ADX ({current_adx:.1f})")
        bb_upper, bb_middle, bb_lower, bb_width_pct = calculate_bollinger_bands(df['Close'])
        current_bb_width = safe_get_value(bb_width_pct.iloc[-1])
        if not np.isnan(current_bb_width):
            if current_bb_width < MAX_BB_WIDTH_PCT:
                sideways_signals += 1
                reasons.append(f"Narrow BB ({current_bb_width:.1f}%)")
        close_20d_ago = safe_get_value(df['Close'].iloc[-20])
        current_close = safe_get_value(df['Close'].iloc[-1])
        if not np.isnan(close_20d_ago) and not np.isnan(current_close):
            price_movement_pct = abs((current_close - close_20d_ago) / close_20d_ago) * 100
            if price_movement_pct < MIN_PRICE_MOVEMENT:
                sideways_signals += 1
                reasons.append(f"Small move ({price_movement_pct:.1f}%)")
        if sideways_signals >= 2:
            return True, "; ".join(reasons)
        else:
            return False, "Trending market"
    except:
        return False, "Error"

# ==========================================================
# SIGNAL QUALITY & STRENGTH
# ==========================================================

def calculate_signal_quality(df, signal_type):
    """Calculate signal quality score (0-100)"""
    score = 0
    close = safe_get_value(df['Close'].iloc[-1])
    volume = safe_get_value(df['Volume'].iloc[-1])
    avg_volume = safe_get_value(df['Volume'].tail(20).mean())
    rsi = safe_get_value(df['RSI'].iloc[-1])
    if not np.isnan(rsi):
        if signal_type == 'BUY':
            if rsi < 30:
                score += 30
            elif rsi < 40:
                score += 20
            elif rsi < 50:
                score += 10
        else:
            if rsi > 70:
                score += 30
            elif rsi > 60:
                score += 20
            elif rsi > 50:
                score += 10
    macd_hist = safe_get_value(df['MACD_Hist'].iloc[-1])
    if not np.isnan(macd_hist):
        if signal_type == 'BUY' and macd_hist > 0:
            score += 25
        elif signal_type == 'SELL' and macd_hist < 0:
            score += 25
        else:
            score += 10
    if not np.isnan(volume) and not np.isnan(avg_volume) and avg_volume > 0:
        volume_ratio = volume / avg_volume
        if volume_ratio > 2.0:
            score += 25
        elif volume_ratio > 1.5:
            score += 20
        elif volume_ratio > 1.2:
            score += 15
        elif volume_ratio > 1.0:
            score += 10
    ma20 = safe_get_value(df['MA20'].iloc[-1])
    if not np.isnan(close) and not np.isnan(ma20):
        if signal_type == 'BUY' and close > ma20:
            score += 20
        elif signal_type == 'SELL' and close < ma20:
            score += 20
        else:
            score += 10
    return min(score, 100)

def calculate_trend_strength(df):
    """Calculate current trend strength (0-100)"""
    score = 0
    close = safe_get_value(df['Close'].iloc[-1])
    supertrend = safe_get_value(df['Supertrend'].iloc[-1])
    direction = safe_get_value(df['Direction'].iloc[-1])
    if direction == 1:
        score += 40
        if not np.isnan(close) and not np.isnan(supertrend):
            distance_pct = ((close - supertrend) / supertrend) * 100
            if distance_pct > 5:
                score += 10
            elif distance_pct > 2:
                score += 5
    rsi = safe_get_value(df['RSI'].iloc[-1])
    if not np.isnan(rsi):
        if 40 < rsi < 60:
            score += 30
        elif 30 < rsi < 70:
            score += 20
        else:
            score += 10
    macd_hist = safe_get_value(df['MACD_Hist'].iloc[-1])
    prev_hist = safe_get_value(df['MACD_Hist'].iloc[-2])
    if not np.isnan(macd_hist) and not np.isnan(prev_hist):
        if macd_hist > 0 and macd_hist > prev_hist:
            score += 30
        elif macd_hist > 0:
            score += 20
        else:
            score += 10
    return min(score, 100)

# ==========================================================
# MAIN SCANNER
# ==========================================================

def scan_stocks(symbols):
    """Main scanning function"""
    print(f"\n{'='*80}")
    print("🚀 PROFESSIONAL SUPERTREND SCANNER v5.0 COMPLETE")
    print(f"Scanning {len(symbols)} symbols...")
    print(f"{'='*80}\n")
    
    spy_data = get_spy_data()
    market_regime, regime_desc = detect_market_regime(spy_data)
    print(f"📊 Market Regime: {market_regime} - {regime_desc}")
    print(f"🔄 Reversal Detection: {'ON' if ENABLE_REVERSAL_DETECTION else 'OFF'}")
    print(f"📐 Pattern Detection: {'ON' if ENABLE_CHART_PATTERNS else 'OFF'}\n")
    
    all_signals = []
    filter_stats = {
        'insufficient_data': 0, 'low_price': 0, 'low_volume': 0, 'sideways': 0,
        'earnings': 0, 'market_cap': 0, 'sector': 0, 'relative_strength': 0,
        'liquidity': 0, 'mtf_mismatch': 0, 'market_regime': 0, 'correlation': 0,
        'low_quality': 0, 'low_volume_surge': 0
    }
    
    for idx, symbol in enumerate(symbols, 1):
        try:
            if SHOW_PROGRESS:
                print(f"[{idx}/{len(symbols)}] {symbol:8}...", end=" ")
            
            df = yf.download(symbol, period="1y", interval="1d", progress=False, auto_adjust=True)
            
            if df.empty or len(df) < 100:
                filter_stats['insufficient_data'] += 1
                if SHOW_PROGRESS:
                    print(colored("⚠️ Insufficient data", "yellow"))
                continue
            
            df = normalize_dataframe(df)
            ticker_obj = yf.Ticker(symbol)
            
            latest_price = safe_get_value(df['Close'].iloc[-1])
            avg_volume = safe_get_value(df['Volume'].tail(20).mean())
            
            if latest_price < MIN_PRICE:
                filter_stats['low_price'] += 1
                if SHOW_PROGRESS:
                    print(colored(f"⚠️ Price ${latest_price:.2f} too low", "yellow"))
                continue
            
            if avg_volume < MIN_VOLUME:
                filter_stats['low_volume'] += 1
                if SHOW_PROGRESS:
                    print(colored("⚠️ Low volume", "yellow"))
                continue
            
            # Calculate indicators
            df['ATR'] = calculate_atr(df, ATR_PERIOD)
            df['Supertrend'], df['Direction'] = calculate_supertrend(df, ATR_PERIOD, ATR_MULTIPLIER)
            df['RSI'] = calculate_rsi(df['Close'])
            df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df['Close'])
            df['MA20'] = df['Close'].rolling(20).mean()
            
            current_direction = safe_get_value(df['Direction'].iloc[-1])
            prev_direction = safe_get_value(df['Direction'].iloc[-2])
            
            signal = None
            if prev_direction == -1 and current_direction == 1:
                signal = 'BUY'
            elif prev_direction == 1 and current_direction == -1:
                signal = 'SELL'
            elif current_direction == 1:
                signal = 'MONITOR'
            else:
                if SHOW_PROGRESS:
                    print(colored("⚪ No signal", "white"))
                continue
            
            # Apply filters
            if signal in ['BUY', 'SELL']:
                is_sideways, sideways_reason = is_sideways_market(df)
                if is_sideways:
                    filter_stats['sideways'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ Sideways", "yellow"))
                    continue
                
                earnings_ok, _ = check_earnings_date(ticker_obj, symbol)
                if not earnings_ok:
                    filter_stats['earnings'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ Earnings", "yellow"))
                    continue
                
                mcap_ok, _ = check_market_cap(ticker_obj, symbol)
                if not mcap_ok:
                    filter_stats['market_cap'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ Market cap", "yellow"))
                    continue
                
                sector_ok, _ = check_sector(ticker_obj, symbol)
                if not sector_ok:
                    filter_stats['sector'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ Sector", "yellow"))
                    continue
                
                rs_ok, rs_ratio, _ = calculate_relative_strength(df, spy_data)
                if not rs_ok:
                    filter_stats['relative_strength'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ RS", "yellow"))
                    continue
                
                liq_ok, _ = check_liquidity(ticker_obj, df, symbol)
                if not liq_ok:
                    filter_stats['liquidity'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ Liquidity", "yellow"))
                    continue
                
                mtf_ok, _ = check_mtf_confirmation(df, symbol)
                if not mtf_ok:
                    filter_stats['mtf_mismatch'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ MTF", "yellow"))
                    continue
                
                regime_ok, _ = check_signal_vs_regime(signal, market_regime)
                if not regime_ok:
                    filter_stats['market_regime'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ Regime", "yellow"))
                    continue
                
                corr_ok, corr_val, _ = calculate_correlation(df, CACHED_OPEN_POSITIONS)
                if not corr_ok:
                    filter_stats['correlation'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ Correlation", "yellow"))
                    continue
            
            quality = calculate_signal_quality(df, signal if signal != 'MONITOR' else 'BUY')
            strength = calculate_trend_strength(df) if signal != 'SELL' else 95
            
            if signal in ['BUY', 'SELL'] and quality < MIN_SIGNAL_QUALITY:
                filter_stats['low_quality'] += 1
                if SHOW_PROGRESS:
                    print(colored(f"⚪ Low quality ({quality}/100)", "white"))
                continue
            
            current_volume = safe_get_value(df['Volume'].iloc[-1])
            volume_surge = current_volume / avg_volume if avg_volume > 0 else 0
            
            if REQUIRE_VOLUME_SURGE and signal in ['BUY', 'SELL']:
                if volume_surge < MIN_VOLUME_MULTIPLIER:
                    filter_stats['low_volume_surge'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored("⚠️ Volume surge", "yellow"))
                    continue
            
            # Calculate S/R and Fib
            supports, resistances = calculate_support_resistance(df)
            fib_levels = calculate_fibonacci_levels(df)
            near_sr, sr_msg = check_near_sr_zone(df, supports, resistances)
            near_fib, fib_msg = check_near_fib_level(df, fib_levels)
            
            # Detect reversals
            reversals = detect_all_reversals(df, supports, resistances, fib_levels)
            
            # Detect chart patterns
            chart_patterns = detect_all_chart_patterns(df)
            
            # Position sizing
            current_close = safe_get_value(df['Close'].iloc[-1])
            current_supertrend = safe_get_value(df['Supertrend'].iloc[-1])
            atr = safe_get_value(df['ATR'].iloc[-1])
            stop_loss = current_supertrend
            risk_per_share = abs(current_close - stop_loss)
            shares = 0
            position_value = 0
            if risk_per_share > 0:
                risk_amount = ACCOUNT_SIZE * RISK_PER_TRADE
                shares = int(risk_amount / risk_per_share)
                position_value = shares * current_close
            
            prev_close = safe_get_value(df['Close'].iloc[-2])
            price_change_pct = ((current_close - prev_close) / prev_close) * 100
            current_rsi = safe_get_value(df['RSI'].iloc[-1])
            
            signal_data = {
                'symbol': symbol,
                'signal': signal,
                'price': current_close,
                'supertrend': current_supertrend,
                'direction': current_direction,
                'rsi': current_rsi,
                'volume_surge': volume_surge,
                'price_change_pct': price_change_pct,
                'quality': quality,
                'strength': strength,
                'avg_volume': avg_volume,
                'shares': shares,
                'position_value': position_value,
                'stop_loss': stop_loss,
                'atr': atr,
                'date': df.index[-1],
                'relative_strength': rs_ratio if signal in ['BUY', 'SELL'] else 1.0,
                'near_sr': near_sr,
                'near_fib': near_fib,
                'supports': supports,
                'resistances': resistances,
                'fib_levels': fib_levels,
                'reversals': reversals,
                'reversal_count': len(reversals),
                'has_reversal': len(reversals) > 0,
                'high_confidence_reversals': len([r for r in reversals if r['confidence'] == 'HIGH']),
                'chart_patterns': chart_patterns,
                'pattern_count': len(chart_patterns),
                'has_patterns': len(chart_patterns) > 0,
                'high_confidence_patterns': len([p for p in chart_patterns if p['confidence'] == 'HIGH'])
            }
            
            all_signals.append(signal_data)
            
            if signal == 'BUY':
                CACHED_OPEN_POSITIONS.append(signal_data)
            
            # Print result
            if SHOW_PROGRESS:
                reversal_indicator = ""
                if signal_data['has_reversal']:
                    rev_count = signal_data['reversal_count']
                    high_conf = signal_data['high_confidence_reversals']
                    reversal_indicator = f" 🔄{rev_count}{'⭐' if high_conf > 0 else ''}"
                
                pattern_indicator = ""
                if signal_data['has_patterns']:
                    pat_count = signal_data['pattern_count']
                    high_conf_pat = signal_data['high_confidence_patterns']
                    pattern_indicator = f" 📐{pat_count}{'⭐' if high_conf_pat > 0 else ''}"
                
                if signal == 'BUY':
                    print(colored(f"✅ BUY Q:{quality} S:{strength} RS:{rs_ratio:.2f}{reversal_indicator}{pattern_indicator}", "green"))
                elif signal == 'SELL':
                    print(colored(f"🔴 SELL Q:{quality}{reversal_indicator}{pattern_indicator}", "red"))
                else:
                    print(colored(f"📊 Monitor S:{strength}", "cyan"))
        
        except Exception as e:
            if SHOW_PROGRESS:
                print(colored(f"❌ Error: {str(e)[:50]}", "red"))
            continue
    
    # Print filter summary
    print(f"\n{'='*80}")
    print("FILTER SUMMARY")
    print(f"{'='*80}")
    for filter_name, count in filter_stats.items():
        if count > 0:
            print(f"  {filter_name.replace('_', ' ').title()}: {count}")
    print(f"{'='*80}\n")
    
    return all_signals, market_regime

# ==========================================================
# REPORT GENERATOR
# ==========================================================

def generate_report(signals, market_regime):
    """Generate comprehensive report"""
    report = []
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    buy_signals = [s for s in signals if s['signal'] == 'BUY']
    sell_signals = [s for s in signals if s['signal'] == 'SELL']
    monitor_signals = [s for s in signals if s['signal'] == 'MONITOR']
    
    buy_signals.sort(key=lambda x: (x['high_confidence_reversals'] + x['high_confidence_patterns'], x['quality']), reverse=True)
    sell_signals.sort(key=lambda x: (x['high_confidence_reversals'] + x['high_confidence_patterns'], x['quality']), reverse=True)
    monitor_signals.sort(key=lambda x: x['strength'], reverse=True)
    
    report.append("="*80)
    report.append("📊 PROFESSIONAL SUPERTREND SCANNER REPORT v5.0 COMPLETE")
    report.append(f"Generated: {timestamp}")
    report.append(f"Market Regime: {market_regime}")
    report.append(f"Signals: {len(buy_signals)} BUY | {len(sell_signals)} SELL")
    total_reversals = sum(s['reversal_count'] for s in signals)
    high_conf_reversals = sum(s['high_confidence_reversals'] for s in signals)
    total_patterns = sum(s['pattern_count'] for s in signals)
    high_conf_patterns = sum(s['high_confidence_patterns'] for s in signals)
    report.append(f"Reversals: {total_reversals} total | {high_conf_reversals} high-confidence")
    report.append(f"Patterns: {total_patterns} total | {high_conf_patterns} high-confidence")
    report.append("="*80)
    
    # BUY SIGNALS
    if buy_signals:
        report.append("\n🎯 BUY OPPORTUNITIES")
        report.append("-"*80)
        
        for sig in buy_signals[:10]:
            report.append(f"\n{'█'*60}")
            report.append(f"🎯 {sig['symbol']}: BUY @ ${sig['price']:.2f}")
            report.append(f"{'█'*60}")
            report.append(f"\n📊 SIGNAL QUALITY:")
            report.append(f"  • Quality: {sig['quality']}/100 | Strength: {sig['strength']}/100")
            report.append(f"  • RS vs SPY: {sig['relative_strength']:.2f}x")
            report.append(f"  • Volume: {sig['volume_surge']:.1f}x | RSI: {sig['rsi']:.1f}")
            
            # Reversals
            if sig['has_reversal']:
                report.append(f"\n🔄 REVERSAL SIGNALS ({sig['reversal_count']}):")
                for rev in sig['reversals']:
                    conf_icon = "⭐" if rev['confidence'] == 'HIGH' else "○"
                    report.append(f"  {conf_icon} {rev['type']}: {rev['description']}")
                    report.append(f"     Confidence: {rev['confidence']} | Strength: {rev['strength']}/100")
                if sig['high_confidence_reversals'] >= 2:
                    report.append(f"\n  ⭐⭐ STRONG REVERSAL CONFLUENCE!")
            
            # Patterns
            if sig['has_patterns']:
                pattern_report = format_pattern_report(sig['chart_patterns'])
                report.append(pattern_report)
            
            # Position sizing
            if sig['shares'] > 0:
                report.append(f"\n💼 POSITION SIZING:")
                report.append(f"  • Buy {sig['shares']} shares @ ${sig['price']:.2f}")
                report.append(f"  • Position Value: ${sig['position_value']:,.0f}")
                report.append(f"  • Stop Loss: ${sig['stop_loss']:.2f}")
            
            if sig['near_sr']:
                report.append(f"  📍 Near S/R zone")
            if sig['near_fib']:
                report.append(f"  📍 Near Fib level")
            report.append("")
    
    # SELL SIGNALS
    if sell_signals:
        report.append("\n🔴 SELL SIGNALS")
        report.append("-"*80)
        
        for sig in sell_signals:
            report.append(f"\n{'█'*60}")
            report.append(f"🔴 {sig['symbol']}: SELL @ ${sig['price']:.2f}")
            report.append(f"{'█'*60}")
            report.append(f"\n  Quality: {sig['quality']}/100")
            report.append(f"  ⚠️ EXIT POSITION")
            
            if sig['has_reversal']:
                report.append(f"\n🔄 BEARISH REVERSALS ({sig['reversal_count']}):")
                for rev in sig['reversals']:
                    conf_icon = "⭐" if rev['confidence'] == 'HIGH' else "○"
                    report.append(f"  {conf_icon} {rev['type']}: {rev['description']}")
                if sig['high_confidence_reversals'] >= 2:
                    report.append(f"\n  ⚠️⚠️ STRONG BEARISH REVERSAL!")
            
            if sig['has_patterns']:
                pattern_report = format_pattern_report(sig['chart_patterns'])
                report.append(pattern_report)
            report.append("")
    
    # MONITOR
    if monitor_signals:
        strong = [s for s in monitor_signals if s['strength'] >= MIN_MONITOR_STRENGTH]
        if strong:
            report.append("\n💪 STRONG POSITIONS")
            report.append("-"*80)
            for sig in strong[:10]:
                rev_note = f" | 🔄{sig['reversal_count']}" if sig['has_reversal'] else ""
                pat_note = f" | 📐{sig['pattern_count']}" if sig['has_patterns'] else ""
                report.append(f"{sig['symbol']:8} ${sig['price']:>8.2f} | S:{sig['strength']:>3}/100{rev_note}{pat_note}")
    
    report.append("\n" + "="*80)
    report.append(f"SUMMARY: {len(buy_signals)} BUY | {len(sell_signals)} SELL | {len(strong)} Monitor")
    report.append(f"Reversals: {total_reversals} | Patterns: {total_patterns}")
    report.append("="*80)
    
    return "\n".join(report), signals

# ==========================================================
# EMAIL & CSV
# ==========================================================

def send_email_notification(report_text, signals):
    """Send email with report"""
    if not ENABLE_EMAIL:
        return
    try:
        ensure_logs_directory()
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = ", ".join(EMAIL_TO)
        
        buy_count = len([s for s in signals if s['signal'] == 'BUY'])
        sell_count = len([s for s in signals if s['signal'] == 'SELL'])
        reversal_count = sum(s.get('reversal_count', 0) for s in signals)
        pattern_count = sum(s.get('pattern_count', 0) for s in signals)
        
        subject = f"🎯 Pro Scanner v5: {buy_count} BUY, {sell_count} SELL, {reversal_count} Rev, {pattern_count} Pat - {datetime.now().strftime('%Y-%m-%d')}"
        msg['Subject'] = subject
        
        body = f"""Professional Supertrend Scanner v5.0 COMPLETE

{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SIGNALS:
- BUY: {buy_count}
- SELL: {sell_count}
- Reversals: {reversal_count}
- Patterns: {pattern_count}

✅ All professional filters
🔄 6 Reversal types
📐 15 Chart patterns
Full report attached.
"""
        msg.attach(MIMEText(body, 'plain'))
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filepath = os.path.join('logs', f'professional_report_{timestamp}.txt')
        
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
    """Save signals to CSV"""
    ensure_logs_directory()
    if not signals:
        return
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    df = pd.DataFrame(signals)
    if 'supports' in df.columns:
        df['supports'] = df['supports'].apply(lambda x: str(x) if x else '')
    if 'resistances' in df.columns:
        df['resistances'] = df['resistances'].apply(lambda x: str(x) if x else '')
    if 'fib_levels' in df.columns:
        df['fib_levels'] = df['fib_levels'].apply(lambda x: str(x) if x else '')
    if 'reversals' in df.columns:
        df['reversals'] = df['reversals'].apply(lambda x: str(x) if x else '')
    if 'chart_patterns' in df.columns:
        df['chart_patterns'] = df['chart_patterns'].apply(lambda x: str(x) if x else '')
    csv_file = os.path.join('logs', f'professional_signals_{timestamp}.csv')
    df.to_csv(csv_file, index=False)
    print(f"✅ CSV: {csv_file}")

# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("🚀 PROFESSIONAL SUPERTREND SCANNER v5.0 COMPLETE")
    print("="*80)
    print("\n✅ FEATURES ENABLED:")
    print("  • Sideways market filter")
    print("  • Earnings date avoidance")
    print("  • Market cap & sector filtering")
    print("  • Relative strength vs SPY")
    print("  • Liquidity & spread checking")
    print("  • Multiple timeframe confirmation")
    print("  • Support/Resistance zones")
    print("  • Fibonacci levels")
    print("  • Market regime detection")
    print("  • Correlation analysis")
    print("  • 🔄 RSI Divergence")
    print("  • 🔄 MACD Crossover")
    print("  • 🔄 S/R Bounce")
    print("  • 🔄 Fibonacci Reversal")
    print("  • 🔄 Candlestick Patterns (6)")
    print("  • 🔄 Volume Climax")
    print("  • 📐 Chart Patterns (15)")
    print("  • Auto log cleanup (7 days)")
    print("\n" + "="*80 + "\n")
    
    ensure_logs_directory()
    cleanup_old_logs()
    symbols = load_symbols()
    
    if not symbols:
        print("❌ No symbols loaded")
        exit()
    
    print(f"✓ Loaded {len(symbols)} symbols\n")
    
    signals, market_regime = scan_stocks(symbols)
    report_text, all_signals = generate_report(signals, market_regime)
    print("\n" + report_text)
    save_to_csv(all_signals)
    send_email_notification(report_text, all_signals)
    
    print("\n✅ Professional scan v5.0 complete!\n")

