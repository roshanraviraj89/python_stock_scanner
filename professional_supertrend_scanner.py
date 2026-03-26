"""
PROFESSIONAL-GRADE SUPERTREND SCANNER
======================================
With Advanced Fundamental & Technical Filters

Features:
- Sideways market detection
- Earnings date filter
- Market cap & sector filtering
- Relative strength vs SPY
- Multiple timeframe confirmation (Daily + Weekly)
- Support/Resistance zones
- Fibonacci levels
- Market regime detection (Bull/Bear/Neutral)
- Correlation analysis
- Liquidity/spread checking
- Auto log cleanup (7 days)

Author: Professional Trading System
Version: 3.0 Professional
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

warnings.filterwarnings('ignore')
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

# ==========================================================
# ENHANCED PROFESSIONAL SETTINGS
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

# === NEW: FUNDAMENTAL FILTERS ===
ENABLE_FUNDAMENTAL_FILTERS = True

# Earnings Filter
AVOID_EARNINGS_WINDOW = True
EARNINGS_DAYS_BUFFER = 5  # Days before/after earnings to avoid

# Market Cap Filter
MIN_MARKET_CAP = 1_000_000_000  # $1B minimum (large cap)
MAX_MARKET_CAP = None  # No maximum (set to value if needed)

# Sector Filter (None = allow all, or list like ['Technology', 'Healthcare'])
ALLOWED_SECTORS = None  # Set to list to filter, e.g., ['Technology', 'Healthcare']
BLOCKED_SECTORS = None  # Set to list to block, e.g., ['Energy']

# Relative Strength vs SPY
REQUIRE_RELATIVE_STRENGTH = True
MIN_RS_RATIO = 1.0  # Must outperform SPY (1.0 = equal, 1.2 = 20% better)
RS_LOOKBACK_DAYS = 60  # Calculate RS over 60 days

# Liquidity & Spread
CHECK_LIQUIDITY = True
MIN_AVG_DOLLAR_VOLUME = 50_000_000  # $50M average daily dollar volume
MAX_BID_ASK_SPREAD_PCT = 0.5  # Max 0.5% spread

# === NEW: TECHNICAL FILTERS ===
ENABLE_ADVANCED_TECHNICAL = True

# Multiple Timeframe Confirmation
REQUIRE_MTF_CONFIRMATION = True  # Daily + Weekly must agree

# Support/Resistance
CALCULATE_SR_ZONES = True
SR_LOOKBACK_DAYS = 60
SR_TOUCH_THRESHOLD = 0.02  # 2% proximity to S/R zone

# Fibonacci Levels
CALCULATE_FIBONACCI = True
FIB_LOOKBACK_DAYS = 60
FIB_LEVEL_THRESHOLD = 0.015  # 1.5% proximity to Fib level

# Market Regime Detection
ENABLE_MARKET_REGIME = True
SPY_TREND_PERIOD = 50  # Days to determine market regime

# Correlation Analysis
ENABLE_CORRELATION_CHECK = True
MAX_POSITION_CORRELATION = 0.7  # Don't add highly correlated positions
CORRELATION_LOOKBACK_DAYS = 30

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
SHOW_FILTER_DETAILS = True  # Show why stocks are filtered

# Log Settings
LOG_RETENTION_DAYS = 7

# ==========================================================
# GLOBAL CACHE FOR MARKET DATA
# ==========================================================

# Cache SPY data and open positions to avoid repeated downloads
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
    """Calculate ADX (Average Directional Index)"""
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
# NEW: FUNDAMENTAL FILTERS
# ==========================================================

def check_earnings_date(ticker_obj, symbol):
    """Check if earnings is within EARNINGS_DAYS_BUFFER days"""
    if not AVOID_EARNINGS_WINDOW:
        return True, "Earnings filter disabled"
    
    try:
        calendar = ticker_obj.calendar
        if calendar is None or calendar.empty:
            return True, "No earnings data available"
        
        # Get next earnings date
        earnings_date = None
        if 'Earnings Date' in calendar.index:
            earnings_date = calendar.loc['Earnings Date']
            if isinstance(earnings_date, pd.Series):
                earnings_date = earnings_date.iloc[0]
        
        if earnings_date is None:
            return True, "No earnings date found"
        
        # Convert to datetime if string
        if isinstance(earnings_date, str):
            earnings_date = pd.to_datetime(earnings_date)
        
        # Check if within buffer
        days_to_earnings = (earnings_date - datetime.now()).days
        
        if abs(days_to_earnings) <= EARNINGS_DAYS_BUFFER:
            return False, f"Earnings in {days_to_earnings} days (within {EARNINGS_DAYS_BUFFER}-day buffer)"
        
        return True, f"Earnings in {days_to_earnings} days (safe)"
    
    except Exception as e:
        # If we can't determine earnings date, allow trade (fail open)
        return True, f"Could not check earnings: {str(e)[:50]}"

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
            return False, f"Market cap ${market_cap/1e9:.2f}B < ${MIN_MARKET_CAP/1e9:.2f}B minimum"
        
        if MAX_MARKET_CAP and market_cap > MAX_MARKET_CAP:
            return False, f"Market cap ${market_cap/1e9:.2f}B > ${MAX_MARKET_CAP/1e9:.2f}B maximum"
        
        return True, f"Market cap ${market_cap/1e9:.2f}B ✅"
    
    except Exception as e:
        return True, f"Could not check market cap"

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
    
    except Exception as e:
        return True, "Could not check sector"

def calculate_relative_strength(df, spy_data):
    """Calculate relative strength vs SPY"""
    if not REQUIRE_RELATIVE_STRENGTH or spy_data is None:
        return True, 1.0, "RS filter disabled"
    
    try:
        # Align dates
        common_dates = df.index.intersection(spy_data.index)
        if len(common_dates) < RS_LOOKBACK_DAYS:
            return True, 1.0, "Insufficient data for RS"
        
        # Get last RS_LOOKBACK_DAYS of data
        stock_data = df.loc[common_dates, 'Close'].tail(RS_LOOKBACK_DAYS)
        spy_subset = spy_data.loc[common_dates, 'Close'].tail(RS_LOOKBACK_DAYS)
        
        # Calculate returns
        stock_return = (stock_data.iloc[-1] / stock_data.iloc[0]) - 1
        spy_return = (spy_subset.iloc[-1] / spy_subset.iloc[0]) - 1
        
        # Relative strength ratio
        if spy_return == 0:
            rs_ratio = 1.0
        else:
            rs_ratio = (1 + stock_return) / (1 + spy_return)
        
        if rs_ratio < MIN_RS_RATIO:
            return False, rs_ratio, f"RS {rs_ratio:.2f} < {MIN_RS_RATIO:.2f} (underperforming SPY)"
        
        return True, rs_ratio, f"RS {rs_ratio:.2f} ✅ (outperforming SPY)"
    
    except Exception as e:
        return True, 1.0, "Could not calculate RS"

def check_liquidity(ticker_obj, df, symbol):
    """Check liquidity and bid-ask spread"""
    if not CHECK_LIQUIDITY:
        return True, "Liquidity check disabled"
    
    try:
        # Check average dollar volume
        avg_volume = df['Volume'].tail(20).mean()
        avg_price = df['Close'].tail(20).mean()
        avg_dollar_volume = avg_volume * avg_price
        
        if avg_dollar_volume < MIN_AVG_DOLLAR_VOLUME:
            return False, f"Avg dollar volume ${avg_dollar_volume/1e6:.1f}M < ${MIN_AVG_DOLLAR_VOLUME/1e6:.1f}M"
        
        # Check bid-ask spread (if available)
        try:
            info = ticker_obj.info
            bid = info.get('bid', None)
            ask = info.get('ask', None)
            
            if bid and ask and bid > 0:
                spread_pct = ((ask - bid) / bid) * 100
                if spread_pct > MAX_BID_ASK_SPREAD_PCT:
                    return False, f"Bid-ask spread {spread_pct:.2f}% > {MAX_BID_ASK_SPREAD_PCT}%"
        except:
            pass  # Bid-ask not available, skip this check
        
        return True, f"Liquidity ✅ (${avg_dollar_volume/1e6:.1f}M daily)"
    
    except Exception as e:
        return True, "Could not check liquidity"

# ==========================================================
# NEW: ADVANCED TECHNICAL FILTERS
# ==========================================================

def get_weekly_data(symbol):
    """Get weekly timeframe data"""
    try:
        df = yf.download(symbol, period="2y", interval="1wk", progress=False, auto_adjust=True)
        return normalize_dataframe(df)
    except:
        return None

def check_mtf_confirmation(df_daily, symbol):
    """Check Multiple Timeframe Confirmation (Daily + Weekly)"""
    if not REQUIRE_MTF_CONFIRMATION:
        return True, "MTF filter disabled"
    
    try:
        # Get weekly data
        df_weekly = get_weekly_data(symbol)
        if df_weekly is None or len(df_weekly) < 50:
            return True, "Insufficient weekly data"
        
        # Calculate weekly Supertrend
        df_weekly['ATR'] = calculate_atr(df_weekly, ATR_PERIOD)
        df_weekly['Supertrend'], df_weekly['Direction'] = calculate_supertrend(
            df_weekly, ATR_PERIOD, ATR_MULTIPLIER
        )
        
        # Check current weekly direction
        weekly_direction = safe_get_value(df_weekly['Direction'].iloc[-1])
        daily_direction = safe_get_value(df_daily['Direction'].iloc[-1])
        
        if weekly_direction != daily_direction:
            return False, f"MTF mismatch (Daily: {daily_direction}, Weekly: {weekly_direction})"
        
        return True, f"MTF aligned ✅ (Both {daily_direction})"
    
    except Exception as e:
        return True, f"Could not check MTF"

def calculate_support_resistance(df):
    """Calculate Support/Resistance zones"""
    if not CALCULATE_SR_ZONES:
        return [], []
    
    try:
        # Use last SR_LOOKBACK_DAYS
        recent_df = df.tail(SR_LOOKBACK_DAYS)
        
        # Find local highs (resistance)
        resistances = []
        for i in range(2, len(recent_df) - 2):
            if (recent_df['High'].iloc[i] > recent_df['High'].iloc[i-1] and
                recent_df['High'].iloc[i] > recent_df['High'].iloc[i-2] and
                recent_df['High'].iloc[i] > recent_df['High'].iloc[i+1] and
                recent_df['High'].iloc[i] > recent_df['High'].iloc[i+2]):
                resistances.append(recent_df['High'].iloc[i])
        
        # Find local lows (support)
        supports = []
        for i in range(2, len(recent_df) - 2):
            if (recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i-1] and
                recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i-2] and
                recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i+1] and
                recent_df['Low'].iloc[i] < recent_df['Low'].iloc[i+2]):
                supports.append(recent_df['Low'].iloc[i])
        
        # Cluster nearby levels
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
    
    # Check support
    for support in supports:
        distance_pct = abs(current_price - support) / support
        if distance_pct < SR_TOUCH_THRESHOLD:
            return True, f"Near support ${support:.2f} ({distance_pct*100:.1f}% away)"
    
    # Check resistance
    for resistance in resistances:
        distance_pct = abs(current_price - resistance) / resistance
        if distance_pct < SR_TOUCH_THRESHOLD:
            return True, f"Near resistance ${resistance:.2f} ({distance_pct*100:.1f}% away)"
    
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
    """Detect overall market regime (Bull/Bear/Neutral)"""
    if not ENABLE_MARKET_REGIME or spy_data is None:
        return "UNKNOWN", "Market regime detection disabled"
    
    try:
        # Calculate SPY moving averages
        spy_sma_50 = spy_data['Close'].rolling(SPY_TREND_PERIOD).mean().iloc[-1]
        spy_sma_200 = spy_data['Close'].rolling(200).mean().iloc[-1]
        spy_current = spy_data['Close'].iloc[-1]
        
        # Determine regime
        if spy_current > spy_sma_50 and spy_sma_50 > spy_sma_200:
            return "BULL", f"SPY above 50-day & 200-day MA (${spy_current:.2f})"
        elif spy_current < spy_sma_50 and spy_sma_50 < spy_sma_200:
            return "BEAR", f"SPY below 50-day & 200-day MA (${spy_current:.2f})"
        else:
            return "NEUTRAL", f"SPY mixed signals (${spy_current:.2f})"
    
    except Exception as e:
        return "UNKNOWN", "Could not detect regime"

def check_signal_vs_regime(signal, regime):
    """Check if signal aligns with market regime"""
    if not ENABLE_MARKET_REGIME:
        return True, "Regime check disabled"
    
    if regime == "BEAR" and signal == "BUY":
        return False, "BUY signal in BEAR market (fighting trend)"
    
    if regime == "BULL" and signal == "SELL":
        # Allow SELL signals in bull market (take profits)
        return True, "SELL in BULL market (profit taking)"
    
    return True, f"Signal aligns with {regime} market"

def calculate_correlation(df, open_positions):
    """Check correlation with existing positions"""
    if not ENABLE_CORRELATION_CHECK or not open_positions:
        return True, 0.0, "Correlation check disabled or no positions"
    
    try:
        # Get returns for this stock
        returns = df['Close'].pct_change().tail(CORRELATION_LOOKBACK_DAYS)
        
        max_correlation = 0.0
        correlated_symbol = None
        
        # Check correlation with each open position
        for position in open_positions:
            pos_symbol = position.get('symbol')
            if pos_symbol:
                # Download position data
                pos_df = yf.download(
                    pos_symbol, 
                    period="3mo", 
                    interval="1d", 
                    progress=False,
                    auto_adjust=True
                )
                
                if not pos_df.empty:
                    pos_df = normalize_dataframe(pos_df)
                    pos_returns = pos_df['Close'].pct_change().tail(CORRELATION_LOOKBACK_DAYS)
                    
                    # Align dates and calculate correlation
                    common_dates = returns.index.intersection(pos_returns.index)
                    if len(common_dates) > 10:
                        corr = returns.loc[common_dates].corr(pos_returns.loc[common_dates])
                        
                        if abs(corr) > abs(max_correlation):
                            max_correlation = corr
                            correlated_symbol = pos_symbol
        
        if abs(max_correlation) > MAX_POSITION_CORRELATION:
            return False, max_correlation, f"High correlation {max_correlation:.2f} with {correlated_symbol}"
        
        return True, max_correlation, f"Max correlation {max_correlation:.2f} ✅"
    
    except Exception as e:
        return True, 0.0, "Could not check correlation"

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
        # ADX check
        adx = calculate_adx(df, 14)
        current_adx = safe_get_value(adx.iloc[-1])
        
        if not np.isnan(current_adx):
            if current_adx < MIN_ADX_TREND:
                sideways_signals += 1
                reasons.append(f"Low ADX ({current_adx:.1f})")
        
        # Bollinger Band width check
        bb_upper, bb_middle, bb_lower, bb_width_pct = calculate_bollinger_bands(df['Close'])
        current_bb_width = safe_get_value(bb_width_pct.iloc[-1])
        
        if not np.isnan(current_bb_width):
            if current_bb_width < MAX_BB_WIDTH_PCT:
                sideways_signals += 1
                reasons.append(f"Narrow BB ({current_bb_width:.1f}%)")
        
        # Price movement check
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
    
    except Exception as e:
        return False, f"Error: {str(e)}"

# ==========================================================
# SIGNAL QUALITY & STRENGTH
# ==========================================================

def calculate_signal_quality(df, signal_type):
    """Calculate signal quality score (0-100)"""
    score = 0
    
    close = safe_get_value(df['Close'].iloc[-1])
    volume = safe_get_value(df['Volume'].iloc[-1])
    avg_volume = safe_get_value(df['Volume'].tail(20).mean())
    
    # RSI (30 points)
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
    
    # MACD (25 points)
    macd_hist = safe_get_value(df['MACD_Hist'].iloc[-1])
    if not np.isnan(macd_hist):
        if signal_type == 'BUY' and macd_hist > 0:
            score += 25
        elif signal_type == 'SELL' and macd_hist < 0:
            score += 25
        else:
            score += 10
    
    # Volume (25 points)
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
    
    # Moving averages (20 points)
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
# MAIN SCANNER WITH ALL FILTERS
# ==========================================================

def scan_stocks(symbols):
    """Main scanning function with ALL professional filters"""
    
    print(f"\n{'='*80}")
    print("🚀 PROFESSIONAL-GRADE SUPERTREND SCANNER v3.0")
    print(f"Scanning {len(symbols)} symbols with advanced filters...")
    print(f"{'='*80}\n")
    
    # Get SPY data once for all symbols
    spy_data = get_spy_data()
    market_regime, regime_desc = detect_market_regime(spy_data)
    
    print(f"📊 Market Regime: {market_regime} - {regime_desc}\n")
    
    all_signals = []
    filter_stats = {
        'insufficient_data': 0,
        'low_price': 0,
        'low_volume': 0,
        'sideways': 0,
        'earnings': 0,
        'market_cap': 0,
        'sector': 0,
        'relative_strength': 0,
        'liquidity': 0,
        'mtf_mismatch': 0,
        'market_regime': 0,
        'correlation': 0,
        'low_quality': 0,
        'low_volume_surge': 0
    }
    
    for idx, symbol in enumerate(symbols, 1):
        try:
            if SHOW_PROGRESS:
                print(f"[{idx}/{len(symbols)}] {symbol:8}...", end=" ")
            
            # Download data
            df = yf.download(symbol, period="1y", interval="1d", progress=False, auto_adjust=True)
            
            if df.empty or len(df) < 100:
                filter_stats['insufficient_data'] += 1
                if SHOW_PROGRESS:
                    print(colored("⚠️ Insufficient data", "yellow"))
                continue
            
            df = normalize_dataframe(df)
            ticker_obj = yf.Ticker(symbol)
            
            # Basic price/volume filters
            latest_price = safe_get_value(df['Close'].iloc[-1])
            avg_volume = safe_get_value(df['Volume'].tail(20).mean())
            
            if latest_price < MIN_PRICE:
                filter_stats['low_price'] += 1
                if SHOW_PROGRESS:
                    print(colored(f"⚠️ Price ${latest_price:.2f} < ${MIN_PRICE}", "yellow"))
                continue
            
            if avg_volume < MIN_VOLUME:
                filter_stats['low_volume'] += 1
                if SHOW_PROGRESS:
                    print(colored(f"⚠️ Low volume", "yellow"))
                continue
            
            # Calculate indicators
            df['ATR'] = calculate_atr(df, ATR_PERIOD)
            df['Supertrend'], df['Direction'] = calculate_supertrend(df, ATR_PERIOD, ATR_MULTIPLIER)
            df['RSI'] = calculate_rsi(df['Close'])
            df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df['Close'])
            df['MA20'] = df['Close'].rolling(20).mean()
            
            # Get signal direction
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
            
            # === APPLY ALL FILTERS ===
            
            # Sideways market check
            if signal in ['BUY', 'SELL']:
                is_sideways, sideways_reason = is_sideways_market(df)
                if is_sideways:
                    filter_stats['sideways'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ Sideways: {sideways_reason}", "yellow"))
                    continue
            
            # Fundamental filters
            if signal in ['BUY', 'SELL']:
                # Earnings check
                earnings_ok, earnings_msg = check_earnings_date(ticker_obj, symbol)
                if not earnings_ok:
                    filter_stats['earnings'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {earnings_msg}", "yellow"))
                    continue
                
                # Market cap check
                mcap_ok, mcap_msg = check_market_cap(ticker_obj, symbol)
                if not mcap_ok:
                    filter_stats['market_cap'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {mcap_msg}", "yellow"))
                    continue
                
                # Sector check
                sector_ok, sector_msg = check_sector(ticker_obj, symbol)
                if not sector_ok:
                    filter_stats['sector'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {sector_msg}", "yellow"))
                    continue
                
                # Relative strength check
                rs_ok, rs_ratio, rs_msg = calculate_relative_strength(df, spy_data)
                if not rs_ok:
                    filter_stats['relative_strength'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {rs_msg}", "yellow"))
                    continue
                
                # Liquidity check
                liq_ok, liq_msg = check_liquidity(ticker_obj, df, symbol)
                if not liq_ok:
                    filter_stats['liquidity'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {liq_msg}", "yellow"))
                    continue
            
            # Advanced technical filters
            if signal in ['BUY', 'SELL']:
                # Multiple timeframe confirmation
                mtf_ok, mtf_msg = check_mtf_confirmation(df, symbol)
                if not mtf_ok:
                    filter_stats['mtf_mismatch'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {mtf_msg}", "yellow"))
                    continue
                
                # Market regime check
                regime_ok, regime_msg = check_signal_vs_regime(signal, market_regime)
                if not regime_ok:
                    filter_stats['market_regime'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {regime_msg}", "yellow"))
                    continue
                
                # Correlation check
                corr_ok, corr_val, corr_msg = calculate_correlation(df, CACHED_OPEN_POSITIONS)
                if not corr_ok:
                    filter_stats['correlation'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ {corr_msg}", "yellow"))
                    continue
            
            # Calculate quality and strength
            quality = calculate_signal_quality(df, signal if signal != 'MONITOR' else 'BUY')
            strength = calculate_trend_strength(df) if signal != 'SELL' else 95
            
            # Quality filter
            if signal in ['BUY', 'SELL'] and quality < MIN_SIGNAL_QUALITY:
                filter_stats['low_quality'] += 1
                if SHOW_PROGRESS:
                    print(colored(f"⚪ Low quality ({quality}/100)", "white"))
                continue
            
            # Volume surge filter
            current_volume = safe_get_value(df['Volume'].iloc[-1])
            volume_surge = current_volume / avg_volume if avg_volume > 0 else 0
            
            if REQUIRE_VOLUME_SURGE and signal in ['BUY', 'SELL']:
                if volume_surge < MIN_VOLUME_MULTIPLIER:
                    filter_stats['low_volume_surge'] += 1
                    if SHOW_PROGRESS and SHOW_FILTER_DETAILS:
                        print(colored(f"⚠️ Low volume surge ({volume_surge:.1f}x)", "yellow"))
                    continue
            
            # Calculate S/R and Fib levels
            supports, resistances = calculate_support_resistance(df)
            fib_levels = calculate_fibonacci_levels(df)
            near_sr, sr_msg = check_near_sr_zone(df, supports, resistances)
            near_fib, fib_msg = check_near_fib_level(df, fib_levels)
            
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
            
            # Store signal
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
                # Additional data
                'relative_strength': rs_ratio if signal in ['BUY', 'SELL'] else 1.0,
                'near_sr': near_sr,
                'near_fib': near_fib,
                'supports': supports,
                'resistances': resistances,
                'fib_levels': fib_levels
            }
            
            all_signals.append(signal_data)
            
            # Add to open positions cache if BUY
            if signal == 'BUY':
                CACHED_OPEN_POSITIONS.append(signal_data)
            
            # Print result
            if SHOW_PROGRESS:
                if signal == 'BUY':
                    print(colored(f"✅ BUY Q:{quality} S:{strength} RS:{rs_ratio:.2f}", "green"))
                elif signal == 'SELL':
                    print(colored(f"🔴 SELL Q:{quality}", "red"))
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
# REPORT GENERATOR (Abbreviated for space)
# ==========================================================

def generate_report(signals, market_regime):
    """Generate comprehensive report"""
    
    report = []
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    buy_signals = [s for s in signals if s['signal'] == 'BUY']
    sell_signals = [s for s in signals if s['signal'] == 'SELL']
    monitor_signals = [s for s in signals if s['signal'] == 'MONITOR']
    
    buy_signals.sort(key=lambda x: x['quality'], reverse=True)
    sell_signals.sort(key=lambda x: x['quality'], reverse=True)
    monitor_signals.sort(key=lambda x: x['strength'], reverse=True)
    
    report.append("="*80)
    report.append("📊 PROFESSIONAL SUPERTREND SCANNER REPORT v3.0")
    report.append(f"Generated: {timestamp}")
    report.append(f"Market Regime: {market_regime}")
    report.append(f"Total Signals: {len(buy_signals)} BUY | {len(sell_signals)} SELL")
    report.append("="*80)
    
    # BUY SIGNALS
    if buy_signals:
        report.append("\n🎯 BUY OPPORTUNITIES (Professional Grade)")
        report.append("-"*80)
        
        for sig in buy_signals[:10]:  # Top 10
            report.append(f"\n{sig['symbol']}: ${sig['price']:.2f}")
            report.append(f"  Quality: {sig['quality']}/100 | Strength: {sig['strength']}/100")
            report.append(f"  RS vs SPY: {sig['relative_strength']:.2f}x")
            report.append(f"  Volume: {sig['volume_surge']:.1f}x | RSI: {sig['rsi']:.1f}")
            
            if sig['shares'] > 0:
                report.append(f"  Position: {sig['shares']} shares @ ${sig['price']:.2f}")
                report.append(f"  Stop: ${sig['stop_loss']:.2f}")
            
            if sig['near_sr']:
                report.append(f"  📍 Near S/R zone")
            if sig['near_fib']:
                report.append(f"  📍 Near Fibonacci level")
    
    # SELL SIGNALS
    if sell_signals:
        report.append("\n🔴 SELL SIGNALS")
        report.append("-"*80)
        for sig in sell_signals:
            report.append(f"\n{sig['symbol']}: ${sig['price']:.2f}")
            report.append(f"  Quality: {sig['quality']}/100")
            report.append(f"  ⚠️ EXIT POSITION")
    
    # MONITOR
    if monitor_signals:
        strong = [s for s in monitor_signals if s['strength'] >= MIN_MONITOR_STRENGTH]
        if strong:
            report.append("\n💪 STRONG POSITIONS")
            report.append("-"*80)
            for sig in strong[:10]:
                report.append(f"{sig['symbol']}: ${sig['price']:.2f} | S:{sig['strength']}/100")
    
    report.append("\n" + "="*80)
    return "\n".join(report), signals

# ==========================================================
# EMAIL & CSV (Same as before)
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
        
        subject = f"🎯 Pro Scanner: {buy_count} BUY, {sell_count} SELL - {datetime.now().strftime('%Y-%m-%d')}"
        msg['Subject'] = subject
        
        body = f"""Professional Supertrend Scanner v3.0
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

BUY: {buy_count} | SELL: {sell_count}

✅ All professional filters applied
Full report attached.
"""
        
        msg.attach(MIMEText(body, 'plain'))
        
        # Attach report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filepath = os.path.join('logs', f'professional_report_{timestamp}.txt')
        
        with open(report_filepath, 'w') as f:
            f.write(report_text)
        
        filename_only = os.path.basename(report_filepath)
        
        with open(report_filepath, 'rb') as f:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename={filename_only}')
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
    
    # Remove complex objects
    if 'supports' in df.columns:
        df['supports'] = df['supports'].apply(lambda x: str(x) if x else '')
    if 'resistances' in df.columns:
        df['resistances'] = df['resistances'].apply(lambda x: str(x) if x else '')
    if 'fib_levels' in df.columns:
        df['fib_levels'] = df['fib_levels'].apply(lambda x: str(x) if x else '')
    
    csv_file = os.path.join('logs', f'professional_signals_{timestamp}.csv')
    df.to_csv(csv_file, index=False)
    print(f"✅ CSV: {csv_file}")

# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("🚀 PROFESSIONAL-GRADE SUPERTREND SCANNER v3.0")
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
    print("  • Auto log cleanup (7 days)")
    print("\n" + "="*80 + "\n")
    
    ensure_logs_directory()
    cleanup_old_logs()
    
    symbols = load_symbols()
    
    if not symbols:
        print("❌ No symbols loaded. Check CSV files.")
        exit()
    
    print(f"✓ Loaded {len(symbols)} symbols\n")
    
    # Run scan
    signals, market_regime = scan_stocks(symbols)
    
    # Generate report
    report_text, all_signals = generate_report(signals, market_regime)
    
    # Print report
    print("\n" + report_text)
    
    # Save to CSV
    save_to_csv(all_signals)
    
    # Send email
    send_email_notification(report_text, all_signals)
    
    print("\n✅ Professional scan complete!\n")
