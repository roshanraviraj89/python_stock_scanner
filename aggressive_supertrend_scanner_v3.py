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
# ENHANCED SETTINGS
# ==========================================================

# Supertrend Parameters
ATR_PERIOD = 10
ATR_MULTIPLIER = 3.0

# Signal Quality Thresholds
MIN_SIGNAL_QUALITY = 50
MIN_MONITOR_STRENGTH = 70      # Positions below this are shown as "weakening"
ALERT_STRENGTH_THRESHOLD = 80  # Alert when strength drops below this

# NEW: Sideways Market Detection Settings
ENABLE_SIDEWAYS_FILTER = True  # Toggle sideways market filter
MIN_ADX_TREND = 20             # ADX must be > 20 for trending market
MAX_BB_WIDTH_PCT = 5           # Bollinger Band width % (lower = sideways)
MIN_PRICE_MOVEMENT = 3         # Minimum % move in last 20 days

# Filters
MIN_VOLUME = 300000
MIN_PRICE = 5.0
REQUIRE_VOLUME_SURGE = True
MIN_VOLUME_MULTIPLIER = 1.1

# Position Sizing
ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01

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

# NEW: Log Cleanup Settings
LOG_RETENTION_DAYS = 7  # Keep only last 7 days of logs

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def ensure_logs_directory():
    """Create logs directory if it doesn't exist"""
    if not os.path.exists('logs'):
        os.makedirs('logs')
        print("✅ Created 'logs' directory")

def cleanup_old_logs():
    """Delete log files older than LOG_RETENTION_DAYS"""
    try:
        cutoff_date = datetime.now() - timedelta(days=LOG_RETENTION_DAYS)
        
        # Find all log files
        log_patterns = [
            'logs/aggressive_report_*.txt',
            'logs/aggressive_supertrend_signals_*.csv'
        ]
        
        deleted_count = 0
        for pattern in log_patterns:
            for filepath in glob.glob(pattern):
                # Get file creation time
                file_time = datetime.fromtimestamp(os.path.getctime(filepath))
                
                # Delete if older than cutoff
                if file_time < cutoff_date:
                    os.remove(filepath)
                    deleted_count += 1
                    if SHOW_PROGRESS:
                        print(f"🗑️  Deleted old log: {os.path.basename(filepath)}")
        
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

# ==========================================================
# PREVIOUS REPORT TRACKER
# ==========================================================

def get_latest_report_file():
    """Find the most recent report file"""
    report_files = glob.glob('logs/aggressive_report_*.txt')
    if not report_files:
        return None
    return max(report_files, key=os.path.getctime)

def extract_positions_from_report(report_file):
    """Extract position symbols and their strength from previous report"""
    if not report_file or not os.path.exists(report_file):
        return {}
    
    positions = {}
    try:
        with open(report_file, 'r') as f:
            current_symbol = None
            for line in f:
                # Look for position monitor lines like "XLK: Price $146.87 | Strength: 100/100"
                if ': Price $' in line and 'Strength:' in line:
                    parts = line.split(':')
                    if len(parts) >= 2:
                        symbol = parts[0].strip()
                        # Extract strength
                        if 'Strength:' in line:
                            strength_part = line.split('Strength:')[1].split('/')[0].strip()
                            try:
                                strength = int(strength_part)
                                positions[symbol] = {
                                    'strength': strength,
                                    'line': line.strip()
                                }
                            except:
                                pass
    except Exception as e:
        print(f"⚠️  Could not parse previous report: {str(e)}")
    
    return positions

def track_disappeared_signals(previous_positions, current_signals):
    """Track signals that disappeared or weakened"""
    
    disappeared = []
    weakened = []
    strength_alerts = []
    
    if not previous_positions:
        return disappeared, weakened, strength_alerts
    
    # Get current symbol set
    current_symbols = {s['symbol'] for s in current_signals}
    
    # Check each previous position
    for symbol, prev_data in previous_positions.items():
        prev_strength = prev_data['strength']
        
        # Find current data
        current_signal = next((s for s in current_signals if s['symbol'] == symbol), None)
        
        if not current_signal:
            # Position completely disappeared
            disappeared.append({
                'symbol': symbol,
                'prev_strength': prev_strength,
                'status': 'Removed from scanner',
                'reason': 'Signal strength fell below minimum threshold or trend reversed'
            })
        else:
            curr_strength = current_signal.get('strength', 0)
            
            # Check if strength dropped significantly
            if curr_strength < prev_strength - 20:
                weakened.append({
                    'symbol': symbol,
                    'prev_strength': prev_strength,
                    'curr_strength': curr_strength,
                    'drop': prev_strength - curr_strength,
                    'signal_type': current_signal.get('signal', 'UNKNOWN')
                })
            
            # Check if below alert threshold
            if curr_strength < ALERT_STRENGTH_THRESHOLD and prev_strength >= ALERT_STRENGTH_THRESHOLD:
                strength_alerts.append({
                    'symbol': symbol,
                    'prev_strength': prev_strength,
                    'curr_strength': curr_strength,
                    'signal_type': current_signal.get('signal', 'UNKNOWN')
                })
    
    return disappeared, weakened, strength_alerts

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
    """
    Calculate ADX (Average Directional Index)
    ADX > 25 = Strong trend
    ADX 20-25 = Moderate trend
    ADX < 20 = Weak/No trend (SIDEWAYS)
    """
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    # Calculate +DM and -DM
    high_diff = high.diff()
    low_diff = -low.diff()
    
    plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
    minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
    
    # Calculate True Range
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # Smooth using EMA
    atr = tr.ewm(span=period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(span=period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(span=period, adjust=False).mean() / atr)
    
    # Calculate DX and ADX
    dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
    adx = dx.ewm(span=period, adjust=False).mean()
    
    return adx

def calculate_bollinger_bands(close, period=20, std_dev=2):
    """
    Calculate Bollinger Bands
    Narrow bands = Low volatility = Sideways market
    """
    sma = close.rolling(window=period).mean()
    std = close.rolling(window=period).std()
    upper = sma + (std * std_dev)
    lower = sma - (std * std_dev)
    
    # Calculate band width as percentage
    band_width_pct = ((upper - lower) / sma) * 100
    
    return upper, sma, lower, band_width_pct

# ==========================================================
# NEW: SIDEWAYS MARKET DETECTION
# ==========================================================

def is_sideways_market(df):
    """
    Detect if stock is in sideways/consolidation mode
    Returns: (is_sideways, reason)
    
    Sideways indicators:
    1. Low ADX (< 20) = No clear trend
    2. Narrow Bollinger Bands (< 5% width) = Low volatility
    3. Small price movement (< 3% in 20 days) = Range-bound
    """
    
    if not ENABLE_SIDEWAYS_FILTER:
        return False, "Filter disabled"
    
    reasons = []
    sideways_signals = 0
    
    try:
        # Calculate ADX
        adx = calculate_adx(df, 14)
        current_adx = safe_get_value(adx.iloc[-1])
        
        if not np.isnan(current_adx):
            if current_adx < MIN_ADX_TREND:
                sideways_signals += 1
                reasons.append(f"Low ADX ({current_adx:.1f} < {MIN_ADX_TREND}) - No clear trend")
        
        # Calculate Bollinger Band width
        bb_upper, bb_middle, bb_lower, bb_width_pct = calculate_bollinger_bands(df['Close'])
        current_bb_width = safe_get_value(bb_width_pct.iloc[-1])
        
        if not np.isnan(current_bb_width):
            if current_bb_width < MAX_BB_WIDTH_PCT:
                sideways_signals += 1
                reasons.append(f"Narrow Bollinger Bands ({current_bb_width:.1f}% < {MAX_BB_WIDTH_PCT}%) - Low volatility")
        
        # Calculate 20-day price movement
        close_20d_ago = safe_get_value(df['Close'].iloc[-20])
        current_close = safe_get_value(df['Close'].iloc[-1])
        
        if not np.isnan(close_20d_ago) and not np.isnan(current_close):
            price_movement_pct = abs((current_close - close_20d_ago) / close_20d_ago) * 100
            
            if price_movement_pct < MIN_PRICE_MOVEMENT:
                sideways_signals += 1
                reasons.append(f"Small price movement ({price_movement_pct:.1f}% < {MIN_PRICE_MOVEMENT}%) - Range-bound")
        
        # Consider sideways if 2 or more indicators agree
        if sideways_signals >= 2:
            return True, "; ".join(reasons)
        else:
            return False, "Trending market confirmed"
    
    except Exception as e:
        return False, f"Error checking sideways: {str(e)}"

# ==========================================================
# SIGNAL QUALITY CALCULATOR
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
        else:  # SELL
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
    
    # Supertrend alignment (40 points)
    if direction == 1:  # Uptrend
        score += 40
        # Distance from supertrend
        if not np.isnan(close) and not np.isnan(supertrend):
            distance_pct = ((close - supertrend) / supertrend) * 100
            if distance_pct > 5:
                score += 10
            elif distance_pct > 2:
                score += 5
    
    # RSI momentum (30 points)
    rsi = safe_get_value(df['RSI'].iloc[-1])
    if not np.isnan(rsi):
        if 40 < rsi < 60:
            score += 30
        elif 30 < rsi < 70:
            score += 20
        else:
            score += 10
    
    # MACD trend (30 points)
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
    """Main scanning function with enhanced tracking and sideways filter"""
    
    print(f"\n{'='*80}")
    print("🚀 ENHANCED AGGRESSIVE SUPERTREND SCANNER")
    print(f"Scanning {len(symbols)} symbols...")
    if ENABLE_SIDEWAYS_FILTER:
        print("✅ Sideways market filter: ENABLED")
    print(f"{'='*80}\n")
    
    all_signals = []
    sideways_filtered = 0
    
    for idx, symbol in enumerate(symbols, 1):
        try:
            if SHOW_PROGRESS:
                print(f"[{idx}/{len(symbols)}] Scanning {symbol:8}...", end=" ")
            
            # Download data
            df = yf.download(
                symbol,
                period="6mo",
                interval="1d",
                auto_adjust=True,
                progress=False
            )
            
            if df.empty or len(df) < 50:
                if SHOW_PROGRESS:
                    print(colored("⚠️ Insufficient data", "yellow"))
                continue
            
            df = normalize_dataframe(df)
            
            # Basic filters
            latest_price = safe_get_value(df['Close'].iloc[-1])
            avg_volume = safe_get_value(df['Volume'].tail(20).mean())
            
            if latest_price < MIN_PRICE or avg_volume < MIN_VOLUME:
                if SHOW_PROGRESS:
                    print(colored("⚠️ Filtered", "yellow"))
                continue
            
            # Calculate indicators
            df['ATR'] = calculate_atr(df, ATR_PERIOD)
            df['Supertrend'], df['Direction'] = calculate_supertrend(df, ATR_PERIOD, ATR_MULTIPLIER)
            df['RSI'] = calculate_rsi(df['Close'])
            df['MACD'], df['MACD_Signal'], df['MACD_Hist'] = calculate_macd(df['Close'])
            df['MA20'] = df['Close'].rolling(20).mean()
            
            # Get current values
            current_close = safe_get_value(df['Close'].iloc[-1])
            prev_close = safe_get_value(df['Close'].iloc[-2])
            current_direction = safe_get_value(df['Direction'].iloc[-1])
            prev_direction = safe_get_value(df['Direction'].iloc[-2])
            current_supertrend = safe_get_value(df['Supertrend'].iloc[-1])
            current_rsi = safe_get_value(df['RSI'].iloc[-1])
            current_volume = safe_get_value(df['Volume'].iloc[-1])
            
            # Calculate metrics
            volume_surge = current_volume / avg_volume if avg_volume > 0 else 0
            price_change_pct = ((current_close - prev_close) / prev_close) * 100
            
            signal = None
            quality = 0
            strength = 0
            
            # Detect signals
            if prev_direction == -1 and current_direction == 1:
                # BUY signal detected
                signal = 'BUY'
                
                # NEW: Check for sideways market BEFORE generating signal
                is_sideways, sideways_reason = is_sideways_market(df)
                
                if is_sideways:
                    sideways_filtered += 1
                    if SHOW_PROGRESS:
                        print(colored(f"⚠️ SIDEWAYS MARKET - Signal filtered", "yellow"))
                        print(colored(f"   Reason: {sideways_reason}", "yellow"))
                    continue  # Skip this signal
                
                quality = calculate_signal_quality(df, 'BUY')
                strength = calculate_trend_strength(df)
                
                if SHOW_PROGRESS:
                    print(colored(f"✅ BUY (Q:{quality} S:{strength})", "green"))
            
            elif prev_direction == 1 and current_direction == -1:
                # SELL signal detected
                signal = 'SELL'
                
                # NEW: Check for sideways market
                is_sideways, sideways_reason = is_sideways_market(df)
                
                if is_sideways:
                    sideways_filtered += 1
                    if SHOW_PROGRESS:
                        print(colored(f"⚠️ SIDEWAYS MARKET - Signal filtered", "yellow"))
                        print(colored(f"   Reason: {sideways_reason}", "yellow"))
                    continue  # Skip this signal
                
                quality = calculate_signal_quality(df, 'SELL')
                strength = 95  # SELL signals always high priority
                
                if SHOW_PROGRESS:
                    print(colored(f"🔴 SELL (Q:{quality})", "red"))
            
            elif current_direction == 1:
                # Existing uptrend - monitor
                signal = 'MONITOR'
                quality = calculate_signal_quality(df, 'BUY')
                strength = calculate_trend_strength(df)
                
                if SHOW_PROGRESS:
                    print(colored(f"📊 Monitor (S:{strength})", "cyan"))
            
            else:
                if SHOW_PROGRESS:
                    print(colored("⚪ No signal", "white"))
                continue
            
            # Volume check (only for BUY/SELL, not MONITOR)
            if REQUIRE_VOLUME_SURGE and signal in ['BUY', 'SELL']:
                if volume_surge < MIN_VOLUME_MULTIPLIER:
                    if SHOW_PROGRESS:
                        print(colored(f"  └─ Filtered: Low volume ({volume_surge:.1f}x)", "yellow"))
                    continue
            
            # Quality check
            if quality < MIN_SIGNAL_QUALITY and signal in ['BUY', 'SELL']:
                if SHOW_PROGRESS:
                    print(colored(f"  └─ Filtered: Low quality ({quality}/100)", "yellow"))
                continue
            
            # Calculate position sizing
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
                'date': df.index[-1]
            }
            
            all_signals.append(signal_data)
            
        except Exception as e:
            if SHOW_PROGRESS:
                print(colored(f"❌ Error: {str(e)[:50]}", "red"))
            continue
    
    # Print sideways filter summary
    if ENABLE_SIDEWAYS_FILTER and sideways_filtered > 0:
        print(f"\n⚠️  Sideways market filter removed {sideways_filtered} false signals")
    
    return all_signals

# ==========================================================
# ENHANCED REPORT GENERATOR
# ==========================================================

def generate_report(signals, previous_report_file=None):
    """Generate enhanced report with tracking"""
    
    report = []
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Extract previous positions
    previous_positions = extract_positions_from_report(previous_report_file)
    
    # Track changes
    disappeared, weakened, strength_alerts = track_disappeared_signals(previous_positions, signals)
    
    # Separate signals
    buy_signals = [s for s in signals if s['signal'] == 'BUY']
    sell_signals = [s for s in signals if s['signal'] == 'SELL']
    monitor_signals = [s for s in signals if s['signal'] == 'MONITOR']
    
    # Sort
    buy_signals.sort(key=lambda x: x['quality'], reverse=True)
    sell_signals.sort(key=lambda x: x['quality'], reverse=True)
    monitor_signals.sort(key=lambda x: x['strength'], reverse=True)
    
    # Header
    report.append("="*80)
    report.append("📊 ENHANCED AGGRESSIVE SUPERTREND SCANNER REPORT")
    report.append(f"Generated: {timestamp}")
    report.append(f"Total Signals: {len(buy_signals) + len(sell_signals)}")
    if ENABLE_SIDEWAYS_FILTER:
        report.append("✅ Sideways Market Filter: ACTIVE")
    report.append("="*80)
    
    # TRACKING SECTION
    if disappeared or weakened or strength_alerts:
        report.append("\n⚠️  SIGNAL CHANGES SINCE LAST SCAN")
        report.append("-"*80)
        
        if disappeared:
            report.append(f"\n🔴 DISAPPEARED SIGNALS ({len(disappeared)}):")
            for item in disappeared:
                report.append(f"\n{item['symbol']}:")
                report.append(f"  Previous Strength: {item['prev_strength']}/100")
                report.append(f"  Status: {item['status']}")
                report.append(f"  Reason: {item['reason']}")
                report.append(f"  ⚠️  ACTION: Check position manually - trend may be reversing!")
        
        if weakened:
            report.append(f"\n⚠️  WEAKENED SIGNALS ({len(weakened)}):")
            for item in weakened:
                report.append(f"\n{item['symbol']}: Strength dropped {item['drop']} points")
                report.append(f"  Was: {item['prev_strength']}/100 → Now: {item['curr_strength']}/100")
                report.append(f"  Signal: {item['signal_type']}")
                report.append(f"  ⚠️  ACTION: Consider tightening stop loss")
        
        if strength_alerts:
            report.append(f"\n🔔 STRENGTH ALERTS ({len(strength_alerts)}):")
            for item in strength_alerts:
                report.append(f"\n{item['symbol']}: Fell below {ALERT_STRENGTH_THRESHOLD}% threshold")
                report.append(f"  Was: {item['prev_strength']}/100 → Now: {item['curr_strength']}/100")
                report.append(f"  Signal: {item['signal_type']}")
                report.append(f"  ⚠️  ACTION: Monitor closely for exit signals")
        
        report.append("\n" + "="*80)
    
    # SELL SIGNALS
    if sell_signals:
        report.append("\n🔥 IMMEDIATE ACTION REQUIRED")
        report.append("-"*80)
        
        for sig in sell_signals:
            report.append(f"\n{'█'*80}")
            report.append(f"🎯 {sig['symbol']}: SELL ⭐ STRENGTH: {sig['strength']}% | QUALITY: {sig['quality']}/100")
            report.append(f"{'█'*80}")
            report.append(f"\n💰 CURRENT PRICE: ${sig['price']:.2f} ({sig['price_change_pct']:+.2f}% today)")
            report.append(f"📊 Volume: {sig['avg_volume']:,.0f} avg | {sig['volume_surge']:.1f}x surge | RSI: {sig['rsi']:.1f}")
            report.append(f"\n{'-'*80}")
            report.append(f"📝 NOTES:")
            report.append(f"   ⚠️ SUPERTREND SELL SIGNAL - Trend reversed to DOWN")
            report.append(f"   Exit all positions in {sig['symbol']}")
            report.append(f"   Price: ${sig['price']:.2f}")
            report.append(f"   Supertrend: ${sig['supertrend']:.2f}")
            report.append("")
    
    # BUY SIGNALS
    if buy_signals:
        report.append("\n🎯 BUY OPPORTUNITIES")
        report.append("-"*80)
        
        for sig in buy_signals:
            report.append(f"\n{'█'*80}")
            report.append(f"🎯 {sig['symbol']}: BUY ⭐ QUALITY: {sig['quality']}/100 | STRENGTH: {sig['strength']}/100")
            report.append(f"{'█'*80}")
            report.append(f"\n💰 ENTRY: ${sig['price']:.2f} ({sig['price_change_pct']:+.2f}% today)")
            report.append(f"📊 Volume: {sig['avg_volume']:,.0f} avg | {sig['volume_surge']:.1f}x surge | RSI: {sig['rsi']:.1f}")
            
            if sig['shares'] > 0:
                report.append(f"\n📋 POSITION SIZING:")
                report.append(f"   • Buy {sig['shares']} shares = ${sig['position_value']:,.0f} position")
                report.append(f"   • Stop Loss: ${sig['stop_loss']:.2f} (at Supertrend)")
                report.append(f"   • Risk: ${abs(sig['price'] - sig['stop_loss']) * sig['shares']:,.0f} (1% of account)")
            
            report.append("")
    
    # MONITOR POSITIONS - Enhanced with strength categories
    if monitor_signals:
        report.append("\n📌 POSITIONS TO MONITOR")
        report.append("-"*80)
        
        # Categorize by strength
        strong = [s for s in monitor_signals if s['strength'] >= MIN_MONITOR_STRENGTH]
        weakening = [s for s in monitor_signals if 50 <= s['strength'] < MIN_MONITOR_STRENGTH]
        weak = [s for s in monitor_signals if s['strength'] < 50]
        
        if strong:
            report.append(f"\n💪 STRONG POSITIONS (Strength ≥ {MIN_MONITOR_STRENGTH}):")
            for sig in strong:
                report.append(f"\n{sig['symbol']}: Price ${sig['price']:.2f} | Strength: {sig['strength']}/100")
                report.append(f"  📈 In uptrend")
                report.append(f"  Strength: {sig['strength']}/100")
                report.append(f"  📋 ACTION PLAN IF HOLDING:")
                report.append(f"    Current Price: ${sig['price']:.2f}")
                report.append(f"    Support: ${sig['stop_loss']:.2f}")
                
                # Calculate position from support
                gain_from_support = ((sig['price'] - sig['stop_loss']) / sig['stop_loss']) * 100
                if gain_from_support > 10:
                    report.append(f"    Status: Strong move (+{gain_from_support:.1f}%)")
                elif gain_from_support > 5:
                    report.append(f"    Status: Approaching Tier 1 (+{gain_from_support:.1f}%)")
                else:
                    report.append(f"    Status: Early stage (+{gain_from_support:.1f}%)")
        
        if weakening:
            report.append(f"\n⚠️  WEAKENING POSITIONS (Strength {50}-{MIN_MONITOR_STRENGTH-1}):")
            for sig in weakening:
                report.append(f"\n{sig['symbol']}: Price ${sig['price']:.2f} | Strength: {sig['strength']}/100 ⚠️")
                report.append(f"  📉 Trend weakening but still above Supertrend")
                report.append(f"  🔔 ALERT: Monitor closely - consider tightening stops")
                report.append(f"  Current Stop: ${sig['stop_loss']:.2f}")
                report.append(f"  RSI: {sig['rsi']:.1f}")
        
        if weak:
            report.append(f"\n🔴 WEAK POSITIONS (Strength < 50):")
            for sig in weak:
                report.append(f"\n{sig['symbol']}: Price ${sig['price']:.2f} | Strength: {sig['strength']}/100 🔴")
                report.append(f"  ⚠️  CRITICAL: Very weak trend - prepare to exit")
                report.append(f"  Consider exiting or setting very tight stop at ${sig['stop_loss']:.2f}")
                report.append(f"  RSI: {sig['rsi']:.1f}")
    
    # Summary
    report.append(f"\n{'='*80}")
    report.append(f"\n📊 SUMMARY: {len(buy_signals)} BUY signals | {len(sell_signals)} SELL signals")
    if disappeared:
        report.append(f"⚠️  {len(disappeared)} signals disappeared since last scan")
    if weakened:
        report.append(f"⚠️  {len(weakened)} signals weakened significantly")
    report.append("="*80)
    
    return "\n".join(report), signals

# ==========================================================
# EMAIL NOTIFICATION
# ==========================================================

def send_email_notification(report_text, signals):
    """Send email with report"""
    
    if not ENABLE_EMAIL:
        print("📧 Email disabled")
        return
    
    try:
        print("\n📧 Preparing email...")
        
        ensure_logs_directory()
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = ", ".join(EMAIL_TO)
        
        buy_count = len([s for s in signals if s['signal'] == 'BUY'])
        sell_count = len([s for s in signals if s['signal'] == 'SELL'])
        
        subject = f"🚀 Supertrend: {buy_count} BUY, {sell_count} SELL - {datetime.now().strftime('%Y-%m-%d')}"
        msg['Subject'] = subject
        
        body = f"""Enhanced Aggressive Supertrend Scanner
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY:
- BUY Signals: {buy_count}
- SELL Signals: {sell_count}

✅ Sideways Market Filter: {'ACTIVE' if ENABLE_SIDEWAYS_FILTER else 'DISABLED'}

Full report attached.

⚠️ This is for informational purposes only.
"""
        
        msg.attach(MIMEText(body, 'plain'))
        
        # Attach report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filepath = os.path.join('logs', f'aggressive_report_{timestamp}.txt')
        
        with open(report_filepath, 'w') as f:
            f.write(report_text)
        
        filename_only = os.path.basename(report_filepath)
        
        with open(report_filepath, 'rb') as f:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename={filename_only}')
            msg.attach(part)
        
        # Send
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        server.quit()
        
        print(f"✅ Email sent to {', '.join(EMAIL_TO)}")
        print(f"✅ Report saved: {report_filepath}")
        
    except Exception as e:
        print(f"❌ Email failed: {str(e)}")

# ==========================================================
# SAVE TO CSV
# ==========================================================

def save_to_csv(signals):
    """Save signals to CSV"""
    
    ensure_logs_directory()
    
    if not signals:
        return
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    df = pd.DataFrame(signals)
    csv_file = os.path.join('logs', f'aggressive_supertrend_signals_{timestamp}.csv')
    df.to_csv(csv_file, index=False)
    
    print(f"✅ Signals saved to: {csv_file}")

# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("🚀 ENHANCED AGGRESSIVE SUPERTREND SCANNER v2.0")
    print("With Sideways Market Filter & Auto Log Cleanup")
    print("="*80 + "\n")
    
    ensure_logs_directory()
    
    # Clean up old logs first
    cleanup_old_logs()
    
    # Load symbols
    symbols = load_symbols()
    
    if not symbols:
        print("❌ No symbols loaded. Check CSV files.")
        exit()
    
    print(f"✓ Loaded {len(symbols)} symbols\n")
    
    # Find previous report
    previous_report = get_latest_report_file()
    if previous_report:
        print(f"✓ Found previous report: {os.path.basename(previous_report)}")
        print("  → Will track signal changes\n")
    else:
        print("⚠️  No previous report found")
        print("  → This is the first scan (no change tracking)\n")
    
    # Run scan
    signals = scan_stocks(symbols)
    
    # Generate report with tracking
    report_text, all_signals = generate_report(signals, previous_report)
    
    # Print report
    print("\n" + report_text)
    
    # Save to CSV
    save_to_csv(all_signals)
    
    # Send email
    send_email_notification(report_text, all_signals)
    
    print("\n✅ Scan complete!\n")
