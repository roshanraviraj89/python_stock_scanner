import yfinance as yf
import pandas as pd
import numpy as np
from termcolor import colored
import warnings
import logging
from datetime import datetime, timedelta
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import os

warnings.filterwarnings('ignore')
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

# ==========================================================
# ENHANCED SETTINGS
# ==========================================================

# RSI Settings
RSI_LENGTH = 14
DAILY_RSI_LOW = 30
DAILY_RSI_HIGH = 70
WEEKLY_RSI_MAX = 50
WEEKLY_RSI_MIN = 25

# Moving Averages
MA_LENGTH = 40
DAILY_MA_20 = 20

# Advanced Filters (RELAXED for more signals)
MIN_VOLUME = 300000        # REDUCED from 500k
MIN_PRICE = 5.0
MAX_ATR_PERCENT = 12.0     # INCREASED from 10
REQUIRE_VOLUME_SURGE = True
VOLUME_SURGE_MIN = 1.1     # REDUCED from 1.2

# Signal Quality Scoring
ENABLE_SIGNAL_SCORING = True
MIN_SIGNAL_SCORE = 50      # REDUCED from 60

# Position Sizing
SUGGEST_POSITION_SIZING = True
DEFAULT_ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01

# Progress Display
SHOW_DETAILED_PROGRESS = True  # Show what's happening for each symbol
SHOW_FILTER_REASONS = True     # Show why symbols are filtered

# Email Configuration
ENABLE_EMAIL = True  # Set to True to enable email notifications
EMAIL_FROM = "roshanraviraj89@gmail.com"  # Your Gmail address
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"  # Gmail App Password (NOT regular password)
EMAIL_TO = ["roshanraviraj89@gmail.com", "roshanraviraj@yahoo.com"]  # List of recipients
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# CSV Files
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def ensure_logs_directory():
    """Create logs directory if it doesn't exist"""
    if not os.path.exists('logs'):
        os.makedirs('logs')
        print("✅ Created 'logs' directory")

def normalize_dataframe(df):
    """Normalize DataFrame to handle MultiIndex columns from yfinance"""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    return df

def safe_get_value(series_or_value):
    """Safely extract scalar value from Series or return value as-is"""
    if isinstance(series_or_value, pd.Series):
        if len(series_or_value) > 0:
            return float(series_or_value.iloc[0])
        else:
            return np.nan
    else:
        return float(series_or_value)

def print_progress(symbol, current, total, status, details=""):
    """Print formatted progress with details"""
    percentage = (current / total) * 100
    bar_length = 30
    filled = int(bar_length * current / total)
    bar = '█' * filled + '░' * (bar_length - filled)
    
    # Color code based on status
    if status == "BUY" or status == "SELL":
        color = "green"
        emoji = "✅"
    elif status == "FILTERED":
        color = "yellow"
        emoji = "⚠️ "
    elif status == "SKIPPED":
        color = "red"
        emoji = "❌"
    else:
        color = "white"
        emoji = "⚪"
    
    message = f"[{current}/{total}] {bar} {percentage:5.1f}% | {emoji} {symbol:8} | {status:12}"
    
    if details:
        message += f" | {details}"
    
    print(colored(message, color))

# ==========================================================
# LOAD SYMBOLS
# ==========================================================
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
# TECHNICAL INDICATORS
# ==========================================================

def rma(series, length):
    """Wilder's RMA"""
    rma_series = pd.Series(index=series.index, dtype="float64")
    rma_series.iloc[:length] = np.nan
    
    if len(series) <= length:
        return rma_series
    
    rma_series.iloc[length] = series.iloc[:length].mean()
    for i in range(length + 1, len(series)):
        rma_series.iloc[i] = (rma_series.iloc[i - 1] * (length - 1) + series.iloc[i]) / length
    
    return rma_series

def calculate_rsi(close, length=14):
    """Calculate RSI"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_atr(df, length=14):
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
    atr = pd.Series(tr, index=df.index).rolling(window=length).mean()
    return atr

def calculate_macd(close):
    """Calculate MACD"""
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram

def calculate_support_resistance(df, window=20):
    """Identify recent support and resistance levels"""
    high_roll = df['High'].rolling(window=window).max()
    low_roll = df['Low'].rolling(window=window).min()
    support = safe_get_value(low_roll.iloc[-1])
    resistance = safe_get_value(high_roll.iloc[-1])
    return support, resistance

# ==========================================================
# SIGNAL QUALITY SCORING
# ==========================================================

def score_signal(df_daily, df_weekly, signal_type='buy'):
    """Score signal quality from 0-100"""
    score = 0
    reasons = []
    
    try:
        latest_daily = df_daily.iloc[-1]
        latest_weekly = df_weekly.iloc[-1]
        
        weekly_rsi = safe_get_value(latest_weekly['RSI'])
        weekly_close = safe_get_value(latest_weekly['Close'])
        weekly_ma40 = safe_get_value(latest_weekly['MA40'])
        daily_close = safe_get_value(latest_daily['Close'])
        daily_ma20 = safe_get_value(latest_daily['MA20'])
        daily_volume = safe_get_value(latest_daily['Volume'])
        macd_hist = safe_get_value(latest_daily['MACD_Hist'])
        daily_atr = safe_get_value(latest_daily['ATR'])
        daily_support = safe_get_value(latest_daily['Support'])
        
        prev_macd_hist = safe_get_value(df_daily['MACD_Hist'].iloc[-2])
        avg_volume = df_daily['Volume'].tail(20).mean()
        
        # WEEKLY FACTORS (40 points)
        if not np.isnan(weekly_rsi):
            if signal_type == 'buy':
                if weekly_rsi < 30:
                    score += 20
                    reasons.append("Weekly RSI extremely oversold")
                elif weekly_rsi < 40:
                    score += 15
                    reasons.append("Weekly RSI oversold")
                elif weekly_rsi < 50:
                    score += 10
                    reasons.append("Weekly RSI neutral")
        
        if not np.isnan(weekly_close) and not np.isnan(weekly_ma40):
            if weekly_close > weekly_ma40:
                score += 20
                reasons.append("Above 40-week MA (uptrend)")
            elif weekly_close > weekly_ma40 * 0.95:
                score += 10
                reasons.append("Near 40-week MA")
        
        # DAILY FACTORS (40 points)
        if not np.isnan(daily_volume) and not np.isnan(avg_volume):
            volume_surge = daily_volume / avg_volume
            if volume_surge > 1.5:
                score += 15
                reasons.append(f"Strong volume surge ({volume_surge:.1f}x)")
            elif volume_surge > 1.2:
                score += 10
                reasons.append(f"Volume surge ({volume_surge:.1f}x)")
            elif volume_surge > 1.0:
                score += 5
        
        if not np.isnan(macd_hist) and not np.isnan(prev_macd_hist):
            if signal_type == 'buy':
                if macd_hist > 0 and macd_hist > prev_macd_hist:
                    score += 15
                    reasons.append("MACD bullish and rising")
                elif macd_hist > prev_macd_hist:
                    score += 10
                    reasons.append("MACD turning bullish")
        
        if not np.isnan(daily_close) and not np.isnan(daily_ma20):
            if daily_close > daily_ma20:
                score += 10
                reasons.append("Above 20-day MA")
            elif daily_close > daily_ma20 * 0.98:
                score += 5
        
        # RISK FACTORS (20 points)
        if not np.isnan(daily_atr) and not np.isnan(daily_close):
            atr_pct = (daily_atr / daily_close) * 100
            if atr_pct < 3:
                score += 10
                reasons.append("Low volatility")
            elif atr_pct < 5:
                score += 5
                reasons.append("Moderate volatility")
        
        if signal_type == 'buy':
            if not np.isnan(daily_close) and not np.isnan(daily_support):
                dist_from_support = ((daily_close - daily_support) / daily_close) * 100
                if abs(dist_from_support) < 2:
                    score += 10
                    reasons.append("Near support level")
                elif abs(dist_from_support) < 5:
                    score += 5
    
    except Exception as e:
        score = 0
        reasons = ["Error calculating score"]
    
    return score, reasons

# ==========================================================
# ENHANCED SCANNER WITH DETAILED PROGRESS
# ==========================================================

def scan_stocks(symbols):
    """Enhanced scanner with detailed progress tracking"""
    
    print("\n" + "="*80)
    print("ENHANCED MTF RSI SCANNER WITH DETAILED PROGRESS")
    print(f"Scanning {len(symbols)} symbols...")
    print("="*80 + "\n")
    
    buy_signals = []
    sell_signals = []
    processed = 0
    skipped = 0
    filtered = 0
    
    # Track filter reasons
    filter_stats = {
        'insufficient_data': 0,
        'low_price': 0,
        'low_volume': 0,
        'weekly_rsi_range': 0,
        'below_40w_ma': 0,
        'high_volatility': 0,
        'no_volume_surge': 0,
        'low_signal_score': 0,
        'no_rsi_cross': 0
    }
    
    total = len(symbols)
    
    for idx, symbol in enumerate(symbols, 1):
        try:
            # Handle ticker formatting
            symbol_yf = symbol if symbol.endswith('.L') else symbol.replace('.', '-')
            
            # Download data
            if SHOW_DETAILED_PROGRESS:
                print(f"\n[{idx}/{total}] 📥 Downloading {symbol}...", end=" ")
            
            df_daily = yf.download(
                symbol_yf,
                period="1y",
                interval="1d",
                auto_adjust=True,
                progress=False
            )
            
            # Check 1: Sufficient data
            if df_daily.empty or len(df_daily) < 100:
                filter_stats['insufficient_data'] += 1
                if SHOW_FILTER_REASONS:
                    print_progress(symbol, idx, total, "FILTERED", 
                                 f"Insufficient data ({len(df_daily)} days)")
                skipped += 1
                continue
            
            # Normalize DataFrame
            df_daily = normalize_dataframe(df_daily)
            
            if SHOW_DETAILED_PROGRESS:
                print("✓ Data downloaded")
                print(f"    └─ Calculating indicators...", end=" ")
            
            # Extract basic values
            latest_price = safe_get_value(df_daily['Close'].iloc[-1])
            avg_volume = df_daily['Volume'].tail(20).mean()
            
            if np.isnan(latest_price) or np.isnan(avg_volume):
                filter_stats['insufficient_data'] += 1
                if SHOW_FILTER_REASONS:
                    print_progress(symbol, idx, total, "FILTERED", "Invalid price/volume data")
                skipped += 1
                continue
            
            # Check 2: Minimum price
            if latest_price < MIN_PRICE:
                filter_stats['low_price'] += 1
                if SHOW_FILTER_REASONS:
                    print_progress(symbol, idx, total, "FILTERED", 
                                 f"Price ${latest_price:.2f} < ${MIN_PRICE}")
                filtered += 1
                continue
            
            # Check 3: Minimum volume
            if avg_volume < MIN_VOLUME:
                filter_stats['low_volume'] += 1
                if SHOW_FILTER_REASONS:
                    print_progress(symbol, idx, total, "FILTERED", 
                                 f"Volume {avg_volume:,.0f} < {MIN_VOLUME:,.0f}")
                filtered += 1
                continue
            
            # Calculate weekly data
            df_weekly = df_daily.resample("W-FRI").agg({
                'Open': 'first',
                'High': 'max',
                'Low': 'min',
                'Close': 'last',
                'Volume': 'sum'
            })
            
            df_weekly['RSI'] = calculate_rsi(df_weekly['Close'], RSI_LENGTH)
            df_weekly['MA40'] = df_weekly['Close'].rolling(MA_LENGTH).mean()
            
            # Calculate daily indicators
            df_daily['RSI'] = calculate_rsi(df_daily['Close'], RSI_LENGTH)
            df_daily['MA20'] = df_daily['Close'].rolling(DAILY_MA_20).mean()
            df_daily['ATR'] = calculate_atr(df_daily, 14)
            
            macd, macd_signal, macd_hist = calculate_macd(df_daily['Close'])
            df_daily['MACD'] = macd
            df_daily['MACD_Signal'] = macd_signal
            df_daily['MACD_Hist'] = macd_hist
            
            support, resistance = calculate_support_resistance(df_daily, 20)
            df_daily['Support'] = support
            df_daily['Resistance'] = resistance
            
            if SHOW_DETAILED_PROGRESS:
                print("✓")
            
            # Extract weekly values
            latest_weekly = df_weekly.iloc[-1]
            weekly_rsi = safe_get_value(latest_weekly['RSI'])
            weekly_close = safe_get_value(latest_weekly['Close'])
            weekly_ma40 = safe_get_value(latest_weekly['MA40'])
            
            if np.isnan(weekly_rsi) or np.isnan(weekly_ma40):
                filter_stats['insufficient_data'] += 1
                if SHOW_FILTER_REASONS:
                    print_progress(symbol, idx, total, "FILTERED", "Insufficient weekly data")
                skipped += 1
                continue
            
            # Check 4: Weekly RSI range
            if weekly_rsi < WEEKLY_RSI_MIN or weekly_rsi > WEEKLY_RSI_MAX:
                filter_stats['weekly_rsi_range'] += 1
                if SHOW_FILTER_REASONS:
                    print_progress(symbol, idx, total, "FILTERED", 
                                 f"Weekly RSI {weekly_rsi:.1f} outside {WEEKLY_RSI_MIN}-{WEEKLY_RSI_MAX}")
                filtered += 1
                continue
            
            # Check 5: Price vs 40-week MA
            if weekly_close < weekly_ma40 * 0.90:
                filter_stats['below_40w_ma'] += 1
                if SHOW_FILTER_REASONS:
                    pct_below = ((weekly_ma40 - weekly_close) / weekly_ma40) * 100
                    print_progress(symbol, idx, total, "FILTERED", 
                                 f"{pct_below:.1f}% below 40-week MA (weak trend)")
                filtered += 1
                continue
            
            # Check 6: ATR volatility
            latest_atr = safe_get_value(df_daily['ATR'].iloc[-1])
            if not np.isnan(latest_atr):
                atr_pct = (latest_atr / latest_price) * 100
                if atr_pct > MAX_ATR_PERCENT:
                    filter_stats['high_volatility'] += 1
                    if SHOW_FILTER_REASONS:
                        print_progress(symbol, idx, total, "FILTERED", 
                                     f"High volatility (ATR {atr_pct:.1f}% > {MAX_ATR_PERCENT}%)")
                    filtered += 1
                    continue
            else:
                atr_pct = 0
            
            # Get RSI values
            prev_rsi = safe_get_value(df_daily['RSI'].iloc[-2])
            curr_rsi = safe_get_value(df_daily['RSI'].iloc[-1])
            
            if np.isnan(prev_rsi) or np.isnan(curr_rsi):
                filter_stats['insufficient_data'] += 1
                if SHOW_FILTER_REASONS:
                    print_progress(symbol, idx, total, "FILTERED", "Invalid RSI data")
                skipped += 1
                continue
            
            # Check for signals
            signal_found = False
            
            # BUY SIGNAL
            if prev_rsi < DAILY_RSI_LOW and curr_rsi > DAILY_RSI_LOW:
                
                if SHOW_DETAILED_PROGRESS:
                    print(f"    └─ 🎯 RSI crossed above {DAILY_RSI_LOW} ({prev_rsi:.1f} → {curr_rsi:.1f})")
                
                # Check volume surge
                if REQUIRE_VOLUME_SURGE:
                    current_volume = safe_get_value(df_daily['Volume'].iloc[-1])
                    volume_surge = current_volume / avg_volume
                    
                    if volume_surge < VOLUME_SURGE_MIN:
                        filter_stats['no_volume_surge'] += 1
                        if SHOW_FILTER_REASONS:
                            print_progress(symbol, idx, total, "FILTERED", 
                                         f"No volume surge ({volume_surge:.2f}x < {VOLUME_SURGE_MIN}x)")
                        filtered += 1
                        continue
                else:
                    volume_surge = 1.0
                
                # Calculate signal score
                if ENABLE_SIGNAL_SCORING:
                    score, reasons = score_signal(df_daily, df_weekly, 'buy')
                    
                    if SHOW_DETAILED_PROGRESS:
                        print(f"    └─ 📊 Signal quality score: {score}/100")
                    
                    if score < MIN_SIGNAL_SCORE:
                        filter_stats['low_signal_score'] += 1
                        if SHOW_FILTER_REASONS:
                            print_progress(symbol, idx, total, "FILTERED", 
                                         f"Low quality score ({score}/100 < {MIN_SIGNAL_SCORE})")
                        filtered += 1
                        continue
                else:
                    score = 0
                    reasons = []
                
                # Calculate position sizing
                if SUGGEST_POSITION_SIZING:
                    stop_loss = support
                    risk_per_share = latest_price - stop_loss
                    if risk_per_share > 0:
                        risk_amount = DEFAULT_ACCOUNT_SIZE * RISK_PER_TRADE
                        shares = int(risk_amount / risk_per_share)
                        position_value = shares * latest_price
                    else:
                        shares = 0
                        position_value = 0
                else:
                    shares = 0
                    position_value = 0
                    stop_loss = support
                
                buy_signals.append({
                    'symbol': symbol,
                    'signal_type': 'BUY',
                    'price': latest_price,
                    'daily_rsi': curr_rsi,
                    'weekly_rsi': weekly_rsi,
                    'volume_surge': volume_surge,
                    'atr_pct': atr_pct,
                    'score': score,
                    'reasons': reasons,
                    'stop_loss': stop_loss,
                    'target': latest_price + (latest_price - stop_loss) * 2,
                    'shares': shares,
                    'position_value': position_value,
                    'support': support,
                    'resistance': resistance,
                    'date': df_daily.index[-1].date()
                })
                
                signal_found = True
                print_progress(symbol, idx, total, "BUY", 
                             f"RSI {curr_rsi:.1f} | Score {score}/100 | Price ${latest_price:.2f}")
            
            # SELL SIGNAL
            elif prev_rsi > DAILY_RSI_HIGH and curr_rsi < DAILY_RSI_HIGH:
                
                if weekly_rsi > 60:
                    
                    if SHOW_DETAILED_PROGRESS:
                        print(f"    └─ 🎯 RSI crossed below {DAILY_RSI_HIGH} ({prev_rsi:.1f} → {curr_rsi:.1f})")
                    
                    current_volume = safe_get_value(df_daily['Volume'].iloc[-1])
                    volume_surge = current_volume / avg_volume
                    
                    if ENABLE_SIGNAL_SCORING:
                        score, reasons = score_signal(df_daily, df_weekly, 'sell')
                        
                        if score < MIN_SIGNAL_SCORE:
                            filter_stats['low_signal_score'] += 1
                            if SHOW_FILTER_REASONS:
                                print_progress(symbol, idx, total, "FILTERED", 
                                             f"Low SELL score ({score}/100)")
                            filtered += 1
                            continue
                    else:
                        score = 0
                        reasons = []
                    
                    sell_signals.append({
                        'symbol': symbol,
                        'signal_type': 'SELL',
                        'price': latest_price,
                        'daily_rsi': curr_rsi,
                        'weekly_rsi': weekly_rsi,
                        'volume_surge': volume_surge,
                        'score': score,
                        'reasons': reasons,
                        'resistance': resistance,
                        'date': df_daily.index[-1].date()
                    })
                    
                    signal_found = True
                    print_progress(symbol, idx, total, "SELL", 
                                 f"RSI {curr_rsi:.1f} | Score {score}/100 | Price ${latest_price:.2f}")
            
            if not signal_found:
                filter_stats['no_rsi_cross'] += 1
                if SHOW_DETAILED_PROGRESS:
                    print_progress(symbol, idx, total, "NO SIGNAL", 
                                 f"RSI {curr_rsi:.1f} (no cross)")
            
            processed += 1
            
        except Exception as e:
            error_msg = str(e).lower()
            if "no data found" not in error_msg and "possibly delisted" not in error_msg:
                if SHOW_DETAILED_PROGRESS:
                    print_progress(symbol, idx, total, "ERROR", str(e)[:50])
            skipped += 1
    
    # Print detailed summary
    print(f"\n{'='*80}")
    print(f"DETAILED SCAN SUMMARY")
    print(f"{'='*80}")
    print(f"\n📊 OVERALL STATISTICS:")
    print(f"  Total symbols scanned: {total}")
    print(f"  Successfully processed: {processed}")
    print(f"  Skipped (errors/no data): {skipped}")
    print(f"  Filtered out: {filtered}")
    print(f"  🟢 BUY signals found: {len(buy_signals)}")
    print(f"  🔴 SELL signals found: {len(sell_signals)}")
    
    print(f"\n🔍 FILTER BREAKDOWN:")
    print(f"  {'Filter Reason':<30} {'Count':>10}")
    print(f"  {'-'*42}")
    for reason, count in sorted(filter_stats.items(), key=lambda x: x[1], reverse=True):
        if count > 0:
            reason_display = reason.replace('_', ' ').title()
            print(f"  {reason_display:<30} {count:>10}")
    
    print(f"\n💡 SUGGESTIONS:")
    if filter_stats['low_volume'] > total * 0.3:
        print(f"  • {filter_stats['low_volume']} stocks filtered for low volume")
        print(f"    → Consider reducing MIN_VOLUME from {MIN_VOLUME:,} to {int(MIN_VOLUME*0.5):,}")
    
    if filter_stats['weekly_rsi_range'] > total * 0.3:
        print(f"  • {filter_stats['weekly_rsi_range']} stocks outside weekly RSI range")
        print(f"    → Consider widening WEEKLY_RSI range ({WEEKLY_RSI_MIN}-{WEEKLY_RSI_MAX})")
    
    if filter_stats['low_signal_score'] > total * 0.2:
        print(f"  • {filter_stats['low_signal_score']} stocks filtered for low quality score")
        print(f"    → Consider reducing MIN_SIGNAL_SCORE from {MIN_SIGNAL_SCORE} to {MIN_SIGNAL_SCORE-10}")
    
    if filter_stats['no_rsi_cross'] > total * 0.5:
        print(f"  • {filter_stats['no_rsi_cross']} stocks had no RSI crossover today")
        print(f"    → This is normal - crossovers happen infrequently")
    
    print(f"{'='*80}\n")
    
    return buy_signals, sell_signals

# ==========================================================
# GENERATE REPORT
# ==========================================================

def generate_report(buy_signals, sell_signals):
    """Generate formatted report"""
    
    report = []
    report.append("="*80)
    report.append("ENHANCED MTF RSI SCANNER REPORT")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("="*80)
    
    if buy_signals:
        buy_signals_sorted = sorted(buy_signals, key=lambda x: x['score'], reverse=True)
        
        report.append("\n🟢 BUY SIGNALS (Ranked by Quality Score)")
        report.append("-"*80)
        
        for sig in buy_signals_sorted:
            report.append(f"\n{sig['symbol']} - BUY @ ${sig['price']:.2f}")
            report.append(f"  Score: {sig['score']}/100 | Daily RSI: {sig['daily_rsi']:.1f} | Weekly RSI: {sig['weekly_rsi']:.1f}")
            report.append(f"  Volume: {sig['volume_surge']:.1f}x | ATR: {sig['atr_pct']:.1f}%")
            
            if sig['shares'] > 0:
                report.append(f"\n  📊 POSITION SIZING:")
                report.append(f"     Buy {sig['shares']} shares = ${sig['position_value']:,.0f} position")
                report.append(f"     Stop Loss: ${sig['stop_loss']:.2f}")
                report.append(f"     Target: ${sig['target']:.2f} (2:1 R/R)")
                report.append(f"     Risk: ${(sig['price'] - sig['stop_loss']) * sig['shares']:,.0f}")
            
            if sig['reasons']:
                report.append(f"\n  💡 REASONS:")
                for reason in sig['reasons']:
                    report.append(f"     • {reason}")
            
            report.append(f"\n  📍 SUPPORT/RESISTANCE:")
            report.append(f"     Support: ${sig['support']:.2f} | Resistance: ${sig['resistance']:.2f}")
            report.append("")
    
    if sell_signals:
        sell_signals_sorted = sorted(sell_signals, key=lambda x: x['score'], reverse=True)
        
        report.append("\n🔴 SELL SIGNALS (Take Profits / Exit Positions)")
        report.append("-"*80)
        
        for sig in sell_signals_sorted:
            report.append(f"\n{sig['symbol']} - SELL @ ${sig['price']:.2f}")
            report.append(f"  Score: {sig['score']}/100 | Daily RSI: {sig['daily_rsi']:.1f} | Weekly RSI: {sig['weekly_rsi']:.1f}")
            report.append(f"  Volume: {sig['volume_surge']:.1f}x")
            
            if sig['reasons']:
                report.append(f"\n  💡 REASONS:")
                for reason in sig['reasons']:
                    report.append(f"     • {reason}")
            report.append("")
    
    if not buy_signals and not sell_signals:
        report.append("\n❌ No signals found today.")
        report.append("\n💡 TIP: RSI crossovers are infrequent. This is normal.")
        report.append("   Try running the scanner daily to catch signals as they occur.")
    
    report.append("\n" + "="*80)
    report.append("DISCLAIMER: This is an automated scanner for informational purposes only.")
    report.append("Always conduct your own research before making trading decisions.")
    report.append("="*80)
    
    return "\n".join(report)

# ==========================================================
# EMAIL NOTIFICATION - FIXED VERSION
# ==========================================================

def send_email_notification(buy_signals, sell_signals, report_text):
    """Send email with scan results - FIXED VERSION"""
    if not ENABLE_EMAIL:
        print("📧 Email notifications disabled")
        return
    
    try:
        print("\n📧 Preparing email notification...")
        
        # Ensure logs directory exists
        ensure_logs_directory()
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = ", ".join(EMAIL_TO)
        
        buy_count = len(buy_signals)
        sell_count = len(sell_signals)
        subject = f"📊 MTF RSI: {buy_count} BUY, {sell_count} SELL - {datetime.now().strftime('%Y-%m-%d')}"
        msg['Subject'] = subject
        
        body = f"""MTF RSI Scanner Results
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- BUY Signals: {buy_count}
- SELL Signals: {sell_count}
"""
        
        if buy_signals:
            body += "\nTOP BUY SIGNALS:\n" + "-" * 40 + "\n"
            for i, sig in enumerate(sorted(buy_signals, key=lambda x: x['score'], reverse=True)[:3], 1):
                body += f"\n{i}. {sig['symbol']} @ ${sig['price']:.2f}\n"
                body += f"   Score: {sig['score']}/100 | RSI: {sig['daily_rsi']:.1f}\n"
                if sig['shares'] > 0:
                    body += f"   Position: {sig['shares']} shares | Stop: ${sig['stop_loss']:.2f}\n"
        
        body += f"\n\nFull report attached.\n\n"
        body += "⚠️ DISCLAIMER: For informational purposes only. Not financial advice."
        
        msg.attach(MIMEText(body, 'plain'))
        
        # Create report file in logs directory - FIXED
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filepath = os.path.join('logs', f'mtf_rsi_report_{timestamp}.txt')
        
        # Save report to file
        with open(report_filepath, 'w') as f:
            f.write(report_text)
        
        print(f"   └─ Report saved to: {report_filepath}")
        
        # Attach the report file - FIXED
        # IMPORTANT: Use only the filename (not the full path) in the attachment header
        filename_only = os.path.basename(report_filepath)
        
        with open(report_filepath, 'rb') as f:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(f.read())
            encoders.encode_base64(part)
            # This is the fix - use only filename, not full path
            part.add_header('Content-Disposition', f'attachment; filename={filename_only}')
            msg.attach(part)
        
        print(f"   └─ Attachment added: {filename_only}")
        
        # Send email
        print(f"   └─ Connecting to {SMTP_SERVER}...")
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        
        print(f"   └─ Logging in...")
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        
        print(f"   └─ Sending email...")
        server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        server.quit()
        
        print(f"\n✅ Email sent successfully to {', '.join(EMAIL_TO)}")
        print(f"✅ Report saved to: {report_filepath}")
        
    except smtplib.SMTPAuthenticationError:
        print(f"\n❌ Email authentication failed!")
        print(f"   Please verify your Gmail App Password is correct.")
        print(f"   Generate a new one at: https://myaccount.google.com/apppasswords")
    except smtplib.SMTPException as e:
        print(f"\n❌ SMTP error: {str(e)}")
        print(f"   Check your internet connection and Gmail settings.")
    except Exception as e:
        print(f"\n❌ Email failed: {str(e)}")
        print(f"   Please check your email configuration:")
        print(f"   - Email: {EMAIL_FROM}")
        print(f"   - SMTP Server: {SMTP_SERVER}:{SMTP_PORT}")
        print(f"   - Password: {'Set (' + str(len(EMAIL_PASSWORD)) + ' chars)' if EMAIL_PASSWORD else 'NOT SET'}")

# ==========================================================
# SAVE TO CSV - FIXED VERSION
# ==========================================================

def save_results_to_csv(buy_signals, sell_signals):
    """Save signals to CSV - FIXED VERSION"""
    
    # Ensure logs directory exists
    ensure_logs_directory()
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    if buy_signals:
        buy_df = pd.DataFrame(buy_signals)
        buy_file = os.path.join('logs', f'mtf_rsi_buy_signals_{timestamp}.csv')
        buy_df.to_csv(buy_file, index=False)
        print(f"✅ BUY signals saved to {buy_file}")
    
    if sell_signals:
        sell_df = pd.DataFrame(sell_signals)
        sell_file = os.path.join('logs', f'mtf_rsi_sell_signals_{timestamp}.csv')
        sell_df.to_csv(sell_file, index=False)
        print(f"✅ SELL signals saved to {sell_file}")

# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("ENHANCED MTF RSI SCANNER")
    print("Multi-Timeframe RSI with Advanced Filtering & Progress Tracking")
    print("="*80 + "\n")
    
    # Ensure logs directory exists at startup
    ensure_logs_directory()
    
    symbols = load_symbols()
    
    if not symbols:
        print("❌ No symbols loaded. Check CSV files.")
        exit()
    
    print(f"✓ Loaded {len(symbols)} symbols\n")
    
    # Run scan
    buy_signals, sell_signals = scan_stocks(symbols)
    
    # Generate report
    report_text = generate_report(buy_signals, sell_signals)
    
    # Print to console
    print("\n" + report_text)
    
    # Save to CSV
    save_results_to_csv(buy_signals, sell_signals)
    
    # Send email
    send_email_notification(buy_signals, sell_signals, report_text)
    
    print("\n✅ Scan complete!\n")