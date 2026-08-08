import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import os
warnings.filterwarnings('ignore')

# ==========================================================
# CONFIGURATION
# ==========================================================
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]
TIMEFRAME = '1d'  # Daily timeframe
LOOKBACK_PERIOD = '6mo'  # How much historical data to fetch

# Supertrend parameters
ATR_PERIOD = 10
ATR_MULTIPLIER = 3.0
USE_ATR = True

# False Signal Filtering Parameters
ENABLE_FILTERING = True
MIN_VOLUME = 500000  # Minimum average daily volume
MIN_PRICE = 5.0  # Minimum stock price (avoid penny stocks)
MAX_ATR_PCT = 10.0  # Maximum ATR% (avoid extremely volatile stocks)
MIN_RSI_DIVERGENCE = 5  # Minimum RSI change for confirmation
REQUIRE_VOLUME_CONFIRMATION = True  # Require volume surge for signals
MIN_LIQUIDITY_SCORE = 30  # Minimum liquidity score (0-100)

# Email Configuration
ENABLE_EMAIL = True  # Set to True to enable email notifications
EMAIL_FROM = "roshanraviraj89@gmail.com"  # Your Gmail address
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"  # Gmail App Password (NOT regular password)
EMAIL_TO = ["roshanraviraj89@gmail.com", "roshanraviraj@yahoo.com"]  # List of recipients
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# ==========================================================
# LOAD SYMBOLS FROM CSV FILES
# ==========================================================
def load_symbols_from_csv(csv_files):
    """
    Load stock symbols from multiple CSV files
    """
    symbols = []
    
    for file in csv_files:
        try:
            print(f"Loading symbols from {file}...")
            df = pd.read_csv(file)
            
            # Check if 'symbol' column exists
            if 'symbol' not in df.columns:
                print(f"  ⚠️  Warning: 'symbol' column not found in {file}")
                for col in ['Symbol', 'SYMBOL', 'ticker', 'Ticker', 'TICKER']:
                    if col in df.columns:
                        df.rename(columns={col: 'symbol'}, inplace=True)
                        print(f"  ✓ Using '{col}' column instead")
                        break
            
            file_symbols = df["symbol"].dropna().astype(str).str.strip().tolist()
            symbols.extend(file_symbols)
            print(f"  ✓ Loaded {len(file_symbols)} symbols from {file}")
            
        except FileNotFoundError:
            print(f"  ❌ Warning: {file} not found, skipping...")
        except Exception as e:
            print(f"  ❌ Error reading {file}: {str(e)}")
    
    symbols = list(set([s.upper() for s in symbols if s and len(s) > 0]))
    print(f"\n✓ Total unique symbols loaded: {len(symbols)}\n")
    return symbols


class ImprovedSupertrendScanner:
    """
    Enhanced Supertrend scanner with false signal filtering
    """
    
    def __init__(self, atr_period=10, atr_multiplier=3.0, use_atr=True):
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_atr = use_atr
        self.filtered_count = 0
    
    def normalize_dataframe(self, df):
        """Normalize DataFrame to handle MultiIndex columns from yfinance"""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        df = df.loc[:, ~df.columns.duplicated()]
        return df
    
    def calculate_atr(self, df):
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
        atr = pd.Series(tr, index=df.index).rolling(window=self.atr_period).mean()
        return atr
    
    def calculate_supertrend(self, df):
        """Calculate Supertrend indicator"""
        df = df.copy()
        df = self.normalize_dataframe(df)
        
        src = (df['High'] + df['Low']) / 2
        atr = self.calculate_atr(df)
        
        up = src - (self.atr_multiplier * atr)
        dn = src + (self.atr_multiplier * atr)
        
        up_values = up.values.copy()
        dn_values = dn.values.copy()
        trend = np.ones(len(df), dtype=int)
        supertrend = np.zeros(len(df))
        
        close_values = df['Close'].values
        
        for i in range(1, len(df)):
            if close_values[i-1] > up_values[i-1]:
                up_values[i] = max(up_values[i], up_values[i-1])
            
            if close_values[i-1] < dn_values[i-1]:
                dn_values[i] = min(dn_values[i], dn_values[i-1])
            
            if trend[i-1] == -1 and close_values[i] > dn_values[i-1]:
                trend[i] = 1
            elif trend[i-1] == 1 and close_values[i] < up_values[i-1]:
                trend[i] = -1
            else:
                trend[i] = trend[i-1]
            
            if trend[i] == 1:
                supertrend[i] = up_values[i]
            else:
                supertrend[i] = dn_values[i]
        
        df['up'] = up_values
        df['dn'] = dn_values
        df['trend'] = trend
        df['supertrend'] = supertrend
        df['atr'] = atr
        
        df['buy_signal'] = False
        df['sell_signal'] = False
        
        for i in range(1, len(df)):
            if trend[i] == 1 and trend[i-1] == -1:
                df.iloc[i, df.columns.get_loc('buy_signal')] = True
            elif trend[i] == -1 and trend[i-1] == 1:
                df.iloc[i, df.columns.get_loc('sell_signal')] = True
        
        return df
    
    def add_early_warning_signals(self, df):
        """Add early warning indicators with enhanced filtering"""
        df = df.copy()
        
        # 1. RSI (14-period)
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        df['rsi'].fillna(50, inplace=True)
        
        # Track RSI changes for divergence detection
        df['rsi_change'] = df['rsi'].diff()
        df['rsi_momentum'] = df['rsi'].diff(periods=3)
        
        # 2. MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # MACD crossover detection
        df['macd_bullish'] = (df['macd'] > df['macd_signal']) & (df['macd'].shift(1) <= df['macd_signal'].shift(1))
        df['macd_bearish'] = (df['macd'] < df['macd_signal']) & (df['macd'].shift(1) >= df['macd_signal'].shift(1))
        
        # 3. Price distance from Supertrend
        df['dist_to_up'] = ((df['Close'] - df['up']) / df['Close']) * 100
        df['dist_to_dn'] = ((df['dn'] - df['Close']) / df['Close']) * 100
        
        # 4. Momentum
        df['roc_5'] = df['Close'].pct_change(periods=5) * 100
        df['roc_10'] = df['Close'].pct_change(periods=10) * 100
        
        # 5. Volume analysis (ENHANCED)
        df['volume_sma_20'] = df['Volume'].rolling(window=20).mean()
        df['volume_sma_50'] = df['Volume'].rolling(window=50).mean()
        df['volume_surge'] = df['Volume'] / df['volume_sma_20'].replace(0, np.nan)
        df['volume_surge'].fillna(1.0, inplace=True)
        
        # Volume trend
        df['volume_trend_up'] = df['volume_sma_20'] > df['volume_sma_50']
        
        # 6. Volatility
        df['atr_pct'] = (df['atr'] / df['Close']) * 100
        
        # 7. Moving averages
        df['sma_20'] = df['Close'].rolling(window=20).mean()
        df['sma_50'] = df['Close'].rolling(window=50).mean()
        df['sma_200'] = df['Close'].rolling(window=200).mean()
        df['price_above_sma20'] = df['Close'] > df['sma_20']
        df['price_above_sma50'] = df['Close'] > df['sma_50']
        df['price_above_sma200'] = df['Close'] > df['sma_200']
        
        # 8. Support/Resistance strength
        df['support_touches'] = self.count_touches(df, df['dn'], window=20)
        df['resistance_touches'] = self.count_touches(df, df['up'], window=20)
        
        # 9. Liquidity Score (0-100)
        df['liquidity_score'] = self.calculate_liquidity_score(df)
        
        # 10. ENHANCED EARLY BUY SIGNALS with multiple confirmations
        df['early_buy'] = (
            (df['trend'] == -1) &
            (df['dist_to_dn'] < 3) &
            (df['rsi'] < 40) &
            (df['rsi_change'] > 0) &  # RSI starting to turn up
            (df['roc_5'] > -3) &
            (df['macd_hist'] > df['macd_hist'].shift(1)) &
            (df['volume_surge'] > 1.2) &  # Increased volume requirement
            (df['support_touches'] >= 1)  # Support level tested
        )
        
        # 11. ENHANCED EARLY SELL SIGNALS with multiple confirmations
        df['early_sell'] = (
            (df['trend'] == 1) &
            (df['dist_to_up'] < 3) &
            (df['rsi'] > 60) &
            (df['rsi_change'] < 0) &  # RSI starting to turn down
            (df['roc_5'] < 3) &
            (df['macd_hist'] < df['macd_hist'].shift(1)) &
            (df['volume_surge'] > 1.2) &
            (df['resistance_touches'] >= 1)  # Resistance tested
        )
        
        # 12. Signal Quality Score (0-100)
        df['signal_quality'] = self.calculate_signal_quality(df)
        
        # 13. Trend strength
        df['bullish_strength'] = (
            (df['trend'] == 1) * 30 +
            (df['rsi'] > 50) * 15 +
            (df['macd'] > df['macd_signal']) * 15 +
            (df['price_above_sma20']) * 15 +
            (df['price_above_sma50']) * 15 +
            (df['volume_surge'] > 1) * 10
        )
        
        # 14. Days since signal
        df['days_since_buy'] = 0
        df['days_since_sell'] = 0
        
        buy_mask = df['buy_signal'].values
        sell_mask = df['sell_signal'].values
        
        last_buy_idx = -999
        last_sell_idx = -999
        
        for i in range(len(df)):
            if buy_mask[i]:
                last_buy_idx = i
            if sell_mask[i]:
                last_sell_idx = i
            
            if last_buy_idx >= 0:
                df.iloc[i, df.columns.get_loc('days_since_buy')] = i - last_buy_idx
            if last_sell_idx >= 0:
                df.iloc[i, df.columns.get_loc('days_since_sell')] = i - last_sell_idx
        
        return df
    
    def count_touches(self, df, level_series, window=20, tolerance=0.02):
        """Count how many times price touched a level (support/resistance)"""
        touches = np.zeros(len(df))
        
        for i in range(window, len(df)):
            level = level_series.iloc[i]
            if pd.isna(level):
                continue
            
            # Check if price came within tolerance of the level
            window_data = df.iloc[i-window:i]
            low_touches = ((window_data['Low'] - level).abs() / level) < tolerance
            high_touches = ((window_data['High'] - level).abs() / level) < tolerance
            touches[i] = (low_touches | high_touches).sum()
        
        return touches
    
    def calculate_liquidity_score(self, df):
        """Calculate liquidity score based on volume and price action"""
        score = np.zeros(len(df))
        
        avg_volume = df['Volume'].tail(20).mean()
        avg_price = df['Close'].tail(20).mean()
        
        for i in range(len(df)):
            vol_score = min((df['Volume'].iloc[i] / avg_volume) * 50, 50) if avg_volume > 0 else 0
            spread = ((df['High'].iloc[i] - df['Low'].iloc[i]) / df['Close'].iloc[i]) * 100
            spread_score = max(50 - (spread * 10), 0)
            score[i] = vol_score + spread_score
        
        return score
    
    def calculate_signal_quality(self, df):
        """Calculate overall signal quality (0-100)"""
        quality = np.zeros(len(df))
        
        for i in range(len(df)):
            q = 0
            
            # Volume confirmation (30 points)
            if df['volume_surge'].iloc[i] > 1.3:
                q += 30
            elif df['volume_surge'].iloc[i] > 1.1:
                q += 15
            
            # RSI confirmation (25 points)
            rsi = df['rsi'].iloc[i]
            if df['trend'].iloc[i] == 1 and 40 < rsi < 70:
                q += 25
            elif df['trend'].iloc[i] == -1 and 30 < rsi < 60:
                q += 25
            
            # MACD confirmation (25 points)
            if df['trend'].iloc[i] == 1 and df['macd'].iloc[i] > df['macd_signal'].iloc[i]:
                q += 25
            elif df['trend'].iloc[i] == -1 and df['macd'].iloc[i] < df['macd_signal'].iloc[i]:
                q += 25
            
            # Moving average alignment (20 points)
            if df['trend'].iloc[i] == 1 and df['price_above_sma50'].iloc[i]:
                q += 20
            elif df['trend'].iloc[i] == -1 and not df['price_above_sma50'].iloc[i]:
                q += 20
            
            quality[i] = q
        
        return quality
    
    def apply_false_signal_filters(self, df, ticker):
        """Apply filters to remove false signals"""
        if not ENABLE_FILTERING:
            return True, []
        
        latest = df.iloc[-1]
        filter_reasons = []
        
        # Filter 1: Minimum volume
        avg_volume = df['Volume'].tail(20).mean()
        if avg_volume < MIN_VOLUME:
            filter_reasons.append(f"Low volume ({avg_volume:,.0f} < {MIN_VOLUME:,.0f})")
        
        # Filter 2: Minimum price (avoid penny stocks)
        if latest['Close'] < MIN_PRICE:
            filter_reasons.append(f"Low price (${latest['Close']:.2f} < ${MIN_PRICE:.2f})")
        
        # Filter 3: Maximum ATR% (avoid extreme volatility)
        if latest['atr_pct'] > MAX_ATR_PCT:
            filter_reasons.append(f"High volatility ({latest['atr_pct']:.1f}% > {MAX_ATR_PCT}%)")
        
        # Filter 4: Liquidity score
        if latest['liquidity_score'] < MIN_LIQUIDITY_SCORE:
            filter_reasons.append(f"Low liquidity (score: {latest['liquidity_score']:.0f})")
        
        # Filter 5: Volume confirmation for signals
        if REQUIRE_VOLUME_CONFIRMATION:
            if latest['buy_signal'] or latest['sell_signal']:
                if latest['volume_surge'] < 1.1:
                    filter_reasons.append(f"No volume confirmation ({latest['volume_surge']:.2f}x)")
        
        # Filter 6: RSI divergence check
        if latest['buy_signal']:
            if abs(latest['rsi_change']) < MIN_RSI_DIVERGENCE:
                filter_reasons.append(f"Weak RSI momentum ({abs(latest['rsi_change']):.1f})")
        
        # Filter 7: Signal quality threshold
        if latest['signal_quality'] < 40:
            filter_reasons.append(f"Low signal quality ({latest['signal_quality']:.0f}/100)")
        
        if filter_reasons:
            self.filtered_count += 1
            return False, filter_reasons
        
        return True, []
    
    def scan_stocks(self, tickers, period='6mo', interval='1d'):
        """Scan multiple stocks with false signal filtering"""
        results = []
        total = len(tickers)
        self.filtered_count = 0
        
        print(f"{'='*80}")
        print(f"SCANNING {total} SYMBOLS ON DAILY TIMEFRAME")
        if ENABLE_FILTERING:
            print(f"FALSE SIGNAL FILTERING: ENABLED")
        print(f"{'='*80}\n")
        
        for idx, ticker in enumerate(tickers, 1):
            try:
                print(f"[{idx}/{total}] Analyzing {ticker}...", end=' ')
                
                df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
                
                if df.empty or len(df) < 50:
                    print("❌ Insufficient data")
                    continue
                
                df = self.calculate_supertrend(df)
                df = self.add_early_warning_signals(df)
                
                # Apply false signal filters
                passed_filter, filter_reasons = self.apply_false_signal_filters(df, ticker)
                
                if not passed_filter:
                    print(f"⚠️  Filtered: {', '.join(filter_reasons[:2])}")
                    continue
                
                latest = df.iloc[-1]
                prev = df.iloc[-2] if len(df) > 1 else latest
                
                signal = None
                signal_strength = 0
                reasons = []
                entry_price = None
                stop_loss = None
                target = None
                
                # OFFICIAL SUPERTREND SIGNALS
                if latest['buy_signal']:
                    signal = 'BUY'
                    signal_strength = 95
                    entry_price = latest['Close']
                    stop_loss = latest['supertrend']
                    target = entry_price + (entry_price - stop_loss) * 2
                    reasons.append('✅ Supertrend BUY signal (trend reversed to UP)')
                    reasons.append(f'Signal Quality: {latest["signal_quality"]:.0f}/100')
                    reasons.append(f'Entry: ${entry_price:.2f} | Stop: ${stop_loss:.2f} | Target: ${target:.2f}')
                
                elif latest['sell_signal']:
                    signal = 'SELL'
                    signal_strength = 95
                    entry_price = latest['Close']
                    stop_loss = latest['supertrend']
                    target = entry_price - (stop_loss - entry_price) * 2
                    reasons.append('⚠️ Supertrend SELL signal (trend reversed to DOWN)')
                    reasons.append(f'Signal Quality: {latest["signal_quality"]:.0f}/100')
                    reasons.append(f'Exit: ${entry_price:.2f} | Stop: ${stop_loss:.2f}')
                
                # EARLY WARNING SIGNALS
                elif latest['early_buy']:
                    signal = 'EARLY BUY WARNING'
                    signal_strength = 75
                    entry_price = latest['Close']
                    stop_loss = latest['dn']
                    reasons.append(f'⚡ Price near support: ${latest["dn"]:.2f} ({latest["dist_to_dn"]:.1f}% away)')
                    reasons.append(f'📊 RSI: {latest["rsi"]:.1f} (oversold, turning up)')
                    reasons.append(f'📈 MACD histogram turning positive')
                    reasons.append(f'🔊 Volume: {latest["volume_surge"]:.1f}x average')
                    reasons.append(f'Quality Score: {latest["signal_quality"]:.0f}/100')
                
                elif latest['early_sell']:
                    signal = 'EARLY SELL WARNING'
                    signal_strength = 75
                    entry_price = latest['Close']
                    stop_loss = latest['up']
                    reasons.append(f'⚡ Price near resistance: ${latest["up"]:.2f} ({latest["dist_to_up"]:.1f}% away)')
                    reasons.append(f'📊 RSI: {latest["rsi"]:.1f} (overbought, turning down)')
                    reasons.append(f'📉 MACD histogram turning negative')
                    reasons.append(f'🔊 Volume: {latest["volume_surge"]:.1f}x average')
                    reasons.append(f'Quality Score: {latest["signal_quality"]:.0f}/100')
                
                # TREND CONTINUATION
                elif latest['trend'] == 1 and latest['bullish_strength'] >= 70:
                    if latest['days_since_buy'] <= 5:
                        signal = 'RECENT BUY - HOLD'
                        signal_strength = 65
                        reasons.append(f'📈 Strong uptrend ({latest["days_since_buy"]:.0f} days old)')
                        reasons.append(f'💪 Bullish strength: {latest["bullish_strength"]:.0f}/100')
                        reasons.append(f'Support: ${latest["supertrend"]:.2f}')
                
                elif latest['trend'] == -1 and latest['bullish_strength'] <= 30:
                    if latest['days_since_sell'] <= 5:
                        signal = 'RECENT SELL - AVOID'
                        signal_strength = 65
                        reasons.append(f'📉 Strong downtrend ({latest["days_since_sell"]:.0f} days old)')
                        reasons.append(f'Resistance: ${latest["supertrend"]:.2f}')
                
                if signal:
                    result = {
                        'Ticker': ticker,
                        'Signal': signal,
                        'Strength': signal_strength,
                        'Quality_Score': float(latest['signal_quality']),
                        'Price': float(latest['Close']),
                        'Change_%': float(((latest['Close'] - prev['Close']) / prev['Close']) * 100),
                        'Trend': 'UPTREND' if latest['trend'] == 1 else 'DOWNTREND',
                        'Supertrend': float(latest['supertrend']),
                        'RSI': float(latest['rsi']),
                        'MACD': float(latest['macd']),
                        'Volume_Surge': float(latest['volume_surge']),
                        'Avg_Volume': float(df['Volume'].tail(20).mean()),
                        'ATR_%': float(latest['atr_pct']),
                        'Liquidity_Score': float(latest['liquidity_score']),
                        'Bullish_Score': float(latest['bullish_strength']),
                        'Entry': float(entry_price) if entry_price else None,
                        'Stop_Loss': float(stop_loss) if stop_loss else None,
                        'Target': float(target) if target else None,
                        'Date': latest.name.strftime('%Y-%m-%d') if hasattr(latest.name, 'strftime') else str(latest.name),
                        'Reasons': ' • '.join(reasons)
                    }
                    results.append(result)
                    print(f"✅ {signal}")
                else:
                    print("⚪ No signal")
            
            except Exception as e:
                print(f"❌ Error: {str(e)}")
                continue
        
        print(f"\n{'='*80}")
        print(f"Filtered out {self.filtered_count} stocks due to quality criteria")
        print(f"{'='*80}\n")
        
        if results:
            results_df = pd.DataFrame(results)
            results_df = results_df.sort_values(['Strength', 'Quality_Score'], ascending=False)
            return results_df
        else:
            return pd.DataFrame()
    
    def generate_report(self, results_df):
        """Generate detailed trading report"""
        if results_df.empty:
            print("\n" + "="*80)
            print("❌ NO SIGNALS FOUND")
            print("="*80)
            return ""
        
        report = []
        report.append("="*80)
        report.append("📊 SUPERTREND DAILY SCANNER REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total Signals: {len(results_df)}")
        report.append("="*80)
        
        # 1. IMMEDIATE ACTION SIGNALS
        immediate = results_df[results_df['Signal'].isin(['BUY', 'SELL'])]
        if not immediate.empty:
            report.append("\n🔥 IMMEDIATE ACTION REQUIRED (Official Supertrend Signals)")
            report.append("-"*80)
            for _, row in immediate.iterrows():
                report.append(f"\n{row['Ticker']}: {row['Signal']} ⭐ Strength: {row['Strength']}% | Quality: {row['Quality_Score']:.0f}/100")
                report.append(f"  💰 Price: ${row['Price']:.2f} ({row['Change_%']:+.2f}% today)")
                report.append(f"  📍 Supertrend: ${row['Supertrend']:.2f}")
                report.append(f"  📊 Volume: {row['Avg_Volume']:,.0f} avg | {row['Volume_Surge']:.1f}x surge")
                if pd.notna(row['Entry']) and pd.notna(row['Stop_Loss']):
                    report.append(f"  🎯 Entry: ${row['Entry']:.2f} | Stop: ${row['Stop_Loss']:.2f}", )
                    if pd.notna(row['Target']):
                        risk = abs(row['Entry'] - row['Stop_Loss'])
                        reward = abs(row['Target'] - row['Entry'])
                        if risk > 0:
                            report.append(f"     Target: ${row['Target']:.2f} (R/R: {reward/risk:.1f}:1)")
                report.append(f"  📋 {row['Reasons']}")
        
        # 2. EARLY WARNING SIGNALS
        early = results_df[results_df['Signal'].str.contains('WARNING')]
        if not early.empty:
            report.append("\n⚠️  EARLY WARNING SIGNALS (Prepare to Act)")
            report.append("-"*80)
            for _, row in early.iterrows():
                report.append(f"\n{row['Ticker']}: {row['Signal']} ⭐ Strength: {row['Strength']}% | Quality: {row['Quality_Score']:.0f}/100")
                report.append(f"  💰 Price: ${row['Price']:.2f} ({row['Change_%']:+.2f}% today)")
                report.append(f"  📊 RSI: {row['RSI']:.1f} | MACD: {row['MACD']:.3f} | Volume: {row['Volume_Surge']:.1f}x")
                report.append(f"  📋 {row['Reasons']}")
        
        # 3. MONITORING SIGNALS
        monitor = results_df[results_df['Signal'].str.contains('HOLD|AVOID')]
        if not monitor.empty:
            report.append("\n📌 MONITORING (Recent Signals - Track These)")
            report.append("-"*80)
            for _, row in monitor.iterrows():
                report.append(f"{row['Ticker']}: {row['Signal']} | Score: {row['Bullish_Score']:.0f}/100 | " +
                      f"Price: ${row['Price']:.2f} | RSI: {row['RSI']:.1f}")
        
        report.append("\n" + "="*80)
        
        # Summary
        buy_signals = len(results_df[results_df['Signal'].str.contains('BUY')])
        sell_signals = len(results_df[results_df['Signal'].str.contains('SELL')])
        
        report.append(f"\n📈 BUY Signals: {buy_signals} | 📉 SELL Signals: {sell_signals}")
        report.append("="*80 + "\n")
        
        # Print to console
        for line in report:
            print(line)
        
        return "\n".join(report)


def send_email_report(subject, body, attachments=None):
    """Send email with scan results"""
    if not ENABLE_EMAIL:
        print("📧 Email notifications disabled")
        return
    
    try:
        print("\n📧 Sending email report...")
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = ", ".join(EMAIL_TO)
        msg['Subject'] = subject
        
        # Add body
        msg.attach(MIMEText(body, 'plain'))
        
        # Add attachments
        if attachments:
            for filepath in attachments:
                if os.path.exists(filepath):
                    with open(filepath, 'rb') as f:
                        part = MIMEBase('application', 'octet-stream')
                        part.set_payload(f.read())
                        encoders.encode_base64(part)
                        part.add_header('Content-Disposition', f'attachment; filename={os.path.basename(filepath)}')
                        msg.attach(part)
        
        # Send email
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        text = msg.as_string()
        server.sendmail(EMAIL_FROM, EMAIL_TO, text)
        server.quit()
        
        print("✅ Email sent successfully!")
        
    except Exception as e:
        print(f"❌ Failed to send email: {str(e)}")
        print("Please check your email configuration")


# ==========================================================
# MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":
    
    print(f"\n{'='*80}")
    print(f"SUPERTREND SCANNER - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
    
    # Load symbols
    SYMBOLS = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    
    if not SYMBOLS:
        print("❌ No symbols loaded. Please check your CSV files.")
        exit()
    
    # Initialize scanner
    scanner = ImprovedSupertrendScanner(
        atr_period=ATR_PERIOD,
        atr_multiplier=ATR_MULTIPLIER,
        use_atr=USE_ATR
    )
    
    # Run scan
    results = scanner.scan_stocks(
        tickers=SYMBOLS,
        period=LOOKBACK_PERIOD,
        interval='1d'
    )
    
    # Generate report
    report_text = scanner.generate_report(results)
    
    # Save results
    attachments = []
    if not results.empty:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save CSV
        csv_file = f"supertrend_daily_scan_{timestamp}.csv"
        results.to_csv(csv_file, index=False)
        print(f"✅ Results saved to: {csv_file}")
        attachments.append(csv_file)
        
        # Save text report
        txt_file = f"supertrend_report_{timestamp}.txt"
        with open(txt_file, 'w') as f:
            f.write(report_text)
        print(f"✅ Report saved to: {txt_file}")
        attachments.append(txt_file)
        
        # Send email
        if ENABLE_EMAIL:
            subject = f"📊 Supertrend Scanner Results - {datetime.now().strftime('%Y-%m-%d')}"
            
            # Create summary for email
            buy_count = len(results[results['Signal'].str.contains('BUY')])
            sell_count = len(results[results['Signal'].str.contains('SELL')])
            
            email_body = f"""
Supertrend Daily Scanner Results
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Summary:
- Total Signals: {len(results)}
- BUY Signals: {buy_count}
- SELL Signals: {sell_count}
- Stocks Scanned: {len(SYMBOLS)}

Top 5 Opportunities:
"""
            top_5 = results.nlargest(5, 'Quality_Score')
            for i, (_, row) in enumerate(top_5.iterrows(), 1):
                email_body += f"\n{i}. {row['Ticker']}: {row['Signal']} (Quality: {row['Quality_Score']:.0f}/100)"
                email_body += f"\n   Price: ${row['Price']:.2f} | RSI: {row['RSI']:.1f}\n"
            
            email_body += f"\n\nFull report attached.\n\nDisclaimer: This is an automated trading signal scanner. Always do your own research before making investment decisions."
            
            send_email_report(subject, email_body, attachments)
    
    print(f"\n{'='*80}")
    print(f"SCAN COMPLETE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")