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
# AGGRESSIVE SCANNER CONFIGURATION
# ==========================================================
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]
TIMEFRAME = '1d'
LOOKBACK_PERIOD = '6mo'

# Supertrend parameters (OPTIMIZED from backtest)
ATR_PERIOD = 10
ATR_MULTIPLIER = 3.0
USE_ATR = True

# Aggressive entry filters (RELAXED)
ENABLE_FILTERING = True
MIN_VOLUME = 300000              # Reduced
MIN_PRICE = 5.0
MAX_ATR_PCT = 10.0
MIN_RSI_DIVERGENCE = 3           # Reduced
REQUIRE_VOLUME_CONFIRMATION = True
MIN_LIQUIDITY_SCORE = 20         # Reduced
REQUIRE_TREND_ALIGNMENT = False  # DISABLED for aggressive

# Risk management (from backtest)
STOP_LOSS_ATR_MULTIPLIER = 2.0   # Wider stops
TRAILING_STOP_ATR_MULTIPLIER = 2.5

# Tiered profit targets (from backtest)
TIER1_RR_RATIO = 1.5  # First 33%
TIER2_RR_RATIO = 2.5  # Second 33%
TIER3_RR_RATIO = 3.5  # Final 34%

# Email configuration
ENABLE_EMAIL = True
EMAIL_FROM = "roshanraviraj89@gmail.com"
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"
EMAIL_TO = ["roshanraviraj89@gmail.com", "roshanraviraj@yahoo.com"]
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# ==========================================================
# LOAD SYMBOLS
# ==========================================================
def load_symbols_from_csv(csv_files):
    """Load stock symbols from CSV files"""
    symbols = []
    for file in csv_files:
        try:
            print(f"Loading symbols from {file}...")
            df = pd.read_csv(file)
            
            if 'symbol' not in df.columns:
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


class AggressiveSupertrendScanner:
    """
    Aggressive Supertrend scanner with tiered profit-taking recommendations
    """
    
    def __init__(self, atr_period=10, atr_multiplier=3.0, use_atr=True):
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_atr = use_atr
        self.filtered_count = 0
    
    def normalize_dataframe(self, df):
        """Normalize DataFrame to handle MultiIndex columns"""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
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
    
    def add_indicators(self, df):
        """Add additional technical indicators"""
        df = df.copy()
        
        # RSI
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        df['rsi'].fillna(50, inplace=True)
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Moving Averages
        df['sma_20'] = df['Close'].rolling(window=20).mean()
        df['sma_50'] = df['Close'].rolling(window=50).mean()
        df['sma_200'] = df['Close'].rolling(window=200).mean()
        
        # Volume
        df['volume_sma_20'] = df['Volume'].rolling(window=20).mean()
        df['volume_sma_50'] = df['Volume'].rolling(window=50).mean()
        df['volume_surge'] = df['Volume'] / df['volume_sma_20'].replace(0, np.nan)
        df['volume_surge'].fillna(1.0, inplace=True)
        
        # ATR percentage
        df['atr_pct'] = (df['atr'] / df['Close']) * 100
        
        # Price distance from Supertrend
        df['dist_to_up'] = ((df['Close'] - df['up']) / df['Close']) * 100
        df['dist_to_dn'] = ((df['dn'] - df['Close']) / df['Close']) * 100
        
        # Momentum
        df['roc_5'] = df['Close'].pct_change(periods=5) * 100
        df['roc_10'] = df['Close'].pct_change(periods=10) * 100
        
        # Liquidity Score
        df['liquidity_score'] = self.calculate_liquidity_score(df)
        
        # Signal Quality
        df['signal_quality'] = self.calculate_signal_quality(df)
        
        # Early warning signals (RELAXED for aggressive)
        df['early_buy'] = (
            (df['trend'] == -1) &
            (df['dist_to_dn'] < 4) &          # RELAXED from 3
            (df['rsi'] < 45) &                # RELAXED from 40
            (df['roc_5'] > -5) &              # RELAXED from -3
            (df['macd_hist'] > df['macd_hist'].shift(1)) &
            (df['volume_surge'] > 1.15)       # RELAXED from 1.2
        )
        
        df['early_sell'] = (
            (df['trend'] == 1) &
            (df['dist_to_up'] < 4) &          # RELAXED from 3
            (df['rsi'] > 65) &                # RELAXED from 60
            (df['roc_5'] < 5) &               # RELAXED from 3
            (df['macd_hist'] < df['macd_hist'].shift(1)) &
            (df['volume_surge'] > 1.15)
        )
        
        # Trend strength
        df['bullish_strength'] = (
            (df['trend'] == 1) * 30 +
            (df['rsi'] > 50) * 15 +
            (df['macd'] > df['macd_signal']) * 15 +
            (df['Close'] > df['sma_20']) * 15 +
            (df['Close'] > df['sma_50']) * 15 +
            (df['volume_surge'] > 1) * 10
        )
        
        # Days since signal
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
    
    def calculate_liquidity_score(self, df):
        """Calculate liquidity score"""
        score = np.zeros(len(df))
        avg_volume = df['Volume'].tail(20).mean()
        
        for i in range(len(df)):
            vol_score = min((df['Volume'].iloc[i] / avg_volume) * 50, 50) if avg_volume > 0 else 0
            spread = ((df['High'].iloc[i] - df['Low'].iloc[i]) / df['Close'].iloc[i]) * 100
            spread_score = max(50 - (spread * 10), 0)
            score[i] = vol_score + spread_score
        
        return score
    
    def calculate_signal_quality(self, df):
        """Calculate signal quality score"""
        quality = np.zeros(len(df))
        
        for i in range(len(df)):
            q = 0
            
            # Volume (30 points)
            if df['volume_surge'].iloc[i] > 1.3:
                q += 30
            elif df['volume_surge'].iloc[i] > 1.1:
                q += 15
            
            # RSI (25 points)
            rsi = df['rsi'].iloc[i]
            if df['trend'].iloc[i] == 1 and 40 < rsi < 70:
                q += 25
            elif df['trend'].iloc[i] == -1 and 30 < rsi < 60:
                q += 25
            
            # MACD (25 points)
            if df['trend'].iloc[i] == 1 and df['macd'].iloc[i] > df['macd_signal'].iloc[i]:
                q += 25
            elif df['trend'].iloc[i] == -1 and df['macd'].iloc[i] < df['macd_signal'].iloc[i]:
                q += 25
            
            # MA alignment (20 points)
            if pd.notna(df['sma_50'].iloc[i]):
                if df['trend'].iloc[i] == 1 and df['Close'].iloc[i] > df['sma_50'].iloc[i]:
                    q += 20
                elif df['trend'].iloc[i] == -1 and df['Close'].iloc[i] < df['sma_50'].iloc[i]:
                    q += 20
            
            quality[i] = q
        
        return quality
    
    def apply_filters(self, df, ticker):
        """Apply relaxed filters for aggressive strategy"""
        if not ENABLE_FILTERING:
            return True, []
        
        latest = df.iloc[-1]
        filter_reasons = []
        
        # Minimum volume
        avg_volume = df['Volume'].tail(20).mean()
        if avg_volume < MIN_VOLUME:
            filter_reasons.append(f"Low volume ({avg_volume:,.0f})")
        
        # Minimum price
        if latest['Close'] < MIN_PRICE:
            filter_reasons.append(f"Low price (${latest['Close']:.2f})")
        
        # Maximum ATR%
        if latest['atr_pct'] > MAX_ATR_PCT:
            filter_reasons.append(f"High volatility ({latest['atr_pct']:.1f}%)")
        
        # Liquidity score
        if latest['liquidity_score'] < MIN_LIQUIDITY_SCORE:
            filter_reasons.append(f"Low liquidity ({latest['liquidity_score']:.0f})")
        
        # Volume confirmation (relaxed)
        if REQUIRE_VOLUME_CONFIRMATION:
            if latest['buy_signal'] or latest['sell_signal']:
                if latest['volume_surge'] < 1.1:  # RELAXED from 1.2
                    filter_reasons.append(f"No volume confirmation")
        
        # Signal quality (relaxed threshold)
        if latest['signal_quality'] < 30:  # RELAXED from 40
            filter_reasons.append(f"Low signal quality")
        
        if filter_reasons:
            self.filtered_count += 1
            return False, filter_reasons
        
        return True, []
    
    def calculate_position_sizing(self, entry_price, stop_loss, account_size=100000, risk_pct=0.01):
        """Calculate position size based on risk"""
        risk_amount = account_size * risk_pct
        risk_per_share = entry_price - stop_loss
        
        if risk_per_share <= 0:
            return 0
        
        shares = int(risk_amount / risk_per_share)
        return shares
    
    def scan_stocks(self, tickers, period='6mo', interval='1d'):
        """Scan stocks for trading opportunities"""
        results = []
        total = len(tickers)
        self.filtered_count = 0
        
        print(f"{'='*80}")
        print(f"AGGRESSIVE SUPERTREND SCANNER - DAILY TIMEFRAME")
        print(f"Scanning {total} symbols with RELAXED filters")
        print(f"{'='*80}\n")
        
        for idx, ticker in enumerate(tickers, 1):
            try:
                print(f"[{idx}/{total}] Scanning {ticker}...", end=' ')
                
                df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
                
                if df.empty or len(df) < 50:
                    print("❌ Insufficient data")
                    continue
                
                df = self.calculate_supertrend(df)
                df = self.add_indicators(df)
                
                # Apply filters
                passed_filter, filter_reasons = self.apply_filters(df, ticker)
                
                if not passed_filter:
                    print(f"⚠️  Filtered: {', '.join(filter_reasons[:2])}")
                    continue
                
                latest = df.iloc[-1]
                prev = df.iloc[-2] if len(df) > 1 else latest
                
                signal = None
                signal_strength = 0
                reasons = []
                
                # Calculate stop loss and targets
                stop_loss = latest['Close'] - (STOP_LOSS_ATR_MULTIPLIER * latest['atr'])
                risk_per_share = latest['Close'] - stop_loss
                
                # Tier targets
                tier1_target = latest['Close'] + (risk_per_share * TIER1_RR_RATIO)
                tier2_target = latest['Close'] + (risk_per_share * TIER2_RR_RATIO)
                tier3_target = latest['Close'] + (risk_per_share * TIER3_RR_RATIO)
                
                # Breakeven stop (after Tier 1)
                breakeven_stop = latest['Close']
                
                # Calculate position size (1% risk)
                shares = self.calculate_position_sizing(latest['Close'], stop_loss, 100000, 0.01)
                
                # Tier allocations
                tier1_shares = int(shares * 0.33)
                tier2_shares = int(shares * 0.33)
                tier3_shares = shares - tier1_shares - tier2_shares
                
                # OFFICIAL SUPERTREND SIGNALS
                if latest['buy_signal']:
                    signal = 'BUY'
                    signal_strength = 95
                    reasons.append('✅ SUPERTREND BUY SIGNAL - Trend reversed to UP')
                    reasons.append(f'Quality Score: {latest["signal_quality"]:.0f}/100')
                    reasons.append('')
                    reasons.append('📊 ENTRY PLAN:')
                    reasons.append(f'  Entry Price: ${latest["Close"]:.2f}')
                    reasons.append(f'  Total Shares: {shares}')
                    reasons.append(f'  Position Value: ${latest["Close"] * shares:,.2f}')
                    reasons.append('')
                    reasons.append('🎯 TIERED PROFIT TARGETS:')
                    reasons.append(f'  TIER 1 ({TIER1_RR_RATIO}R): Sell {tier1_shares} shares @ ${tier1_target:.2f} → Move stop to ${breakeven_stop:.2f}')
                    reasons.append(f'  TIER 2 ({TIER2_RR_RATIO}R): Sell {tier2_shares} shares @ ${tier2_target:.2f} → Trail at {AGGRESSIVE_TRAIL_MULTIPLIER}x ATR')
                    reasons.append(f'  TIER 3 ({TIER3_RR_RATIO}R): Sell {tier3_shares} shares @ ${tier3_target:.2f}+ → Trailing stop')
                    reasons.append('')
                    reasons.append('🛑 RISK MANAGEMENT:')
                    reasons.append(f'  Initial Stop: ${stop_loss:.2f} (Risk: ${risk_per_share:.2f}/share)')
                    reasons.append(f'  Total Risk: ${risk_per_share * shares:,.2f} (1% of account)')
                    reasons.append(f'  After Tier 1: Move stop to BREAKEVEN')
                    reasons.append(f'  After Tier 2: Trail at {TRAILING_STOP_ATR_MULTIPLIER}x ATR (${TRAILING_STOP_ATR_MULTIPLIER * latest["atr"]:.2f})')
                
                elif latest['sell_signal']:
                    signal = 'SELL'
                    signal_strength = 95
                    reasons.append('⚠️ SUPERTREND SELL SIGNAL - Trend reversed to DOWN')
                    reasons.append(f'Exit all positions in {ticker}')
                    reasons.append(f'Price: ${latest["Close"]:.2f}')
                    reasons.append(f'Supertrend: ${latest["supertrend"]:.2f}')
                
                # EARLY WARNING SIGNALS
                elif latest['early_buy']:
                    signal = 'EARLY BUY WARNING'
                    signal_strength = 75
                    reasons.append(f'⚡ Price approaching support: ${latest["dn"]:.2f} ({latest["dist_to_dn"]:.1f}% away)')
                    reasons.append(f'📊 RSI: {latest["rsi"]:.1f} (oversold, turning up)')
                    reasons.append(f'📈 MACD histogram positive')
                    reasons.append(f'🔊 Volume: {latest["volume_surge"]:.1f}x average')
                    reasons.append(f'Quality: {latest["signal_quality"]:.0f}/100')
                    reasons.append('')
                    reasons.append('💡 PREPARE TO ENTER:')
                    reasons.append(f'  Watch for BUY signal')
                    reasons.append(f'  Planned Entry: ~${latest["Close"]:.2f}')
                    reasons.append(f'  Planned Stop: ~${stop_loss:.2f}')
                
                elif latest['early_sell']:
                    signal = 'EARLY SELL WARNING'
                    signal_strength = 75
                    reasons.append(f'⚡ Price near resistance: ${latest["up"]:.2f}')
                    reasons.append(f'📊 RSI: {latest["rsi"]:.1f} (overbought)')
                    reasons.append(f'Consider taking partial profits if holding')
                
                # TREND CONTINUATION
                elif latest['trend'] == 1 and latest['bullish_strength'] >= 70:
                    if latest['days_since_buy'] <= 5:
                        signal = 'RECENT BUY - HOLD & SCALE'
                        signal_strength = 65
                        reasons.append(f'📈 In uptrend ({latest["days_since_buy"]:.0f} days since signal)')
                        reasons.append(f'Strength: {latest["bullish_strength"]:.0f}/100')
                        reasons.append('')
                        reasons.append('📋 ACTION PLAN IF HOLDING:')
                        reasons.append(f'  Current Price: ${latest["Close"]:.2f}')
                        reasons.append(f'  Support: ${latest["supertrend"]:.2f}')
                        reasons.append('')
                        
                        # Calculate where we are relative to targets
                        current_gain = ((latest["Close"] - latest["supertrend"]) / latest["supertrend"]) * 100
                        
                        if current_gain < 3:
                            reasons.append(f'  Status: Early stage (+{current_gain:.1f}%)')
                            reasons.append(f'  Action: HOLD all shares, wait for Tier 1')
                        elif current_gain < 5:
                            reasons.append(f'  Status: Approaching Tier 1 (+{current_gain:.1f}%)')
                            reasons.append(f'  Action: Prepare to sell 33% at target')
                        elif current_gain < 8:
                            reasons.append(f'  Status: Between Tier 1 & 2 (+{current_gain:.1f}%)')
                            reasons.append(f'  Action: Move stop to breakeven if not done')
                        else:
                            reasons.append(f'  Status: Strong move (+{current_gain:.1f}%)')
                            reasons.append(f'  Action: Trail stop aggressively')
                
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
                        'Bullish_Score': float(latest['bullish_strength']),
                        'Entry': float(latest['Close']),
                        'Stop_Loss': float(stop_loss),
                        'Tier1_Target': float(tier1_target),
                        'Tier2_Target': float(tier2_target),
                        'Tier3_Target': float(tier3_target),
                        'Shares': shares,
                        'Tier1_Shares': tier1_shares,
                        'Tier2_Shares': tier2_shares,
                        'Tier3_Shares': tier3_shares,
                        'Date': latest.name.strftime('%Y-%m-%d') if hasattr(latest.name, 'strftime') else str(latest.name),
                        'Reasons': ' | '.join(reasons)
                    }
                    results.append(result)
                    print(f"✅ {signal}")
                else:
                    print("⚪ No signal")
            
            except Exception as e:
                print(f"❌ Error: {str(e)}")
                continue
        
        print(f"\n{'='*80}")
        print(f"Filtered out {self.filtered_count} stocks")
        print(f"{'='*80}\n")
        
        if results:
            results_df = pd.DataFrame(results)
            results_df = results_df.sort_values(['Strength', 'Quality_Score'], ascending=False)
            return results_df
        else:
            return pd.DataFrame()
    
    def generate_report(self, results_df):
        """Generate detailed trading report with scaling instructions"""
        if results_df.empty:
            print("\n" + "="*80)
            print("❌ NO SIGNALS FOUND")
            print("="*80)
            return ""
        
        report = []
        report.append("="*80)
        report.append("📊 AGGRESSIVE SUPERTREND SCANNER REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Total Signals: {len(results_df)}")
        report.append("="*80)
        
        # IMMEDIATE ACTION SIGNALS
        immediate = results_df[results_df['Signal'].isin(['BUY', 'SELL'])]
        if not immediate.empty:
            report.append("\n🔥 IMMEDIATE ACTION REQUIRED")
            report.append("-"*80)
            for _, row in immediate.iterrows():
                report.append(f"\n{'█'*80}")
                report.append(f"🎯 {row['Ticker']}: {row['Signal']} ⭐ STRENGTH: {row['Strength']}% | QUALITY: {row['Quality_Score']:.0f}/100")
                report.append(f"{'█'*80}")
                report.append(f"\n💰 CURRENT PRICE: ${row['Price']:.2f} ({row['Change_%']:+.2f}% today)")
                report.append(f"📊 Volume: {row['Avg_Volume']:,.0f} avg | {row['Volume_Surge']:.1f}x surge | RSI: {row['RSI']:.1f}")
                
                if row['Signal'] == 'BUY':
                    report.append(f"\n{'─'*80}")
                    report.append("📋 COMPLETE TRADING PLAN:")
                    report.append(f"{'─'*80}")
                    report.append(f"\n1️⃣  ENTRY:")
                    report.append(f"   • Buy {row['Shares']} shares @ ${row['Entry']:.2f}")
                    report.append(f"   • Total investment: ${row['Entry'] * row['Shares']:,.2f}")
                    report.append(f"   • Set initial stop loss: ${row['Stop_Loss']:.2f}")
                    
                    report.append(f"\n2️⃣  TIER 1 EXIT (33% at {TIER1_RR_RATIO}:1 R/R):")
                    report.append(f"   • WHEN price reaches ${row['Tier1_Target']:.2f}")
                    report.append(f"   • SELL {row['Tier1_Shares']} shares")
                    report.append(f"   • Profit: ${(row['Tier1_Target'] - row['Entry']) * row['Tier1_Shares']:,.2f}")
                    report.append(f"   • IMMEDIATELY move stop to BREAKEVEN (${row['Entry']:.2f})")
                    report.append(f"   • Remaining: {row['Tier2_Shares'] + row['Tier3_Shares']} shares (now a 'free trade')")
                    
                    report.append(f"\n3️⃣  TIER 2 EXIT (33% at {TIER2_RR_RATIO}:1 R/R):")
                    report.append(f"   • WHEN price reaches ${row['Tier2_Target']:.2f}")
                    report.append(f"   • SELL {row['Tier2_Shares']} shares")
                    report.append(f"   • Profit: ${(row['Tier2_Target'] - row['Entry']) * row['Tier2_Shares']:,.2f}")
                    report.append(f"   • Switch to AGGRESSIVE trailing stop (2.0x ATR)")
                    report.append(f"   • Remaining: {row['Tier3_Shares']} shares")
                    
                    report.append(f"\n4️⃣  TIER 3 EXIT (Final 34% at {TIER3_RR_RATIO}:1 R/R or trailing stop):")
                    report.append(f"   • TARGET: ${row['Tier3_Target']:.2f}")
                    report.append(f"   • OR let trailing stop take you out")
                    report.append(f"   • Potential profit: ${(row['Tier3_Target'] - row['Entry']) * row['Tier3_Shares']:,.2f}")
                    
                    total_if_all_hit = (
                        (row['Tier1_Target'] - row['Entry']) * row['Tier1_Shares'] +
                        (row['Tier2_Target'] - row['Entry']) * row['Tier2_Shares'] +
                        (row['Tier3_Target'] - row['Entry']) * row['Tier3_Shares']
                    )
                    
                    report.append(f"\n💰 POTENTIAL OUTCOMES:")
                    report.append(f"   • If only Tier 1 hits then reverses: +${(row['Tier1_Target'] - row['Entry']) * row['Tier1_Shares']:,.2f}")
                    report.append(f"   • If Tier 1 & 2 hit: +${(row['Tier1_Target'] - row['Entry']) * row['Tier1_Shares'] + (row['Tier2_Target'] - row['Entry']) * row['Tier2_Shares']:,.2f}")
                    report.append(f"   • If all 3 tiers hit: +${total_if_all_hit:,.2f} ({(total_if_all_hit / (row['Entry'] * row['Shares']) * 100):.1f}%)")
                    
                    max_risk = (row['Entry'] - row['Stop_Loss']) * row['Shares']
                    report.append(f"\n🛑 RISK:")
                    report.append(f"   • Maximum loss: ${max_risk:,.2f} ({(max_risk / (row['Entry'] * row['Shares']) * 100):.1f}%)")
                    report.append(f"   • Risk per share: ${row['Entry'] - row['Stop_Loss']:.2f}")
                    report.append(f"   • After Tier 1: ZERO RISK (breakeven stop)")
                
                report.append(f"\n{'─'*80}")
                report.append("📝 NOTES:")
                for reason in row['Reasons'].split(' | '):
                    if reason.strip():
                        report.append(f"   {reason}")
                report.append("")
        
        # EARLY WARNING SIGNALS
        early = results_df[results_df['Signal'].str.contains('WARNING')]
        if not early.empty:
            report.append("\n⚠️  EARLY WARNING SIGNALS - Prepare to Act")
            report.append("-"*80)
            for _, row in early.iterrows():
                report.append(f"\n{row['Ticker']}: {row['Signal']} (Quality: {row['Quality_Score']:.0f}/100)")
                report.append(f"  Price: ${row['Price']:.2f} | RSI: {row['RSI']:.1f} | Volume: {row['Volume_Surge']:.1f}x")
                for reason in row['Reasons'].split(' | ')[:5]:
                    if reason.strip():
                        report.append(f"  • {reason}")
        
        # MONITORING SIGNALS
        monitor = results_df[results_df['Signal'].str.contains('HOLD|SCALE')]
        if not monitor.empty:
            report.append("\n📌 POSITIONS TO MONITOR")
            report.append("-"*80)
            for _, row in monitor.iterrows():
                report.append(f"\n{row['Ticker']}: Price ${row['Price']:.2f} | Strength: {row['Bullish_Score']:.0f}/100")
                for reason in row['Reasons'].split(' | ')[:8]:
                    if reason.strip():
                        report.append(f"  {reason}")
        
        report.append("\n" + "="*80)
        
        # Summary
        buy_signals = len(results_df[results_df['Signal'].str.contains('BUY')])
        sell_signals = len(results_df[results_df['Signal'].str.contains('SELL')])
        
        report.append(f"\n📊 SUMMARY: {buy_signals} BUY signals | {sell_signals} SELL signals")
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
        
        msg.attach(MIMEText(body, 'plain'))
        
        if attachments:
            for filepath in attachments:
                if os.path.exists(filepath):
                    with open(filepath, 'rb') as f:
                        part = MIMEBase('application', 'octet-stream')
                        part.set_payload(f.read())
                        encoders.encode_base64(part)
                        part.add_header('Content-Disposition', f'attachment; filename={os.path.basename(filepath)}')
                        msg.attach(part)
        
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        text = msg.as_string()
        server.sendmail(EMAIL_FROM, EMAIL_TO, text)
        server.quit()
        
        print("✅ Email sent successfully!")
        
    except Exception as e:
        print(f"❌ Failed to send email: {str(e)}")


# ==========================================================
# MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":
    
    print(f"\n{'='*80}")
    print(f"AGGRESSIVE SUPERTREND SCANNER - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
    
    # Load symbols
    SYMBOLS = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    
    if not SYMBOLS:
        print("❌ No symbols loaded")
        exit()
    
    # Initialize scanner
    scanner = AggressiveSupertrendScanner(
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
        csv_file = f"aggressive_scan_{timestamp}.csv"
        results.to_csv(csv_file, index=False)
        print(f"✅ Results saved to: {csv_file}")
        attachments.append(csv_file)
        
        # Save text report
        txt_file = f"aggressive_report_{timestamp}.txt"
        with open(txt_file, 'w') as f:
            f.write(report_text)
        print(f"✅ Report saved to: {txt_file}")
        attachments.append(txt_file)
        
        # Send email
        if ENABLE_EMAIL:
            buy_count = len(results[results['Signal'].str.contains('BUY')])
            sell_count = len(results[results['Signal'].str.contains('SELL')])
            
            subject = f"🚀 Aggressive Supertrend Scanner - {buy_count} BUY Signals - {datetime.now().strftime('%Y-%m-%d')}"
            
            email_body = f"""
Aggressive Supertrend Scanner Results
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

SUMMARY:
- Total Signals: {len(results)}
- BUY Signals: {buy_count}
- SELL Signals: {sell_count}

STRATEGY: Tiered Profit-Taking
- Tier 1: 33% @ 1.5R (move to breakeven)
- Tier 2: 33% @ 2.5R (aggressive trail)
- Tier 3: 34% @ 3.5R+ (trailing stop)

TOP 5 OPPORTUNITIES:
"""
            top_5 = results.nlargest(5, 'Quality_Score')
            for i, (_, row) in enumerate(top_5.iterrows(), 1):
                email_body += f"\n{i}. {row['Ticker']}: {row['Signal']}"
                email_body += f"\n   Entry: ${row['Price']:.2f} | Stop: ${row['Stop_Loss']:.2f}"
                email_body += f"\n   Targets: T1=${row['Tier1_Target']:.2f}, T2=${row['Tier2_Target']:.2f}, T3=${row['Tier3_Target']:.2f}\n"
            
            email_body += f"\n\nFull report attached.\n\n⚠️ RISK DISCLAIMER: This is an automated scanner. Always do your own research and never risk more than 1-2% per trade."
            
            send_email_report(subject, email_body, attachments)
    
    print(f"\n{'='*80}")
    print(f"SCAN COMPLETE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*80}\n")
