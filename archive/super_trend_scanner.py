import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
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

# ==========================================================
# LOAD SYMBOLS FROM CSV FILES
# ==========================================================
def load_symbols_from_csv(csv_files):
    """
    Load stock symbols from multiple CSV files
    
    Expected CSV format:
    symbol
    AAPL
    MSFT
    GOOGL
    """
    symbols = []
    
    for file in csv_files:
        try:
            print(f"Loading symbols from {file}...")
            df = pd.read_csv(file)
            
            # Check if 'symbol' column exists
            if 'symbol' not in df.columns:
                print(f"  ⚠️  Warning: 'symbol' column not found in {file}")
                # Try common alternative column names
                for col in ['Symbol', 'SYMBOL', 'ticker', 'Ticker', 'TICKER']:
                    if col in df.columns:
                        df.rename(columns={col: 'symbol'}, inplace=True)
                        print(f"  ✓ Using '{col}' column instead")
                        break
            
            # Extract symbols
            file_symbols = df["symbol"].dropna().astype(str).str.strip().tolist()
            symbols.extend(file_symbols)
            print(f"  ✓ Loaded {len(file_symbols)} symbols from {file}")
            
        except FileNotFoundError:
            print(f"  ❌ Warning: {file} not found, skipping...")
        except Exception as e:
            print(f"  ❌ Error reading {file}: {str(e)}")
    
    # Remove duplicates and invalid symbols
    symbols = list(set([s.upper() for s in symbols if s and len(s) > 0]))
    
    print(f"\n✓ Total unique symbols loaded: {len(symbols)}\n")
    return symbols


class ImprovedSupertrendScanner:
    """
    Enhanced Supertrend scanner with early entry/exit detection
    Optimized for DAILY timeframe analysis
    """
    
    def __init__(self, atr_period=10, atr_multiplier=3.0, use_atr=True):
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_atr = use_atr
    
    def normalize_dataframe(self, df):
        """
        Normalize DataFrame to handle MultiIndex columns from yfinance
        """
        # If columns are MultiIndex, flatten them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # Ensure we have the required columns
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        # Remove any duplicate columns
        df = df.loc[:, ~df.columns.duplicated()]
        
        return df
    
    def calculate_atr(self, df):
        """Calculate Average True Range"""
        high = df['High'].values
        low = df['Low'].values
        close = df['Close'].values
        
        # True Range calculation
        tr = np.zeros(len(df))
        
        for i in range(1, len(df)):
            hl = high[i] - low[i]
            hc = abs(high[i] - close[i-1])
            lc = abs(low[i] - close[i-1])
            tr[i] = max(hl, hc, lc)
        
        # Set first TR value
        tr[0] = high[0] - low[0]
        
        # Calculate ATR
        atr = pd.Series(tr, index=df.index).rolling(window=self.atr_period).mean()
        
        return atr
    
    def calculate_supertrend(self, df):
        """Calculate Supertrend indicator - Daily timeframe optimized"""
        df = df.copy()
        
        # Normalize DataFrame
        df = self.normalize_dataframe(df)
        
        # Source (HL2) - average of high and low
        src = (df['High'] + df['Low']) / 2
        
        # ATR calculation
        atr = self.calculate_atr(df)
        
        # Upper and Lower bands
        up = src - (self.atr_multiplier * atr)
        dn = src + (self.atr_multiplier * atr)
        
        # Initialize arrays
        up_values = up.values.copy()
        dn_values = dn.values.copy()
        trend = np.ones(len(df), dtype=int)
        supertrend = np.zeros(len(df))
        
        close_values = df['Close'].values
        
        # Calculate Supertrend
        for i in range(1, len(df)):
            # Update upper band
            if close_values[i-1] > up_values[i-1]:
                up_values[i] = max(up_values[i], up_values[i-1])
            
            # Update lower band
            if close_values[i-1] < dn_values[i-1]:
                dn_values[i] = min(dn_values[i], dn_values[i-1])
            
            # Determine trend
            if trend[i-1] == -1 and close_values[i] > dn_values[i-1]:
                trend[i] = 1
            elif trend[i-1] == 1 and close_values[i] < up_values[i-1]:
                trend[i] = -1
            else:
                trend[i] = trend[i-1]
            
            # Set supertrend value
            if trend[i] == 1:
                supertrend[i] = up_values[i]
            else:
                supertrend[i] = dn_values[i]
        
        # Add to dataframe
        df['up'] = up_values
        df['dn'] = dn_values
        df['trend'] = trend
        df['supertrend'] = supertrend
        df['atr'] = atr
        
        # Buy and Sell signals (trend reversals)
        df['buy_signal'] = False
        df['sell_signal'] = False
        
        for i in range(1, len(df)):
            if trend[i] == 1 and trend[i-1] == -1:
                df.iloc[i, df.columns.get_loc('buy_signal')] = True
            elif trend[i] == -1 and trend[i-1] == 1:
                df.iloc[i, df.columns.get_loc('sell_signal')] = True
        
        return df
    
    def add_early_warning_signals(self, df):
        """
        Add early warning indicators - Daily timeframe optimized
        """
        df = df.copy()
        
        # 1. RSI (14-period) for momentum
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        
        # Avoid division by zero
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        df['rsi'].fillna(50, inplace=True)
        
        # 2. MACD for trend strength
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # 3. Price distance from Supertrend bands
        df['dist_to_up'] = ((df['Close'] - df['up']) / df['Close']) * 100
        df['dist_to_dn'] = ((df['dn'] - df['Close']) / df['Close']) * 100
        
        # 4. Momentum (Rate of Change - 5 days)
        df['roc_5'] = df['Close'].pct_change(periods=5) * 100
        
        # 5. Volume analysis
        df['volume_sma_20'] = df['Volume'].rolling(window=20).mean()
        df['volume_surge'] = df['Volume'] / df['volume_sma_20'].replace(0, np.nan)
        df['volume_surge'].fillna(1.0, inplace=True)
        
        # 6. Volatility (ATR as % of price)
        df['atr_pct'] = (df['atr'] / df['Close']) * 100
        
        # 7. Moving averages for confirmation
        df['sma_20'] = df['Close'].rolling(window=20).mean()
        df['sma_50'] = df['Close'].rolling(window=50).mean()
        df['price_above_sma20'] = df['Close'] > df['sma_20']
        df['price_above_sma50'] = df['Close'] > df['sma_50']
        
        # 8. EARLY BUY SIGNALS (catch reversals before official signal)
        df['early_buy'] = (
            (df['trend'] == -1) &  # Currently in downtrend
            (df['dist_to_dn'] < 3) &  # Price within 3% of support
            (df['rsi'] < 40) &  # Oversold
            (df['roc_5'] > -3) &  # Momentum stabilizing
            (df['macd_hist'] > df['macd_hist'].shift(1)) &  # MACD histogram turning up
            (df['volume_surge'] > 1.1)  # Above average volume
        )
        
        # 9. EARLY SELL SIGNALS (catch reversals before official signal)
        df['early_sell'] = (
            (df['trend'] == 1) &  # Currently in uptrend
            (df['dist_to_up'] < 3) &  # Price within 3% of resistance
            (df['rsi'] > 60) &  # Overbought
            (df['roc_5'] < 3) &  # Momentum weakening
            (df['macd_hist'] < df['macd_hist'].shift(1)) &  # MACD histogram turning down
            (df['volume_surge'] > 1.1)  # Above average volume
        )
        
        # 10. Trend strength score (0-100)
        df['bullish_strength'] = (
            (df['trend'] == 1) * 30 +
            (df['rsi'] > 50) * 15 +
            (df['macd'] > df['macd_signal']) * 15 +
            (df['price_above_sma20']) * 15 +
            (df['price_above_sma50']) * 15 +
            (df['volume_surge'] > 1) * 10
        )
        
        # 11. Days since signal (for timing)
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
    
    def scan_stocks(self, tickers, period='6mo', interval='1d'):
        """
        Scan multiple stocks on DAILY timeframe
        
        Parameters:
        -----------
        tickers : list
            List of stock symbols
        period : str
            Data period (1mo, 3mo, 6mo, 1y, 2y, 5y, max)
        interval : str
            Data interval - use '1d' for daily
        """
        results = []
        total = len(tickers)
        
        print(f"{'='*80}")
        print(f"SCANNING {total} SYMBOLS ON DAILY TIMEFRAME")
        print(f"{'='*80}\n")
        
        for idx, ticker in enumerate(tickers, 1):
            try:
                print(f"[{idx}/{total}] Analyzing {ticker}...", end=' ')
                
                # Download daily data
                df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=False)
                
                if df.empty or len(df) < 50:
                    print("❌ Insufficient data")
                    continue
                
                # Calculate Supertrend
                df = self.calculate_supertrend(df)
                
                # Add early warning signals
                df = self.add_early_warning_signals(df)
                
                # Get latest and previous day data
                latest = df.iloc[-1]
                prev = df.iloc[-2] if len(df) > 1 else latest
                
                # Determine signal type and strength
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
                    target = entry_price + (entry_price - stop_loss) * 2  # 2:1 R/R
                    reasons.append('✅ Supertrend BUY signal (trend reversed to UP)')
                    reasons.append(f'Entry: ${entry_price:.2f} | Stop: ${stop_loss:.2f} | Target: ${target:.2f}')
                
                elif latest['sell_signal']:
                    signal = 'SELL'
                    signal_strength = 95
                    entry_price = latest['Close']
                    stop_loss = latest['supertrend']
                    target = entry_price - (stop_loss - entry_price) * 2  # 2:1 R/R
                    reasons.append('⚠️ Supertrend SELL signal (trend reversed to DOWN)')
                    reasons.append(f'Exit: ${entry_price:.2f} | Stop: ${stop_loss:.2f}')
                
                # EARLY WARNING SIGNALS
                elif latest['early_buy']:
                    signal = 'EARLY BUY WARNING'
                    signal_strength = 75
                    entry_price = latest['Close']
                    stop_loss = latest['dn']
                    reasons.append(f'⚡ Price near support: ${latest["dn"]:.2f} ({latest["dist_to_dn"]:.1f}% away)')
                    reasons.append(f'📊 RSI: {latest["rsi"]:.1f} (oversold)')
                    reasons.append(f'📈 MACD turning positive')
                    if latest['volume_surge'] > 1.3:
                        reasons.append(f'🔊 Volume surge: {latest["volume_surge"]:.1f}x average')
                
                elif latest['early_sell']:
                    signal = 'EARLY SELL WARNING'
                    signal_strength = 75
                    entry_price = latest['Close']
                    stop_loss = latest['up']
                    reasons.append(f'⚡ Price near resistance: ${latest["up"]:.2f} ({latest["dist_to_up"]:.1f}% away)')
                    reasons.append(f'📊 RSI: {latest["rsi"]:.1f} (overbought)')
                    reasons.append(f'📉 MACD turning negative')
                    if latest['volume_surge'] > 1.3:
                        reasons.append(f'🔊 Volume surge: {latest["volume_surge"]:.1f}x average')
                
                # TREND CONTINUATION (for monitoring existing positions)
                elif latest['trend'] == 1 and latest['bullish_strength'] >= 70:
                    if latest['days_since_buy'] <= 5:
                        signal = 'RECENT BUY - HOLD'
                        signal_strength = 65
                        reasons.append(f'📈 Strong uptrend ({latest["days_since_buy"]:.0f} days since buy signal)')
                        reasons.append(f'💪 Bullish strength: {latest["bullish_strength"]:.0f}/100')
                        reasons.append(f'Support at: ${latest["supertrend"]:.2f}')
                
                elif latest['trend'] == -1 and latest['bullish_strength'] <= 30:
                    if latest['days_since_sell'] <= 5:
                        signal = 'RECENT SELL - AVOID'
                        signal_strength = 65
                        reasons.append(f'📉 Strong downtrend ({latest["days_since_sell"]:.0f} days since sell signal)')
                        reasons.append(f'Resistance at: ${latest["supertrend"]:.2f}')
                
                # Store result if signal found
                if signal:
                    result = {
                        'Ticker': ticker,
                        'Signal': signal,
                        'Strength': signal_strength,
                        'Price': float(latest['Close']),
                        'Change_%': float(((latest['Close'] - prev['Close']) / prev['Close']) * 100),
                        'Trend': 'UPTREND' if latest['trend'] == 1 else 'DOWNTREND',
                        'Supertrend': float(latest['supertrend']),
                        'RSI': float(latest['rsi']),
                        'MACD': float(latest['macd']),
                        'Volume_Surge': float(latest['volume_surge']),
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
        
        # Convert to DataFrame and sort
        if results:
            results_df = pd.DataFrame(results)
            results_df = results_df.sort_values('Strength', ascending=False)
            return results_df
        else:
            return pd.DataFrame()
    
    def generate_report(self, results_df):
        """Generate detailed trading report"""
        if results_df.empty:
            print("\n" + "="*80)
            print("❌ NO SIGNALS FOUND")
            print("="*80)
            return
        
        print("\n" + "="*80)
        print("📊 SUPERTREND DAILY SCANNER REPORT")
        print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Total Signals: {len(results_df)}")
        print("="*80)
        
        # 1. IMMEDIATE ACTION SIGNALS
        immediate = results_df[results_df['Signal'].isin(['BUY', 'SELL'])]
        if not immediate.empty:
            print("\n🔥 IMMEDIATE ACTION REQUIRED (Official Supertrend Signals)")
            print("-"*80)
            for _, row in immediate.iterrows():
                print(f"\n{row['Ticker']}: {row['Signal']} ⭐ Strength: {row['Strength']}%")
                print(f"  💰 Price: ${row['Price']:.2f} ({row['Change_%']:+.2f}% today)")
                print(f"  📍 Supertrend: ${row['Supertrend']:.2f}")
                if pd.notna(row['Entry']) and pd.notna(row['Stop_Loss']):
                    print(f"  🎯 Entry: ${row['Entry']:.2f} | Stop: ${row['Stop_Loss']:.2f}", end='')
                    if pd.notna(row['Target']):
                        risk = abs(row['Entry'] - row['Stop_Loss'])
                        reward = abs(row['Target'] - row['Entry'])
                        if risk > 0:
                            print(f" | Target: ${row['Target']:.2f} (R/R: {reward/risk:.1f}:1)")
                        else:
                            print(f" | Target: ${row['Target']:.2f}")
                    else:
                        print()
                print(f"  📋 {row['Reasons']}")
        
        # 2. EARLY WARNING SIGNALS
        early = results_df[results_df['Signal'].str.contains('WARNING')]
        if not early.empty:
            print("\n⚠️  EARLY WARNING SIGNALS (Prepare to Act)")
            print("-"*80)
            for _, row in early.iterrows():
                print(f"\n{row['Ticker']}: {row['Signal']} ⭐ Strength: {row['Strength']}%")
                print(f"  💰 Price: ${row['Price']:.2f} ({row['Change_%']:+.2f}% today)")
                print(f"  📊 RSI: {row['RSI']:.1f} | MACD: {row['MACD']:.3f} | Volume: {row['Volume_Surge']:.1f}x")
                print(f"  📋 {row['Reasons']}")
        
        # 3. MONITORING SIGNALS
        monitor = results_df[results_df['Signal'].str.contains('HOLD|AVOID')]
        if not monitor.empty:
            print("\n📌 MONITORING (Recent Signals - Track These)")
            print("-"*80)
            for _, row in monitor.iterrows():
                print(f"{row['Ticker']}: {row['Signal']} | Score: {row['Bullish_Score']:.0f}/100 | " +
                      f"Price: ${row['Price']:.2f} | RSI: {row['RSI']:.1f}")
        
        print("\n" + "="*80)
        
        # Summary statistics
        buy_signals = len(results_df[results_df['Signal'].str.contains('BUY')])
        sell_signals = len(results_df[results_df['Signal'].str.contains('SELL')])
        
        print(f"\n📈 BUY Signals: {buy_signals} | 📉 SELL Signals: {sell_signals}")
        print("="*80 + "\n")


# ==========================================================
# MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":
    
    # Load symbols from CSV files
    SYMBOLS = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    
    if not SYMBOLS:
        print("❌ No symbols loaded. Please check your CSV files.")
        exit()
    
    # Initialize scanner with daily timeframe settings
    scanner = ImprovedSupertrendScanner(
        atr_period=ATR_PERIOD,
        atr_multiplier=ATR_MULTIPLIER,
        use_atr=USE_ATR
    )
    
    # Run scan on DAILY timeframe
    results = scanner.scan_stocks(
        tickers=SYMBOLS,
        period=LOOKBACK_PERIOD,
        interval='1d'  # Daily bars
    )
    
    # Generate formatted report
    scanner.generate_report(results)
    
    # Save results to CSV with timestamp
    if not results.empty:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"supertrend_daily_scan_{timestamp}.csv"
        results.to_csv(filename, index=False)
        print(f"✅ Results saved to: {filename}\n")
        
        # Also save a summary
        summary_file = f"supertrend_summary_{timestamp}.txt"
        with open(summary_file, 'w') as f:
            f.write("SUPERTREND DAILY SCANNER - TOP OPPORTUNITIES\n")
            f.write("="*80 + "\n\n")
            
            top_signals = results.nlargest(10, 'Strength')
            for _, row in top_signals.iterrows():
                f.write(f"{row['Ticker']}: {row['Signal']} (Strength: {row['Strength']}%)\n")
                f.write(f"  Price: ${row['Price']:.2f} | {row['Reasons']}\n\n")
        
        print(f"✅ Summary saved to: {summary_file}\n")

        