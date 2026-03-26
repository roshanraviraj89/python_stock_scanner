"""
UNIVERSAL SMART MONEY CONCEPTS SCANNER
=======================================
Supports: Stocks, ETFs, Indices, Commodities, Forex, Crypto

Asset Classes:
- STOCKS: US Stocks (AAPL, MSFT, etc.)
- INDICES: Market Indices (^GSPC, ^DJI, etc.)
- COMMODITIES: Futures (GC=F, CL=F, etc.)
- FOREX: Currency Pairs (EURUSD=X, GBPUSD=X, etc.)
- CRYPTO: Cryptocurrencies (BTC-USD, ETH-USD, etc.)

Usage:
python universal_smc_scanner.py --asset-class STOCKS
python universal_smc_scanner.py --asset-class FOREX
python universal_smc_scanner.py --asset-class CRYPTO
"""

import os
import sys
import argparse
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ==========================================================
# ASSET CLASS DETECTION & CONFIGURATION
# ==========================================================

class AssetClassConfig:
    """Configuration for different asset classes"""
    
    STOCKS = {
        'name': 'US Stocks',
        'symbols_file': 'symbols_large_cap_stocks.csv',
        'min_volume': 300000,
        'min_price': 5.0,
        'max_price': None,
        'min_market_cap': 1_000_000_000,
        'use_volume_filter': True,
        'use_earnings_filter': True,
        'use_market_cap_filter': True,
        'data_period': '6mo',
        'data_interval': '1d',
        'swing_length': 50,
        'min_strength': 60,
        'fvg_threshold': 0.5,
    }
    
    INDICES = {
        'name': 'Market Indices',
        'symbols': ['^GSPC', '^DJI', '^IXIC', '^RUT', '^VIX', 
                   '^FTSE', '^N225', '^HSI', '^GDAXI', '^FCHI'],
        'min_volume': 0,  # No volume filter
        'min_price': 0,
        'max_price': None,
        'min_market_cap': None,
        'use_volume_filter': False,
        'use_earnings_filter': False,
        'use_market_cap_filter': False,
        'data_period': '6mo',
        'data_interval': '1d',
        'swing_length': 50,
        'min_strength': 65,  # Higher threshold for cleaner signals
        'fvg_threshold': 0.5,
    }
    
    COMMODITIES = {
        'name': 'Commodities',
        'symbols': ['GC=F', 'SI=F', 'CL=F', 'NG=F', 'HG=F',  # Metals & Energy
                   'ZC=F', 'ZW=F', 'ZS=F', 'KC=F', 'SB=F'],  # Agriculture
        'min_volume': 0,
        'min_price': 0,
        'max_price': None,
        'min_market_cap': None,
        'use_volume_filter': False,
        'use_earnings_filter': False,
        'use_market_cap_filter': False,
        'data_period': '6mo',
        'data_interval': '1d',
        'swing_length': 40,  # Slightly lower for commodities
        'min_strength': 60,
        'fvg_threshold': 0.6,  # Commodities have larger gaps
    }
    
    FOREX = {
        'name': 'Forex (Currency Pairs)',
        'symbols': ['EURUSD=X', 'GBPUSD=X', 'USDJPY=X', 'AUDUSD=X',
                   'USDCAD=X', 'NZDUSD=X', 'USDCHF=X', 'EURGBP=X'],
        'min_volume': 0,  # Forex volume unreliable
        'min_price': 0,
        'max_price': None,
        'min_market_cap': None,
        'use_volume_filter': False,  # CRITICAL: Don't use volume for forex
        'use_earnings_filter': False,
        'use_market_cap_filter': False,
        'data_period': '3mo',  # Shorter for 24hr markets
        'data_interval': '4h',  # 4-hour candles better for forex
        'swing_length': 30,  # Adjusted for 4H timeframe
        'min_strength': 65,
        'fvg_threshold': 0.4,  # Forex has tighter spreads
    }
    
    CRYPTO = {
        'name': 'Cryptocurrencies',
        'symbols': ['BTC-USD', 'ETH-USD', 'BNB-USD', 'SOL-USD',
                   'ADA-USD', 'XRP-USD', 'DOGE-USD', 'DOT-USD'],
        'min_volume': 1_000_000,  # High volume needed
        'min_price': 0.01,  # Some altcoins trade low
        'max_price': None,
        'min_market_cap': 100_000_000,  # $100M minimum
        'use_volume_filter': True,
        'use_earnings_filter': False,
        'use_market_cap_filter': True,
        'data_period': '3mo',
        'data_interval': '4h',  # 4-hour for crypto
        'swing_length': 30,
        'min_strength': 65,
        'fvg_threshold': 0.8,  # Crypto very volatile
    }
    
    @staticmethod
    def get_config(asset_class):
        """Get configuration for asset class"""
        configs = {
            'STOCKS': AssetClassConfig.STOCKS,
            'INDICES': AssetClassConfig.INDICES,
            'COMMODITIES': AssetClassConfig.COMMODITIES,
            'FOREX': AssetClassConfig.FOREX,
            'CRYPTO': AssetClassConfig.CRYPTO,
        }
        return configs.get(asset_class.upper(), AssetClassConfig.STOCKS)

# ==========================================================
# SYMBOL DETECTION
# ==========================================================

def detect_asset_class(symbol):
    """Auto-detect asset class from symbol format"""
    
    if symbol.startswith('^'):
        return 'INDICES'
    elif symbol.endswith('=F'):
        return 'COMMODITIES'
    elif symbol.endswith('=X'):
        return 'FOREX'
    elif '-USD' in symbol or '-USDT' in symbol:
        return 'CRYPTO'
    else:
        return 'STOCKS'

def load_symbols(asset_class, config):
    """Load symbols based on asset class"""
    
    # If symbols are defined in config, use those
    if 'symbols' in config:
        print(f"✓ Using {len(config['symbols'])} pre-defined {config['name']} symbols")
        return config['symbols']
    
    # Otherwise load from CSV
    if 'symbols_file' in config:
        try:
            df = pd.read_csv(config['symbols_file'])
            if 'symbol' in df.columns:
                symbols = df["symbol"].dropna().tolist()
            elif 'Symbol' in df.columns:
                symbols = df["Symbol"].dropna().tolist()
            print(f"✓ Loaded {len(symbols)} symbols from {config['symbols_file']}")
            return list(set(symbols))
        except FileNotFoundError:
            print(f"⚠️  Warning: {config['symbols_file']} not found")
            return []
    
    return []

# ==========================================================
# ASSET-CLASS-AWARE FILTERS
# ==========================================================

def apply_asset_class_filters(df, symbol, config):
    """Apply filters appropriate for asset class"""
    
    latest_price = df['Close'].iloc[-1]
    avg_volume = df['Volume'].tail(20).mean() if 'Volume' in df.columns else 0
    
    # Price filter
    if config['min_price'] > 0:
        if latest_price < config['min_price']:
            return False, f"Price ${latest_price:.2f} < ${config['min_price']}"
    
    if config['max_price'] is not None:
        if latest_price > config['max_price']:
            return False, f"Price ${latest_price:.2f} > ${config['max_price']}"
    
    # Volume filter (only if enabled)
    if config['use_volume_filter']:
        if avg_volume < config['min_volume']:
            return False, f"Low volume ({avg_volume:,.0f})"
    
    # Market cap filter (only for stocks/crypto)
    if config['use_market_cap_filter']:
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            market_cap = info.get('marketCap', 0)
            
            if market_cap < config['min_market_cap']:
                return False, f"Market cap ${market_cap/1e9:.2f}B too low"
        except:
            pass  # If we can't get market cap, don't filter
    
    return True, "Passed filters"

# ==========================================================
# SIMPLIFIED SMC CORE (From previous scanner)
# ==========================================================

def calculate_atr(df, period=14):
    """Calculate ATR"""
    high = df['High']
    low = df['Low']
    close = df['Close']
    
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return atr

def detect_swing_points(df, length):
    """Detect swing highs and lows"""
    swing_highs = []
    swing_lows = []
    
    for i in range(length, len(df) - length):
        if df['High'].iloc[i] == df['High'].iloc[i-length:i+length+1].max():
            swing_highs.append(i)
        if df['Low'].iloc[i] == df['Low'].iloc[i-length:i+length+1].min():
            swing_lows.append(i)
    
    return swing_highs, swing_lows

def detect_market_structure(df, length):
    """Detect BOS and CHoCH"""
    swing_highs, swing_lows = detect_swing_points(df, length)
    
    if len(swing_highs) < 2 or len(swing_lows) < 2:
        return None, None
    
    bos_bull = False
    choch_bull = False
    bos_bear = False
    choch_bear = False
    
    current_close = df['Close'].iloc[-1]
    
    if len(swing_highs) >= 2:
        prev_high = df['High'].iloc[swing_highs[-2]]
        if current_close > prev_high:
            bos_bull = True
    
    if len(swing_lows) >= 2:
        prev_low = df['Low'].iloc[swing_lows[-2]]
        if current_close < prev_low:
            bos_bear = True
    
    # Calculate strength score
    score = 50
    if bos_bull:
        score += 30
    elif bos_bear:
        score -= 30
    
    return {
        'bos_bull': bos_bull,
        'bos_bear': bos_bear,
        'choch_bull': choch_bull,
        'choch_bear': choch_bear,
        'strength': max(0, min(100, score))
    }, swing_highs[-1] if swing_highs else None

# ==========================================================
# MAIN SCANNER
# ==========================================================

def scan_symbol(symbol, config):
    """Scan single symbol with asset-class-aware settings"""
    
    try:
        # Download data with asset-specific settings
        df = yf.download(
            symbol,
            period=config['data_period'],
            interval=config['data_interval'],
            progress=False,
            auto_adjust=True
        )
        
        if df.empty or len(df) < 50:
            return None, "Insufficient data"
        
        # Normalize columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        # Apply asset-class-specific filters
        passed, reason = apply_asset_class_filters(df, symbol, config)
        if not passed:
            return None, reason
        
        # Calculate ATR
        atr = calculate_atr(df)
        
        # Detect market structure
        structure, swing_idx = detect_market_structure(df, config['swing_length'])
        
        if structure is None:
            return None, "No structure"
        
        # Filter by minimum strength
        if structure['strength'] < config['min_strength']:
            return None, f"Weak signal ({structure['strength']}/100)"
        
        # Determine signal
        if structure['bos_bull']:
            signal = 'BUY'
        elif structure['bos_bear']:
            signal = 'SELL'
        else:
            signal = 'NEUTRAL'
        
        # Build result
        current_price = df['Close'].iloc[-1]
        current_volume = df['Volume'].iloc[-1] if 'Volume' in df.columns else 0
        avg_volume = df['Volume'].tail(20).mean() if 'Volume' in df.columns else 0
        
        result = {
            'symbol': symbol,
            'asset_class': detect_asset_class(symbol),
            'signal': signal,
            'strength': structure['strength'],
            'price': current_price,
            'volume': current_volume,
            'avg_volume': avg_volume,
            'volume_ratio': current_volume / avg_volume if avg_volume > 0 else 0,
            'bos_bull': structure['bos_bull'],
            'bos_bear': structure['bos_bear'],
            'date': df.index[-1]
        }
        
        return result, "Success"
        
    except Exception as e:
        return None, f"Error: {str(e)[:50]}"

def scan_all_symbols(symbols, config):
    """Scan all symbols for an asset class"""
    
    print(f"\n{'='*80}")
    print(f"🎯 SCANNING {config['name'].upper()}")
    print(f"Symbols: {len(symbols)}")
    print(f"Timeframe: {config['data_interval']}")
    print(f"{'='*80}\n")
    
    all_signals = []
    
    for idx, symbol in enumerate(symbols, 1):
        print(f"[{idx}/{len(symbols)}] {symbol:12}...", end=" ")
        
        result, message = scan_symbol(symbol, config)
        
        if result is None:
            print(f"⚪ {message}")
        else:
            all_signals.append(result)
            
            if result['signal'] == 'BUY':
                print(f"✅ BUY ({result['strength']}/100)")
            elif result['signal'] == 'SELL':
                print(f"🔴 SELL ({result['strength']}/100)")
            else:
                print(f"⚪ NEUTRAL ({result['strength']}/100)")
    
    return all_signals

# ==========================================================
# REPORT GENERATOR
# ==========================================================

def generate_report(signals, asset_class_name):
    """Generate report for asset class"""
    
    report = []
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    buy_signals = [s for s in signals if s['signal'] == 'BUY']
    sell_signals = [s for s in signals if s['signal'] == 'SELL']
    
    buy_signals.sort(key=lambda x: x['strength'], reverse=True)
    sell_signals.sort(key=lambda x: x['strength'], reverse=True)
    
    report.append("="*80)
    report.append(f"🎯 {asset_class_name.upper()} - SMART MONEY CONCEPTS REPORT")
    report.append(f"Generated: {timestamp}")
    report.append(f"Signals: {len(buy_signals)} BUY | {len(sell_signals)} SELL")
    report.append("="*80)
    
    if buy_signals:
        report.append("\n✅ BUY OPPORTUNITIES")
        report.append("-"*80)
        
        for sig in buy_signals[:10]:
            report.append(f"\n{sig['symbol']:12} ${sig['price']:>10.2f}")
            report.append(f"  Strength: {sig['strength']}/100")
            if sig['volume_ratio'] > 0:
                report.append(f"  Volume: {sig['volume_ratio']:.1f}x")
            if sig['bos_bull']:
                report.append(f"  📈 Bullish BOS (Break of Structure)")
    
    if sell_signals:
        report.append("\n\n🔴 SELL SIGNALS")
        report.append("-"*80)
        
        for sig in sell_signals[:10]:
            report.append(f"\n{sig['symbol']:12} ${sig['price']:>10.2f}")
            report.append(f"  Strength: {sig['strength']}/100")
            if sig['bos_bear']:
                report.append(f"  📉 Bearish BOS")
    
    report.append(f"\n{'='*80}")
    report.append(f"SUMMARY: {len(buy_signals)} BUY | {len(sell_signals)} SELL")
    report.append("="*80)
    
    return "\n".join(report)

# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():
    """Main execution with command-line arguments"""
    
    parser = argparse.ArgumentParser(description='Universal SMC Scanner')
    parser.add_argument(
        '--asset-class',
        type=str,
        default='STOCKS',
        choices=['STOCKS', 'INDICES', 'COMMODITIES', 'FOREX', 'CRYPTO'],
        help='Asset class to scan'
    )
    
    args = parser.parse_args()
    
    # Get configuration for asset class
    config = AssetClassConfig.get_config(args.asset_class)
    
    print("\n" + "="*80)
    print("🌍 UNIVERSAL SMART MONEY CONCEPTS SCANNER")
    print("="*80)
    print(f"\nAsset Class: {config['name']}")
    print(f"Timeframe: {config['data_interval']}")
    print(f"Period: {config['data_period']}")
    print(f"Swing Length: {config['swing_length']}")
    print("\n" + "="*80 + "\n")
    
    # Load symbols
    symbols = load_symbols(args.asset_class, config)
    
    if not symbols:
        print(f"❌ No symbols loaded for {args.asset_class}")
        return
    
    # Scan symbols
    signals = scan_all_symbols(symbols, config)
    
    # Generate report
    report = generate_report(signals, config['name'])
    
    print("\n" + report)
    
    # Save results
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = f"logs/smc_{args.asset_class.lower()}_{timestamp}.txt"
    
    os.makedirs('logs', exist_ok=True)
    with open(report_file, 'w') as f:
        f.write(report)
    
    print(f"\n✅ Report saved: {report_file}\n")

if __name__ == "__main__":
    main()
