"""
PROFESSIONAL MULTI-INDICATOR STOCK SCANNER - FIXED
===================================================
Strategy: Multi-layer confirmation system with 5 validation layers
Target Accuracy: 60-70% win rate
False Signal Filtering: Heavy emphasis on confluence

Author: Professional Trading System
For: eToro UK Trading
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import time
import os
from termcolor import colored

warnings.filterwarnings('ignore')
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

# ==========================================================
# CONFIGURATION
# ==========================================================

# Data settings
SYMBOLS_CSV = "etoro_uk_symbols.csv"
LOOKBACK_PERIOD = "6mo"  # Historical data to download
TIMEFRAME = "1d"         # Daily timeframe

# Signal Quality Requirements (STRICT for accuracy)
MIN_SIGNAL_SCORE = 70         # Minimum score out of 100
REQUIRE_TREND_CONFIRMATION = True
REQUIRE_MOMENTUM_CONFLUENCE = True  # At least 3 momentum indicators must agree
REQUIRE_VOLUME_CONFIRMATION = True
MIN_VOLUME_MULTIPLIER = 1.3   # Volume must be 1.3x average

# Risk Management
MAX_ATR_PERCENT = 8.0         # Maximum volatility
MIN_PRICE = 10.0              # Minimum stock price
MIN_AVG_VOLUME = 1000000      # Minimum average volume

# Position Sizing
ACCOUNT_SIZE = 10000          # Your trading account size (£)
RISK_PER_TRADE = 0.02         # 2% risk per trade
MAX_POSITIONS = 5             # Maximum concurrent positions

# Email Configuration
ENABLE_EMAIL = True
EMAIL_FROM = "roshanraviraj89@gmail.com"
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"
EMAIL_TO = ["roshanraviraj89@gmail.com", "roshanraviraj@yahoo.com"]
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Display Settings
SHOW_PROGRESS = True
SHOW_CALCULATIONS = False

# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def ensure_logs_directory():
    """Create logs directory if it doesn't exist"""
    if not os.path.exists('logs'):
        os.makedirs('logs')
        print("✅ Created 'logs' directory")

def safe_float(value):
    """Safely convert Series or scalar to float"""
    if isinstance(value, pd.Series):
        if len(value) > 0:
            return float(value.iloc[0]) if not pd.isna(value.iloc[0]) else np.nan
        return np.nan
    return float(value) if not pd.isna(value) else np.nan

# ==========================================================
# TECHNICAL INDICATORS - PROFESSIONAL GRADE
# ==========================================================

class TechnicalIndicators:
    """Professional-grade technical indicator calculations"""
    
    @staticmethod
    def normalize_df(df):
        """Handle MultiIndex DataFrames from yfinance"""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df.loc[:, ~df.columns.duplicated()]
    
    @staticmethod
    def calculate_rsi(close, period=14):
        """RSI (Relative Strength Index)"""
        delta = close.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    @staticmethod
    def calculate_macd(close, fast=12, slow=26, signal=9):
        """MACD (Moving Average Convergence Divergence)"""
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        macd_histogram = macd - macd_signal
        return macd, macd_signal, macd_histogram
    
    @staticmethod
    def calculate_stochastic(high, low, close, k_period=14, d_period=3):
        """Stochastic Oscillator"""
        lowest_low = low.rolling(window=k_period).min()
        highest_high = high.rolling(window=k_period).max()
        k = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        d = k.rolling(window=d_period).mean()
        return k, d
    
    @staticmethod
    def calculate_cci(high, low, close, period=20):
        """CCI (Commodity Channel Index)"""
        tp = (high + low + close) / 3
        sma_tp = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        cci = (tp - sma_tp) / (0.015 * mad)
        return cci
    
    @staticmethod
    def calculate_adx(high, low, close, period=14):
        """ADX (Average Directional Index)"""
        high_diff = high.diff()
        low_diff = -low.diff()
        
        plus_dm = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0)
        minus_dm = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0)
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        atr = tr.rolling(window=period).mean()
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)
        
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window=period).mean()
        
        return adx, plus_di, minus_di
    
    @staticmethod
    def calculate_bollinger_bands(close, period=20, std_dev=2):
        """Bollinger Bands"""
        sma = close.rolling(window=period).mean()
        std = close.rolling(window=period).std()
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        return upper, sma, lower
    
    @staticmethod
    def calculate_obv(close, volume):
        """OBV (On-Balance Volume)"""
        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        return obv
    
    @staticmethod
    def calculate_atr(high, low, close, period=14):
        """ATR (Average True Range)"""
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr
    
    @staticmethod
    def calculate_vwap(high, low, close, volume):
        """VWAP (Volume Weighted Average Price)"""
        typical_price = (high + low + close) / 3
        vwap = (typical_price * volume).cumsum() / volume.cumsum()
        return vwap
    
    @staticmethod
    def calculate_ichimoku(high, low, close):
        """Ichimoku Cloud"""
        tenkan_sen = (high.rolling(window=9).max() + low.rolling(window=9).min()) / 2
        kijun_sen = (high.rolling(window=26).max() + low.rolling(window=26).min()) / 2
        senkou_span_a = ((tenkan_sen + kijun_sen) / 2).shift(26)
        senkou_span_b = ((high.rolling(window=52).max() + low.rolling(window=52).min()) / 2).shift(26)
        return tenkan_sen, kijun_sen, senkou_span_a, senkou_span_b
    
    @staticmethod
    def calculate_pivot_points(high, low, close):
        """Pivot Points"""
        # Convert to scalar values
        h = safe_float(high)
        l = safe_float(low)
        c = safe_float(close)
        
        pivot = (h + l + c) / 3
        r1 = 2 * pivot - l
        s1 = 2 * pivot - h
        r2 = pivot + (h - l)
        s2 = pivot - (h - l)
        return pivot, r1, s1, r2, s2

# ==========================================================
# SIGNAL ANALYZER - THE BRAIN
# ==========================================================

class SignalAnalyzer:
    """Analyzes all indicators and generates high-probability signals"""
    
    def __init__(self):
        self.ti = TechnicalIndicators()
    
    def analyze_stock(self, df):
        """Comprehensive analysis of a stock"""
        
        # Normalize DataFrame
        df = self.ti.normalize_df(df)
        
        # Calculate ALL indicators
        indicators = self._calculate_all_indicators(df)
        
        # Layer 1: Trend Analysis
        trend_score, trend_reasons = self._analyze_trend(df, indicators)
        
        # Layer 2: Momentum Analysis
        momentum_score, momentum_reasons = self._analyze_momentum(df, indicators)
        
        # Layer 3: Volume Analysis
        volume_score, volume_reasons = self._analyze_volume(df, indicators)
        
        # Layer 4: Volatility Analysis
        volatility_score, volatility_reasons = self._analyze_volatility(df, indicators)
        
        # Layer 5: Support/Resistance Analysis
        sr_score, sr_reasons = self._analyze_support_resistance(df, indicators)
        
        # Combine scores (weighted)
        total_score = (
            trend_score * 0.30 +
            momentum_score * 0.25 +
            volume_score * 0.20 +
            volatility_score * 0.15 +
            sr_score * 0.10
        )
        
        # Determine signal type
        signal = self._determine_signal(df, indicators, total_score)
        
        # Combine all reasons
        all_reasons = (
            trend_reasons + 
            momentum_reasons + 
            volume_reasons + 
            volatility_reasons + 
            sr_reasons
        )
        
        # Create trade plan
        trade_plan = self._create_trade_plan(df, indicators, signal)
        
        return signal, total_score, all_reasons, trade_plan
    
    def _calculate_all_indicators(self, df):
        """Calculate all technical indicators"""
        
        indicators = {}
        
        close = df['Close']
        high = df['High']
        low = df['Low']
        volume = df['Volume']
        
        # Moving Averages
        indicators['sma_20'] = close.rolling(window=20).mean()
        indicators['sma_50'] = close.rolling(window=50).mean()
        indicators['sma_200'] = close.rolling(window=200).mean()
        indicators['ema_12'] = close.ewm(span=12, adjust=False).mean()
        indicators['ema_26'] = close.ewm(span=26, adjust=False).mean()
        
        # RSI
        indicators['rsi'] = self.ti.calculate_rsi(close, 14)
        
        # MACD
        macd, macd_signal, macd_hist = self.ti.calculate_macd(close)
        indicators['macd'] = macd
        indicators['macd_signal'] = macd_signal
        indicators['macd_histogram'] = macd_hist
        
        # Stochastic
        stoch_k, stoch_d = self.ti.calculate_stochastic(high, low, close)
        indicators['stoch_k'] = stoch_k
        indicators['stoch_d'] = stoch_d
        
        # CCI
        indicators['cci'] = self.ti.calculate_cci(high, low, close)
        
        # ADX
        adx, plus_di, minus_di = self.ti.calculate_adx(high, low, close)
        indicators['adx'] = adx
        indicators['plus_di'] = plus_di
        indicators['minus_di'] = minus_di
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self.ti.calculate_bollinger_bands(close)
        indicators['bb_upper'] = bb_upper
        indicators['bb_middle'] = bb_middle
        indicators['bb_lower'] = bb_lower
        
        # Volume
        indicators['volume_sma'] = volume.rolling(window=20).mean()
        indicators['obv'] = self.ti.calculate_obv(close, volume)
        indicators['vwap'] = self.ti.calculate_vwap(high, low, close, volume)
        
        # ATR
        indicators['atr'] = self.ti.calculate_atr(high, low, close)
        
        # Ichimoku
        tenkan, kijun, senkou_a, senkou_b = self.ti.calculate_ichimoku(high, low, close)
        indicators['tenkan_sen'] = tenkan
        indicators['kijun_sen'] = kijun
        indicators['senkou_span_a'] = senkou_a
        indicators['senkou_span_b'] = senkou_b
        
        # Pivot Points (fixed to use safe_float)
        pivot, r1, s1, r2, s2 = self.ti.calculate_pivot_points(
            high.iloc[-1], low.iloc[-1], close.iloc[-1]
        )
        indicators['pivot'] = pivot
        indicators['resistance_1'] = r1
        indicators['support_1'] = s1
        
        return indicators
    
    def _analyze_trend(self, df, ind):
        """Layer 1: Analyze trend strength and direction"""
        score = 0
        reasons = []
        
        close = safe_float(df['Close'].iloc[-1])
        
        # Moving Average Analysis (40 points)
        sma_50 = safe_float(ind['sma_50'].iloc[-1])
        sma_200 = safe_float(ind['sma_200'].iloc[-1])
        
        if not np.isnan(sma_50) and not np.isnan(sma_200):
            # Golden Cross / Death Cross
            if sma_50 > sma_200:
                score += 20
                reasons.append("✅ Golden Cross (50MA > 200MA) - Bullish")
            elif sma_50 < sma_200:
                score -= 20
                reasons.append("⚠️ Death Cross (50MA < 200MA) - Bearish")
            
            # Price vs Moving Averages
            if close > sma_50:
                score += 10
                reasons.append("✅ Price above 50-day MA")
            else:
                reasons.append("⚠️ Price below 50-day MA")
            
            if close > sma_200:
                score += 10
                reasons.append("✅ Price above 200-day MA (Long-term uptrend)")
            else:
                reasons.append("⚠️ Price below 200-day MA")
        
        # ADX Trend Strength (30 points)
        adx_value = safe_float(ind['adx'].iloc[-1])
        
        if not np.isnan(adx_value):
            if adx_value > 40:
                score += 30
                reasons.append(f"✅ Strong trend (ADX: {adx_value:.1f})")
            elif adx_value > 25:
                score += 20
                reasons.append(f"✅ Moderate trend (ADX: {adx_value:.1f})")
            elif adx_value > 20:
                score += 10
                reasons.append(f"⚠️ Weak trend (ADX: {adx_value:.1f})")
            else:
                reasons.append(f"❌ No clear trend (ADX: {adx_value:.1f})")
        
        # Ichimoku Cloud (30 points)
        senkou_a = safe_float(ind['senkou_span_a'].iloc[-1])
        senkou_b = safe_float(ind['senkou_span_b'].iloc[-1])
        
        if not np.isnan(senkou_a) and not np.isnan(senkou_b):
            cloud_top = max(senkou_a, senkou_b)
            cloud_bottom = min(senkou_a, senkou_b)
            
            if close > cloud_top:
                score += 30
                reasons.append("✅ Price above Ichimoku Cloud (Bullish)")
            elif close < cloud_bottom:
                score -= 30
                reasons.append("⚠️ Price below Ichimoku Cloud (Bearish)")
            else:
                reasons.append("⚠️ Price inside Ichimoku Cloud (Neutral)")
        
        return score, reasons
    
    def _analyze_momentum(self, df, ind):
        """Layer 2: Analyze momentum indicators"""
        score = 0
        reasons = []
        bullish_count = 0
        bearish_count = 0
        
        # RSI (25 points)
        rsi = safe_float(ind['rsi'].iloc[-1])
        
        if not np.isnan(rsi):
            if rsi < 30:
                score += 25
                reasons.append(f"✅ RSI Oversold ({rsi:.1f}) - Bullish reversal potential")
                bullish_count += 1
            elif 40 < rsi < 60:
                score += 15
                reasons.append(f"✅ RSI Neutral ({rsi:.1f})")
            elif rsi > 70:
                score -= 15
                reasons.append(f"⚠️ RSI Overbought ({rsi:.1f}) - Caution")
                bearish_count += 1
            else:
                reasons.append(f"RSI: {rsi:.1f}")
        
        # MACD (25 points)
        macd = safe_float(ind['macd'].iloc[-1])
        macd_sig = safe_float(ind['macd_signal'].iloc[-1])
        macd_hist = safe_float(ind['macd_histogram'].iloc[-1])
        prev_hist = safe_float(ind['macd_histogram'].iloc[-2])
        
        if not np.isnan(macd) and not np.isnan(macd_sig):
            if macd > macd_sig and prev_hist < 0 and macd_hist > 0:
                score += 25
                reasons.append("✅ MACD Bullish Crossover")
                bullish_count += 1
            elif macd > macd_sig:
                score += 15
                reasons.append("✅ MACD Bullish")
                bullish_count += 1
            elif macd < macd_sig:
                reasons.append("⚠️ MACD Bearish")
                bearish_count += 1
        
        # Stochastic (25 points)
        stoch_k = safe_float(ind['stoch_k'].iloc[-1])
        stoch_d = safe_float(ind['stoch_d'].iloc[-1])
        
        if not np.isnan(stoch_k) and not np.isnan(stoch_d):
            if stoch_k < 20 and stoch_d < 20:
                score += 25
                reasons.append(f"✅ Stochastic Oversold ({stoch_k:.1f}) - Bullish")
                bullish_count += 1
            elif stoch_k > 80 and stoch_d > 80:
                score -= 15
                reasons.append(f"⚠️ Stochastic Overbought ({stoch_k:.1f})")
                bearish_count += 1
            elif stoch_k > stoch_d:
                score += 10
                reasons.append("✅ Stochastic Bullish")
                bullish_count += 1
        
        # CCI (25 points)
        cci = safe_float(ind['cci'].iloc[-1])
        
        if not np.isnan(cci):
            if cci < -100:
                score += 25
                reasons.append(f"✅ CCI Oversold ({cci:.1f})")
                bullish_count += 1
            elif cci > 100:
                score -= 15
                reasons.append(f"⚠️ CCI Overbought ({cci:.1f})")
                bearish_count += 1
            elif cci > 0:
                score += 10
                bullish_count += 1
        
        # Momentum Confluence Check
        if REQUIRE_MOMENTUM_CONFLUENCE:
            if bullish_count < 3:
                score = score * 0.5
                reasons.append(f"⚠️ Low momentum confluence ({bullish_count}/4 bullish)")
            else:
                reasons.append(f"✅ Strong momentum confluence ({bullish_count}/4 bullish)")
        
        return score, reasons
    
    def _analyze_volume(self, df, ind):
        """Layer 3: Volume confirmation"""
        score = 0
        reasons = []
        
        latest_volume = safe_float(df['Volume'].iloc[-1])
        avg_volume = safe_float(ind['volume_sma'].iloc[-1])
        
        if np.isnan(avg_volume) or avg_volume == 0:
            return 0, ["⚠️ No volume data"]
        
        volume_ratio = latest_volume / avg_volume
        
        # Volume Surge (40 points)
        if volume_ratio > 2.0:
            score += 40
            reasons.append(f"✅ Exceptional volume surge ({volume_ratio:.1f}x average)")
        elif volume_ratio > 1.5:
            score += 30
            reasons.append(f"✅ Strong volume surge ({volume_ratio:.1f}x average)")
        elif volume_ratio > 1.3:
            score += 20
            reasons.append(f"✅ Good volume ({volume_ratio:.1f}x average)")
        elif volume_ratio > 1.0:
            score += 10
            reasons.append(f"Volume: {volume_ratio:.1f}x average")
        else:
            reasons.append(f"⚠️ Below average volume ({volume_ratio:.1f}x)")
        
        # OBV Trend (30 points)
        obv_current = safe_float(ind['obv'].iloc[-1])
        obv_past = safe_float(ind['obv'].iloc[-10])
        
        if not np.isnan(obv_current) and not np.isnan(obv_past):
            obv_trend = obv_current - obv_past
            
            if obv_trend > 0:
                score += 30
                reasons.append("✅ OBV trending up (Accumulation)")
            else:
                reasons.append("⚠️ OBV trending down (Distribution)")
        
        # VWAP (30 points)
        vwap = safe_float(ind['vwap'].iloc[-1])
        close = safe_float(df['Close'].iloc[-1])
        
        if not np.isnan(vwap):
            if close > vwap:
                score += 30
                reasons.append("✅ Price above VWAP (Institutional support)")
            else:
                reasons.append("⚠️ Price below VWAP")
        
        return score, reasons
    
    def _analyze_volatility(self, df, ind):
        """Layer 4: Volatility and risk assessment"""
        score = 0
        reasons = []
        
        close = safe_float(df['Close'].iloc[-1])
        
        # ATR Analysis (50 points)
        atr = safe_float(ind['atr'].iloc[-1])
        
        if not np.isnan(atr) and not np.isnan(close):
            atr_percent = (atr / close) * 100
            
            if atr_percent < 2:
                score += 50
                reasons.append(f"✅ Low volatility (ATR: {atr_percent:.1f}%) - Stable")
            elif atr_percent < 4:
                score += 35
                reasons.append(f"✅ Moderate volatility (ATR: {atr_percent:.1f}%)")
            elif atr_percent < MAX_ATR_PERCENT:
                score += 20
                reasons.append(f"⚠️ Higher volatility (ATR: {atr_percent:.1f}%)")
            else:
                score += 0
                reasons.append(f"❌ Very high volatility (ATR: {atr_percent:.1f}%) - Risky")
        
        # Bollinger Bands (50 points)
        bb_upper = safe_float(ind['bb_upper'].iloc[-1])
        bb_lower = safe_float(ind['bb_lower'].iloc[-1])
        bb_middle = safe_float(ind['bb_middle'].iloc[-1])
        
        if not np.isnan(bb_upper) and not np.isnan(bb_lower):
            bb_width = ((bb_upper - bb_lower) / bb_middle) * 100
            
            if close < bb_lower:
                score += 50
                reasons.append("✅ Price at lower Bollinger Band (Oversold)")
            elif close > bb_upper:
                score += 0
                reasons.append("⚠️ Price at upper Bollinger Band (Overbought)")
            else:
                score += 25
                reasons.append(f"Bollinger Band width: {bb_width:.1f}%")
        
        return score, reasons
    
    def _analyze_support_resistance(self, df, ind):
        """Layer 5: Support and Resistance levels"""
        score = 0
        reasons = []
        
        close = safe_float(df['Close'].iloc[-1])
        
        # Pivot Points (50 points)
        s1 = ind['support_1']
        
        # Distance from support
        dist_from_support = ((close - s1) / close) * 100
        
        if abs(dist_from_support) < 1:
            score += 50
            reasons.append(f"✅ Near support level (£{s1:.2f})")
        elif abs(dist_from_support) < 3:
            score += 30
            reasons.append(f"✅ Close to support (£{s1:.2f})")
        else:
            score += 10
        
        # 20-day high/low (50 points)
        high_20 = safe_float(df['High'].tail(20).max())
        low_20 = safe_float(df['Low'].tail(20).min())
        
        if not np.isnan(high_20) and not np.isnan(low_20):
            range_position = ((close - low_20) / (high_20 - low_20)) * 100
            
            if range_position < 20:
                score += 50
                reasons.append(f"✅ Near 20-day low ({range_position:.0f}% of range)")
            elif range_position < 40:
                score += 30
                reasons.append(f"Lower part of 20-day range ({range_position:.0f}%)")
            elif range_position > 80:
                score += 0
                reasons.append(f"⚠️ Near 20-day high ({range_position:.0f}% of range)")
            else:
                score += 15
        
        return score, reasons
    
    def _determine_signal(self, df, ind, score):
        """Determine BUY/SELL/HOLD signal"""
        
        if score < MIN_SIGNAL_SCORE:
            return "HOLD"
        
        if REQUIRE_TREND_CONFIRMATION:
            close = safe_float(df['Close'].iloc[-1])
            sma_50 = safe_float(ind['sma_50'].iloc[-1])
            
            if np.isnan(sma_50):
                return "HOLD"
            
            if close > sma_50:
                adx = safe_float(ind['adx'].iloc[-1])
                if not np.isnan(adx):
                    if adx > 20:
                        return "BUY"
                    else:
                        return "HOLD"
                else:
                    return "BUY"
            else:
                if score < 30:
                    return "SELL"
                else:
                    return "HOLD"
        
        return "BUY" if score >= MIN_SIGNAL_SCORE else "HOLD"
    
    def _create_trade_plan(self, df, ind, signal):
        """Create detailed trade plan"""
        
        if signal == "HOLD":
            return None
        
        close = safe_float(df['Close'].iloc[-1])
        atr = safe_float(ind['atr'].iloc[-1])
        
        if np.isnan(close) or np.isnan(atr):
            return None
        
        # Calculate position size (2% risk)
        stop_loss = close - (2 * atr)
        risk_per_share = close - stop_loss
        
        if risk_per_share <= 0:
            return None
        
        risk_amount = ACCOUNT_SIZE * RISK_PER_TRADE
        shares = int(risk_amount / risk_per_share)
        
        if shares <= 0:
            return None
        
        position_value = shares * close
        
        # Calculate targets
        target_1 = close + (risk_per_share * 1.5)
        target_2 = close + (risk_per_share * 2.5)
        target_3 = close + (risk_per_share * 4.0)
        
        plan = {
            'signal': signal,
            'entry_price': close,
            'stop_loss': stop_loss,
            'target_1': target_1,
            'target_2': target_2,
            'target_3': target_3,
            'shares': shares,
            'position_value': position_value,
            'risk_amount': risk_amount,
            'potential_profit_1': (target_1 - close) * shares,
            'potential_profit_2': (target_2 - close) * shares,
            'potential_profit_3': (target_3 - close) * shares,
            'risk_reward_1': 1.5,
            'risk_reward_2': 2.5,
            'risk_reward_3': 4.0,
            'support': ind['support_1'],
            'resistance': ind['resistance_1']
        }
        
        return plan

# ==========================================================
# SCANNER ENGINE
# ==========================================================

class StockScanner:
    """Main scanner that orchestrates the entire process"""
    
    def __init__(self):
        self.analyzer = SignalAnalyzer()
        self.results = []
    
    def load_symbols(self):
        """Load symbols from CSV"""
        try:
            df = pd.read_csv(SYMBOLS_CSV)
            symbols = df['symbol'].tolist()
            print(f"✅ Loaded {len(symbols)} symbols from {SYMBOLS_CSV}")
            return symbols
        except FileNotFoundError:
            print(f"❌ Error: {SYMBOLS_CSV} not found!")
            return []
    
    def scan(self, symbols):
        """Scan all symbols for signals"""
        
        print(f"\n{'='*80}")
        print(f"PROFESSIONAL MULTI-INDICATOR SCANNER")
        print(f"Scanning {len(symbols)} symbols for high-probability setups...")
        print(f"Minimum Score Required: {MIN_SIGNAL_SCORE}/100")
        print(f"{'='*80}\n")
        
        buy_signals = []
        sell_signals = []
        
        filtered_counts = {
            'insufficient_data': 0,
            'low_price': 0,
            'low_volume': 0,
            'high_volatility': 0,
            'low_score': 0,
            'errors': 0
        }
        
        for idx, symbol in enumerate(symbols, 1):
            try:
                if SHOW_PROGRESS:
                    print(f"[{idx}/{len(symbols)}] Analyzing {symbol:8}...", end=" ")
                
                # Download data
                df = yf.download(
                    symbol,
                    period=LOOKBACK_PERIOD,
                    interval=TIMEFRAME,
                    progress=False,
                    auto_adjust=False
                )
                
                if df.empty or len(df) < 100:
                    filtered_counts['insufficient_data'] += 1
                    if SHOW_PROGRESS:
                        print(colored("⚠️ Insufficient data", "yellow"))
                    continue
                
                # Normalize
                df = TechnicalIndicators.normalize_df(df)
                
                # Basic filters
                close = safe_float(df['Close'].iloc[-1])
                avg_volume = safe_float(df['Volume'].tail(20).mean())
                
                # Price filter
                if close < MIN_PRICE:
                    filtered_counts['low_price'] += 1
                    if SHOW_PROGRESS:
                        print(colored(f"⚠️ Price £{close:.2f} < £{MIN_PRICE}", "yellow"))
                    continue
                
                # Volume filter
                if avg_volume < MIN_AVG_VOLUME:
                    filtered_counts['low_volume'] += 1
                    if SHOW_PROGRESS:
                        print(colored(f"⚠️ Low volume ({avg_volume:,.0f})", "yellow"))
                    continue
                
                # Analyze stock
                signal, score, reasons, trade_plan = self.analyzer.analyze_stock(df)
                
                # Score filter
                if score < MIN_SIGNAL_SCORE:
                    filtered_counts['low_score'] += 1
                    if SHOW_PROGRESS:
                        print(colored(f"⚪ Score: {score:.0f}/100 (Below threshold)", "white"))
                    continue
                
                # Store results
                result = {
                    'symbol': symbol,
                    'signal': signal,
                    'score': score,
                    'price': close,
                    'reasons': reasons,
                    'trade_plan': trade_plan
                }
                
                if signal == "BUY":
                    buy_signals.append(result)
                    if SHOW_PROGRESS:
                        print(colored(f"✅ BUY - Score: {score:.0f}/100", "green"))
                elif signal == "SELL":
                    sell_signals.append(result)
                    if SHOW_PROGRESS:
                        print(colored(f"🔴 SELL - Score: {score:.0f}/100", "red"))
                else:
                    if SHOW_PROGRESS:
                        print(colored(f"⚪ HOLD - Score: {score:.0f}/100", "white"))
                
            except Exception as e:
                filtered_counts['errors'] += 1
                if SHOW_PROGRESS:
                    print(colored(f"❌ Error: {str(e)[:50]}", "red"))
                continue
        
        # Print summary
        self._print_summary(len(symbols), buy_signals, sell_signals, filtered_counts)
        
        return buy_signals, sell_signals
    
    def _print_summary(self, total, buy_signals, sell_signals, filtered):
        """Print scan summary"""
        
        print(f"\n{'='*80}")
        print("SCAN SUMMARY")
        print(f"{'='*80}")
        print(f"Total symbols scanned: {total}")
        print(f"🟢 BUY signals: {len(buy_signals)}")
        print(f"🔴 SELL signals: {len(sell_signals)}")
        
        print(f"\nFiltered out:")
        print(f"  • Insufficient data: {filtered['insufficient_data']}")
        print(f"  • Low price (< £{MIN_PRICE}): {filtered['low_price']}")
        print(f"  • Low volume: {filtered['low_volume']}")
        print(f"  • Below score threshold: {filtered['low_score']}")
        print(f"  • Errors: {filtered['errors']}")
        print(f"{'='*80}\n")

# ==========================================================
# REPORT GENERATOR
# ==========================================================

def generate_report(buy_signals, sell_signals):
    """Generate detailed trading report"""
    
    report = []
    report.append("="*80)
    report.append("PROFESSIONAL MULTI-INDICATOR SCANNER REPORT")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S GMT')}")
    report.append(f"For: eToro UK Trading Account")
    report.append("="*80)
    
    # BUY SIGNALS
    if buy_signals:
        buy_signals_sorted = sorted(buy_signals, key=lambda x: x['score'], reverse=True)
        
        report.append("\n🟢 BUY SIGNALS - HIGH PROBABILITY SETUPS")
        report.append("="*80)
        
        for i, sig in enumerate(buy_signals_sorted, 1):
            plan = sig['trade_plan']
            
            report.append(f"\n{'█'*80}")
            report.append(f"#{i} - {sig['symbol']} | Score: {sig['score']:.0f}/100 | Price: £{sig['price']:.2f}")
            report.append(f"{'█'*80}")
            
            if plan:
                report.append(f"\n📊 TRADE PLAN:")
                report.append(f"  Entry: £{plan['entry_price']:.2f}")
                report.append(f"  Position Size: {plan['shares']} shares = £{plan['position_value']:,.2f}")
                report.append(f"  Stop Loss: £{plan['stop_loss']:.2f} (Risk: £{plan['risk_amount']:,.2f})")
                report.append(f"\n  🎯 TARGETS:")
                report.append(f"     Target 1 (1.5R): £{plan['target_1']:.2f} → Profit: £{plan['potential_profit_1']:,.2f}")
                report.append(f"     Target 2 (2.5R): £{plan['target_2']:.2f} → Profit: £{plan['potential_profit_2']:,.2f}")
                report.append(f"     Target 3 (4.0R): £{plan['target_3']:.2f} → Profit: £{plan['potential_profit_3']:,.2f}")
                report.append(f"\n  📍 KEY LEVELS:")
                report.append(f"     Support: £{plan['support']:.2f}")
                report.append(f"     Resistance: £{plan['resistance']:.2f}")
            
            report.append(f"\n  💡 ANALYSIS:")
            for reason in sig['reasons'][:10]:
                report.append(f"     {reason}")
            
            report.append("")
    
    # SELL SIGNALS
    if sell_signals:
        sell_signals_sorted = sorted(sell_signals, key=lambda x: x['score'], reverse=True)
        
        report.append("\n🔴 SELL SIGNALS - TAKE PROFITS / EXIT POSITIONS")
        report.append("="*80)
        
        for i, sig in enumerate(sell_signals_sorted, 1):
            report.append(f"\n{sig['symbol']} - Score: {sig['score']:.0f}/100 - Price: £{sig['price']:.2f}")
            report.append(f"Reasons:")
            for reason in sig['reasons'][:5]:
                report.append(f"  • {reason}")
            report.append("")
    
    if not buy_signals and not sell_signals:
        report.append("\n❌ No high-probability signals found today.")
        report.append("\n💡 This is normal - quality over quantity!")
        report.append("   The scanner filters aggressively for accuracy.")
    
    report.append("\n" + "="*80)
    report.append("⚠️  RISK DISCLAIMER")
    report.append("="*80)
    report.append("This scanner is for informational purposes only.")
    report.append("• Always do your own research before trading")
    report.append("• Never risk more than you can afford to lose")
    report.append("• Past performance does not guarantee future results")
    report.append("• Consider seeking advice from a qualified financial advisor")
    report.append("="*80)
    
    return "\n".join(report)

# ==========================================================
# EMAIL NOTIFICATION
# ==========================================================

def send_email(buy_signals, sell_signals, report_text):
    """Send email with scan results"""
    
    if not ENABLE_EMAIL:
        print("📧 Email notifications disabled")
        return
    
    try:
        print("\n📧 Preparing email notification...")
        
        ensure_logs_directory()
        
        msg = MIMEMultipart()
        msg['From'] = EMAIL_FROM
        msg['To'] = ", ".join(EMAIL_TO)
        
        buy_count = len(buy_signals)
        sell_count = len(sell_signals)
        
        subject = f"🎯 Stock Scanner: {buy_count} BUY Signals - {datetime.now().strftime('%d %b %Y')}"
        msg['Subject'] = subject
        
        # Email body
        body = f"""Professional Multi-Indicator Stock Scanner
{datetime.now().strftime('%d %B %Y, %H:%M GMT')}

SUMMARY:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
🟢 BUY Signals: {buy_count}
🔴 SELL Signals: {sell_count}

"""
        
        if buy_signals:
            body += "TOP 3 BUY OPPORTUNITIES:\n" + "━"*40 + "\n\n"
            
            for i, sig in enumerate(sorted(buy_signals, key=lambda x: x['score'], reverse=True)[:3], 1):
                plan = sig['trade_plan']
                body += f"{i}. {sig['symbol']} - Score: {sig['score']:.0f}/100\n"
                body += f"   Price: £{sig['price']:.2f}\n"
                if plan:
                    body += f"   Entry: {plan['shares']} shares @ £{plan['entry_price']:.2f}\n"
                    body += f"   Stop: £{plan['stop_loss']:.2f} | Target: £{plan['target_2']:.2f}\n"
                    body += f"   Risk: £{plan['risk_amount']:,.0f} | Potential: £{plan['potential_profit_2']:,.0f}\n"
                body += "\n"
        
        body += "\n📎 Full detailed report attached.\n\n"
        body += "⚠️  Trade responsibly. This is not financial advice.\n"
        body += "Always do your own research before making any trades."
        
        msg.attach(MIMEText(body, 'plain'))
        
        # Attach report - FIXED
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_filepath = os.path.join('logs', f'scanner_report_{timestamp}.txt')
        
        with open(report_filepath, 'w') as f:
            f.write(report_text)
        
        filename_only = os.path.basename(report_filepath)
        
        with open(report_filepath, 'rb') as f:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(f.read())
            encoders.encode_base64(part)
            part.add_header('Content-Disposition', f'attachment; filename={filename_only}')
            msg.attach(part)
        
        print(f"   └─ Attachment added: {filename_only}")
        
        # Send
        print(f"   └─ Connecting to {SMTP_SERVER}...")
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        server.quit()
        
        print(f"\n✅ Email sent successfully to {', '.join(EMAIL_TO)}")
        print(f"✅ Report saved: {report_filepath}")
        
    except Exception as e:
        print(f"❌ Email failed: {str(e)}")

# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":
    
    print("\n" + "="*80)
    print("PROFESSIONAL MULTI-INDICATOR STOCK SCANNER")
    print("For eToro UK Trading")
    print("="*80 + "\n")
    
    # Ensure logs directory
    ensure_logs_directory()
    
    # Initialize scanner
    scanner = StockScanner()
    
    # Load symbols
    symbols = scanner.load_symbols()
    
    if not symbols:
        print("❌ No symbols to scan. Exiting.")
        exit()
    
    # Run scan
    buy_signals, sell_signals = scanner.scan(symbols)
    
    # Generate report
    report = generate_report(buy_signals, sell_signals)
    
    # Print to console
    print("\n" + report)
    
    # Save to file in logs directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_file = os.path.join('logs', f'scanner_report_{timestamp}.txt')
    with open(report_file, 'w') as f:
        f.write(report)
    
    # Save signals to CSV in logs directory
    if buy_signals:
        buy_df = pd.DataFrame([{
            'Symbol': s['symbol'],
            'Score': s['score'],
            'Price': s['price'],
            'Entry': s['trade_plan']['entry_price'] if s['trade_plan'] else None,
            'Stop': s['trade_plan']['stop_loss'] if s['trade_plan'] else None,
            'Target': s['trade_plan']['target_2'] if s['trade_plan'] else None,
            'Shares': s['trade_plan']['shares'] if s['trade_plan'] else None
        } for s in buy_signals])
        buy_file = os.path.join('logs', f'buy_signals_{timestamp}.csv')
        buy_df.to_csv(buy_file, index=False)
        print(f"\n✅ BUY signals saved to: {buy_file}")
    
    # Send email
    send_email(buy_signals, sell_signals, report)
    
    print("\n✅ Scan complete!\n") 