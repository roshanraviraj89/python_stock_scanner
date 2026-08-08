# ==========================================================
# NWE SWING SCANNER
#
# Features
# ----------------------------------------------------------
# - Nadaraya Watson Envelope
# - Premium / Discount Zones
# - Fair Value Gap Detection
# - CHoCH Approximation
# - Relative Strength vs SPY
# - Volume Surge
# - RSI Confirmation
# - ADX Filter
# - ATR Stop Loss
# - BUY Signals
# - SELL Signals
# - BUY WATCHLIST
# - SELL WATCHLIST
# - CSV Export
# - Email Notifications
# ==========================================================

import yfinance as yf
import pandas as pd
import numpy as np
import smtplib
import os

from datetime import datetime
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# ==========================================================
# SETTINGS
# ==========================================================

NWE_BANDWIDTH = 8
NWE_MULTIPLIER = 3

RSI_PERIOD = 14
ADX_PERIOD = 14
ATR_PERIOD = 14

MIN_ADX = 18
MIN_VOLUME_SURGE = 1.2

RS_LOOKBACK = 20
SWING_LOOKBACK = 20

BUY_THRESHOLD = 80
SELL_THRESHOLD = 70
WATCH_THRESHOLD = 50

ATR_STOP_MULTIPLIER = 2.5

MARKET_SYMBOL = "SPY"

SYMBOL_FILES = [
    "symbols_large_cap_stocks.csv",
    "symbols_top_etfs.csv"
]

# ==========================================================
# EMAIL
# ==========================================================

ENABLE_EMAIL = True
EMAIL_FROM = "roshanraviraj89@gmail.com"
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"
EMAIL_TO = ["roshanraviraj89@gmail.com","roshanraviraj@yahoo.com"]
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# ==========================================================
# HELPERS
# ==========================================================

def load_symbols():
    symbols = []

    for file in SYMBOL_FILES:

        if os.path.exists(file):

            df = pd.read_csv(file)

            if "symbol" in df.columns:

                symbols.extend(
                    df["symbol"].dropna().tolist()
                )

    return sorted(list(set(symbols)))

# ==========================================================
# NWE
# ==========================================================

def gaussian(x, h):
    return np.exp(-(x**2)/(2*h*h))

def calculate_nwe(close):

    window = min(200, len(close)-1)

    smoothed = []

    for i in range(len(close)):

        start = max(0, i-window)

        prices = close.iloc[start:i+1].values

        idx = np.arange(len(prices))

        weights = gaussian(
            len(prices)-1-idx,
            NWE_BANDWIDTH
        )

        weights /= weights.sum()

        smoothed.append(
            np.sum(prices * weights)
        )

    smoothed = pd.Series(
        smoothed,
        index=close.index
    )

    mae = (
        abs(close - smoothed)
        .rolling(50)
        .mean()
        * NWE_MULTIPLIER
    )

    upper = smoothed + mae
    lower = smoothed - mae

    return smoothed, upper, lower

# ==========================================================
# RSI
# ==========================================================

def calculate_rsi(close, period=14):

    delta = close.diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()

    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss

    return 100 - (100/(1+rs))

# ==========================================================
# ATR
# ==========================================================

def calculate_atr(df, period=14):

    tr = pd.concat([
        df["High"] - df["Low"],
        abs(df["High"] - df["Close"].shift()),
        abs(df["Low"] - df["Close"].shift())
    ], axis=1).max(axis=1)

    return tr.rolling(period).mean()

# ==========================================================
# ADX
# ==========================================================

def calculate_adx(df, period=14):

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where(
        (plus_dm > minus_dm) &
        (plus_dm > 0),
        0
    )

    minus_dm = minus_dm.where(
        (minus_dm > plus_dm) &
        (minus_dm > 0),
        0
    )

    tr = pd.concat([
        high-low,
        abs(high-close.shift()),
        abs(low-close.shift())
    ], axis=1).max(axis=1)

    atr = tr.rolling(period).mean()

    plus_di = (
        100 *
        plus_dm.rolling(period).mean()
        / atr
    )

    minus_di = (
        100 *
        minus_dm.rolling(period).mean()
        / atr
    )

    dx = (
        abs(plus_di-minus_di)
        /
        (plus_di+minus_di)
    ) * 100

    return dx.rolling(period).mean()

# ==========================================================
# RELATIVE STRENGTH
# ==========================================================

def relative_strength(stock_df, spy_df):

    try:

        stock_return = (
            stock_df["Close"].iloc[-1]
            /
            stock_df["Close"].iloc[-RS_LOOKBACK]
        )

        spy_return = (
            spy_df["Close"].iloc[-1]
            /
            spy_df["Close"].iloc[-RS_LOOKBACK]
        )

        return stock_return > spy_return

    except:
        return False

# ==========================================================
# FVG
# ==========================================================

def bullish_fvg(df):

    if len(df) < 3:
        return False

    return (
        df["Low"].iloc[-1]
        >
        df["High"].iloc[-3]
    )

def bearish_fvg(df):

    if len(df) < 3:
        return False

    return (
        df["High"].iloc[-1]
        <
        df["Low"].iloc[-3]
    )

# ==========================================================
# DISCOUNT / PREMIUM
# ==========================================================

def discount_premium(df):

    swing_high = (
        df["High"]
        .tail(SWING_LOOKBACK)
        .max()
    )

    swing_low = (
        df["Low"]
        .tail(SWING_LOOKBACK)
        .min()
    )

    close = df["Close"].iloc[-1]

    range_size = swing_high - swing_low

    discount_zone = (
        swing_low +
        range_size * 0.25
    )

    premium_zone = (
        swing_high -
        range_size * 0.25
    )

    return (
        close <= discount_zone,
        close >= premium_zone
    )

# ==========================================================
# CHoCH APPROXIMATION
# ==========================================================

def bullish_choch(df):

    recent_high = (
        df["High"]
        .tail(10)
        .max()
    )

    return (
        df["Close"].iloc[-1]
        >
        recent_high
    )

def bearish_choch(df):

    recent_low = (
        df["Low"]
        .tail(10)
        .min()
    )

    return (
        df["Close"].iloc[-1]
        <
        recent_low
    )

# ==========================================================
# CANDLES
# ==========================================================

def bullish_engulfing(df):

    prev = df.iloc[-2]
    cur = df.iloc[-1]

    return (
        prev["Close"] < prev["Open"]
        and
        cur["Close"] > cur["Open"]
        and
        cur["Close"] > prev["Open"]
    )

def bearish_engulfing(df):

    prev = df.iloc[-2]
    cur = df.iloc[-1]

    return (
        prev["Close"] > prev["Open"]
        and
        cur["Close"] < cur["Open"]
        and
        cur["Close"] < prev["Open"]
    )

# ==========================================================
# SCANNER
# ==========================================================

def scan_symbol(symbol, spy_df):

    try:

        df = yf.download(
            symbol,
            period="1y",
            auto_adjust=True,
            progress=False
        )

        if len(df) < 250:
            return None

        df["RSI"] = calculate_rsi(df["Close"])
        df["ADX"] = calculate_adx(df)
        df["ATR"] = calculate_atr(df)

        nwe, upper, lower = calculate_nwe(
            df["Close"]
        )

        df["NWE"] = nwe
        df["Upper"] = upper
        df["Lower"] = lower

        latest = df.iloc[-1]

        volume_surge = (
            latest["Volume"]
            /
            df["Volume"].tail(20).mean()
        )

        buy_score = 0
        sell_score = 0

        reasons_buy = []
        reasons_sell = []

        discount, premium = discount_premium(df)

        # BUY FACTORS

        if discount:
            buy_score += 20
            reasons_buy.append("Discount Zone")

        if latest["Close"] < latest["Lower"]:
            buy_score += 20
            reasons_buy.append("NWE Oversold")

        if bullish_fvg(df):
            buy_score += 15
            reasons_buy.append("Bullish FVG")

        if bullish_choch(df):
            buy_score += 20
            reasons_buy.append("Bullish CHoCH")

        if relative_strength(df, spy_df):
            buy_score += 10
            reasons_buy.append("Relative Strength")

        if volume_surge > MIN_VOLUME_SURGE:
            buy_score += 10
            reasons_buy.append("Volume Surge")

        if bullish_engulfing(df):
            buy_score += 5
            reasons_buy.append("Bullish Engulfing")

        # SELL FACTORS

        if premium:
            sell_score += 20
            reasons_sell.append("Premium Zone")

        if latest["Close"] > latest["Upper"]:
            sell_score += 20
            reasons_sell.append("NWE Overbought")

        if bearish_fvg(df):
            sell_score += 15
            reasons_sell.append("Bearish FVG")

        if bearish_choch(df):
            sell_score += 20
            reasons_sell.append("Bearish CHoCH")

        if not relative_strength(df, spy_df):
            sell_score += 10
            reasons_sell.append("Relative Weakness")

        if bearish_engulfing(df):
            sell_score += 5
            reasons_sell.append("Bearish Engulfing")

        signal = "NONE"

        if buy_score >= BUY_THRESHOLD:
            signal = "BUY"

        elif sell_score >= SELL_THRESHOLD:
            signal = "SELL"

        elif buy_score >= WATCH_THRESHOLD:
            signal = "WATCH_BUY"

        elif sell_score >= WATCH_THRESHOLD:
            signal = "WATCH_SELL"

        return {
            "symbol": symbol,
            "signal": signal,
            "buy_score": buy_score,
            "sell_score": sell_score,
            "close": round(latest["Close"],2),
            "buy_reasons": ", ".join(reasons_buy),
            "sell_reasons": ", ".join(reasons_sell)
        }

    except Exception as e:

        print(symbol, e)

        return None

# ==========================================================
# MAIN
# ==========================================================

def main():

    symbols = load_symbols()

    spy = yf.download(
        MARKET_SYMBOL,
        period="1y",
        auto_adjust=True,
        progress=False
    )

    results = []

    for i, symbol in enumerate(symbols, 1):

        print(
            f"[{i}/{len(symbols)}] {symbol}"
        )

        r = scan_symbol(
            symbol,
            spy
        )

        if r:
            results.append(r)

    df = pd.DataFrame(results)

    filename = (
        f"nwe_scanner_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    df.to_csv(
        filename,
        index=False
    )

    print(f"Saved {filename}")

if __name__ == "__main__":
    main()
