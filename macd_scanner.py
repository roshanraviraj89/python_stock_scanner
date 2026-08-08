# Professional MACD Swing Trading Scanner (TradingView CM_Ult_MacD_MTF Inspired)

# ==========================================================
# PROFESSIONAL MACD SWING TRADING SCANNER
# Based on CM_Ult_MacD_MTF TradingView Logic
# Features:
# - MACD bullish/bearish crossovers
# - Histogram momentum confirmation
# - Weekly MACD trend filter
# - SPY market regime filter
# - ADX sideways market filter
# - RSI confirmation filter
# - Volume surge confirmation
# - ATR stop-loss
# - Position sizing
# - BUY + SELL signals
# - CSV export
# - Email notifications
# ==========================================================

import yfinance as yf
import pandas as pd
import numpy as np
import os
import smtplib
import warnings
import logging
from datetime import datetime
from termcolor import colored
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# ==========================================================
# SETTINGS
# ==========================================================
FAST_LENGTH = 12
SLOW_LENGTH = 26
SIGNAL_LENGTH = 9

MARKET_MA = 200
WEEKLY_FAST = 12
WEEKLY_SLOW = 26
WEEKLY_SIGNAL = 9

ADX_PERIOD = 14
RSI_PERIOD = 14
ATR_PERIOD = 14

MIN_ADX = 15
MIN_VOLUME = 500000
MIN_VOLUME_SURGE = 1.0
RSI_BUY_MIN = 40
RSI_BUY_MAX = 75
RSI_SELL_MAX = 60
MAX_EXTENSION_PCT = 15

ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01
ATR_STOP_MULTIPLIER = 2.0

MARKET_SYMBOL = "SPY"

SYMBOLS_CSV_FILES = [
    "symbols_large_cap_stocks.csv",
    "symbols_top_etfs.csv"
]

# ==========================================================
# EMAIL SETTINGS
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
def safe_value(val):
    if isinstance(val, pd.Series):
        return float(val.iloc[0])
    return float(val)


def normalize_dataframe(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.loc[:, ~df.columns.duplicated()]


def load_symbols():
    symbols = []
    for file in SYMBOLS_CSV_FILES:
        if os.path.exists(file):
            df = pd.read_csv(file)
            if "symbol" in df.columns:
                symbols.extend(df["symbol"].dropna().tolist())
    return sorted(list(set(symbols)))

# ==========================================================
# INDICATORS
# ==========================================================
def calculate_rsi(close, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_atr(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def calculate_adx(df, period=14):
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di)) * 100
    return dx.rolling(period).mean()


def calculate_macd(close, fast=12, slow=26, signal=9):
    fast_ema = close.ewm(span=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, adjust=False).mean()
    macd = fast_ema - slow_ema
    signal_line = macd.rolling(signal).mean()  # Matches TradingView source SMA signal
    hist = macd - signal_line
    return macd, signal_line, hist

# ==========================================================
# MARKET REGIME FILTER
# ==========================================================
def market_is_bullish():
    spy = yf.download(MARKET_SYMBOL, period="2y", interval="1d", progress=False, auto_adjust=True)
    spy = normalize_dataframe(spy)

    if spy.empty or len(spy) < MARKET_MA:
        return False

    spy["MA200"] = spy["Close"].rolling(MARKET_MA).mean()

    return safe_value(spy["Close"].iloc[-1]) > safe_value(spy["MA200"].iloc[-1])

# ==========================================================
# WEEKLY MACD FILTER
# ==========================================================
def weekly_macd_bullish(symbol):
    try:
        df = yf.download(symbol, period="3y", interval="1wk", progress=False, auto_adjust=True)
        df = normalize_dataframe(df)

        if df.empty or len(df) < 50:
            return False

        df["MACD"], df["Signal"], df["Hist"] = calculate_macd(
            df["Close"], WEEKLY_FAST, WEEKLY_SLOW, WEEKLY_SIGNAL
        )

        latest = df.iloc[-1]
        return latest["MACD"] > latest["Signal"] and latest["Hist"] > 0

    except:
        return False

# ==========================================================
# SIGNAL QUALITY SCORE
# ==========================================================
def calculate_signal_quality(signal_type, rsi, adx, volume_surge, hist):
    score = 30  # MACD base

    # Histogram strength
    if signal_type == "BUY":
        if hist > 0:
            score += 15
    else:
        if hist < 0:
            score += 15

    # ADX trend strength
    if adx > 40:
        score += 20
    elif adx > 30:
        score += 15
    elif adx > 20:
        score += 10

    # RSI quality
    if signal_type == "BUY":
        if 50 <= rsi <= 60:
            score += 15
        elif RSI_BUY_MIN <= rsi <= RSI_BUY_MAX:
            score += 10
    else:
        if rsi < 50:
            score += 15

    # Volume confirmation
    if volume_surge > 2:
        score += 20
    elif volume_surge > 1.5:
        score += 15
    elif volume_surge > 1.2:
        score += 10

    return min(score, 100)

# ==========================================================
# EMAIL FUNCTION
# ==========================================================
def send_email_notification(signals, csv_filename=None):
    if not ENABLE_EMAIL or not EMAIL_PASSWORD:
        return

    try:
        buy_count = len([s for s in signals if s["signal"] == "BUY"])
        sell_count = len([s for s in signals if s["signal"] == "SELL"])

        msg = MIMEMultipart()
        msg["From"] = EMAIL_FROM
        msg["To"] = ", ".join(EMAIL_TO)
        msg["Subject"] = f"🚀 MACD Scanner - {buy_count} BUY | {sell_count} SELL - {datetime.now().strftime('%Y-%m-%d')}"

        body = []
        body.append("PROFESSIONAL MACD SCANNER REPORT")
        body.append(f"Generated: {datetime.now()}")
        body.append(f"BUY Signals: {buy_count}")
        body.append(f"SELL Signals: {sell_count}")
        body.append("")

        for s in signals:
            body.append(f"{s['signal']}: {s['symbol']}")
            body.append(f"Price: ${s['price']}")
            body.append(f"Quality: {s['quality']}/100")
            body.append(f"MACD Hist: {s['hist']}")
            body.append(f"RSI: {s['rsi']}")
            body.append("-" * 40)

        msg.attach(MIMEText("\n".join(body), "plain"))

        if csv_filename and os.path.exists(csv_filename):
            with open(csv_filename, "rb") as attachment:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(attachment.read())
            encoders.encode_base64(part)
            part.add_header(
                "Content-Disposition",
                f"attachment; filename={os.path.basename(csv_filename)}"
            )
            msg.attach(part)

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        server.quit()

        print("✅ Email sent successfully")

    except Exception as e:
        print(f"❌ Email failed: {e}")

# ==========================================================
# MAIN SYMBOL SCAN
# ==========================================================
def scan_symbol(symbol):
    try:
        df = yf.download(symbol, period="1y", interval="1d", progress=False, auto_adjust=True)
        df = normalize_dataframe(df)

        if df.empty or len(df) < 100:
            return None

        df["EMA200"] = df["Close"].rolling(MARKET_MA).mean()
        df["RSI"] = calculate_rsi(df["Close"], RSI_PERIOD)
        df["ATR"] = calculate_atr(df, ATR_PERIOD)
        df["ADX"] = calculate_adx(df, ADX_PERIOD)
        df["MACD"], df["Signal"], df["Hist"] = calculate_macd(df["Close"])

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        close = safe_value(latest["Close"])
        volume = safe_value(latest["Volume"])
        avg_volume = df["Volume"].tail(20).mean()

        if volume < MIN_VOLUME:
            return None

        volume_surge = volume / avg_volume if avg_volume > 0 else 0

        # TradingView-style MACD crosses
        bullish_cross = prev["MACD"] < prev["Signal"] and latest["MACD"] > latest["Signal"]
        bearish_cross = prev["MACD"] > prev["Signal"] and latest["MACD"] < latest["Signal"]

        if not bullish_cross and not bearish_cross:
            return None

        adx = safe_value(latest["ADX"])
        rsi = safe_value(latest["RSI"])
        hist = safe_value(latest["Hist"])

        # Sideways market filter
        if np.isnan(adx) or adx < MIN_ADX:
            return None

        if bullish_cross:
            if close < latest["EMA200"]:
                return None
            if volume_surge < MIN_VOLUME_SURGE:
                return None
            if np.isnan(rsi) or not (RSI_BUY_MIN <= rsi <= RSI_BUY_MAX):
                return None
            if ((close - latest["Close"].rolling(20).mean().iloc[-1]) / latest["Close"].rolling(20).mean().iloc[-1]) * 100 > MAX_EXTENSION_PCT:
                return None
            if not weekly_macd_bullish(symbol):
                return None
            signal_type = "BUY"

        else:
            if np.isnan(rsi) or rsi > RSI_SELL_MAX:
                return None
            signal_type = "SELL"

        atr = safe_value(latest["ATR"])
        stop_loss = close - (atr * ATR_STOP_MULTIPLIER) if signal_type == "BUY" else close + (atr * ATR_STOP_MULTIPLIER)

        risk_per_share = abs(close - stop_loss)
        if risk_per_share <= 0:
            return None

        risk_amount = ACCOUNT_SIZE * RISK_PER_TRADE
        shares = int(risk_amount / risk_per_share)
        position_value = shares * close

        quality = calculate_signal_quality(signal_type, rsi, adx, volume_surge, hist)

        return {
            "symbol": symbol,
            "signal": signal_type,
            "price": round(close, 2),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "hist": round(hist, 4),
            "volume_surge": round(volume_surge, 2),
            "quality": quality,
            "stop_loss": round(stop_loss, 2),
            "shares": shares,
            "position_value": round(position_value, 2),
            "date": df.index[-1].date()
        }

    except:
        return None

# ==========================================================
# MAIN EXECUTION
# ==========================================================
def main():
    print("\n" + "=" * 80)
    print("🚀 PROFESSIONAL MACD SWING TRADING SCANNER")
    print("TradingView CM_Ult_MacD_MTF Inspired")
    print("=" * 80 + "\n")

    symbols = load_symbols()
    print(f"Loaded {len(symbols)} symbols...\n")

    signals = []

    for idx, symbol in enumerate(symbols, 1):
        print(f"[{idx}/{len(symbols)}] Scanning {symbol:8}...", end=" ")

        result = scan_symbol(symbol)

        if result:
            signals.append(result)
            color = "green" if result["signal"] == "BUY" else "red"
            print(colored(f"✅ {result['signal']} ({result['quality']}/100)", color))
        else:
            print(colored("⚪ No signal", "white"))

    buy_signals = sorted([s for s in signals if s["signal"] == "BUY"], key=lambda x: x["quality"], reverse=True)
    sell_signals = sorted([s for s in signals if s["signal"] == "SELL"], key=lambda x: x["quality"], reverse=True)

    print("\n🔥 BUY SIGNALS")
    print("=" * 80)
    for s in buy_signals:
        print(f"BUY: {s['symbol']} | Price: ${s['price']} | Quality: {s['quality']}/100")

    print("\n🔴 SELL / EXIT SIGNALS")
    print("=" * 80)
    for s in sell_signals:
        print(f"SELL: {s['symbol']} | Price: ${s['price']} | Quality: {s['quality']}/100")

    filename = None
    if signals:
        df = pd.DataFrame(signals)
        filename = f"macd_scanner_signals_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(filename, index=False)
        print(f"\n✅ Signals saved to {filename}")

    send_email_notification(signals, filename)

    print("\n✅ Scan complete.\n")

if __name__ == "__main__":
    main()
