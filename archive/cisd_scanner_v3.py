# ==========================================================
# PROFESSIONAL CISD SWING TRADING SCANNER
# Based on TradingView CISD (Change in State of Delivery)
# Features:
# - Bullish / Bearish CISD detection
# - Liquidity sweep confirmation
# - EMA200 trend filter
# - Weekly trend alignment
# - ADX sideways market filter
# - RSI confirmation
# - Volume surge filter
# - ATR stop loss
# - Position sizing
# - BUY / SELL signals
# - Signal quality ranking
# - CSV export
# - Email notifications
# - Progress display + rejection reasons
# ==========================================================

import yfinance as yf
import pandas as pd
import numpy as np
import os
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

# ==========================================================
# SETTINGS
# ==========================================================
SHORT_EMA = 20
LONG_EMA = 50
MARKET_EMA = 200
WEEKLY_EMA = 30
ADX_PERIOD = 14
RSI_PERIOD = 14
ATR_PERIOD = 14

MIN_ADX = 18
RSI_BUY_MIN = 45
RSI_BUY_MAX = 75
RSI_SELL_MIN = 25
RSI_SELL_MAX = 55
MIN_VOLUME = 500000
MIN_VOLUME_SURGE = 1.2
ATR_STOP_MULTIPLIER = 2.5

ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01

SWING_LEN = 8
LIQUIDITY_LOOKBACK = 15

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
    invalid = ["MMC", "SPR"]
    symbols = [s for s in symbols if s not in invalid]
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
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - df["Close"].shift()).abs()
    tr3 = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def calculate_adx(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)

    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di)) * 100
    return dx.rolling(period).mean()

# ==========================================================
# MARKET FILTERS
# ==========================================================
def market_is_bullish():
    spy = yf.download(MARKET_SYMBOL, period="2y", interval="1d", progress=False, auto_adjust=True)
    spy = normalize_dataframe(spy)

    if spy.empty or len(spy) < MARKET_EMA:
        return False

    spy["EMA200"] = spy["Close"].ewm(span=MARKET_EMA).mean()
    return spy["Close"].iloc[-1] > spy["EMA200"].iloc[-1]


def weekly_trend(symbol):
    try:
        df = yf.download(symbol, period="2y", interval="1wk", progress=False, auto_adjust=True)
        df = normalize_dataframe(df)

        if df.empty or len(df) < WEEKLY_EMA:
            return False

        df["EMA30"] = df["Close"].ewm(span=WEEKLY_EMA).mean()
        return df["Close"].iloc[-1] > df["EMA30"].iloc[-1]
    except:
        return False

# ==========================================================
# CISD DETECTION
# ==========================================================
def detect_cisd(df):
    if len(df) < SWING_LEN + LIQUIDITY_LOOKBACK:
        return None

    recent = df.tail(SWING_LEN + LIQUIDITY_LOOKBACK)
    latest = df.iloc[-1]

    swing_high = recent["High"].rolling(SWING_LEN).max().iloc[:-1].max()
    swing_low = recent["Low"].rolling(SWING_LEN).min().iloc[:-1].min()

    bullish_sweep = latest["Low"] < swing_low and latest["Close"] > swing_low
    bearish_sweep = latest["High"] > swing_high and latest["Close"] < swing_high

    prev_open = df["Open"].iloc[-2]

    if bullish_sweep and latest["Close"] > prev_open:
        return "BUY"
    elif bearish_sweep and latest["Close"] < prev_open:
        return "SELL"

    return None

# ==========================================================
# SIGNAL QUALITY
# ==========================================================
def signal_quality(signal, rsi, adx, volume_surge, weekly):
    score = 30

    if weekly:
        score += 15

    if adx > 40:
        score += 15
    elif adx > 30:
        score += 10
    elif adx > 18:
        score += 5

    if signal == "BUY" and RSI_BUY_MIN <= rsi <= RSI_BUY_MAX:
        score += 15
    elif signal == "SELL" and RSI_SELL_MIN <= rsi <= RSI_SELL_MAX:
        score += 15

    if volume_surge > 2:
        score += 15
    elif volume_surge > 1.2:
        score += 10

    return min(score, 100)

# ==========================================================
# EMAIL FUNCTION
# ==========================================================
def send_email(signals, filename=None):
    if not ENABLE_EMAIL:
        return

    try:
        msg = MIMEMultipart()
        msg["From"] = EMAIL_FROM
        msg["To"] = ", ".join(EMAIL_TO)
        msg["Subject"] = f"CISD Scanner Report - {datetime.now().strftime('%Y-%m-%d')}"

        body = []
        body.append("CISD STOCK SCANNER REPORT")
        body.append("=" * 50)

        if not signals:
            body.append("No high-probability CISD signals today.")
        else:
            for s in signals:
                body.append(
                    f"{s['signal']}: {s['symbol']} | Price: ${s['price']} | Quality: {s['quality']}/100"
                )

        msg.attach(MIMEText("\n".join(body), "plain"))

        if filename and os.path.exists(filename):
            with open(filename, "rb") as f:
                part = MIMEBase("application", "octet-stream")
                part.set_payload(f.read())
                encoders.encode_base64(part)
                part.add_header(
                    "Content-Disposition",
                    f"attachment; filename={os.path.basename(filename)}"
                )
                msg.attach(part)

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.sendmail(EMAIL_FROM, EMAIL_TO, msg.as_string())
        server.quit()

        print("✅ Email sent successfully.")

    except Exception as e:
        print(f"❌ Email failed: {e}")

# ==========================================================
# SCAN SYMBOL
# ==========================================================
def scan_symbol(symbol):
    try:
        df = yf.download(symbol, period="1y", interval="1d", progress=False, auto_adjust=True)
        df = normalize_dataframe(df)

        if df.empty or len(df) < MARKET_EMA:
            return None, "Insufficient data"

        df["EMA200"] = df["Close"].ewm(span=MARKET_EMA).mean()
        df["RSI"] = calculate_rsi(df["Close"])
        df["ATR"] = calculate_atr(df)
        df["ADX"] = calculate_adx(df)

        latest = df.iloc[-1]
        close = latest["Close"]
        volume = latest["Volume"]
        avg_volume = df["Volume"].tail(20).mean()

        if volume < MIN_VOLUME:
            return None, f"Low volume ({int(volume)})"

        volume_surge = volume / avg_volume if avg_volume > 0 else 0
        if volume_surge < MIN_VOLUME_SURGE:
            return None, f"Weak volume surge ({volume_surge:.2f}x)"

        signal = detect_cisd(df)
        if not signal:
            return None, "No CISD setup"

        adx = latest["ADX"]
        if np.isnan(adx) or adx < MIN_ADX:
            return None, f"Weak ADX ({adx:.2f})"

        rsi = latest["RSI"]
        if signal == "BUY" and not (RSI_BUY_MIN <= rsi <= RSI_BUY_MAX):
            return None, f"RSI out of range ({rsi:.2f})"
        if signal == "SELL" and not (RSI_SELL_MIN <= rsi <= RSI_SELL_MAX):
            return None, f"RSI out of range ({rsi:.2f})"

        weekly = weekly_trend(symbol)
        if signal == "BUY" and not weekly:
            return None, "Weekly bearish"

        atr = latest["ATR"]
        stop_loss = close - atr * ATR_STOP_MULTIPLIER if signal == "BUY" else close + atr * ATR_STOP_MULTIPLIER

        risk_per_share = abs(close - stop_loss)
        if risk_per_share <= 0:
            return None, "Invalid ATR risk"

        shares = int((ACCOUNT_SIZE * RISK_PER_TRADE) / risk_per_share)

        quality = signal_quality(signal, rsi, adx, volume_surge, weekly)

        result = {
            "symbol": symbol,
            "signal": signal,
            "price": round(close, 2),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "volume_surge": round(volume_surge, 2),
            "quality": quality,
            "stop_loss": round(stop_loss, 2),
            "shares": shares,
            "position_value": round(shares * close, 2),
            "date": df.index[-1].date()
        }

        return result, "VALID SIGNAL"

    except Exception as e:
        return None, f"ERROR: {str(e)}"

# ==========================================================
# MAIN
# ==========================================================
def main():
    print("\n===== CISD PROFESSIONAL STOCK SCANNER =====\n")

    symbols = load_symbols()
    signals = []

    for idx, symbol in enumerate(symbols, 1):
        print(f"[{idx}/{len(symbols)}] Scanning {symbol:8}...", end=" ")

        result, reason = scan_symbol(symbol)

        if result:
            signals.append(result)
            print(f"✅ {result['signal']} | Quality {result['quality']}/100")
        else:
            print(f"⚪ No Signal | {reason}")

    signals = sorted(signals, key=lambda x: x["quality"], reverse=True)

    filename = None
    if signals:
        filename = f"cisd_signals_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        pd.DataFrame(signals).to_csv(filename, index=False)
        print(f"\n✅ Signals saved to {filename}")

    send_email(signals, filename)

    print(f"\n📊 Total Signals: {len(signals)}")
    print(f"📈 Symbols Scanned: {len(symbols)}")
    print("\n✅ Scan complete.\n")

# ==========================================================
# RUN
# ==========================================================
if __name__ == "__main__":
    main()

