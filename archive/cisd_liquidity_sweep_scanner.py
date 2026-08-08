# ==========================================================
# INSTITUTIONAL CISD + LIQUIDITY SWEEP SCANNER
# Professional Smart Money Swing Trading Scanner
#
# FEATURES
# ----------------------------------------------------------
# ✅ CISD Detection
# ✅ Liquidity Sweep Detection
# ✅ EMA Trend Filters
# ✅ Weekly Trend Confirmation
# ✅ ADX Sideways Market Filter
# ✅ RSI Momentum Filter
# ✅ Volume Surge Confirmation
# ✅ ATR Displacement Filter
# ✅ BUY + SELL Signals
# ✅ Signal Quality Ranking
# ✅ CSV Export
# ✅ Email Notifications
# ✅ Progress + Rejection Reasons
#
# TIMEFRAME:
# Daily Swing Trading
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
EMA_200 = 200
WEEKLY_EMA = 30

RSI_PERIOD = 14
ADX_PERIOD = 14
ATR_PERIOD = 14

SWING_LEN = 5
LIQUIDITY_LOOKBACK = 15

MIN_ADX = 18
MIN_VOLUME = 300000
MIN_VOLUME_SURGE = 1

RSI_BUY_MIN = 45
RSI_BUY_MAX = 68

RSI_SELL_MIN = 30
RSI_SELL_MAX = 50

ATR_STOP_MULTIPLIER = 2.5
DISPLACEMENT_ATR_MULTIPLIER = 0.7

ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01

MARKET_SYMBOL = "SPY"

SYMBOLS_CSV_FILES = [
    "symbols_large_cap_stocks.csv",
    "symbols_top_etfs.csv"
]

# ==========================================================
# EMAIL SETTINGS
# ==========================================================


SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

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

    df = df.loc[:, ~df.columns.duplicated()]
    return df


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

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where(
        (plus_dm > minus_dm) & (plus_dm > 0),
        0
    )

    minus_dm = minus_dm.where(
        (minus_dm > plus_dm) & (minus_dm > 0),
        0
    )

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

    spy = yf.download(
        MARKET_SYMBOL,
        period="2y",
        interval="1d",
        progress=False,
        auto_adjust=True
    )

    spy = normalize_dataframe(spy)

    if spy.empty or len(spy) < EMA_200:
        return False

    spy["EMA200"] = spy["Close"].ewm(span=EMA_200).mean()

    return spy["Close"].iloc[-1] > spy["EMA200"].iloc[-1]


def weekly_trend(symbol):

    try:

        df = yf.download(
            symbol,
            period="2y",
            interval="1wk",
            progress=False,
            auto_adjust=True
        )

        df = normalize_dataframe(df)

        if df.empty or len(df) < WEEKLY_EMA:
            return False

        df["EMA30"] = df["Close"].ewm(span=WEEKLY_EMA).mean()

        return df["Close"].iloc[-1] > df["EMA30"].iloc[-1]

    except:
        return False

# ==========================================================
# LIQUIDITY SWEEP DETECTION
# ==========================================================

def detect_liquidity_sweep(df):

    recent = df.tail(LIQUIDITY_LOOKBACK)

    latest = recent.iloc[-1]

    swing_high = recent["High"].rolling(SWING_LEN).max().iloc[:-1].max()
    swing_low = recent["Low"].rolling(SWING_LEN).min().iloc[:-1].min()

    bullish_sweep = (
        latest["Low"] < swing_low and
        latest["Close"] > swing_low
    )

    bearish_sweep = (
        latest["High"] > swing_high and
        latest["Close"] < swing_high
    )

    return bullish_sweep, bearish_sweep

# ==========================================================
# CISD DETECTION
# ==========================================================

def detect_cisd(df):

    latest = df.iloc[-1]
    prev = df.iloc[-2]

    bullish_cisd = (
        prev["Close"] < prev["Open"] and
        latest["Close"] > latest["Open"] and
        latest["Close"] > prev["Open"]
    )

    bearish_cisd = (
        prev["Close"] > prev["Open"] and
        latest["Close"] < latest["Open"] and
        latest["Close"] < prev["Open"]
    )

    return bullish_cisd, bearish_cisd

# ==========================================================
# DISPLACEMENT FILTER
# ==========================================================

def valid_displacement(df):

    latest = df.iloc[-1]

    candle_body = abs(latest["Close"] - latest["Open"])

    return candle_body > (
        latest["ATR"] * DISPLACEMENT_ATR_MULTIPLIER
    )

# ==========================================================
# SIGNAL QUALITY
# ==========================================================

def calculate_quality(
    signal,
    rsi,
    adx,
    volume_surge,
    weekly_alignment
):

    score = 40

    if weekly_alignment:
        score += 15

    if adx > 40:
        score += 15
    elif adx > 30:
        score += 10

    if volume_surge > 2:
        score += 15
    elif volume_surge > 1.3:
        score += 10

    if signal == "BUY":
        if 50 <= rsi <= 65:
            score += 15

    if signal == "SELL":
        if 35 <= rsi <= 50:
            score += 15

    return min(score, 100)

# ==========================================================
# EMAIL
# ==========================================================

def send_email(signals, filename=None):

    if not ENABLE_EMAIL:
        return

    try:

        msg = MIMEMultipart()

        msg["From"] = EMAIL_FROM
        msg["To"] = ", ".join(EMAIL_TO)

        msg["Subject"] = (
            f"CISD Scanner Report "
            f"{datetime.now().strftime('%Y-%m-%d')}"
        )

        body = []

        body.append("INSTITUTIONAL CISD SCANNER REPORT")
        body.append("=" * 60)
        body.append("")

        if not signals:
            body.append("No valid signals today.")

        else:

            for s in signals:

                body.append(
                    f"{s['signal']} | "
                    f"{s['symbol']} | "
                    f"Price ${s['price']} | "
                    f"Quality {s['quality']}/100"
                )

        msg.attach(MIMEText("\n".join(body), "plain"))

        if filename and os.path.exists(filename):

            with open(filename, "rb") as attachment:

                part = MIMEBase(
                    "application",
                    "octet-stream"
                )

                part.set_payload(attachment.read())

            encoders.encode_base64(part)

            part.add_header(
                "Content-Disposition",
                f"attachment; filename={os.path.basename(filename)}"
            )

            msg.attach(part)

        server = smtplib.SMTP(
            SMTP_SERVER,
            SMTP_PORT
        )

        server.starttls()

        server.login(
            EMAIL_FROM,
            EMAIL_PASSWORD
        )

        server.sendmail(
            EMAIL_FROM,
            EMAIL_TO,
            msg.as_string()
        )

        server.quit()

        print("✅ Email sent successfully")

    except Exception as e:

        print(f"❌ Email failed: {e}")

# ==========================================================
# SCAN SYMBOL
# ==========================================================

def scan_symbol(symbol):

    try:

        df = yf.download(
            symbol,
            period="1y",
            interval="1d",
            progress=False,
            auto_adjust=True
        )

        df = normalize_dataframe(df)

        if df.empty or len(df) < EMA_200:
            return None, "Not enough data"

        # ==================================================
        # INDICATORS
        # ==================================================

        df["EMA20"] = df["Close"].ewm(span=SHORT_EMA).mean()
        df["EMA50"] = df["Close"].ewm(span=LONG_EMA).mean()
        df["EMA200"] = df["Close"].ewm(span=EMA_200).mean()

        df["RSI"] = calculate_rsi(df["Close"])
        df["ATR"] = calculate_atr(df)
        df["ADX"] = calculate_adx(df)

        latest = df.iloc[-1]

        close = latest["Close"]
        volume = latest["Volume"]

        avg_volume = df["Volume"].tail(20).mean()

        # ==================================================
        # VOLUME FILTER
        # ==================================================

        if volume < MIN_VOLUME:
            return None, "Low volume"

        volume_surge = volume / avg_volume

        if volume_surge < MIN_VOLUME_SURGE:
            return None, "No volume surge"

        # ==================================================
        # TREND FILTERS
        # ==================================================

        bullish_trend = (
            close > latest["EMA20"] and
            latest["EMA20"] > latest["EMA50"] and
            latest["EMA50"] > latest["EMA200"]
        )

        bearish_trend = (
            close < latest["EMA20"] and
            latest["EMA20"] < latest["EMA50"] and
            latest["EMA50"] < latest["EMA200"]
        )

        # ==================================================
        # ADX FILTER
        # ==================================================

        adx = latest["ADX"]

        if np.isnan(adx) or adx < MIN_ADX:
            return None, "Weak trend / sideways market"

        # ==================================================
        # RSI FILTER
        # ==================================================

        rsi = latest["RSI"]

        # ==================================================
        # LIQUIDITY SWEEP
        # ==================================================

        bullish_sweep, bearish_sweep = detect_liquidity_sweep(df)

        # ==================================================
        # CISD
        # ==================================================

        bullish_cisd, bearish_cisd = detect_cisd(df)

        # ==================================================
        # DISPLACEMENT
        # ==================================================

        if not valid_displacement(df):
            return None, "No displacement candle"

        # ==================================================
        # BUY
        # ==================================================

        signal = None

        if (
            bullish_sweep and
            bullish_cisd and
            bullish_trend and
            RSI_BUY_MIN <= rsi <= RSI_BUY_MAX
        ):

            signal = "BUY"

        # ==================================================
        # SELL
        # ==================================================

        elif (
            bearish_sweep and
            bearish_cisd and
            bearish_trend and
            RSI_SELL_MIN <= rsi <= RSI_SELL_MAX
        ):

            signal = "SELL"

        else:
            return None, "No valid CISD setup"

        # ==================================================
        # WEEKLY TREND
        # ==================================================

        weekly_alignment = weekly_trend(symbol)

        # ==================================================
        # RISK MANAGEMENT
        # ==================================================

        atr = latest["ATR"]

        if signal == "BUY":
            stop_loss = close - (atr * ATR_STOP_MULTIPLIER)
        else:
            stop_loss = close + (atr * ATR_STOP_MULTIPLIER)

        risk_per_share = abs(close - stop_loss)

        if risk_per_share <= 0:
            return None, "Invalid risk"

        shares = int(
            (ACCOUNT_SIZE * RISK_PER_TRADE)
            / risk_per_share
        )

        quality = calculate_quality(
            signal,
            rsi,
            adx,
            volume_surge,
            weekly_alignment
        )

        return {
            "symbol": symbol,
            "signal": signal,
            "price": round(close, 2),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "volume_surge": round(volume_surge, 2),
            "quality": quality,
            "stop_loss": round(stop_loss, 2),
            "shares": shares,
            "date": df.index[-1].date()
        }, None

    except Exception as e:

        return None, str(e)

# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\n" + "=" * 80)
    print("🚀 INSTITUTIONAL CISD LIQUIDITY SWEEP SCANNER")
    print("=" * 80 + "\n")

    symbols = load_symbols()

    print(f"Loaded {len(symbols)} symbols\n")

    signals = []

    for idx, symbol in enumerate(symbols, 1):

        print(
            f"[{idx}/{len(symbols)}] "
            f"Scanning {symbol:8}...",
            end=" "
        )

        result, reason = scan_symbol(symbol)

        if result:

            signals.append(result)

            print(
                f"✅ {result['signal']} "
                f"(Quality {result['quality']}/100)"
            )

        else:

            print(f"❌ {reason}")

    # ======================================================
    # SORT SIGNALS
    # ======================================================

    signals = sorted(
        signals,
        key=lambda x: x["quality"],
        reverse=True
    )

    # ======================================================
    # OUTPUT
    # ======================================================

    print("\n" + "=" * 80)
    print("🔥 FINAL SIGNALS")
    print("=" * 80)

    if not signals:

        print("No high probability setups found")

    else:

        for s in signals:

            print(f"""
==================================================
{s['signal']} : {s['symbol']}
==================================================
Price: ${s['price']}
Quality: {s['quality']}/100
RSI: {s['rsi']}
ADX: {s['adx']}
Volume Surge: {s['volume_surge']}x
Stop Loss: ${s['stop_loss']}
Shares: {s['shares']}
Date: {s['date']}
==================================================
""")

    # ======================================================
    # CSV EXPORT
    # ======================================================

    filename = None

    if signals:

        filename = (
            f"cisd_liquidity_scanner_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )

        pd.DataFrame(signals).to_csv(
            filename,
            index=False
        )

        print(f"\n✅ CSV saved: {filename}")

    # ======================================================
    # EMAIL
    # ======================================================

    send_email(signals, filename)

    print("\n✅ Scan complete\n")

# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    main()
