# ==========================================================
# PROFESSIONAL CISD + LIQUIDITY SWEEP STOCK SCANNER
# Institutional-Grade Swing Trading Scanner
#
# Features:
# - CISD (Change in State of Delivery)
# - Liquidity Sweep Detection
# - EMA Trend Alignment
# - Relative Strength vs SPY
# - ADX Sideways Market Filter
# - RSI Momentum Filter
# - ATR Displacement Candle Filter
# - ATR Stop Loss
# - Position Sizing
# - BUY + SELL Signals
# - Email Notifications
# - CSV Export
# - Detailed Progress Output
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
from termcolor import colored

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

    dx = (
        (plus_di - minus_di).abs() /
        (plus_di + minus_di)
    ) * 100

    return dx.rolling(period).mean()

# ==========================================================
# MARKET FILTER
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

    spy["EMA200"] = spy["Close"].ewm(
        span=EMA_200,
        adjust=False
    ).mean()

    return spy["Close"].iloc[-1] > spy["EMA200"].iloc[-1]

# ==========================================================
# WEEKLY TREND FILTER
# ==========================================================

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

        df["EMA30"] = df["Close"].ewm(
            span=WEEKLY_EMA,
            adjust=False
        ).mean()

        return df["Close"].iloc[-1] > df["EMA30"].iloc[-1]

    except:
        return False

# ==========================================================
# RELATIVE STRENGTH VS SPY
# ==========================================================

def relative_strength_vs_spy(stock_df, spy_df):

    try:

        stock_return = (
            stock_df["Close"].iloc[-1] /
            stock_df["Close"].iloc[-20]
        ) - 1

        spy_return = (
            spy_df["Close"].iloc[-1] /
            spy_df["Close"].iloc[-20]
        ) - 1

        return stock_return - spy_return

    except:
        return 0

# ==========================================================
# CISD + LIQUIDITY SWEEP DETECTION
# ==========================================================

def detect_cisd(df):

    if len(df) < SWING_LEN + LIQUIDITY_LOOKBACK:
        return None

    recent = df.tail(SWING_LEN + LIQUIDITY_LOOKBACK)

    swing_high = (
        recent["High"]
        .rolling(SWING_LEN)
        .max()
        .iloc[:-1]
        .max()
    )

    swing_low = (
        recent["Low"]
        .rolling(SWING_LEN)
        .min()
        .iloc[:-1]
        .min()
    )

    latest = df.iloc[-1]

    bullish_sweep = (
        latest["Low"] < swing_low and
        latest["Close"] > swing_low
    )

    bearish_sweep = (
        latest["High"] > swing_high and
        latest["Close"] < swing_high
    )

    bullish_cisd = (
        bullish_sweep and
        latest["Close"] > df["Open"].iloc[-2]
    )

    bearish_cisd = (
        bearish_sweep and
        latest["Close"] < df["Open"].iloc[-2]
    )

    if bullish_cisd:
        return "BUY"

    if bearish_cisd:
        return "SELL"

    return None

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

        msg["Subject"] = (
            f"CISD Scanner Report "
            f"{datetime.now().strftime('%Y-%m-%d')}"
        )

        body = []

        body.append("PROFESSIONAL CISD SCANNER REPORT")
        body.append("=" * 60)
        body.append("")

        if not signals:

            body.append("No signals today.")

        else:

            for s in signals:

                body.append(
                    f"{s['signal']} | {s['symbol']} | "
                    f"Price: ${s['price']} | "
                    f"Quality: {s['quality']}/100"
                )

        msg.attach(MIMEText("\n".join(body), "plain"))

        if filename and os.path.exists(filename):

            with open(filename, "rb") as attachment:

                part = MIMEBase("application", "octet-stream")

                part.set_payload(attachment.read())

            encoders.encode_base64(part)

            part.add_header(
                "Content-Disposition",
                f"attachment; filename={os.path.basename(filename)}"
            )

            msg.attach(part)

        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)

        server.starttls()

        server.login(EMAIL_FROM, EMAIL_PASSWORD)

        server.sendmail(
            EMAIL_FROM,
            EMAIL_TO,
            msg.as_string()
        )

        server.quit()

        print(colored("✅ Email sent successfully", "green"))

    except Exception as e:

        print(colored(f"❌ Email failed: {e}", "red"))

# ==========================================================
# SIGNAL QUALITY
# ==========================================================

def calculate_quality(
    signal,
    rs,
    adx,
    volume_surge,
    weekly,
    displacement
):

    score = 40

    if weekly:
        score += 15

    if adx > 30:
        score += 15
    elif adx > 20:
        score += 10

    if volume_surge > 1.5:
        score += 15
    elif volume_surge > 1:
        score += 10

    if displacement:
        score += 10

    if signal == "BUY" and rs > 0:
        score += 10

    if signal == "SELL" and rs < 0:
        score += 10

    return min(score, 100)

# ==========================================================
# MAIN SCANNER
# ==========================================================

def scan_symbol(symbol):

    try:

        print(f"Scanning {symbol:<8}...", end=" ")

        df = yf.download(
            symbol,
            period="1y",
            interval="1d",
            progress=False,
            auto_adjust=True
        )

        df = normalize_dataframe(df)

        if df.empty or len(df) < EMA_200:
            print(colored("❌ Insufficient data", "red"))
            return None

        # ==================================================
        # SPY DATA
        # ==================================================

        spy = yf.download(
            MARKET_SYMBOL,
            period="3mo",
            interval="1d",
            progress=False,
            auto_adjust=True
        )

        spy = normalize_dataframe(spy)

        # ==================================================
        # INDICATORS
        # ==================================================

        df["EMA20"] = df["Close"].ewm(
            span=SHORT_EMA,
            adjust=False
        ).mean()

        df["EMA50"] = df["Close"].ewm(
            span=LONG_EMA,
            adjust=False
        ).mean()

        df["EMA200"] = df["Close"].ewm(
            span=EMA_200,
            adjust=False
        ).mean()

        df["RSI"] = calculate_rsi(df["Close"])

        df["ATR"] = calculate_atr(df)

        df["ADX"] = calculate_adx(df)

        latest = df.iloc[-1]

        close = latest["Close"]

        volume = latest["Volume"]

        avg_volume = df["Volume"].tail(20).mean()

        volume_surge = (
            volume / avg_volume
            if avg_volume > 0 else 0
        )

        # ==================================================
        # BASIC FILTERS
        # ==================================================

        if volume < MIN_VOLUME:
            print(colored("❌ Low volume", "yellow"))
            return None

        if volume_surge < MIN_VOLUME_SURGE:
            print(colored("❌ No volume surge", "yellow"))
            return None

        # ==================================================
        # CISD
        # ==================================================

        signal = detect_cisd(df)

        if not signal:
            print(colored("❌ No CISD", "yellow"))
            return None

        # ==================================================
        # TREND ALIGNMENT
        # ==================================================

        bullish_alignment = (
            latest["EMA20"] >
            latest["EMA50"] >
            latest["EMA200"]
        )

        bearish_alignment = (
            latest["EMA20"] <
            latest["EMA50"] <
            latest["EMA200"]
        )

        if signal == "BUY" and not bullish_alignment:
            print(colored("❌ No bullish trend alignment", "yellow"))
            return None

        if signal == "SELL" and not bearish_alignment:
            print(colored("❌ No bearish trend alignment", "yellow"))
            return None

        # ==================================================
        # RSI FILTER
        # ==================================================

        rsi = latest["RSI"]

        if signal == "BUY":

            if not (RSI_BUY_MIN <= rsi <= RSI_BUY_MAX):
                print(colored("❌ RSI filter failed", "yellow"))
                return None

        if signal == "SELL":

            if not (RSI_SELL_MIN <= rsi <= RSI_SELL_MAX):
                print(colored("❌ RSI sell filter failed", "yellow"))
                return None

        # ==================================================
        # ADX FILTER
        # ==================================================

        adx = latest["ADX"]

        if np.isnan(adx) or adx < MIN_ADX:
            print(colored("❌ Weak trend / sideways", "yellow"))
            return None

        # ==================================================
        # DISPLACEMENT CANDLE
        # ==================================================

        candle_range = latest["High"] - latest["Low"]

        atr = latest["ATR"]

        displacement = (
            candle_range >
            atr * DISPLACEMENT_ATR_MULTIPLIER
        )

        if not displacement:
            print(colored("❌ No displacement candle", "yellow"))
            return None

        # ==================================================
        # RELATIVE STRENGTH
        # ==================================================

        rs = relative_strength_vs_spy(df, spy)

        if signal == "BUY" and rs <= 0:
            print(colored("❌ Weak relative strength", "yellow"))
            return None

        if signal == "SELL" and rs >= 0:
            print(colored("❌ Not underperforming SPY", "yellow"))
            return None

        # ==================================================
        # WEEKLY TREND
        # ==================================================

        weekly = weekly_trend(symbol)

        # ==================================================
        # STOP LOSS
        # ==================================================

        if signal == "BUY":

            stop_loss = close - (
                atr * ATR_STOP_MULTIPLIER
            )

        else:

            stop_loss = close + (
                atr * ATR_STOP_MULTIPLIER
            )

        risk_per_share = abs(close - stop_loss)

        shares = int(
            (ACCOUNT_SIZE * RISK_PER_TRADE)
            / risk_per_share
        )

        quality = calculate_quality(
            signal,
            rs,
            adx,
            volume_surge,
            weekly,
            displacement
        )

        print(
            colored(
                f"✅ {signal} "
                f"(Quality {quality}/100)",
                "green"
            )
        )

        return {
            "symbol": symbol,
            "signal": signal,
            "price": round(close, 2),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "volume_surge": round(volume_surge, 2),
            "relative_strength": round(rs, 4),
            "quality": quality,
            "stop_loss": round(stop_loss, 2),
            "shares": shares,
            "date": str(df.index[-1].date())
        }

    except Exception as e:

        print(colored(f"❌ ERROR: {e}", "red"))

        return None

# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\n" + "=" * 80)
    print("🚀 PROFESSIONAL CISD STOCK SCANNER")
    print("=" * 80 + "\n")

    symbols = load_symbols()

    print(f"Loaded {len(symbols)} symbols\n")

    signals = []

    for symbol in symbols:

        result = scan_symbol(symbol)

        if result:
            signals.append(result)

    # ======================================================
    # SORT SIGNALS
    # ======================================================

    signals = sorted(
        signals,
        key=lambda x: x["quality"],
        reverse=True
    )

    # ======================================================
    # RESULTS
    # ======================================================

    print("\n" + "=" * 80)
    print("🔥 FINAL SIGNALS")
    print("=" * 80)

    if not signals:

        print("No signals found.")

    else:

        for s in signals:

            print(
                f"""
{s['signal']} : {s['symbol']}
Price: ${s['price']}
Quality: {s['quality']}/100
RSI: {s['rsi']}
ADX: {s['adx']}
Volume Surge: {s['volume_surge']}x
Relative Strength: {s['relative_strength']}
Stop Loss: ${s['stop_loss']}
Shares: {s['shares']}
Date: {s['date']}
{'-'*60}
"""
            )

    # ======================================================
    # SAVE CSV
    # ======================================================

    filename = None

    if signals:

        filename = (
            f"cisd_scanner_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )

        pd.DataFrame(signals).to_csv(
            filename,
            index=False
        )

        print(
            colored(
                f"✅ Signals saved to {filename}",
                "green"
            )
        )

    # ======================================================
    # EMAIL
    # ======================================================

    send_email(signals, filename)

    print("\n✅ Scan complete.\n")

# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    main()
