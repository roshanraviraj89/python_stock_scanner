# ==========================================================
# ELITE WVF REVERSAL SCANNER
#
# Institutional Grade Swing Trading Scanner
#
# FEATURES
# ----------------------------------------------------------
# ✅ WVF Green Spike Detection
# ✅ Reversal Candlestick Detection
# ✅ Hammer / Bullish Engulfing
# ✅ Volume Surge Confirmation
# ✅ Displacement Candle Detection
# ✅ EMA20 Trend Reclaim
# ✅ Relative Strength vs SPY
# ✅ ADX Trend Strength Filter
# ✅ RSI Momentum Filter
# ✅ BUY Signals
# ✅ MONITOR List
# ✅ Detailed Failure Reasons
# ✅ CSV Export
# ✅ Email Notifications
# ✅ Progress Display
#
# ==========================================================

import yfinance as yf
import pandas as pd
import numpy as np
import os
import smtplib

from datetime import datetime
from termcolor import colored

from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders

# ==========================================================
# SETTINGS
# ==========================================================

# WVF
PD = 22
BBL = 20
MULT = 2.0
LB = 50
PH = 0.85

WVF_SPIKE_THRESHOLD = 7.5

# EMA
EMA20 = 20
EMA50 = 50
EMA200 = 200

# RSI
RSI_PERIOD = 14
RSI_MIN = 40
RSI_MAX = 68

# ADX
ADX_PERIOD = 14
MIN_ADX = 18

# ATR
ATR_PERIOD = 14
DISPLACEMENT_ATR_MULTIPLIER = 0.7

# VOLUME
MIN_VOLUME_SURGE = 1

# RELATIVE STRENGTH
RS_LOOKBACK = 10

MARKET_SYMBOL = "SPY"

# SYMBOL FILES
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

                symbols.extend(
                    df["symbol"]
                    .dropna()
                    .tolist()
                )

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

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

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

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(period).mean()

    plus_di = (
        100 *
        (plus_dm.rolling(period).mean() / atr)
    )

    minus_di = (
        100 *
        (minus_dm.rolling(period).mean() / atr)
    )

    dx = (
        (plus_di - minus_di).abs()
        /
        (plus_di + minus_di)
    ) * 100

    return dx.rolling(period).mean()

# ==========================================================
# WVF
# ==========================================================

def calculate_wvf(df):

    highest_close = (
        df["Close"]
        .rolling(PD)
        .max()
    )

    wvf = (
        (highest_close - df["Low"])
        /
        highest_close
    ) * 100

    mid_line = (
        wvf
        .rolling(BBL)
        .mean()
    )

    std_dev = (
        wvf
        .rolling(BBL)
        .std()
    )

    upper_band = (
        mid_line +
        (std_dev * MULT)
    )

    range_high = (
        wvf
        .rolling(LB)
        .max()
    ) * PH

    df["WVF"] = wvf
    df["UpperBand"] = upper_band
    df["RangeHigh"] = range_high

    return df

# ==========================================================
# CANDLESTICK PATTERNS
# ==========================================================

def bullish_engulfing(df):

    latest = df.iloc[-1]
    prev = df.iloc[-2]

    return (
        prev["Close"] < prev["Open"]
        and
        latest["Close"] > latest["Open"]
        and
        latest["Open"] < prev["Close"]
        and
        latest["Close"] > prev["Open"]
    )


def hammer_candle(df):

    latest = df.iloc[-1]

    body = abs(
        latest["Close"] - latest["Open"]
    )

    lower_wick = (
        min(latest["Close"], latest["Open"])
        - latest["Low"]
    )

    upper_wick = (
        latest["High"]
        - max(latest["Close"], latest["Open"])
    )

    return (
        lower_wick > body * 2
        and
        upper_wick < body
    )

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
# EMAIL
# ==========================================================

def send_email(signals, monitor, filename=None):

    if not ENABLE_EMAIL:
        return

    try:

        msg = MIMEMultipart()

        msg["From"] = EMAIL_FROM

        msg["To"] = ", ".join(EMAIL_TO)

        msg["Subject"] = (
            f"ELITE WVF REVERSAL SCANNER "
            f"{datetime.now().strftime('%Y-%m-%d')}"
        )

        body = []

        body.append(
            "ELITE WVF REVERSAL SCANNER"
        )

        body.append("=" * 70)

        body.append("")

        # ==================================================
        # BUY SIGNALS
        # ==================================================

        body.append("✅ CONFIRMED BUY SIGNALS")
        body.append("=" * 70)
        body.append("")

        if not signals:

            body.append(
                "No confirmed buy signals."
            )

        else:

            for s in signals:

                body.append(
                    f"""
BUY: {s['symbol']}

Price: ${s['price']}
WVF: {s['wvf']}
Volume Surge: {s['volume_surge']}x
RSI: {s['rsi']}
ADX: {s['adx']}
Date: {s['date']}

--------------------------------------------------
"""
                )

        # ==================================================
        # MONITOR LIST
        # ==================================================

        body.append("")
        body.append("👀 MONITOR LIST")
        body.append("=" * 70)
        body.append("")

        if not monitor:

            body.append(
                "No monitor candidates."
            )

        else:

            for s in monitor:

                body.append(
                    f"""
WATCH: {s['symbol']}

Price: ${s['price']}
WVF: {s['wvf']}
RSI: {s['rsi']}
ADX: {s['adx']}

Missing Confirmation:
- """ + "\n- ".join(s['reasons']) + """
--------------------------------------------------
"""
                )

        msg.attach(
            MIMEText("\n".join(body), "plain")
        )

        # ==================================================
        # ATTACH CSV
        # ==================================================

        if filename and os.path.exists(filename):

            with open(filename, "rb") as attachment:

                part = MIMEBase(
                    "application",
                    "octet-stream"
                )

                part.set_payload(
                    attachment.read()
                )

            encoders.encode_base64(part)

            part.add_header(
                "Content-Disposition",
                f"attachment; filename={os.path.basename(filename)}"
            )

            msg.attach(part)

        # ==================================================
        # SEND EMAIL
        # ==================================================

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

        print(
            colored(
                "\n✅ Email sent successfully.",
                "green"
            )
        )

    except Exception as e:

        print(
            colored(
                f"\n❌ Email failed: {e}",
                "red"
            )
        )

# ==========================================================
# SCAN SYMBOL
# ==========================================================

def scan_symbol(symbol, spy_df):

    reasons = []

    try:

        print(
            f"Scanning {symbol:<8}...",
            end=" "
        )

        df = yf.download(
            symbol,
            period="1y",
            interval="1d",
            progress=False,
            auto_adjust=True
        )

        df = normalize_dataframe(df)

        if df.empty or len(df) < 100:

            print(
                colored(
                    "❌ No data",
                    "red"
                )
            )

            return None

        # ==================================================
        # INDICATORS
        # ==================================================

        df = calculate_wvf(df)

        df["EMA20"] = (
            df["Close"]
            .ewm(span=EMA20)
            .mean()
        )

        df["EMA50"] = (
            df["Close"]
            .ewm(span=EMA50)
            .mean()
        )

        df["EMA200"] = (
            df["Close"]
            .ewm(span=EMA200)
            .mean()
        )

        df["ATR"] = calculate_atr(df)

        df["RSI"] = calculate_rsi(df["Close"])

        df["ADX"] = calculate_adx(df)

        latest = df.iloc[-1]

        close = latest["Close"]

        volume = latest["Volume"]

        avg_volume = (
            df["Volume"]
            .tail(20)
            .mean()
        )

        volume_surge = (
            volume / avg_volume
        )

        wvf = latest["WVF"]

        # ==================================================
        # WVF SPIKE
        # ==================================================

        green_spike = (
            wvf >= WVF_SPIKE_THRESHOLD
            and
            wvf >= latest["UpperBand"]
            and
            wvf >= latest["RangeHigh"]
        )

        if not green_spike:

            print(
                colored(
                    "❌ No green spike",
                    "white"
                )
            )

            return None

        # ==================================================
        # REVERSAL CANDLE
        # ==================================================

        engulfing = bullish_engulfing(df)

        hammer = hammer_candle(df)

        if not engulfing and not hammer:

            reasons.append(
                "No bullish reversal candle"
            )

        # ==================================================
        # VOLUME
        # ==================================================

        if volume_surge < MIN_VOLUME_SURGE:

            reasons.append(
                f"Weak volume surge ({round(volume_surge,2)}x)"
            )

        # ==================================================
        # DISPLACEMENT
        # ==================================================

        body_size = abs(
            latest["Close"] - latest["Open"]
        )

        atr = latest["ATR"]

        displacement = (
            body_size >
            atr * DISPLACEMENT_ATR_MULTIPLIER
        )

        if not displacement:

            reasons.append(
                "No displacement candle"
            )

        # ==================================================
        # EMA20
        # ==================================================

        if close < latest["EMA20"]:

            reasons.append(
                "Price below EMA20"
            )

        # ==================================================
        # RSI
        # ==================================================

        rsi = latest["RSI"]

        if not (
            RSI_MIN <= rsi <= RSI_MAX
        ):

            reasons.append(
                f"RSI not ideal ({round(rsi,2)})"
            )

        # ==================================================
        # ADX
        # ==================================================

        adx = latest["ADX"]

        if adx < MIN_ADX:

            reasons.append(
                f"Weak trend ADX ({round(adx,2)})"
            )

        # ==================================================
        # RELATIVE STRENGTH
        # ==================================================

        rs = relative_strength(
            df,
            spy_df
        )

        if not rs:

            reasons.append(
                "Weak relative strength vs SPY"
            )

        # ==================================================
        # BUY SIGNAL
        # ==================================================

        if len(reasons) == 0:

            print(
                colored(
                    "✅ BUY SIGNAL",
                    "green"
                )
            )

            return {
                "type": "BUY",
                "symbol": symbol,
                "price": round(close, 2),
                "wvf": round(wvf, 2),
                "volume_surge": round(volume_surge, 2),
                "rsi": round(rsi, 2),
                "adx": round(adx, 2),
                "date": str(df.index[-1].date())
            }

        # ==================================================
        # MONITOR
        # ==================================================

        print(
            colored(
                "👀 MONITOR",
                "cyan"
            )
        )

        return {
            "type": "MONITOR",
            "symbol": symbol,
            "price": round(close, 2),
            "wvf": round(wvf, 2),
            "volume_surge": round(volume_surge, 2),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "reasons": reasons,
            "date": str(df.index[-1].date())
        }

    except Exception as e:

        print(
            colored(
                f"❌ ERROR {e}",
                "red"
            )
        )

        return None

# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\n" + "=" * 80)

    print("🚀 ELITE WVF REVERSAL SCANNER")

    print("=" * 80 + "\n")

    symbols = load_symbols()

    print(
        f"Loaded {len(symbols)} symbols\n"
    )

    # ======================================================
    # LOAD SPY
    # ======================================================

    spy_df = yf.download(
        MARKET_SYMBOL,
        period="1y",
        interval="1d",
        progress=False,
        auto_adjust=True
    )

    spy_df = normalize_dataframe(spy_df)

    signals = []

    monitor = []

    # ======================================================
    # SCAN
    # ======================================================

    for idx, symbol in enumerate(symbols, 1):

        print(
            f"[{idx}/{len(symbols)}]",
            end=" "
        )

        result = scan_symbol(
            symbol,
            spy_df
        )

        if result:

            if result["type"] == "BUY":

                signals.append(result)

            elif result["type"] == "MONITOR":

                monitor.append(result)

    # ======================================================
    # SORT
    # ======================================================

    signals = sorted(
        signals,
        key=lambda x: x["wvf"],
        reverse=True
    )

    monitor = sorted(
        monitor,
        key=lambda x: x["wvf"],
        reverse=True
    )

    # ======================================================
    # BUY SIGNALS
    # ======================================================

    print("\n" + "=" * 80)

    print("✅ CONFIRMED BUY SIGNALS")

    print("=" * 80)

    if not signals:

        print(
            colored(
                "\nNo confirmed buy signals.\n",
                "yellow"
            )
        )

    else:

        for s in signals:

            print(
                colored(
                    f"""
BUY: {s['symbol']}

Price: ${s['price']}
WVF: {s['wvf']}
Volume Surge: {s['volume_surge']}x
RSI: {s['rsi']}
ADX: {s['adx']}
Date: {s['date']}

{'-'*60}
""",
                    "green"
                )
            )

    # ======================================================
    # MONITOR LIST
    # ======================================================

    print("\n" + "=" * 80)

    print("👀 MONITOR LIST")

    print("=" * 80)

    if not monitor:

        print(
            colored(
                "\nNo monitor candidates.\n",
                "yellow"
            )
        )

    else:

        for s in monitor:

            print(
                colored(
                    f"""
WATCH: {s['symbol']}

Price: ${s['price']}
WVF: {s['wvf']}
RSI: {s['rsi']}
ADX: {s['adx']}

Missing Confirmation:
- """ + "\n- ".join(s['reasons']) + """

{'-'*60}
""",
                    "cyan"
                )
            )

    # ======================================================
    # SAVE CSV
    # ======================================================

    filename = (
        f"elite_wvf_scanner_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    combined = signals + monitor

    if combined:

        pd.DataFrame(combined).to_csv(
            filename,
            index=False
        )

        print(
            colored(
                f"\n✅ Results saved to {filename}",
                "green"
            )
        )

    # ======================================================
    # EMAIL
    # ======================================================

    send_email(
        signals,
        monitor,
        filename
    )

    print("\n✅ Scan complete.\n")

# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    main()
