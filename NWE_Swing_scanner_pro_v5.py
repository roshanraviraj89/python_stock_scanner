# ==========================================================
# NWE SWING SCANNER PRO V4
# Balanced SMC Edition
#
# Features
# - Nadaraya Watson Envelope
# - Smart Money Concepts
# - Liquidity Sweeps
# - BOS / CHoCH
# - Fair Value Gaps
# - Discount / Premium Zones
# - Relative Strength vs SPY
# - Weekly Trend Filter
# - Candlestick Confirmation
# - ATR Position Sizing
# - Email Reports
# - CSV Export
# ==========================================================

import os
import math
import time
import logging
import traceback
import smtplib

from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders

# ==========================================================
# VERSION
# ==========================================================

SCANNER_NAME = "NWE Swing Scanner Pro V4"
SCANNER_EDITION = "Balanced SMC Edition"

# ==========================================================
# SYMBOL FILES
# ==========================================================

SYMBOLS_CSV_FILES = [
    "symbols_large_cap_stocks.csv",
    "symbols_top_etfs.csv"
]

MARKET_SYMBOL = "SPY"

# ==========================================================
# ACCOUNT SETTINGS
# ==========================================================

ACCOUNT_SIZE = 100000

RISK_PER_TRADE = 0.01

# ==========================================================
# INDICATOR SETTINGS
# ==========================================================

RSI_PERIOD = 14

ATR_PERIOD = 14

ADX_PERIOD = 14

RS_LOOKBACK = 20

WEEKLY_EMA = 30

# ==========================================================
# NWE SETTINGS
# ==========================================================

NWE_BANDWIDTH = 8

NWE_MULTIPLIER = 3

# ==========================================================
# SMART MONEY SETTINGS
# ==========================================================

SWING_LEN = 5

LIQUIDITY_LOOKBACK = 15

DISCOUNT_PREMIUM_LOOKBACK = 50

FVG_ATR_MULTIPLIER = 0.50

# ==========================================================
# TREND FILTERS
# ==========================================================

MIN_ADX = 20

MIN_VOLUME_SURGE = 1.20

# ==========================================================
# RISK MANAGEMENT
# ==========================================================

ATR_STOP_MULTIPLIER = 2.5

TARGET_R_MULTIPLE = 3.0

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
# LOGGING
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)

# ==========================================================
# HELPERS
# ==========================================================

def normalize_dataframe(df):

    if isinstance(df.columns, pd.MultiIndex):

        df.columns = (
            df.columns
            .get_level_values(0)
        )

    df = df.loc[
        :,
        ~df.columns.duplicated()
    ]

    return df

# ==========================================================
# DOWNLOAD DATA
# ==========================================================

def download_data(
        symbol,
        period="1y",
        interval="1d"):

    try:

        df = yf.download(
            symbol,
            period=period,
            interval=interval,
            auto_adjust=True,
            progress=False
        )

        df = normalize_dataframe(df)

        return df

    except Exception as e:

        logger.error(
            f"{symbol}: "
            f"download failed "
            f"{e}"
        )

        return pd.DataFrame()

# ==========================================================
# LOAD SYMBOLS
# ==========================================================

def load_symbols():

    symbols = []

    for file in SYMBOLS_CSV_FILES:

        if not os.path.exists(file):

            logger.warning(
                f"Missing file: {file}"
            )

            continue

        try:

            df = pd.read_csv(file)

            if "symbol" not in df.columns:

                continue

            symbols.extend(
                df["symbol"]
                .dropna()
                .tolist()
            )

        except Exception as e:

            logger.error(
                f"{file}: {e}"
            )

    symbols = sorted(
        list(
            set(symbols)
        )
    )

    return symbols

# ==========================================================
# PROGRESS DISPLAY
# ==========================================================

def show_progress(
        current,
        total,
        symbol):

    pct = (
        current
        /
        total
    ) * 100

    print(
        f"[{current}/{total}] "
        f"{pct:5.1f}% "
        f"{symbol}"
    )

# ==========================================================
# CSV EXPORT
# ==========================================================

def save_results_csv(
        results):

    if len(results) == 0:

        return None

    filename = (
        "nwe_scan_"
        +
        datetime.now()
        .strftime(
            "%Y%m%d_%H%M%S"
        )
        +
        ".csv"
    )

    pd.DataFrame(
        results
    ).to_csv(
        filename,
        index=False
    )

    return filename

# ==========================================================
# EMAIL
# ==========================================================

def send_email(
        subject,
        body,
        attachment=None):

    if not ENABLE_EMAIL:

        return

    try:

        msg = MIMEMultipart()

        msg["From"] = EMAIL_FROM

        msg["To"] = (
            ", ".join(
                EMAIL_TO
            )
        )

        msg["Subject"] = subject

        msg.attach(
            MIMEText(
                body,
                "plain"
            )
        )

        if (
            attachment
            and
            os.path.exists(
                attachment
            )
        ):

            with open(
                attachment,
                "rb"
            ) as f:

                part = MIMEBase(
                    "application",
                    "octet-stream"
                )

                part.set_payload(
                    f.read()
                )

                encoders.encode_base64(
                    part
                )

                part.add_header(
                    "Content-Disposition",
                    f"attachment; "
                    f"filename="
                    f"{os.path.basename(attachment)}"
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

        logger.info(
            "Email sent"
        )

    except Exception as e:

        logger.error(
            f"Email error: {e}"
        )

# ==========================================================
# MARKET REGIME
# ==========================================================

def market_is_bullish():

    try:

        spy = download_data(
            MARKET_SYMBOL,
            period="2y"
        )

        if len(spy) < 200:

            return False

        ema200 = (
            spy["Close"]
            .ewm(
                span=200
            )
            .mean()
        )

        return (
            spy["Close"]
            .iloc[-1]
            >
            ema200.iloc[-1]
        )

    except:

        return False
    
# ==========================================================
# RSI
# ==========================================================

def calculate_rsi(
        close,
        period=RSI_PERIOD):

    delta = close.diff()

    gain = delta.clip(
        lower=0
    )

    loss = -delta.clip(
        upper=0
    )

    avg_gain = gain.rolling(
        period
    ).mean()

    avg_loss = loss.rolling(
        period
    ).mean()

    rs = (
        avg_gain /
        avg_loss.replace(
            0,
            np.nan
        )
    )

    return (
        100 -
        (
            100 /
            (1 + rs)
        )
    )


# ==========================================================
# ATR
# ==========================================================

def calculate_atr(
        df,
        period=ATR_PERIOD):

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low

    tr2 = (
        high -
        close.shift()
    ).abs()

    tr3 = (
        low -
        close.shift()
    ).abs()

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    return (
        tr
        .rolling(period)
        .mean()
    )


# ==========================================================
# ADX
# ==========================================================

def calculate_adx(
        df,
        period=ADX_PERIOD):

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()

    minus_dm = -low.diff()

    plus_dm = plus_dm.where(
        (
            plus_dm > minus_dm
        )
        &
        (
            plus_dm > 0
        ),
        0
    )

    minus_dm = minus_dm.where(
        (
            minus_dm > plus_dm
        )
        &
        (
            minus_dm > 0
        ),
        0
    )

    tr1 = high - low

    tr2 = (
        high -
        close.shift()
    ).abs()

    tr3 = (
        low -
        close.shift()
    ).abs()

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    atr = (
        tr
        .rolling(period)
        .mean()
    )

    plus_di = (
        100 *
        (
            plus_dm
            .rolling(period)
            .mean()
            /
            atr
        )
    )

    minus_di = (
        100 *
        (
            minus_dm
            .rolling(period)
            .mean()
            /
            atr
        )
    )

    dx = (
        (
            plus_di -
            minus_di
        ).abs()
        /
        (
            plus_di +
            minus_di
        )
    ) * 100

    return (
        dx
        .rolling(period)
        .mean()
    )


# ==========================================================
# VOLUME SURGE
# ==========================================================

def volume_surge(df):

    avg_volume = (
        df["Volume"]
        .tail(20)
        .mean()
    )

    latest_volume = (
        df["Volume"]
        .iloc[-1]
    )

    if avg_volume <= 0:

        return 0

    return (
        latest_volume /
        avg_volume
    )


# ==========================================================
# RELATIVE STRENGTH VS SPY
# ==========================================================

def relative_strength(
        stock_df,
        spy_df):

    try:

        stock_return = (
            stock_df["Close"]
            .iloc[-1]
            /
            stock_df["Close"]
            .iloc[-RS_LOOKBACK]
        )

        spy_return = (
            spy_df["Close"]
            .iloc[-1]
            /
            spy_df["Close"]
            .iloc[-RS_LOOKBACK]
        )

        return stock_return > spy_return

    except:

        return False


# ==========================================================
# RELATIVE STRENGTH SCORE
# ==========================================================

def relative_strength_score(
        stock_df,
        spy_df):

    try:

        stock_return = (
            (
                stock_df["Close"]
                .iloc[-1]
                /
                stock_df["Close"]
                .iloc[-RS_LOOKBACK]
            ) - 1
        ) * 100

        spy_return = (
            (
                spy_df["Close"]
                .iloc[-1]
                /
                spy_df["Close"]
                .iloc[-RS_LOOKBACK]
            ) - 1
        ) * 100

        return round(
            stock_return -
            spy_return,
            2
        )

    except:

        return 0


# ==========================================================
# WEEKLY TREND
# ==========================================================

def weekly_trend(symbol):

    try:

        weekly = download_data(
            symbol,
            period="2y",
            interval="1wk"
        )

        if len(weekly) < WEEKLY_EMA:

            return False

        ema = (
            weekly["Close"]
            .ewm(
                span=WEEKLY_EMA
            )
            .mean()
        )

        return (
            weekly["Close"]
            .iloc[-1]
            >
            ema.iloc[-1]
        )

    except:

        return False


# ==========================================================
# GAUSSIAN
# ==========================================================

def gaussian(
        x,
        h):

    return np.exp(
        -(
            x ** 2
        )
        /
        (
            2 *
            h *
            h
        )
    )


# ==========================================================
# NWE
# NON-REPAINTING SCANNER VERSION
# ==========================================================

def calculate_nwe(close):

    smoothed = []

    window = min(
        200,
        len(close) - 1
    )

    for i in range(
            len(close)):

        start = max(
            0,
            i - window
        )

        prices = (
            close
            .iloc[start:i+1]
            .values
        )

        idx = np.arange(
            len(prices)
        )

        weights = gaussian(
            len(prices) -
            1 -
            idx,
            NWE_BANDWIDTH
        )

        weights /= (
            weights.sum()
        )

        smoothed.append(
            np.sum(
                prices *
                weights
            )
        )

    smoothed = pd.Series(
        smoothed,
        index=close.index
    )

    mae = (
        (
            close -
            smoothed
        )
        .abs()
        .rolling(50)
        .mean()
        *
        NWE_MULTIPLIER
    )

    upper = (
        smoothed +
        mae
    )

    lower = (
        smoothed -
        mae
    )

    return (
        smoothed,
        upper,
        lower
    )


# ==========================================================
# NWE REVERSAL
# ==========================================================

def nwe_bullish_reversal(df):

    if len(df) < 3:

        return False

    return (

        df["Close"].iloc[-2]
        <
        df["NWE_LOWER"].iloc[-2]

        and

        df["Close"].iloc[-1]
        >
        df["NWE_LOWER"].iloc[-1]

    )


def nwe_bearish_reversal(df):

    if len(df) < 3:

        return False

    return (

        df["Close"].iloc[-2]
        >
        df["NWE_UPPER"].iloc[-2]

        and

        df["Close"].iloc[-1]
        <
        df["NWE_UPPER"].iloc[-1]

    )


# ==========================================================
# TREND ALIGNMENT
# ==========================================================

def trend_alignment(df):

    ema20 = (
        df["Close"]
        .ewm(span=20)
        .mean()
    )

    ema50 = (
        df["Close"]
        .ewm(span=50)
        .mean()
    )

    ema200 = (
        df["Close"]
        .ewm(span=200)
        .mean()
    )

    bullish = (

        ema20.iloc[-1]
        >
        ema50.iloc[-1]

        and

        ema50.iloc[-1]
        >
        ema200.iloc[-1]

    )

    bearish = (

        ema20.iloc[-1]
        <
        ema50.iloc[-1]

        and

        ema50.iloc[-1]
        <
        ema200.iloc[-1]

    )

    return {

        "bullish": bullish,

        "bearish": bearish

    }

# ==========================================================
# SWING HIGHS / LOWS
# ==========================================================

def detect_swings(
        df,
        length=SWING_LEN):

    highs = []
    lows = []

    for i in range(
            length,
            len(df)-length):

        high = df["High"].iloc[i]

        if high == max(
            df["High"]
            .iloc[
                i-length:i+length+1
            ]
        ):

            highs.append(
                (
                    i,
                    high
                )
            )

        low = df["Low"].iloc[i]

        if low == min(
            df["Low"]
            .iloc[
                i-length:i+length+1
            ]
        ):

            lows.append(
                (
                    i,
                    low
                )
            )

    return highs, lows


# ==========================================================
# LIQUIDITY SWEEP
# ==========================================================

def detect_liquidity_sweep(
        df,
        swing_highs,
        swing_lows):

    if (
        len(swing_highs) == 0
        or
        len(swing_lows) == 0
    ):

        return {
            "bullish": False,
            "bearish": False
        }

    latest = df.iloc[-1]

    recent_highs = [
        h[1]
        for h in swing_highs[-LIQUIDITY_LOOKBACK:]
    ]

    recent_lows = [
        l[1]
        for l in swing_lows[-LIQUIDITY_LOOKBACK:]
    ]

    highest_liquidity = max(
        recent_highs
    )

    lowest_liquidity = min(
        recent_lows
    )

    bullish = (

        latest["Low"]
        <
        lowest_liquidity

        and

        latest["Close"]
        >
        lowest_liquidity

    )

    bearish = (

        latest["High"]
        >
        highest_liquidity

        and

        latest["Close"]
        <
        highest_liquidity

    )

    return {

        "bullish": bullish,

        "bearish": bearish,

        "liquidity_high":
            highest_liquidity,

        "liquidity_low":
            lowest_liquidity

    }


# ==========================================================
# BREAK OF STRUCTURE (BOS)
# STRICT VERSION
# ==========================================================

def detect_bos(
        df,
        swing_highs,
        swing_lows):

    if (
        len(swing_highs) == 0
        or
        len(swing_lows) == 0
    ):

        return {

            "bullish": False,

            "bearish": False

        }

    latest_close = (
        df["Close"]
        .iloc[-1]
    )

    latest_atr = (
        df["ATR"]
        .iloc[-1]
    )

    last_high = (
        swing_highs[-1][1]
    )

    last_low = (
        swing_lows[-1][1]
    )

    bullish = (

        latest_close

        >

        (
            last_high
            +
            latest_atr * 0.5
        )

    )

    bearish = (

        latest_close

        <

        (
            last_low
            -
            latest_atr * 0.5
        )

    )

    return {

        "bullish": bullish,

        "bearish": bearish,

        "last_high": last_high,

        "last_low": last_low

    }


# ==========================================================
# CHANGE OF CHARACTER (CHOCH)
# ==========================================================

def detect_choch(
        df,
        sweep,
        bos):

    latest = df.iloc[-1]

    bullish = (

        sweep["bullish"]

        and

        bos["bullish"]

        and

        latest["Close"]
        >
        latest["NWE"]

    )

    bearish = (

        sweep["bearish"]

        and

        bos["bearish"]

        and

        latest["Close"]
        <
        latest["NWE"]

    )

    return {

        "bullish": bullish,

        "bearish": bearish

    }


# ==========================================================
# FAIR VALUE GAP
# STRICT VERSION
# ==========================================================

def detect_fvg(
        df):

    if len(df) < 3:

        return None

    c1 = df.iloc[-3]
    c2 = df.iloc[-2]
    c3 = df.iloc[-1]

    atr = df["ATR"].iloc[-1]

    bullish_gap = (

        c3["Low"]

        >

        c1["High"]

        and

        (
            c3["Low"]
            -
            c1["High"]
        )

        >

        atr *
        FVG_ATR_MULTIPLIER

    )

    bearish_gap = (

        c1["Low"]

        >

        c3["High"]

        and

        (
            c1["Low"]
            -
            c3["High"]
        )

        >

        atr *
        FVG_ATR_MULTIPLIER

    )

    if bullish_gap:

        return {

            "type": "bullish",

            "top":
                c3["Low"],

            "bottom":
                c1["High"]

        }

    if bearish_gap:

        return {

            "type": "bearish",

            "top":
                c1["Low"],

            "bottom":
                c3["High"]

        }

    return None


# ==========================================================
# FVG RETEST
# ==========================================================

def fvg_retest(
        df,
        fvg):

    if fvg is None:

        return False

    latest = df.iloc[-1]

    if fvg["type"] == "bullish":

        return (

            latest["Low"]

            <=

            fvg["top"]

        )

    if fvg["type"] == "bearish":

        return (

            latest["High"]

            >=

            fvg["bottom"]

        )

    return False


# ==========================================================
# DISCOUNT / PREMIUM
# STRICT VERSION
# ==========================================================

def discount_premium_zone(
        df):

    lookback = min(
        DISCOUNT_PREMIUM_LOOKBACK,
        len(df)
    )

    recent = df.tail(
        lookback
    )

    swing_high = (
        recent["High"]
        .max()
    )

    swing_low = (
        recent["Low"]
        .min()
    )

    current = (
        recent["Close"]
        .iloc[-1]
    )

    range_size = (
        swing_high
        -
        swing_low
    )

    discount_level = (

        swing_low

        +

        (
            range_size
            * 0.25
        )

    )

    premium_level = (

        swing_high

        -

        (
            range_size
            * 0.25
        )

    )

    equilibrium = (

        swing_high
        +
        swing_low

    ) / 2

    return {

        "discount":
            current
            <=
            discount_level,

        "premium":
            current
            >=
            premium_level,

        "equilibrium":
            equilibrium,

        "discount_level":
            discount_level,

        "premium_level":
            premium_level,

        "swing_high":
            swing_high,

        "swing_low":
            swing_low

    }


# ==========================================================
# MARKET STRUCTURE SUMMARY
# ==========================================================

def market_structure_score(
        zone,
        sweep,
        bos,
        choch,
        fvg):

    score = 0

    if zone["discount"]:
        score += 15

    if sweep["bullish"]:
        score += 25

    if bos["bullish"]:
        score += 15

    if choch["bullish"]:
        score += 20

    if (
        fvg
        and
        fvg["type"]
        == "bullish"
    ):
        score += 15

    return score
# ==========================================================
# BULLISH ENGULFING
# ==========================================================

def bullish_engulfing(df):

    if len(df) < 2:
        return False

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    return (

        prev["Close"] < prev["Open"]

        and

        curr["Close"] > curr["Open"]

        and

        curr["Open"] < prev["Close"]

        and

        curr["Close"] > prev["Open"]

    )


# ==========================================================
# BEARISH ENGULFING
# ==========================================================

def bearish_engulfing(df):

    if len(df) < 2:
        return False

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    return (

        prev["Close"] > prev["Open"]

        and

        curr["Close"] < curr["Open"]

        and

        curr["Open"] > prev["Close"]

        and

        curr["Close"] < prev["Open"]

    )


# ==========================================================
# HAMMER
# ==========================================================

def hammer(df):

    candle = df.iloc[-1]

    body = abs(
        candle["Close"]
        -
        candle["Open"]
    )

    lower_wick = min(
        candle["Open"],
        candle["Close"]
    ) - candle["Low"]

    upper_wick = candle["High"] - max(
        candle["Open"],
        candle["Close"]
    )

    return (

        lower_wick >
        body * 2

        and

        upper_wick <
        body

    )


# ==========================================================
# SHOOTING STAR
# ==========================================================

def shooting_star(df):

    candle = df.iloc[-1]

    body = abs(
        candle["Close"]
        -
        candle["Open"]
    )

    upper_wick = (
        candle["High"]
        -
        max(
            candle["Open"],
            candle["Close"]
        )
    )

    lower_wick = (
        min(
            candle["Open"],
            candle["Close"]
        )
        -
        candle["Low"]
    )

    return (

        upper_wick >
        body * 2

        and

        lower_wick <
        body

    )


def strong_buy_requirements(
        df,
        zone,
        sweep):

    confirmations = 0

    if bullish_engulfing(df):
        confirmations += 1

    if hammer(df):
        confirmations += 1

    if volume_confirmation(df):
        confirmations += 1

    return (

        zone["discount"]

        and

        nwe_bullish_reversal(df)

        and

        sweep["bullish"]

        and

        confirmations >= 1

    )

# ==========================================================
# VOLUME CONFIRMATION
# ==========================================================

def volume_confirmation(df):

    return (
        volume_surge(df)
        >=
        MIN_VOLUME_SURGE
    )


# ==========================================================
# BUY CONFIRMATIONS
# ==========================================================

def count_buy_confirmations(
        df,
        sweep,
        bos,
        choch,
        fvg,
        rs,
        weekly):

    count = 0
    reasons = []

    if sweep["bullish"]:
        count += 1
        reasons.append(
            "Bullish Sweep"
        )

    if bos["bullish"]:
        count += 1
        reasons.append(
            "Bullish BOS"
        )

    if choch["bullish"]:
        count += 1
        reasons.append(
            "Bullish CHoCH"
        )

    if (
        fvg
        and
        fvg["type"] == "bullish"
    ):
        count += 1
        reasons.append(
            "Bullish FVG"
        )

    if bullish_engulfing(df):
        count += 1
        reasons.append(
            "Bullish Engulfing"
        )

    if hammer(df):
        count += 1
        reasons.append(
            "Hammer"
        )

    if rs:
        count += 1
        reasons.append(
            "RS > SPY"
        )

    if weekly:
        count += 1
        reasons.append(
            "Weekly Trend"
        )

    if volume_confirmation(df):
        count += 1
        reasons.append(
            "Volume Confirmation"
        )

    return count, reasons


# ==========================================================
# SELL CONFIRMATIONS
# ==========================================================

def count_sell_confirmations(
        df,
        sweep,
        bos,
        choch,
        fvg,
        rs,
        weekly):

    count = 0
    reasons = []

    if sweep["bearish"]:
        count += 1
        reasons.append(
            "Bearish Sweep"
        )

    if bos["bearish"]:
        count += 1
        reasons.append(
            "Bearish BOS"
        )

    if choch["bearish"]:
        count += 1
        reasons.append(
            "Bearish CHoCH"
        )

    if (
        fvg
        and
        fvg["type"] == "bearish"
    ):
        count += 1
        reasons.append(
            "Bearish FVG"
        )

    if bearish_engulfing(df):
        count += 1
        reasons.append(
            "Bearish Engulfing"
        )

    if shooting_star(df):
        count += 1
        reasons.append(
            "Shooting Star"
        )

    if not rs:
        count += 1
        reasons.append(
            "Weak RS"
        )

    if not weekly:
        count += 1
        reasons.append(
            "Weekly Trend Bearish"
        )

    return count, reasons


# ==========================================================
# BUY SCORE
# ==========================================================

def calculate_buy_score(
        df,
        zone,
        sweep,
        bos,
        choch,
        fvg,
        rs,
        weekly):




    score = 0

    latest = df.iloc[-1]

    if zone["discount"]:
        score += 15

    if nwe_bullish_reversal(df):
        score += 25

    if sweep["bullish"]:
        score += 20

    if choch["bullish"]:
        score += 15

    if bos["bullish"]:
        score += 10

    if (
        fvg
        and
        fvg["type"] == "bullish"
    ):
        score += 10

    if bullish_engulfing(df):
        score += 15

    if hammer(df):
        score += 10

    if rs:
        score += 10

    if weekly:
        score += 10

    if latest["ADX"] >= MIN_ADX:
        score += 10

    if volume_confirmation(df):
        score += 10

    return min(score, 100)


# ==========================================================
# SELL SCORE
# ==========================================================

def calculate_sell_score(
        df,
        zone,
        sweep,
        bos,
        choch,
        fvg,
        rs,
        weekly):

    score = 0

    latest = df.iloc[-1]

    if zone["premium"]:
        score += 15

    if nwe_bearish_reversal(df):
        score += 25

    if sweep["bearish"]:
        score += 20

    if choch["bearish"]:
        score += 15

    if bos["bearish"]:
        score += 10

    if (
        fvg
        and
        fvg["type"] == "bearish"
    ):
        score += 10

    if bearish_engulfing(df):
        score += 15

    if shooting_star(df):
        score += 10

    if not rs:
        score += 10

    if not weekly:
        score += 10

    if latest["ADX"] >= MIN_ADX:
        score += 10

    return min(score, 100)


# ==========================================================
# SIGNAL CLASSIFICATION
# ==========================================================

def classify_buy_signal(
        score,
        strong_buy=False):

    if strong_buy and score >= 75:
       return "STRONG BUY"

    if score >= 65:
        return "BUY"

    if score >= 50:
        return "WATCH"

    if score >= 35:
        return "MONITOR"

    return "NONE"


def classify_sell_signal(
        score):

    if score >= 85:
        return "STRONG SELL"

    if score >= 65:
        return "SELL"

    return "NONE"


# ==========================================================
# POSITION SIZE
# ==========================================================

def calculate_position_size(
        entry,
        stop_loss):

    risk_amount = (
        ACCOUNT_SIZE
        *
        RISK_PER_TRADE
    )

    risk_per_share = abs(
        entry -
        stop_loss
    )

    if risk_per_share <= 0:

        return 0

    return int(
        risk_amount
        /
        risk_per_share
    )


# ==========================================================
# LONG TRADE PLAN
# ==========================================================

def build_long_trade_plan(
        df):

    latest = df.iloc[-1]

    entry = latest["Close"]

    atr = latest["ATR"]

    stop_loss = (

        entry

        -

        (
            atr *
            ATR_STOP_MULTIPLIER
        )

    )

    risk = (

        entry
        -
        stop_loss

    )

    target_1 = (

        entry

        +

        risk * 2

    )

    target_2 = (

        entry

        +

        risk *
        TARGET_R_MULTIPLE

    )

    rr = (

        target_2
        -
        entry

    ) / risk

    shares = calculate_position_size(
        entry,
        stop_loss
    )

    return {

        "entry":
            round(entry, 2),

        "stop_loss":
            round(stop_loss, 2),

        "target_1":
            round(target_1, 2),

        "target_2":
            round(target_2, 2),

        "risk_reward":
            round(rr, 2),

        "shares":
            shares

    }


# ==========================================================
# SHORT TRADE PLAN
# ==========================================================

def build_short_trade_plan(
        df):

    latest = df.iloc[-1]

    entry = latest["Close"]

    atr = latest["ATR"]

    stop_loss = (

        entry

        +

        (
            atr *
            ATR_STOP_MULTIPLIER
        )

    )

    risk = (

        stop_loss
        -
        entry

    )

    target_1 = (

        entry

        -

        risk * 2

    )

    target_2 = (

        entry

        -

        risk *
        TARGET_R_MULTIPLE

    )

    rr = (

        entry
        -
        target_2

    ) / risk

    shares = calculate_position_size(
        entry,
        stop_loss
    )

    return {

        "entry":
            round(entry, 2),

        "stop_loss":
            round(stop_loss, 2),

        "target_1":
            round(target_1, 2),

        "target_2":
            round(target_2, 2),

        "risk_reward":
            round(rr, 2),

        "shares":
            shares

    }


# ==========================================================
# ENTRY QUALITY
# ==========================================================

def entry_quality(
        buy_score,
        sell_score):

    score = max(
        buy_score,
        sell_score
    )

    if score >= 90:

        return "A+"

    elif score >= 80:

        return "A"

    elif score >= 70:

        return "B"

    elif score >= 60:

        return "C"

    elif score >= 50:

        return "D"

    return "F"


# ==========================================================
# TRADE READY FILTER
# ==========================================================

def trade_ready(
        signal,
        trade_plan):

    if signal not in [
        "STRONG BUY",
        "BUY",
        "STRONG SELL",
        "SELL"
    ]:

        return False

    if trade_plan["risk_reward"] < 2:

        return False

    if trade_plan["shares"] <= 0:

        return False

    return True


# ==========================================================
# RISK SUMMARY
# ==========================================================

def risk_summary(
        trade_plan):

    position_value = (

        trade_plan["entry"]

        *

        trade_plan["shares"]

    )

    risk_per_share = abs(

        trade_plan["entry"]

        -

        trade_plan["stop_loss"]

    )

    total_risk = (

        risk_per_share

        *

        trade_plan["shares"]

    )

    return {

        "position_value":
            round(position_value, 2),

        "total_risk":
            round(total_risk, 2)

    }


# ==========================================================
# BUILD COMPLETE TRADE PACKAGE
# ==========================================================

def build_trade_package(
        signal,
        df):

    if signal in [
        "BUY",
        "STRONG BUY"
    ]:

        trade_plan = (
            build_long_trade_plan(df)
        )

    elif signal in [
        "SELL",
        "STRONG SELL"
    ]:

        trade_plan = (
            build_short_trade_plan(df)
        )

    else:

        return None

    risk = risk_summary(
        trade_plan
    )

    return {

        **trade_plan,

        **risk

    }

# ==========================================================
# MISSING BUY REASONS
# ==========================================================

def missing_buy_reasons(
        df,
        zone,
        sweep,
        bos,
        choch,
        fvg,
        rs,
        weekly):

    missing = []

    if not zone["discount"]:

        missing.append(
            "Not In Discount Zone"
        )

    if not nwe_bullish_reversal(df):

        missing.append(
            "No NWE Reversal"
        )

    if not sweep["bullish"]:

        missing.append(
            "No Liquidity Sweep"
        )

    if not bos["bullish"]:

        missing.append(
            "No Bullish BOS"
        )

    if not choch["bullish"]:

        missing.append(
            "No Bullish CHoCH"
        )

    if (
        fvg is None
        or
        fvg["type"] != "bullish"
    ):

        missing.append(
            "No Bullish FVG"
        )

    if not bullish_engulfing(df):

        missing.append(
            "No Bullish Engulfing"
        )

    if not hammer(df):

        missing.append(
            "No Hammer"
        )

    if not rs:

        missing.append(
            "Weak Relative Strength"
        )

    if not weekly:

        missing.append(
            "Weekly Trend Not Bullish"
        )

    return missing


# ==========================================================
# MISSING SELL REASONS
# ==========================================================

def missing_sell_reasons(
        df,
        zone,
        sweep,
        bos,
        choch,
        fvg,
        rs,
        weekly):

    missing = []

    if not zone["premium"]:

        missing.append(
            "Not In Premium Zone"
        )

    if not nwe_bearish_reversal(df):

        missing.append(
            "No NWE Reversal"
        )

    if not sweep["bearish"]:

        missing.append(
            "No Bearish Sweep"
        )

    if not bos["bearish"]:

        missing.append(
            "No Bearish BOS"
        )

    if not choch["bearish"]:

        missing.append(
            "No Bearish CHoCH"
        )

    if (
        fvg is None
        or
        fvg["type"] != "bearish"
    ):

        missing.append(
            "No Bearish FVG"
        )

    if not bearish_engulfing(df):

        missing.append(
            "No Bearish Engulfing"
        )

    if not shooting_star(df):

        missing.append(
            "No Shooting Star"
        )

    return missing


# ==========================================================
# SIGNAL BUCKETS
# ==========================================================

def create_signal_buckets():

    return {

        "strong_buys": [],

        "buys": [],

        "watchlist": [],

        "monitor": [],

        "sells": []

    }


# ==========================================================
# ADD TO BUCKET
# ==========================================================

def add_to_bucket(
        buckets,
        result):

    buy_signal = result["buy_signal"]

    sell_signal = result["sell_signal"]

    if buy_signal == "STRONG BUY":

        buckets[
            "strong_buys"
        ].append(result)

    elif buy_signal == "BUY":

        buckets[
            "buys"
        ].append(result)

    elif buy_signal == "WATCH":

        buckets[
            "watchlist"
        ].append(result)

    elif buy_signal == "MONITOR":

        buckets[
            "monitor"
        ].append(result)

    if sell_signal in [
        "SELL",
        "STRONG SELL"
    ]:

        buckets[
            "sells"
        ].append(result)


# ==========================================================
# SORT BUCKETS
# ==========================================================

def sort_buckets(
        buckets):

    buckets["strong_buys"] = sorted(
        buckets["strong_buys"],
        key=lambda x:
        x["buy_score"],
        reverse=True
    )

    buckets["buys"] = sorted(
        buckets["buys"],
        key=lambda x:
        x["buy_score"],
        reverse=True
    )

    buckets["watchlist"] = sorted(
        buckets["watchlist"],
        key=lambda x:
        x["buy_score"],
        reverse=True
    )

    buckets["monitor"] = sorted(
        buckets["monitor"],
        key=lambda x:
        x["buy_score"],
        reverse=True
    )

    buckets["sells"] = sorted(
        buckets["sells"],
        key=lambda x:
        x["sell_score"],
        reverse=True
    )

    return buckets


# ==========================================================
# FORMAT SIGNAL
# ==========================================================

def format_signal(result):

    text = []

    text.append(
        f"{result['symbol']}"
    )

    text.append(
        f"Buy Score: "
        f"{result['buy_score']}"
    )

    text.append(
        f"Sell Score: "
        f"{result['sell_score']}"
    )

    if result["entry"]:

        text.append(
            f"Entry: "
            f"{result['entry']}"
        )

        text.append(
            f"Stop: "
            f"{result['stop_loss']}"
        )

        text.append(
            f"Target: "
            f"{result['target_2']}"
        )

        text.append(
            f"RR: "
            f"{result['risk_reward']}"
        )

        text.append(
            f"Shares: "
            f"{result['shares']}"
        )

    text.append(
        f"Quality: "
        f"{result['entry_quality']}"
    )

    text.append(
        f"Missing: "
        f"{result['missing_reasons']}"
    )

    text.append(
        "-" * 60
    )

    return "\n".join(text)


# ==========================================================
# EMAIL REPORT
# ==========================================================

def build_email_report(
        buckets):

    body = []

    body.append(
        f"{SCANNER_NAME}"
    )

    body.append(
        f"{datetime.now()}"
    )

    body.append("")

    sections = [

        (
            "STRONG BUYS",
            buckets["strong_buys"]
        ),

        (
            "BUY SIGNALS",
            buckets["buys"]
        ),

        (
            "WATCHLIST",
            buckets["watchlist"]
        ),

        (
            "MONITOR",
            buckets["monitor"]
        ),

        (
            "SELL SIGNALS",
            buckets["sells"]
        )

    ]

    for title, items in sections:

        body.append(
            "=" * 70
        )

        body.append(title)

        body.append(
            "=" * 70
        )

        body.append("")

        if len(items) == 0:

            body.append(
                "None"
            )

            body.append("")

            continue

        for result in items:

            body.append(
                format_signal(
                    result
                )
            )

            body.append("")

    return "\n".join(body)


# ==========================================================
# CONSOLE REPORT
# ==========================================================

def print_summary(
        buckets):

    print(
        "\n"
        + "=" * 70
    )

    print(
        "SCAN SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        f"Strong Buys: "
        f"{len(buckets['strong_buys'])}"
    )

    print(
        f"Buys: "
        f"{len(buckets['buys'])}"
    )

    print(
        f"Watchlist: "
        f"{len(buckets['watchlist'])}"
    )

    print(
        f"Monitor: "
        f"{len(buckets['monitor'])}"
    )

    print(
        f"Sells: "
        f"{len(buckets['sells'])}"
    )

    print("")

# ==========================================================
# SCAN SYMBOL
# ==========================================================

def scan_symbol(
        symbol,
        spy_df):

    try:

        df = download_data(symbol)

        if len(df) < 250:

            return None

        # ----------------------------------
        # Indicators
        # ----------------------------------

        df["RSI"] = calculate_rsi(
            df["Close"]
        )

        df["ATR"] = calculate_atr(
            df
        )

        df["ADX"] = calculate_adx(
            df
        )

        (
            df["NWE"],
            df["NWE_UPPER"],
            df["NWE_LOWER"]
        ) = calculate_nwe(
            df["Close"]
        )

        # ----------------------------------
        # Smart Money Concepts
        # ----------------------------------

        swing_highs, swing_lows = detect_swings(
            df
        )

        sweep = detect_liquidity_sweep(
            df,
            swing_highs,
            swing_lows
        )

        bos = detect_bos(
            df,
            swing_highs,
            swing_lows
        )

        choch = detect_choch(
            df,
            sweep,
            bos
        )

        fvg = detect_fvg(
            df
        )

        zone = discount_premium_zone(
            df
        )

        # ----------------------------------
        # Trend Filters
        # ----------------------------------

        rs = relative_strength(
            df,
            spy_df
        )

        rs_score = relative_strength_score(
            df,
            spy_df
        )

        weekly = weekly_trend(
            symbol
        )

        trend = trend_alignment(
            df
        )

        # ----------------------------------
        # Scores
        # ----------------------------------

        buy_score = calculate_buy_score(
            df,
            zone,
            sweep,
            bos,
            choch,
            fvg,
            rs,
            weekly
        )

        sell_score = calculate_sell_score(
            df,
            zone,
            sweep,
            bos,
            choch,
            fvg,
            rs,
            weekly
        )

        strong_buy = strong_buy_requirements(
            df,
            zone,
            sweep
        )

        buy_signal = classify_buy_signal(
            buy_score,
            strong_buy
        )

        sell_signal = classify_sell_signal(
            sell_score
        )

        # ----------------------------------
        # Trade Plan
        # ----------------------------------

        trade_package = None

        if buy_signal in [
            "BUY",
            "STRONG BUY"
        ]:

            trade_package = build_trade_package(
                buy_signal,
                df
            )

        elif sell_signal in [
            "SELL",
            "STRONG SELL"
        ]:

            trade_package = build_trade_package(
                sell_signal,
                df
            )

        # ----------------------------------
        # Missing Reasons
        # ----------------------------------

        missing_buy = missing_buy_reasons(
            df,
            zone,
            sweep,
            bos,
            choch,
            fvg,
            rs,
            weekly
        )

        missing_sell = missing_sell_reasons(
            df,
            zone,
            sweep,
            bos,
            choch,
            fvg,
            rs,
            weekly
        )

        latest = df.iloc[-1]

        return {

            "symbol": symbol,

            "close":
                round(
                    latest["Close"],
                    2
                ),

            "buy_score":
                buy_score,

            "sell_score":
                sell_score,

            "buy_signal":
                buy_signal,

            "sell_signal":
                sell_signal,

            "entry_quality":
                entry_quality(
                    buy_score,
                    sell_score
                ),

            "weekly":
                weekly,

            "rs":
                rs,

            "rs_score":
                rs_score,

            "trend_bull":
                trend["bullish"],

            "trend_bear":
                trend["bearish"],

            "discount":
                zone["discount"],

            "premium":
                zone["premium"],

            "bull_sweep":
                sweep["bullish"],

            "bear_sweep":
                sweep["bearish"],

            "bull_bos":
                bos["bullish"],

            "bear_bos":
                bos["bearish"],

            "bull_choch":
                choch["bullish"],

            "bear_choch":
                choch["bearish"],

            "fvg":
                (
                    fvg["type"]
                    if fvg
                    else None
                ),

            "missing_reasons":
                ", ".join(
                    missing_buy
                ),

            "missing_sell_reasons":
                ", ".join(
                    missing_sell
                ),

            "entry":
                trade_package["entry"]
                if trade_package
                else None,

            "stop_loss":
                trade_package["stop_loss"]
                if trade_package
                else None,

            "target_1":
                trade_package["target_1"]
                if trade_package
                else None,

            "target_2":
                trade_package["target_2"]
                if trade_package
                else None,

            "risk_reward":
                trade_package["risk_reward"]
                if trade_package
                else None,

            "shares":
                trade_package["shares"]
                if trade_package
                else None,

            "position_value":
                trade_package["position_value"]
                if trade_package
                else None,

            "total_risk":
                trade_package["total_risk"]
                if trade_package
                else None
        }

    except Exception as e:

        print(
            f"{symbol}: {e}"
        )

        traceback.print_exc()

        return None


# ==========================================================
# MAIN
# ==========================================================

def main():

    print(
        f"\n{SCANNER_NAME}"
    )

    print(
        f"{SCANNER_EDITION}\n"
    )

    symbols = load_symbols()

    print(
        f"Loaded "
        f"{len(symbols)} "
        f"symbols\n"
    )

    if len(symbols) == 0:

        print(
            "No symbols found"
        )

        return

    spy_df = download_data(
        MARKET_SYMBOL
    )

    buckets = create_signal_buckets()

    results = []

    total = len(symbols)

    for idx, symbol in enumerate(
            symbols,
            start=1):

        show_progress(
            idx,
            total,
            symbol
        )

        result = scan_symbol(
            symbol,
            spy_df
        )

        if result:

            results.append(
                result
            )

            add_to_bucket(
                buckets,
                result
            )

    buckets = sort_buckets(
        buckets
    )

    print_summary(
        buckets
    )

    report = build_email_report(
        buckets
    )

    csv_file = save_results_csv(
        results
    )

    print(
        report
    )

    if ENABLE_EMAIL:

        send_email(

            subject=
            f"{SCANNER_NAME} Report",

            body=report,

            attachment=csv_file
        )

    print(
        "\nScan Complete\n"
    )


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
