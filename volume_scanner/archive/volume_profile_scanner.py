import traceback
import pandas as pd
import numpy as np
import yfinance as yf

import os
import smtplib

from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart


# ==========================================================
# VOLUME PROFILE SETTINGS
# ==========================================================

VP_LOOKBACK = 90         # 6 months
VP_BINS = 100             # price buckets
VALUE_AREA_PERCENT = 0.70

HVN_THRESHOLD = 1.50
LVN_THRESHOLD = 0.50

# ==========================================================
# MARKET STRUCTURE SETTINGS
# ==========================================================

SWING_LOOKBACK = 5

COMPRESSION_LOOKBACK = 5

POC_DISTANCE_THRESHOLD = 0.03

MIN_HIGHER_LOWS = 3

# ==========================================================
# MOMENTUM SETTINGS
# ==========================================================

RSI_PERIOD = 14

FAST_EMA = 12
SLOW_EMA = 26
MACD_SIGNAL = 9

EMA20 = 20
EMA50 = 50
EMA200 = 200

RVOL_PERIOD = 20

RS_LOOKBACK = 20

# ==========================================================
# SYMBOL FILES
# ==========================================================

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

EMAIL_MIN_SCORE = 70

# ==========================================================
# BUILD VOLUME PROFILE
# PROFESSIONAL VERSION
# ==========================================================

def build_volume_profile(
        df,
        bins=VP_BINS):

    df = df.tail(VP_LOOKBACK).copy()

    if len(df) < 50:
        return None

    price_low = df["Low"].min()
    price_high = df["High"].max()

    price_range = (
        price_high -
        price_low
    )

    if price_range <= 0:
        return None

    bin_size = (
        price_range /
        bins
    )

    volume_profile = np.zeros(bins)

    # --------------------------------------
    # Distribute candle volume across bins
    # --------------------------------------

    for _, row in df.iterrows():

        candle_low = row["Low"]
        candle_high = row["High"]
        candle_volume = row["Volume"]

        candle_range = (
            candle_high -
            candle_low
        )

        if candle_range <= 0:
            continue

        start_bin = int(
            (candle_low - price_low)
            / bin_size
        )

        end_bin = int(
            (candle_high - price_low)
            / bin_size
        )

        start_bin = max(
            0,
            start_bin
        )

        end_bin = min(
            bins - 1,
            end_bin
        )

        bins_covered = (
            end_bin -
            start_bin +
            1
        )

        volume_per_bin = (
            candle_volume /
            bins_covered
        )

        volume_profile[
            start_bin:end_bin+1
        ] += volume_per_bin

    return {

        "price_low":
            price_low,

        "price_high":
            price_high,

        "bin_size":
            bin_size,

        "volume":
            volume_profile
    }

# ==========================================================
# POINT OF CONTROL
# ==========================================================

def calculate_poc(profile):

    volume = profile["volume"]

    poc_index = np.argmax(
        volume
    )

    poc_price = (

        profile["price_low"]

        +

        (
            poc_index *
            profile["bin_size"]
        )

    )

    return round(
        poc_price,
        2
    )

# ==========================================================
# VALUE AREA
# ==========================================================
def calculate_value_area(
        profile):

    volume = profile["volume"]

    total_volume = np.sum(
        volume
    )

    target_volume = (
        total_volume *
        VALUE_AREA_PERCENT
    )

    poc_index = np.argmax(
        volume
    )

    cumulative = volume[
        poc_index
    ]

    low_idx = poc_index
    high_idx = poc_index

    counter = 0

    while cumulative < target_volume:

        counter += 1

        # Safety break
        if counter > len(volume) * 2:

            print(
                "Safety break in calculate_value_area()"
            )

            break

        left_vol = (

            volume[low_idx - 1]

            if low_idx > 0

            else -1

        )

        right_vol = (

            volume[high_idx + 1]

            if high_idx < len(volume) - 1

            else -1

        )

        if left_vol == -1 and right_vol == -1:

            break

        if right_vol > left_vol:

            high_idx += 1

            if right_vol > 0:

                cumulative += right_vol

        else:

            low_idx -= 1

            if left_vol > 0:

                cumulative += left_vol

    vah = (

        profile["price_low"]

        +

        (
            high_idx *
            profile["bin_size"]
        )

    )

    val = (

        profile["price_low"]

        +

        (
            low_idx *
            profile["bin_size"]
        )

    )

    return (

        round(vah, 2),

        round(val, 2)

    )
# ==========================================================
# HIGH VOLUME NODES
# ==========================================================

def detect_hvn(profile):

    volume = profile["volume"]

    avg_vol = np.mean(
        volume
    )

    hvns = []

    for idx, vol in enumerate(volume):

        if vol >= (
            avg_vol *
            HVN_THRESHOLD
        ):

            price = (

                profile["price_low"]

                +

                (
                    idx *
                    profile["bin_size"]
                )

            )

            hvns.append(
                round(price, 2)
            )

    return hvns


# ==========================================================
# HVN ZONE CLUSTERING
# ==========================================================

def cluster_hvn_zones(
        hvn_prices,
        threshold_pct=0.01):

    if not hvn_prices:
        return []

    hvn_prices = sorted(hvn_prices)

    zones = []

    zone_start = hvn_prices[0]
    zone_end = hvn_prices[0]

    for price in hvn_prices[1:]:

        gap_pct = (
            price -
            zone_end
        ) / zone_end

        if gap_pct <= threshold_pct:

            zone_end = price

        else:

            zones.append(
                (
                    round(zone_start, 2),
                    round(zone_end, 2)
                )
            )

            zone_start = price
            zone_end = price

    zones.append(
        (
            round(zone_start, 2),
            round(zone_end, 2)
        )
    )

    return zones

# ==========================================================
# LOW VOLUME NODES
# ==========================================================

def detect_lvn(profile):

    volume = profile["volume"]

    avg_vol = np.mean(
        volume
    )

    lvns = []

    for idx, vol in enumerate(volume):

        if vol <= (
            avg_vol *
            LVN_THRESHOLD
        ):

            price = (

                profile["price_low"]

                +

                (
                    idx *
                    profile["bin_size"]
                )

            )

            lvns.append(
                round(price, 2)
            )

    return lvns

# ==========================================================
# LVN GAP DETECTION
# ==========================================================

def detect_lvn_gaps(
        lvn_prices):

    if len(lvn_prices) < 2:
        return []

    lvn_prices = sorted(lvn_prices)

    gaps = []

    start = lvn_prices[0]
    previous = lvn_prices[0]

    for price in lvn_prices[1:]:

        if price - previous > 2:

            gaps.append(
                (
                    round(start, 2),
                    round(previous, 2)
                )
            )

            start = price

        previous = price

    gaps.append(
        (
            round(start, 2),
            round(previous, 2)
        )
    )

    return gaps

# ==========================================================
# COMPLETE VOLUME PROFILE
# ==========================================================

def volume_profile_analysis(df):

    profile = build_volume_profile(df)

    if profile is None:
        return None

    poc = calculate_poc(profile)

    vah, val = (
        calculate_value_area(
            profile
        )
    )

    hvns = detect_hvn(profile)

    lvns = detect_lvn(profile)

    hvn_zones = cluster_hvn_zones(
    hvns
    )

    lvn_gaps = detect_lvn_gaps(
    lvns
    )

    return {

      "POC": poc,

      "VAH": vah,

      "VAL": val,

      "HVN": hvns,

      "LVN": lvns,

      "HVN_ZONES": hvn_zones,

      "LVN_GAPS": lvn_gaps,

      "profile": profile
}

# ==========================================================
# FIND ANCHOR SWING LOW
# ==========================================================

def find_anchor_swing_low(
        df,
        lookback=120):

    data = df.tail(lookback)

    return data["Low"].idxmin()

# ==========================================================
# ANCHORED PROFILE
# ==========================================================

def anchored_volume_profile(
        df,
        anchor_idx):

    anchor_df = (
        df.loc[anchor_idx:]
        .copy()
    )

    return volume_profile_analysis(
        anchor_df
    )

# ==========================================================
# WEEKLY VOLUME PROFILE
# ==========================================================

def weekly_volume_profile(df):


    if df is None:
        return None

    if len(df) < 50:
        return None

    if not isinstance(
            df.index,
            pd.DatetimeIndex):
        return None
    weekly = (
        df
        .resample("W")
        .agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        })
        .dropna()
    )

    return volume_profile_analysis(
        weekly
    )

# ==========================================================
# MULTI TIMEFRAME PROFILE
# ==========================================================

def multi_timeframe_profiles(df):

    daily_profile = volume_profile_analysis(
        df
    )

    weekly_profile = weekly_volume_profile(
        df
    )

    anchor_idx = find_anchor_swing_low(
        df
    )

    anchored_profile = anchored_volume_profile(
        df,
        anchor_idx
    )

    return {

        "daily": daily_profile,

        "weekly": weekly_profile,

        "anchored": anchored_profile

    }
# ==========================================================
# POC MIGRATION
# ==========================================================

def poc_migration_score(
        poc_history):

    if len(poc_history) < 5:
        return 0

    rising = all(

        poc_history[i]

        >

        poc_history[i - 1]

        for i in range(
            1,
            len(poc_history)
        )
    )

    return 100 if rising else 0


# ==========================================================
# ACCEPTANCE REJECTION
# ==========================================================

def acceptance_rejection_signal(
        df,
        poc):

    closes = (
        df["Close"]
        .tail(3)
    )

    if (closes > poc).all():
        return "ACCEPTANCE"

    if (closes < poc).all():
        return "REJECTION"

    return "NEUTRAL"



#part2
# ==========================================================
# SWING HIGHS / LOWS
# ==========================================================

def detect_market_swings(
        df,
        lookback=SWING_LOOKBACK):

    swing_highs = []
    swing_lows = []

    for i in range(
            lookback,
            len(df)-lookback):

        high = df["High"].iloc[i]

        if high == max(
                df["High"]
                .iloc[
                    i-lookback:i+lookback+1
                ]):

            swing_highs.append(
                (
                    i,
                    high
                )
            )

        low = df["Low"].iloc[i]

        if low == min(
                df["Low"]
                .iloc[
                    i-lookback:i+lookback+1
                ]):

            swing_lows.append(
                (
                    i,
                    low
                )
            )

    return (
        swing_highs,
        swing_lows
    )

# ==========================================================
# HIGHER LOWS
# ==========================================================

def higher_lows(
        swing_lows,
        count=MIN_HIGHER_LOWS):

    if len(swing_lows) < count:

        return False

    lows = [
        x[1]
        for x in swing_lows[-count:]
    ]

    return all(

        lows[i]
        >
        lows[i-1]

        for i in range(
            1,
            len(lows)
        )

    )

# ==========================================================
# HIGHER HIGHS
# ==========================================================

def higher_highs(
        swing_highs,
        count=MIN_HIGHER_LOWS):

    if len(swing_highs) < count:

        return False

    highs = [
        x[1]
        for x in swing_highs[-count:]
    ]

    return all(

        highs[i]
        >
        highs[i-1]

        for i in range(
            1,
            len(highs)
        )

    )
# ==========================================================
# LOWER HIGHS
# ==========================================================

def lower_highs(
        swing_highs,
        count=MIN_HIGHER_LOWS):

    if len(swing_highs) < count:

        return False

    highs = [
        x[1]
        for x in swing_highs[-count:]
    ]

    return all(

        highs[i]
        <
        highs[i-1]

        for i in range(
            1,
            len(highs)
        )

    )
# ==========================================================
# LOWER LOWS
# ==========================================================

def lower_lows(
        swing_lows,
        count=MIN_HIGHER_LOWS):

    if len(swing_lows) < count:

        return False

    lows = [
        x[1]
        for x in swing_lows[-count:]
    ]

    return all(

        lows[i]
        <
        lows[i-1]

        for i in range(
            1,
            len(lows)
        )

    )
# ==========================================================
# ASCENDING TRIANGLE
# ==========================================================

def ascending_triangle(
        swing_highs,
        swing_lows):

    if (
        len(swing_highs) < 3
        or
        len(swing_lows) < 3
    ):
        return False

    highs = [
        x[1]
        for x in swing_highs[-3:]
    ]

    lows = [
        x[1]
        for x in swing_lows[-3:]
    ]

    resistance_flat = (

        max(highs)
        -
        min(highs)

    ) / max(highs) < 0.03

    rising_lows = all(

        lows[i]
        >
        lows[i-1]

        for i in range(
            1,
            len(lows)
        )

    )

    return (
        resistance_flat
        and
        rising_lows
    )
# ==========================================================
# COMPRESSION
# ==========================================================

def compression_detected(
        swing_highs,
        swing_lows):

    if (
        len(swing_highs) < 3
        or
        len(swing_lows) < 3
    ):
        return False

    highs = [
        x[1]
        for x in swing_highs[-3:]
    ]

    lows = [
        x[1]
        for x in swing_lows[-3:]
    ]

    high_range = (

        max(highs)
        -
        min(highs)

    )

    low_range = (

        lows[-1]
        -
        lows[0]

    )

    return (

        high_range
        <
        (
            np.mean(highs)
            * 0.03
        )

        and

        low_range > 0

    )
# ==========================================================
# DISTANCE TO POC
# ==========================================================

def distance_to_poc(
        price,
        poc):

    return abs(

        price - poc

    ) / poc

# ==========================================================
# POC BREAKOUT SCORE
# ==========================================================
def poc_breakout_score(

        df,

        volume_profile,

        swing_highs,

        swing_lows):

    price = (
        df["Close"].iloc[-1]
    )

    poc = (
        volume_profile["POC"]
    )

    score = 0

    distance_pct = abs(

        (
            price - poc
        )

        / poc

    ) * 100

    # --------------------------------
    # Near POC
    # --------------------------------

    if distance_pct <= 1:

        score += 40

    elif distance_pct <= 3:

        score += 30

    elif distance_pct <= 5:

        score += 20

    elif distance_pct <= 10:

        score += 10

    # --------------------------------
    # Structure
    # --------------------------------

    if higher_lows(
            swing_lows):

        score += 20

    if ascending_triangle(
            swing_highs,
            swing_lows):

        score += 20

    if compression_detected(
            swing_highs,
            swing_lows):

        score += 20

    # --------------------------------
    # Fresh breakout
    # --------------------------------

    breakout_pct = (

        (
            price - poc
        )

        / poc

    ) * 100

    if (
        breakout_pct > 0
        and
        breakout_pct <= 5
    ):

        score += 20

    elif (
        breakout_pct > 5
        and
        breakout_pct <= 10
    ):

        score += 10

    return min(
        score,
        100
    )

#
# ==========================================================
# BREAKOUT VOLUME SCORE
# ==========================================================



# ==========================================================
# BREAKOUT RESISTANCE SCORE
# ==========================================================

def breakout_resistance_score(

        price,

        swing_highs):

    if len(swing_highs) < 3:

        return 0

    recent_highs = [

        h[1]

        for h in swing_highs[-5:]

    ]

    resistance = max(
        recent_highs
    )

    distance = (

        resistance - price

    ) / resistance * 100

    distance = max(
        distance,
        0
    )

    score = max(

        100 - (distance * 10),

        0

    )

    return round(
        score,
        2
    )
# ==========================================================
# POC ACCEPTANCE
# ==========================================================
def poc_acceptance_score(

        df,

        volume_profile):

    price = (
        df["Close"].iloc[-1]
    )

    poc = (
        volume_profile["POC"]
    )

    score = 0
    
    
    distance_pct = abs(
        (
            price - poc
        ) / poc
    ) * 100

    if distance_pct <= 2:
        score += 40
    
    elif distance_pct <= 5:
        score += 30
    
    elif distance_pct <= 10:
        score += 20
    
    elif distance_pct <= 20:
        score += 10
    
    else:
        score += 0
    ##

    
    # --------------------------------
    # Acceptance
    # --------------------------------

    closes_above = (

        df["Close"]

        .tail(5)

        > poc

    ).sum()

    score += closes_above * 6

    # --------------------------------
    # Relative Volume
    # --------------------------------

    avg_volume = (

        df["Volume"]

        .tail(20)

        .mean()

    )

    if avg_volume > 0:

        rvol = (

            df["Volume"].iloc[-1]

            /

            avg_volume

        )

        score += min(

            rvol * 10,

            30

        )

    return round(
        min(score, 100),
        2
    )
# ==========================================================
# MARKET STRUCTURE SUMMARY
# ==========================================================

def structure_summary(
        swing_highs,
        swing_lows):

    return {

        "higher_highs":
            higher_highs(
                swing_highs
            ),

        "higher_lows":
            higher_lows(
                swing_lows
            ),

        "lower_highs":
            lower_highs(
                swing_highs
            ),

        "lower_lows":
            lower_lows(
                swing_lows
            ),

        "ascending_triangle":
            ascending_triangle(
                swing_highs,
                swing_lows
            ),

        "compression":
            compression_detected(
                swing_highs,
                swing_lows
            )
    }
# part 3

# ==========================================================
# RELATIVE VOLUME
# ==========================================================

def calculate_rvol(
        df,
        lookback=RVOL_PERIOD):

    if len(df) < lookback:
        return 0

    avg_volume = (
        df["Volume"]
        .tail(lookback)
        .mean()
    )

    if avg_volume <= 0:
        return 0

    return round(

        df["Volume"].iloc[-1]

        /

        avg_volume,

        2

    )

# ==========================================================
# RSI
# ==========================================================

def calculate_rsi(
        close,
        period=RSI_PERIOD):

    delta = close.diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()

    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    return (

        100

        -

        (
            100
            /
            (1 + rs)
        )

    )

# ==========================================================
# MACD
# ==========================================================

def calculate_macd(close):

    ema_fast = close.ewm(
        span=FAST_EMA,
        adjust=False
    ).mean()

    ema_slow = close.ewm(
        span=SLOW_EMA,
        adjust=False
    ).mean()

    macd = ema_fast - ema_slow

    signal = macd.ewm(
        span=MACD_SIGNAL,
        adjust=False
    ).mean()

    histogram = (
        macd -
        signal
    )

    return (

        macd,
        signal,
        histogram

    )

# ==========================================================
# EMA STACK
# ==========================================================

def ema_trend_stack(df):

    ema20 = (
        df["Close"]
        .ewm(span=EMA20)
        .mean()
    )

    ema50 = (
        df["Close"]
        .ewm(span=EMA50)
        .mean()
    )

    ema200 = (
        df["Close"]
        .ewm(span=EMA200)
        .mean()
    )

    bullish = (

        ema20.iloc[-1]

        >

        ema50.iloc[-1]

        >

        ema200.iloc[-1]

    )

    bearish = (

        ema20.iloc[-1]

        <

        ema50.iloc[-1]

        <

        ema200.iloc[-1]

    )

    return {

        "ema20":
            ema20.iloc[-1],

        "ema50":
            ema50.iloc[-1],

        "ema200":
            ema200.iloc[-1],

        "bullish":
            bullish,

        "bearish":
            bearish
    }

# ==========================================================
# RELATIVE STRENGTH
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

            )

            - 1

        ) * 100

        spy_return = (

            (
                spy_df["Close"]
                .iloc[-1]

                /

                spy_df["Close"]
                .iloc[-RS_LOOKBACK]

            )

            - 1

        ) * 100

        return round(

            stock_return
            -
            spy_return,

            2

        )

    except:

        return 0

# ==========================================================
# MOMENTUM SCORE
# ==========================================================

def momentum_score(
        df):

    score = 0

    rsi = df["RSI"].iloc[-1]

    if rsi > 50:
        score += 25

    if rsi > 60:
        score += 10

    if df["MACD"].iloc[-1] > df["MACD_SIGNAL"].iloc[-1]:
        score += 30

    if df["MACD_HIST"].iloc[-1] > 0:
        score += 15

    trend = ema_trend_stack(df)

    if trend["bullish"]:
        score += 20

    return min(score, 100)

# ==========================================================
# RVOL SCORE
# ==========================================================

def rvol_score(
        rvol):

    score = 0

    if rvol >= 1.2:
        score += 25

    if rvol >= 1.5:
        score += 25

    if rvol >= 2.0:
        score += 25

    if rvol >= 3.0:
        score += 25

    return min(score, 100)

# ==========================================================
# RS SCORE
# ==========================================================

def rs_score(
        rs_value):

    if rs_value <= 0:
        return 0

    if rs_value >= 20:
        return 100

    return min(
        int(
            rs_value * 5
        ),
        100
    )

# ==========================================================
# MASTER SCORE
# ==========================================================

def final_score(

        vp_score,

        structure_score,

        momentum_score,

        rvol_score,

        rs_score):

    return round(

        vp_score * 0.35

        +

        structure_score * 0.25

        +

        momentum_score * 0.15

        +

        rvol_score * 0.15

        +

        rs_score * 0.10,

        2

    )

# ==========================================================
# WEEKLY CONTEXT SCORE
# ==========================================================

def weekly_context_score(

        current_price,

        weekly_profile):

    if weekly_profile is None:

        return 0

    weekly_poc = weekly_profile["POC"]

    weekly_vah = weekly_profile["VAH"]

    distance_pct = (

        (
            current_price
            -
            weekly_poc
        )

        / weekly_poc

    ) * 100

    score = min(

        max(
            distance_pct * 5,
            0
        ),

        100

    )

    if current_price > weekly_vah:

        score += 20

    return min(
        score,
        100
    )
# ==========================================================
# ANCHORED PROFILE SCORE
# ==========================================================
def anchored_profile_score(

        current_price,

        anchored_profile):

    if anchored_profile is None:

        return 0

    anchored_poc = (
        anchored_profile["POC"]
    )

    distance_pct = (

        (
            current_price
            -
            anchored_poc
        )

        / anchored_poc

    ) * 100

    return min(

        max(
            distance_pct * 4,
            0
        ),

        100

    )

# ==========================================================
# MTF FINAL SCORE
# ==========================================================

def final_score_v2(

        daily_vp,

        weekly_vp,

        anchored_vp,

        structure_score,

        momentum_score,

        rvol_score,

        rs_score):

    return round(

        daily_vp * 0.20 +

        weekly_vp * 0.20 +

        anchored_vp * 0.20 +

        structure_score * 0.20 +

        momentum_score * 0.10 +

        rvol_score * 0.05 +

        rs_score * 0.05,

        2

    )

# ==========================================================
# CLASSIFICATION
# ==========================================================

def classify_signal(score):

    if score >= 85:
        return "A+"

    elif score >= 75:
        return "A"

    elif score >= 65:
        return "B"

    elif score >= 55:
        return "C"

    elif score >= 45:
        return "D"

    return "IGNORE"


# ==========================================================
# DISTANCE FROM EMA
# ==========================================================

def distance_from_ema(

        df,

        period):

    ema = (

        df["Close"]

        .ewm(span=period)

        .mean()

        .iloc[-1]

    )

    current_price = (

        df["Close"].iloc[-1]

    )

    return round(

        (

            (current_price - ema)

            / ema

        ) * 100,

        2

    )
    


#part4
# ==========================================================
# ATR
# ==========================================================

def calculate_atr(
        df,
        period=14):

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low

    tr2 = abs(
        high -
        close.shift(1)
    )

    tr3 = abs(
        low -
        close.shift(1)
    )

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    atr = (
        tr
        .rolling(period)
        .mean()
    )


    atr_value = atr.iloc[-1]

    if pd.isna(atr_value):
      return 0

    return float(atr_value)

# ==========================================================
# SETUP TYPE
# ==========================================================

def determine_setup_type(

        price,
        poc,
        vah,
        val,

        breakout_score,
        acceptance_score,

        structure):

    if (
        breakout_score >= 75
        and
        breakout_score > acceptance_score
    ):

        return "POC_BREAKOUT"

    if (
        acceptance_score >= 75
        and
        acceptance_score >= breakout_score
    ):

        return "POC_ACCEPTANCE"

    if (
        price > val
        and
        structure["compression"]
    ):

        return "LVN_EXPANSION"

    if (
        structure["lower_highs"]
        and
        price < poc
    ):

        return "HVN_REJECTION"

    return "NONE"
# ==========================================================
# BUY SELL ENGINE
# ==========================================================

def generate_signal(
        final_score):

    if final_score >= 85:

        return "STRONG BUY"

    elif final_score >= 75:

        return "BUY"

    elif final_score >= 65:

        return "WATCH"

    elif final_score >= 50:

        return "NEUTRAL"

    elif final_score >= 35:

        return "SELL WATCH"

    return "SELL"

# ==========================================================
# ENTRY PRICE
# ==========================================================


def calculate_entry(
        current_price,
        poc):

    return round(
        current_price,
        2
    )

# ==========================================================
# STOP LOSS
# ==========================================================

def calculate_stop(

        entry,
        atr,
        setup_type):

    if setup_type == "POC_BREAKOUT":

        stop = (
            entry
            -
            atr * 1.5
        )

    elif setup_type == "POC_ACCEPTANCE":

        stop = (
            entry
            -
            atr * 1.25
        )

    else:

        stop = (
            entry
            -
            atr * 2
        )

    return round(
        stop,
        2
    )



# ==========================================================
# TARGETS USING HVN ZONES
# ==========================================================

def calculate_targets(

        current_price,

        hvn_zones,

        vah):

    target1 = vah
    target2 = vah

    zones_above = []

    for zone in hvn_zones:

        zone_low = zone[0]

        if zone_low > current_price:

            zones_above.append(zone)

    zones_above = sorted(
        zones_above,
        key=lambda x: x[0]
    )

    if len(zones_above) >= 1:

        # Bottom of first HVN zone
        target1 = zones_above[0][0]

        # Top of same HVN zone
        target2 = zones_above[0][1]

    if target1 <= current_price:

       target1 = vah

    if target2 <= target1:

       target2 = vah


    return (

        round(target1, 2),

        round(target2, 2)

    )

# ==========================================================
# RISK REWARD
# ==========================================================

def calculate_rr(

        entry,
        stop,
        target):

    risk = (

        entry -
        stop

    )

    reward = max(
     0,
     target - entry
    )

    if risk <= 0:

        return 0

    return round(

        reward /
        risk,

        2

    )

# ==========================================================
# POSITION SIZE
# ==========================================================

def position_size(

        account_size,

        risk_pct,

        entry,

        stop):

    risk_amount = (

        account_size *
        risk_pct

    )

    risk_per_share = (

        entry -
        stop

    )

    if risk_per_share <= 0:

        return 0

    shares = (

        risk_amount /
        risk_per_share

    )

    return int(
        shares
    )

# ==========================================================
# SMART TARGETS
# ==========================================================

def calculate_smart_targets(

        current_price,

        atr,

        volume_profile,

        weekly_profile=None,

        anchored_profile=None):

    targets = []

    # --------------------------------------------------
    # HVN Zones Above Current Price
    # --------------------------------------------------

    for zone in volume_profile["HVN_ZONES"]:

        zone_low = zone[0]

        if zone_low > current_price:

            targets.append(zone_low)

    # --------------------------------------------------
    # Weekly VAH
    # --------------------------------------------------

    if weekly_profile is not None:

        weekly_vah = weekly_profile["VAH"]

        if weekly_vah > current_price:

            targets.append(weekly_vah)

    # --------------------------------------------------
    # Anchored VAH
    # --------------------------------------------------

    if anchored_profile is not None:

        anchored_vah = anchored_profile["VAH"]

        if anchored_vah > current_price:

            targets.append(anchored_vah)

    # --------------------------------------------------
    # ATR Expansion Fallback
    # --------------------------------------------------

    if len(targets) == 0:

        target1 = current_price + (atr * 2)

        target2 = current_price + (atr * 4)

        return (

            round(target1, 2),

            round(target2, 2)

        )

    targets = sorted(list(set(targets)))

    target1 = targets[0]

    if len(targets) >= 2:

        target2 = targets[1]

    else:

        target2 = target1 + (atr * 2)

    return (

        round(target1, 2),

        round(target2, 2)

    )

# ==========================================================
# TRADE PLAN
# ==========================================================

def create_trade_plan(

        df,

        volume_profile,

        weekly_profile,

        anchored_profile,

        structure,

        breakout_score,

        acceptance_score,

        final_score,

        account_size=100000,

        risk_pct=0.01):

    current_price = (
        df["Close"].iloc[-1]
    )

    atr = calculate_atr(df)

    signal = generate_signal(
        final_score
    )

    setup_type = determine_setup_type(

        current_price,

        volume_profile["POC"],

        volume_profile["VAH"],

        volume_profile["VAL"],

        breakout_score,

        acceptance_score,

        structure
    )

    entry = round(
        current_price,
        2
    )

    stop = calculate_stop(

        entry,

        atr,

        setup_type
    )

    target1, target2 = (

        calculate_smart_targets(

            current_price,

            atr,

            volume_profile,

            weekly_profile,

            anchored_profile

        )

    )

    rr = calculate_rr(

        entry,

        stop,

        target1
    )

    shares = position_size(

        account_size,

        risk_pct,

        entry,

        stop
    )

    return {

        "signal":
            signal,

        "setup":
            setup_type,

        "entry":
            entry,

        "stop":
            stop,

        "target1":
            target1,

        "target2":
            target2,

        "rr":
            rr,

        "shares":
            shares,

        "atr":
            round(atr, 2)
    }
# ==========================================================
# SCAN SYMBOL
# ==========================================================

def scan_symbol(

        ticker,

        df,

        spy_df):


    df = df.copy()


    # Remove rows with missing OHLCV values
    df = df.dropna(
       subset=[
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]
    )

    # Require sufficient history
    if len(df) < VP_LOOKBACK:
        return None

    if len(spy_df) < RS_LOOKBACK:
        return None



    profiles = multi_timeframe_profiles(
    df
    )


    vp = profiles["daily"]

    weekly_profile = profiles["weekly"]

    anchored_profile = profiles["anchored"]

    if vp is None:
        return None

    swings_h, swings_l = (
        detect_market_swings(df)
    )


    structure = structure_summary(

        swings_h,
        swings_l
    )

    breakout_score = poc_breakout_score(

        df,

        vp,

        swings_h,

        swings_l
    )


    acceptance_score = (
        poc_acceptance_score(
            df,
            vp
        )
    )





    rvol = calculate_rvol(df)
    
    breakout_rvol = rvol

    resistance_score = (

        breakout_resistance_score(

            df["Close"].iloc[-1],

            swings_h

            )

    )
    
    df["RSI"] = calculate_rsi(
        df["Close"]
    )

    macd, signal, hist = (
        calculate_macd(
            df["Close"]
        )
    )

    df["MACD"] = macd
    df["MACD_SIGNAL"] = signal
    df["MACD_HIST"] = hist

    momentum = momentum_score(df)

    distance_50ema = distance_from_ema(
        df,
        50
    )
    
    if distance_50ema < 10:

        extension = "NORMAL"

    elif distance_50ema < 15:

        extension = "EXTENDED"

    else:

        extension = "VERY_EXTENDED"

    distance_200ema = distance_from_ema(
        df,
        200
    )

    rs = relative_strength_score(
        df,
        spy_df
    )



    weekly_score = weekly_context_score(

      df["Close"].iloc[-1],

      weekly_profile
    )



    anchored_score = anchored_profile_score(

      df["Close"].iloc[-1],

      anchored_profile
    )

# ==========================================================
# STRUCTURE SCORE
# ==========================================================

    structure_score = 0

    if structure["higher_lows"]:
        structure_score += 30

    if structure["higher_highs"]:
        structure_score += 30

    if structure["ascending_triangle"]:
        structure_score += 20

    if structure["compression"]:
        structure_score += 20

    structure_score = min(
        structure_score,
        100
    )

    vp_score = max(

    breakout_score,

    acceptance_score

    )

    

    final = final_score_v2(

      vp_score,

      weekly_score,

      anchored_score,

      structure_score,

      momentum,

      rvol_score(rvol),

      rs_score(rs)
    )

    trade_plan = create_trade_plan(

        df,

        vp,

        weekly_profile,

        anchored_profile,

        structure,

        breakout_score,

        acceptance_score,

        final
    )

    classification = classify_signal(
    final
    )
    
    print(
        f"{ticker} "
        f"Price={df['Close'].iloc[-1]:.2f} "
        f"POC={vp['POC']:.2f} "
        f"VAH={vp['VAH']:.2f} "
        f"VAL={vp['VAL']:.2f}"
        )
    distance_to_poc = (

        abs(
            df["Close"].iloc[-1]
            - vp["POC"]
        )
    
        / vp["POC"]

    ) * 100
    
    breakout_rank = (

        breakout_score * 0.40 +
    
        resistance_score * 0.20 +
    
        min(breakout_rvol * 20, 100) * 0.20 +
    
        max(100 - distance_to_poc, 0) * 0.20

    )

    breakout_rank = round(
        breakout_rank,
        2
    )
    
    if distance_to_poc > 50:

        final *= 0.85
    
    return {

        "ticker":
            ticker,

        "price":
            round(
                df["Close"].iloc[-1],
                2
            ),

        "score":
            final,
            
        "classification":
            classification,

        "trade":
            trade_plan,

        "profile":
            vp,

        "structure":
            structure,

        "weekly_profile":
            weekly_profile,

        "anchored_profile":
            anchored_profile,
            
        "distance_50ema":
            distance_50ema,
            
        "extension":
            extension,

        "distance_200ema":
            distance_200ema,
            
        "distance_to_poc":
            round(
            distance_to_poc,
            2
            ),
            
        "breakout_rvol":
            breakout_rvol,
            
        "resistance_score":
            resistance_score,
            
        "breakout_score":
            breakout_score,

        "acceptance_score":
            acceptance_score,
            
        "breakout_rank":
            breakout_rank
    }





# ==========================================================
# TOP CANDIDATES
# ==========================================================

def build_report(results):

    results = [

        r

        for r in results

        if r is not None

    ]

    results = sorted(

        results,

        key=lambda x: x["score"],

        reverse=True

    )

    for r in results[:20]:

        trade = r["trade"]

        classification = r["classification"]

        

        print(

f"""
==================================================

Ticker: {r['ticker']}

Price: {r['price']}

Score: {r['score']}

Classification: {classification}

BreakoutScore: {r['breakout_score']}

DistanceToPOC: {r['distance_to_poc']}%

BreakoutRVOL: {r['breakout_rvol']}

ResistanceScore: {r['resistance_score']}

AcceptanceScore: {r['acceptance_score']}

Signal: {trade['signal']}

Setup: {trade['setup']}

Entry: {trade['entry']}

Stop: {trade['stop']}

Target1: {trade['target1']}

Target2: {trade['target2']}

RR: {trade['rr']}

Shares: {trade['shares']}

Distance50EMA: {r['distance_50ema']}%

Distance200EMA: {r['distance_200ema']}%

Extension: {r['extension']}

==================================================
"""
        )
        
###update

# ==========================================================
# BREAKOUT REPORT
# ==========================================================

def build_breakout_report(results):

    breakouts = [

        r

        for r in results

        if (
            r["trade"]["setup"] == "POC_BREAKOUT"
        and
            r["classification"] in ["A", "B"]
    )

]

    breakouts = sorted(

        breakouts,

        key=lambda x: x["breakout_rank"],

        reverse=True

    )

    print(
        "\nTOP BREAKOUT SETUPS\n"
    )

    if len(breakouts) == 0:

        print(
            "No breakout setups found."
        )

        return

    for r in breakouts[:20]:

        print(

f"""
==================================================

Ticker: {r['ticker']}

Classification: {r['classification']}

Score: {r['score']}

BreakoutRank: {r['breakout_rank']}

BreakoutScore: {r['breakout_score']}

ResistanceScore: {r['resistance_score']}

BreakoutRVOL: {r['breakout_rvol']}

DistanceToPOC: {r['distance_to_poc']}%

Distance50EMA: {r['distance_50ema']}%

Extension: {r['extension']}

Setup: {r['trade']['setup']}

Signal: {r['trade']['signal']}

Entry: {r['trade']['entry']}

Stop: {r['trade']['stop']}

Target1: {r['trade']['target1']}

Target2: {r['trade']['target2']}

RR: {r['trade']['rr']}

Shares: {r['trade']['shares']}

==================================================
"""
)
# ==========================================================
# EXPORT RESULTS
# ==========================================================

def export_results(

        results,

        filename="scanner_results.csv"):

    rows = []

    for r in results:

        trade = r["trade"]

        rows.append({

            "Ticker":
                r["ticker"],

            "Price":
                r["price"],

            "Score":
                r["score"],

            "Classification":
                r["classification"],

            "Signal":
                trade["signal"],

            "Setup":
                trade["setup"],

            "Entry":
                trade["entry"],

            "Stop":
                trade["stop"],

            "Target1":
                trade["target1"],

            "Target2":
                trade["target2"],

            "RR":
                trade["rr"],

            "Shares":
                trade["shares"],
                
            "Distance50EMA":
                r["distance_50ema"],

            "Distance200EMA":
                r["distance_200ema"],
                
            "DistanceToPOC":
                r["distance_to_poc"],

            "BreakoutRVOL":
                r["breakout_rvol"],

            "ResistanceScore":
                r["resistance_score"],

            "BreakoutScore":
                r["breakout_score"],
                
            "BreakoutRank": 
                r["breakout_rank"],

            "AcceptanceScore":
                r["acceptance_score"]

        })

    if len(rows) == 0:

      print(
        "No results to export."
      )

      return

    export_df = pd.DataFrame(
        rows
    )

    export_df = export_df.sort_values(

        by="Score",

        ascending=False

    )

    export_df.to_csv(

        filename,

        index=False

    )

    print(

        f"Saved {filename}"

    )

# ==========================================================
# EMAIL REPORT
# ==========================================================

# ==========================================================
# EMAIL REPORT
# ==========================================================

def send_email_report(results):

    if not ENABLE_EMAIL:

        return

    # --------------------------------------------------
    # Sort Results
    # --------------------------------------------------

    scanner_results = sorted(

        results,

        key=lambda x: x["score"],

        reverse=True

    )

    breakout_results = sorted(

    [

        r

        for r in results

        if (

            r["trade"]["setup"] == "POC_BREAKOUT"

            and

            r["classification"] in ["A+", "A", "B", "C"]

            and

            r["breakout_rank"] >= 70

        )

    ],

    key=lambda x: x["breakout_rank"],

    reverse=True

)

    body = ""

    # --------------------------------------------------
    # TOP BREAKOUTS
    # --------------------------------------------------

    body += """
==============================
TOP BREAKOUT SETUPS
==============================

"""

    if len(breakout_results) == 0:

        body += "No breakout setups found.\n\n"

    else:

        for r in breakout_results[:10]:

            body += f"""
Ticker: {r['ticker']}

Classification: {r['classification']}

Score: {r['score']}

BreakoutRank: {r['breakout_rank']}

BreakoutScore: {r['breakout_score']}

ResistanceScore: {r['resistance_score']}

BreakoutRVOL: {r['breakout_rvol']}

DistanceToPOC: {r['distance_to_poc']}%

Distance50EMA: {r['distance_50ema']}%

Extension: {r['extension']}

Setup: {r['trade']['setup']}

Signal: {r['trade']['signal']}

Entry: {r['trade']['entry']}

Stop: {r['trade']['stop']}

Target1: {r['trade']['target1']}

Target2: {r['trade']['target2']}

RR: {r['trade']['rr']}

Shares: {r['trade']['shares']}

----------------------------------------
"""

    # --------------------------------------------------
    # TOP SCANNER RESULTS
    # --------------------------------------------------

    body += """

==============================
TOP SCANNER RESULTS
==============================

"""

    count = 0

    for r in scanner_results:

        if r["score"] < EMAIL_MIN_SCORE:

            continue

        trade = r["trade"]

        body += f"""
Ticker: {r['ticker']}
Classification: {r['classification']}
Score: {r['score']}
Signal: {trade['signal']}
Setup: {trade['setup']}
Entry: {trade['entry']}
Stop: {trade['stop']}
Target1: {trade['target1']}
Target2: {trade['target2']}
RR: {trade['rr']}
----------------------------------------
"""

        count += 1

    if count == 0:

        body += "\nNo A-rated setups today.\n"

    # --------------------------------------------------
    # SEND EMAIL
    # --------------------------------------------------

    try:

        msg = MIMEMultipart()

        msg["From"] = EMAIL_FROM

        msg["To"] = ", ".join(
            EMAIL_TO
        )

        msg["Subject"] = (
            "Daily Scanner Results"
        )

        msg.attach(

            MIMEText(
                body,
                "plain"
            )

        )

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
            "Email sent."
        )

    except Exception as e:

        print(
            f"Email failed: {e}"
        )


# ==========================================================
# LOAD SYMBOLS FROM CSV
# ==========================================================

def load_symbols_from_csv(

        csv_files):

    symbols = set()

    for file in csv_files:

        try:

            df = pd.read_csv(file)

            first_col = df.columns[0]

            for symbol in df[first_col]:

                if pd.notna(symbol):

                    symbols.add(

                        str(symbol)

                        .strip()

                        .upper()

                    )

        except Exception as e:

            print(

                f"Failed loading {file}: {e}"

            )

    return sorted(

        list(symbols)

    )


# ==========================================================
# SCAN WATCHLIST
# ==========================================================

def scan_watchlist(

        tickers,

        spy_df):

    results = []

    total = len(tickers)

    for i, ticker in enumerate(

            tickers,

            start=1):

        try:

            print(

                f"[{i}/{total}] Scanning {ticker}"

            )

            df = yf.download(

                ticker,

                period="2y",

                progress=False

            )

            print(f"Downloaded {ticker}")

            if isinstance(
                df.columns,
                pd.MultiIndex):

                df.columns = (
                df.columns
                .get_level_values(0)
                )

            if len(df) == 0:

                continue

            result = scan_symbol(

                ticker,

                df,

                spy_df

            )
            
            if result is None:
               continue
            

            results.append(result)


        except Exception:

            print(
                f"\nERROR SCANNING {ticker}"
                )

            traceback.print_exc()

    return results


# ==========================================================
# MAIN
# ==========================================================

def main():

    print(
        "Downloading SPY..."
    )



    spy_df = yf.download(
        "SPY",
        period="2y",
        progress=False
)

    if isinstance(
        spy_df.columns,
        pd.MultiIndex):

        spy_df.columns = (
          spy_df.columns
          .get_level_values(0)
    )

    symbols = load_symbols_from_csv(

        SYMBOLS_CSV_FILES

    )

    print(

        f"Loaded {len(symbols)} symbols"

    )

    results = scan_watchlist(

        symbols,

        spy_df

    )

    build_report(
        results
    )

    build_breakout_report(
        results
    )
    export_results(
        results
    )

    send_email_report(
        results
    )

if __name__ == "__main__":

    main()



