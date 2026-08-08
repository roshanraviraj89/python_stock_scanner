

import traceback
from typing import final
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
# V2 BREAKOUT SETTINGS
# ==========================================================

BREAKOUT_RESISTANCE_LOOKBACK = 6

BREAKOUT_WATCH_DISTANCE_PCT = 2.0

BREAKOUT_CONFIRMATION_BARS = 2

BREAKOUT_RETEST_TOLERANCE_PCT = 1.5

BREAKOUT_EXTENDED_PCT = 8.0

# ==========================================================
# V2 BREAKOUT TIMING SETTINGS
# ==========================================================

BREAKOUT_MAX_AGE_BARS = 10

BREAKOUT_RETEST_LOOKBACK_BARS = 3

BREAKOUT_RETEST_MAX_DISTANCE_PCT = 3.0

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
# V2 BREAKOUT TRADE PLAN SETTINGS
# ==========================================================

V2_STOP_BUFFER_PCT = 0.75

V2_TARGET1_R = 1.5

V2_TARGET2_R = 2.5

# ==========================================================
# INSTITUTIONAL TRADE SETTINGS
# ==========================================================

MIN_TARGET_RR = 1.0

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
# INSTITUTIONAL LEVEL WEIGHTS
# ==========================================================

LEVEL_WEIGHTS = {

    # Weekly
    "Weekly POC": 10,
    "Weekly VAH": 8,
    "Weekly VAL": 8,
    "Weekly HVN": 7,

    # Previous Weekly
    "Previous Weekly POC": 10,
    "Previous Weekly VAH": 9,
    "Previous Weekly VAL": 9,
    "Previous Weekly HVN": 8,

    # Daily
    "Daily POC": 7,
    "Daily VAH": 6,
    "Daily VAL": 6,
    "Daily HVN": 5,

    # Previous Daily
    "Previous Daily POC": 6,
    "Previous Daily VAH": 5,
    "Previous Daily VAL": 5,
    "Previous Daily HVN": 5,

    # Anchored
    "Anchored POC": 8,
    "Anchored VAH": 7,
    "Anchored VAL": 7,

    # Structure
    "Swing High": 6,
    "Swing Low": 6,

    # Bollinger
    "Upper BB": 5,
    "Lower BB": 5,

    # Fibonacci
    "Fib 161": 6,
    "Fib 261": 8
}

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

    # --------------------------------------------------
    # Current Daily
    # --------------------------------------------------

    daily_profile = volume_profile_analysis(df)

    # --------------------------------------------------
    # Previous Daily
    # --------------------------------------------------

    previous_daily = None

    if len(df) > VP_LOOKBACK + 5:

        previous_daily = volume_profile_analysis(
            df.iloc[:-1]
        )

    # --------------------------------------------------
    # Current Weekly
    # --------------------------------------------------

    weekly_profile = weekly_volume_profile(df)

    # --------------------------------------------------
    # Previous Weekly
    # --------------------------------------------------

    previous_weekly = None

    if len(df) > 15:

        weekly_df = (
            df
            .iloc[:-5]
            .copy()
        )

        previous_weekly = weekly_volume_profile(
            weekly_df
        )

    # --------------------------------------------------
    # Anchored
    # --------------------------------------------------

    anchor_idx = find_anchor_swing_low(df)

    anchored_profile = anchored_volume_profile(
        df,
        anchor_idx
    )

    return {

        "daily": {

            "current": daily_profile,
            "previous": previous_daily

        },

        "weekly": {

            "current": weekly_profile,
            "previous": previous_weekly

        },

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
# V2 - FIND BREAKOUT RESISTANCE
# ==========================================================

def find_breakout_resistance(
        df,
        swing_highs):

    if swing_highs is None:

        return None

    if len(swing_highs) < 2:

        return None

    current_bar = len(df) - 1

    valid_highs = []

    for swing in swing_highs:

        swing_index = swing[0]

        swing_price = swing[1]

        # Ignore invalid swing prices
        if swing_price <= 0:

            continue

        # Ignore swing highs too close to the current candle.
        # We want established resistance, not today's high.
        bars_ago = (
            current_bar
            -
            swing_index
        )

        if bars_ago <= SWING_LOOKBACK:

            continue

        valid_highs.append(
            (
                swing_index,
                float(swing_price)
            )
        )

    if len(valid_highs) == 0:

        return None

    recent_highs = (
        valid_highs[
            -BREAKOUT_RESISTANCE_LOOKBACK:
        ]
    )

    resistance_swing = max(

        recent_highs,

        key=lambda x: x[1]

    )

    resistance_index = (
        resistance_swing[0]
    )

    resistance_price = (
        resistance_swing[1]
    )

    resistance_age = (

        current_bar
        -
        resistance_index

    )

    return {

        "price":
            round(
                resistance_price,
                2
            ),

        "index":
            resistance_index,

        "age_bars":
            resistance_age
    }

# ==========================================================
# V2 - DETECT BREAKOUT STAGE
# ==========================================================
# ==========================================================
# V2 - DETECT BREAKOUT STAGE
# ==========================================================

def detect_breakout_stage(
        df,
        resistance_info):

    default_result = {

        "stage": "NONE",

        "resistance": None,

        "distance_pct": None,

        "closes_above": 0,

        "retest": False,

        "breakout_age": None
    }


    if resistance_info is None:

        return default_result


    resistance = float(
        resistance_info["price"]
    )


    if resistance <= 0:

        return default_result


    current_price = float(
        df["Close"].iloc[-1]
    )


    distance_pct = (

        (
            current_price
            -
            resistance
        )

        / resistance

    ) * 100


    # ======================================================
    # COUNT RECENT CLOSES ABOVE RESISTANCE
    # ======================================================

    recent_closes = (

        df["Close"]
        .tail(
            BREAKOUT_CONFIRMATION_BARS
        )

    )


    closes_above = int(

        (
            recent_closes
            >
            resistance
        ).sum()

    )


    # ======================================================
    # FIND THE FIRST RECENT BREAKOUT CLOSE
    # ======================================================

    breakout_age = None


    lookback_bars = min(
        20,
        len(df) - 1
    )


    start_position = (

        len(df)
        -
        lookback_bars

    )


    for i in range(
        start_position,
        len(df)
    ):

        previous_close = float(
            df["Close"].iloc[i - 1]
        )

        current_close = float(
            df["Close"].iloc[i]
        )


        if (
            previous_close
            <=
            resistance

            and

            current_close
            >
            resistance
        ):

            breakout_age = (

                len(df)
                -
                1
                -
                i

            )


    # ======================================================
    # DETECT A REAL RETEST
    # ======================================================

    retest = False


    if (
        breakout_age is not None

        and

        breakout_age >= 1

        and

        breakout_age <= BREAKOUT_MAX_AGE_BARS
    ):

        breakout_position = (

            len(df)
            -
            1
            -
            breakout_age

        )


        # Only inspect the most recent candles
        # after the original breakout

        post_breakout_data = (

            df.iloc[
                breakout_position + 1:
            ]
            .tail(
                BREAKOUT_RETEST_LOOKBACK_BARS
            )

        )


        if len(post_breakout_data) > 0:

            lower_retest_level = (

                resistance
                *
                (
                    1
                    -
                    BREAKOUT_RETEST_TOLERANCE_PCT
                    / 100
                )

            )


            upper_retest_level = (

                resistance
                *
                (
                    1
                    +
                    BREAKOUT_RETEST_TOLERANCE_PCT
                    / 100
                )

            )


            touched_zone = (

                (
                    post_breakout_data["Low"]
                    >=
                    lower_retest_level
                )

                &

                (
                    post_breakout_data["Low"]
                    <=
                    upper_retest_level
                )

            ).any()


            held_resistance = (

                current_price
                >
                resistance

            )


            still_near_resistance = (

                distance_pct
                <=
                BREAKOUT_RETEST_MAX_DISTANCE_PCT

            )


            retest = bool(

                touched_zone

                and

                held_resistance

                and

                still_near_resistance

            )
    # ======================================================
    # CLASSIFY BREAKOUT STAGE
    # ======================================================

    if (
        distance_pct
        >
        BREAKOUT_EXTENDED_PCT
    ):

        stage = "EXTENDED_BREAKOUT"


    elif retest:

        stage = "BREAKOUT_RETEST"


    elif (
        closes_above
        >=
        BREAKOUT_CONFIRMATION_BARS
    ):

        stage = "CONFIRMED_BREAKOUT"


    elif (

        breakout_age == 0

        and

        current_price > resistance

    ):

        stage = "INITIAL_BREAKOUT"


    elif (

        current_price <= resistance

        and

        distance_pct
        >=
        -BREAKOUT_WATCH_DISTANCE_PCT

    ):

        stage = "BREAKOUT_WATCH"


    else:

        stage = "NONE"


    return {

        "stage":
            stage,

        "resistance":
            round(
                resistance,
                2
            ),

        "distance_pct":
            round(
                distance_pct,
                2
            ),

        "closes_above":
            closes_above,

        "retest":
            retest,

        "breakout_age":
            breakout_age
    }
# ==========================================================
# V2 - BREAKOUT QUALITY SCORE
# ==========================================================

def calculate_breakout_quality_v2(

        breakout_info,

        rvol,

        structure):


    if breakout_info is None:

        return 0


    stage = (
        breakout_info["stage"]
    )


    score = 0


    # ----------------------------------------------
    # Breakout stage score
    # ----------------------------------------------

    stage_scores = {

        "NONE":
            0,

        "BREAKOUT_WATCH":
            30,

        "INITIAL_BREAKOUT":
            60,

        "CONFIRMED_BREAKOUT":
            80,

        "BREAKOUT_RETEST":
            100,

        "EXTENDED_BREAKOUT":
            50
    }


    score += (
        stage_scores.get(
            stage,
            0
        )
        *
        0.50
    )


    # ----------------------------------------------
    # Volume score
    # ----------------------------------------------

    if rvol >= 2.0:

        volume_score = 100

    elif rvol >= 1.5:

        volume_score = 80

    elif rvol >= 1.2:

        volume_score = 65

    elif rvol >= 1.0:

        volume_score = 50

    else:

        volume_score = 20


    score += (
        volume_score
        *
        0.20
    )


    # ----------------------------------------------
    # Structure score
    # ----------------------------------------------

    structure_quality = 0


    if structure["higher_lows"]:

        structure_quality += 35


    if structure["higher_highs"]:

        structure_quality += 25


    if structure["ascending_triangle"]:

        structure_quality += 25


    if structure["compression"]:

        structure_quality += 15


    structure_quality = min(

        structure_quality,

        100

    )


    score += (

        structure_quality
        *
        0.20

    )


    # ----------------------------------------------
    # Distance quality
    # ----------------------------------------------

    distance_pct = (
        breakout_info[
            "distance_pct"
        ]
    )


    if distance_pct is None:

        distance_score = 0

    elif (
        distance_pct >= -1
        and
        distance_pct <= 3
    ):

        distance_score = 100

    elif (
        distance_pct > 3
        and
        distance_pct <= 5
    ):

        distance_score = 75

    elif (
        distance_pct > 5
        and
        distance_pct <= 8
    ):

        distance_score = 40

    else:

        distance_score = 20


    score += (

        distance_score
        *
        0.10

    )


    return round(

        min(
            score,
            100
        ),

        2

    )

# ==========================================================
# V2 - BREAKOUT ENTRY QUALITY
# ==========================================================

def calculate_entry_quality_v2(
        breakout_info,
        rvol,
        distance_50ema,
        extension):

    if breakout_info is None:

        return 0


    stage = breakout_info["stage"]

    distance_resistance = (
        breakout_info["distance_pct"]
    )


    # ======================================================
    # 1. BREAKOUT STAGE / TIMING
    # Maximum 30 points
    # ======================================================

    stage_points = {

        "BREAKOUT_RETEST": 30,

        "INITIAL_BREAKOUT": 25,

        "CONFIRMED_BREAKOUT": 20,

        "BREAKOUT_WATCH": 10,

        "EXTENDED_BREAKOUT": 0,

        "NONE": 0

    }

    score = stage_points.get(
        stage,
        0
    )


    # ======================================================
    # 2. DISTANCE ABOVE RESISTANCE
    # Maximum 25 points
    # ======================================================

    if distance_resistance is None:

        resistance_points = 0

    elif (
        distance_resistance >= 0
        and
        distance_resistance <= 2
    ):

        resistance_points = 25

    elif distance_resistance <= 3:

        resistance_points = 20

    elif distance_resistance <= 5:

        resistance_points = 10

    else:

        resistance_points = 0


    score += resistance_points


    # ======================================================
    # 3. DISTANCE FROM 50 EMA
    # Maximum 25 points
    # ======================================================

    if distance_50ema <= 5:

        ema_points = 25

    elif distance_50ema <= 8:

        ema_points = 20

    elif distance_50ema <= 10:

        ema_points = 12

    elif distance_50ema <= 15:

        ema_points = 5

    else:

        ema_points = 0


    score += ema_points


    # ======================================================
    # 4. RELATIVE VOLUME
    # Maximum 20 points
    # ======================================================

    if rvol >= 2.0:

        volume_points = 20

    elif rvol >= 1.5:

        volume_points = 17

    elif rvol >= 1.2:

        volume_points = 14

    elif rvol >= 1.0:

        volume_points = 10

    elif rvol >= 0.8:

        volume_points = 5

    else:

        volume_points = 0


    score += volume_points


    # ======================================================
    # EXTENSION PENALTY
    # ======================================================

    if extension == "VERY_EXTENDED":

        score -= 20

    elif extension == "EXTENDED":

        score -= 10


    return round(

        max(
            min(score, 100),
            0
        ),

        2

    )



# ==========================================================
# V2 - FIND STRUCTURAL TARGETS
# ==========================================================

def find_structural_targets_v2(
        current_price,
        stop,
        swing_highs,
        min_obstacle_pct=0.5,
        min_target_rr=1.0):

    result = {

        "nearest_resistance": None,

        "nearest_resistance_rr": None,

        "primary_target": None,

        "primary_target_rr": None

    }


    if swing_highs is None:

        return result


    risk_per_share = (

        current_price
        -
        stop

    )


    if risk_per_share <= 0:

        return result


    minimum_price = (

        current_price

        *

        (
            1
            +
            min_obstacle_pct
            / 100
        )

    )


    levels_above = sorted(

        set(

            high[1]

            for high in swing_highs

            if high[1] > minimum_price

        )

    )


    if len(levels_above) == 0:

        return result


    # ======================================================
    # NEAREST RESISTANCE
    # ======================================================

    nearest_resistance = (

        levels_above[0]

    )


    nearest_resistance_rr = (

        (
            nearest_resistance
            -
            current_price
        )

        /

        risk_per_share

    )


    # ======================================================
    # PRIMARY TARGET
    #
    # First structural level offering at least 1R
    # ======================================================

    primary_target = None

    primary_target_rr = None


    for level in levels_above:

        level_rr = (

            (
                level
                -
                current_price
            )

            /

            risk_per_share

        )


        if level_rr >= min_target_rr:

            primary_target = level

            primary_target_rr = level_rr

            break


    return {

        "nearest_resistance":
            round(
                nearest_resistance,
                2
            ),

        "nearest_resistance_rr":
            round(
                nearest_resistance_rr,
                2
            ),

        "primary_target":

            (
                round(
                    primary_target,
                    2
                )

                if primary_target is not None

                else None
            ),

        "primary_target_rr":

            (
                round(
                    primary_target_rr,
                    2
                )

                if primary_target_rr is not None

                else None
            )

    }
# ==========================================================
# V2 - BREAKOUT TRADE PLAN
# ==========================================================

def create_breakout_trade_plan_v2(
        current_price,
        breakout_info,
        swing_highs):

    empty_plan = {

        "entry": None,

        "stop": None,

        "target1": None,

        "target2": None,

        "rr": None,

        "risk_per_share": None,

        "nearest_resistance": None,

        "nearest_resistance_rr": None,

        "primary_target": None,

        "primary_target_rr": None



    }

    if breakout_info is None:

        return empty_plan


    stage = breakout_info["stage"]

    resistance = breakout_info["resistance"]


    valid_stages = [

        "INITIAL_BREAKOUT",

        "CONFIRMED_BREAKOUT",

        "BREAKOUT_RETEST"

    ]


    if stage not in valid_stages:

        return empty_plan


    if resistance is None:

        return empty_plan


    # ======================================================
    # ENTRY
    # ======================================================

    entry = current_price


    # ======================================================
    # STOP
    # Place below the broken resistance level
    # ======================================================

    stop = (

        resistance

        *

        (
            1
            -
            V2_STOP_BUFFER_PCT
            / 100
        )

    )


    # ======================================================
    # RISK PER SHARE
    # ======================================================

    risk_per_share = (

        entry
        -
        stop

    )


    if risk_per_share <= 0:

        return empty_plan


    # ======================================================
    # TARGETS
    # ======================================================

    target1 = (

        entry

        +

        (
            risk_per_share
            *
            V2_TARGET1_R
        )

    )


    target2 = (

        entry

        +

        (
            risk_per_share
            *
            V2_TARGET2_R
        )

    )

        # ======================================================
    # STRUCTURAL TARGET
    # ======================================================

    # ======================================================
    # STRUCTURAL TARGET ANALYSIS
    # ======================================================

    structural_targets = (

        find_structural_targets_v2(

            entry,

            stop,

            swing_highs

        )

    )


    # ======================================================
    # STRUCTURAL RISK / REWARD
    # ======================================================


    # ======================================================
    # RISK / REWARD
    # ======================================================

    rr = (

        (
            target1
            -
            entry
        )

        /

        risk_per_share

    )


    return {

        "entry":
            round(entry, 2),

        "stop":
            round(stop, 2),

        "target1":
            round(target1, 2),

        "target2":
            round(target2, 2),

        "rr":
            round(rr, 2),

        "risk_per_share":
            round(risk_per_share, 2),

        "nearest_resistance":
            structural_targets[
                "nearest_resistance"
            ],

        "nearest_resistance_rr":
            structural_targets[
                "nearest_resistance_rr"
            ],

        "primary_target":
            structural_targets[
                "primary_target"
            ],

        "primary_target_rr":
            structural_targets[
                "primary_target_rr"
            ]

}
# ==========================================================
# V2 - ENTRY QUALITY CLASSIFICATION
# ==========================================================

def classify_entry_quality_v2(
        entry_quality):

    if entry_quality >= 85:

        return "EXCELLENT"

    elif entry_quality >= 70:

        return "GOOD"

    elif entry_quality >= 55:

        return "ACCEPTABLE"

    elif entry_quality >= 40:

        return "POOR"

    return "AVOID"


# ==========================================================
# V2 - BREAKOUT CLASSIFICATION
# ==========================================================

def classify_breakout_v2(
        breakout_quality):

    if breakout_quality >= 85:

        return "A+"

    elif breakout_quality >= 75:

        return "A"

    elif breakout_quality >= 65:

        return "B"

    elif breakout_quality >= 55:

        return "C"

    return "IGNORE"

# ==========================================================
# V2 - VALID BREAKOUT SETUP
# ==========================================================

def is_valid_breakout_v2(
        breakout_info,
        breakout_quality):

    valid_stages = [

        "INITIAL_BREAKOUT",

        "CONFIRMED_BREAKOUT",

        "BREAKOUT_RETEST"

    ]


    if (
        breakout_info["stage"]
        not in
        valid_stages
    ):

        return False


    if breakout_quality < 65:

        return False


    return True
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

        rs = stock_return - spy_return

        if pd.isna(rs):
            return 0

        return round(rs, 2)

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

def rs_score(rs_value):

    # Handle None / NaN
    if pd.isna(rs_value):
        return 0

    if rs_value <= 0:
        return 0

    if rs_value >= 20:
        return 100

    return min(
        int(rs_value * 5),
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
# BOLLINGER BANDS
# ==========================================================

def calculate_bollinger_bands(
        df,
        period=20,
        std_dev=2):

    sma = df["Close"].rolling(period).mean()

    deviation = (
        df["Close"]
        .rolling(period)
        .std()
    )

    upper = sma + (deviation * std_dev)
    lower = sma - (deviation * std_dev)

    return {

        "middle": round(float(sma.iloc[-1]), 2),

        "upper": round(float(upper.iloc[-1]), 2),

        "lower": round(float(lower.iloc[-1]), 2)

    }

# ==========================================================
# FIBONACCI EXTENSIONS
# ==========================================================

def calculate_fibonacci_extensions(
        swing_highs,
        swing_lows):

    if len(swing_highs) == 0 or len(swing_lows) == 0:

        return None

    swing_low = swing_lows[-1][1]
    swing_high = swing_highs[-1][1]

    if swing_high <= swing_low:

        return None

    move = swing_high - swing_low

    return {

        "127": round(swing_high + move * 0.272, 2),

        "161": round(swing_high + move * 0.618, 2),

        "200": round(swing_high + move * 1.000, 2),

        "261": round(swing_high + move * 1.618, 2)

    }
# ==========================================================
# INSTITUTIONAL CONFLUENCE ENGINE
# ==========================================================

CONFLUENCE_WEIGHTS = {

    # Volume Profile
    "Weekly POC": 35,
    "Daily POC": 30,
    "Anchored POC": 30,

    "Weekly VAH": 28,
    "Weekly VAL": 28,

    "Daily VAH": 24,
    "Daily VAL": 24,

    "Anchored VAH": 24,
    "Anchored VAL": 24,

    "Weekly HVN": 26,
    "Daily HVN": 22,
    "Anchored HVN": 22,

    # Structure
    "Swing High": 25,
    "Swing Low": 25,

    # Fibonacci
    "Fib 127": 18,
    "Fib 161": 20,
    "Fib 200": 22,
    "Fib 261": 24,

    # Bollinger
    "Upper Bollinger": 14,
    "Lower Bollinger": 14,

    # Other
    "52 Week High": 25,
    "52 Week Low": 25,

    # Previous Profiles

    "Previous Daily POC": 27,
    "Previous Daily VAH": 21,
    "Previous Daily VAL": 21,
    "Previous Daily HVN": 19,

    "Previous Weekly POC": 32,
    "Previous Weekly VAH": 25,
    "Previous Weekly VAL": 25,
    "Previous Weekly HVN": 23,
}

def build_institutional_levels(
    current_price,
    volume_profile,
    previous_volume_profile,
    weekly_profile,
    previous_weekly_profile,
    anchored_profile,
    swing_highs,
    swing_lows,
    fib,
    bollinger
):

    levels = []

    def add_level(
        price,
        level_type,
        timeframe,
        category,
        direction
    ):

        if price is None:
            return

        if price <= 0:
            return

        levels.append({

            "price": round(float(price),2),

            "type": level_type,

            "timeframe": timeframe,

            "category": category,

            "direction": direction,

            "weight": CONFLUENCE_WEIGHTS.get(level_type,10)

        })

    # =====================================================
    # DAILY PROFILE
    # =====================================================

    add_level(
        volume_profile["POC"],
        "Daily POC",
        "Daily",
        "Volume Profile",
        "Neutral"
    )

    add_level(
        volume_profile["VAH"],
        "Daily VAH",
        "Daily",
        "Volume Profile",
        "Resistance"
    )

    add_level(
        volume_profile["VAL"],
        "Daily VAL",
        "Daily",
        "Volume Profile",
        "Support"
    )

    for price in volume_profile["HVN"]:

        direction = (
            "Resistance"
            if price >= current_price
            else "Support"
        )

        add_level(
            price,
            "Daily HVN",
            "Daily",
            "Volume Profile",
            direction
        )

    # =====================================================
# PREVIOUS DAILY PROFILE
# =====================================================

    if previous_volume_profile:

        add_level(
            previous_volume_profile["POC"],
            "Previous Daily POC",
            "Daily",
            "Volume Profile",
            "Neutral"
        )

        add_level(
            previous_volume_profile["VAH"],
            "Previous Daily VAH",
            "Daily",
            "Volume Profile",
            "Resistance"
        )

        add_level(
            previous_volume_profile["VAL"],
            "Previous Daily VAL",
            "Daily",
            "Volume Profile",
            "Support"
        )

        for price in previous_volume_profile["HVN"]:

            direction = (
                "Resistance"
                if price >= current_price
                else "Support"
            )

            add_level(
                price,
                "Previous Daily HVN",
                "Daily",
                "Volume Profile",
                direction
            )

    # =====================================================
    # WEEKLY PROFILE
    # =====================================================

    if weekly_profile:

        add_level(
            weekly_profile["POC"],
            "Weekly POC",
            "Weekly",
            "Volume Profile",
            "Neutral"
        )

        add_level(
            weekly_profile["VAH"],
            "Weekly VAH",
            "Weekly",
            "Volume Profile",
            "Resistance"
        )

        add_level(
            weekly_profile["VAL"],
            "Weekly VAL",
            "Weekly",
            "Volume Profile",
            "Support"
        )

        for price in weekly_profile["HVN"]:

            direction = (
                "Resistance"
                if price >= current_price
                else "Support"
            )

            add_level(
                price,
                "Weekly HVN",
                "Weekly",
                "Volume Profile",
                direction
            )

    # =====================================================
# PREVIOUS WEEKLY PROFILE
# =====================================================

    if previous_weekly_profile:

        add_level(
            previous_weekly_profile["POC"],
            "Previous Weekly POC",
            "Weekly",
            "Volume Profile",
            "Neutral"
        )

        add_level(
            previous_weekly_profile["VAH"],
            "Previous Weekly VAH",
            "Weekly",
            "Volume Profile",
            "Resistance"
        )

        add_level(
            previous_weekly_profile["VAL"],
            "Previous Weekly VAL",
            "Weekly",
            "Volume Profile",
            "Support"
        )

        for price in previous_weekly_profile["HVN"]:

            direction = (
                "Resistance"
                if price >= current_price
                else "Support"
            )

            add_level(
                price,
                "Previous Weekly HVN",
                "Weekly",
                "Volume Profile",
                direction
            )

    # =====================================================
    # ANCHORED PROFILE
    # =====================================================

    if anchored_profile:

        add_level(
            anchored_profile["POC"],
            "Anchored POC",
            "Anchored",
            "Volume Profile",
            "Neutral"
        )

        add_level(
            anchored_profile["VAH"],
            "Anchored VAH",
            "Anchored",
            "Volume Profile",
            "Resistance"
        )

        add_level(
            anchored_profile["VAL"],
            "Anchored VAL",
            "Anchored",
            "Volume Profile",
            "Support"
        )

        for price in anchored_profile["HVN"]:

            direction = (
                "Resistance"
                if price >= current_price
                else "Support"
            )

            add_level(
                price,
                "Anchored HVN",
                "Anchored",
                "Volume Profile",
                direction
            )

    # =====================================================
    # SWING HIGHS
    # =====================================================

    for _, price in swing_highs:

        add_level(
            price,
            "Swing High",
            "Daily",
            "Structure",
            "Resistance"
        )

    # =====================================================
    # SWING LOWS
    # =====================================================

    for _, price in swing_lows:

        add_level(
            price,
            "Swing Low",
            "Daily",
            "Structure",
            "Support"
        )

    # =====================================================
    # FIBONACCI
    # =====================================================

    if fib:

        for level, price in fib.items():

            add_level(
                price,
                f"Fib {level}",
                "Daily",
                "Fibonacci",
                "Resistance"
            )

    # =====================================================
    # BOLLINGER
    # =====================================================

    add_level(
        bollinger["upper"],
        "Upper Bollinger",
        "Daily",
        "Volatility",
        "Resistance"
    )

    add_level(
        bollinger["lower"],
        "Lower Bollinger",
        "Daily",
        "Volatility",
        "Support"
    )

    # =====================================================
    # 52 WEEK HIGH / LOW
    # =====================================================

    add_level(
        float(volume_profile["profile"]["price_high"]),
        "52 Week High",
        "52 Week",
        "Market Structure",
        "Resistance"
    )

    add_level(
        float(volume_profile["profile"]["price_low"]),
        "52 Week Low",
        "52 Week",
        "Market Structure",
        "Support"
    )

    return sorted(
        levels,
        key=lambda x: x["price"]
    )

def cluster_institutional_zones(levels, atr, cluster_factor=0.25):
    """
    Groups nearby institutional levels into support/resistance zones.

    Parameters
    ----------
    levels : list
        Output from build_institutional_levels()

    atr : float
        Current ATR

    cluster_factor : float
        Percentage of ATR used as clustering distance

    Returns
    -------
    List of zones
    """

    if not levels:
        return []

    tolerance = max(float(atr) * cluster_factor, 0.01)

    levels = sorted(levels, key=lambda x: x["price"])

    zones = []

    current = [levels[0]]

    for level in levels[1:]:

        previous = current[-1]

        same_direction = (
        level["direction"] == previous["direction"] or
        "Neutral" in (level["direction"], previous["direction"])
    )

        if (
            abs(level["price"] - previous["price"]) <= tolerance
            and same_direction
        ):
            current.append(level)
        else:
            zones.append(current)
            current = [level]

    zones.append(current)

    results = []

    for zone in zones:

        prices = [x["price"] for x in zone]

        weights = [x["weight"] for x in zone]

        directions = [x["direction"] for x in zone]

        categories = sorted(
            set(x["category"] for x in zone)
        )

        timeframes = sorted(
            set(x["timeframe"] for x in zone)
        )

        reasons = sorted(
            set(x["type"] for x in zone)
        )

        resistance = directions.count("Resistance")
        support = directions.count("Support")

        if resistance > support:
            direction = "Resistance"
        elif support > resistance:
            direction = "Support"
        else:
            direction = "Neutral"

        results.append({

            "low": min(prices),

            "high": max(prices),

            "centre": round(sum(prices) / len(prices), 2),

            "width": round(max(prices) - min(prices), 2),

            "levels": zone,

            "count": len(zone),

            "weight": sum(weights),

            "direction": direction,

            "categories": categories,

            "timeframes": timeframes,

            "reasons": reasons

        })

    return results

def calculate_zone_strength(zones, atr):
    """
    Calculates institutional strength for each support/resistance zone.
    Returns zones with:
        - raw_score
        - strength (0-100)
        - confidence
    """

    if not zones:
        return []

    atr = max(float(atr), 0.01)

    raw_scores = []

    for zone in zones:

        # --------------------------------------------------
        # Base weight
        # --------------------------------------------------

        base_weight = zone["weight"]

        # --------------------------------------------------
        # Timeframe multiplier
        # --------------------------------------------------

        tf_count = len(zone["timeframes"])

        timeframe_multiplier = {
            1: 1.00,
            2: 1.15,
            3: 1.30
        }.get(tf_count, 1.35)

        # --------------------------------------------------
        # Category multiplier
        # --------------------------------------------------

        cat_count = len(zone["categories"])

        category_multiplier = {
            1: 1.00,
            2: 1.10,
            3: 1.20,
            4: 1.30
        }.get(cat_count, 1.35)

        # --------------------------------------------------
        # Compression multiplier
        # --------------------------------------------------

        width_atr = zone["width"] / atr

        if width_atr <= 0.10:
            compression = 1.25
        elif width_atr <= 0.25:
            compression = 1.20
        elif width_atr <= 0.50:
            compression = 1.10
        elif width_atr <= 0.75:
            compression = 1.00
        else:
            compression = 0.90

        # --------------------------------------------------
        # Level count multiplier
        # --------------------------------------------------

        level_count = zone["count"]

        count_multiplier = min(
            1.25,
            1.00 + ((level_count - 1) * 0.04)
        )

        # --------------------------------------------------
        # Raw score
        # --------------------------------------------------

        raw_score = (
            base_weight *
            timeframe_multiplier *
            category_multiplier *
            compression *
            count_multiplier
        )

        zone["raw_score"] = raw_score

        raw_scores.append(raw_score)

    # ------------------------------------------------------
    # Normalise to 0-100
    # ------------------------------------------------------

    max_score = max(raw_scores)
    min_score = min(raw_scores)

    spread = max(max_score - min_score, 1)

    for zone in zones:

        strength = (
            (zone["raw_score"] - min_score)
            / spread
        ) * 100

        zone["strength"] = round(strength, 1)

        if strength >= 90:
            confidence = "VERY_HIGH"
        elif strength >= 75:
            confidence = "HIGH"
        elif strength >= 60:
            confidence = "MEDIUM"
        elif strength >= 40:
            confidence = "LOW"
        else:
            confidence = "VERY_LOW"

        zone["confidence"] = confidence

# ------------------------------------------------------
# Overall ranking score
# ------------------------------------------------------

        zone["ranking_score"] = round(
        
            zone["strength"] +

            (len(zone["timeframes"]) - 1) * 8 +

            (len(zone["categories"]) - 1) * 6 +

            max(zone["count"] - 2, 0) * 3,

            2
        )

    return zones

def rank_institutional_zones(zones):
    """
    Returns zones ranked from strongest to weakest.
    """

    return sorted(

        zones,

        key=lambda z: z["ranking_score"],

        reverse=True

    )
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

def calculate_smart_stop(

    entry,

    atr,

    support_zones,

    swing_lows,

    ema20,

    ema50,

    bollinger,

    volume_profile
):

    candidates = []

    # Recent swing low

    if swing_lows:

        candidates.append((
            swing_lows[-1][1],
            "Recent Swing Low",
            100
        ))

    # Daily VAL

    candidates.append((
        volume_profile["VAL"],
        "Daily VAL",
        90
    ))

    # Lower Bollinger

    candidates.append((
        bollinger["lower"],
        "Lower Bollinger",
        85
    ))

    # EMA20

    candidates.append((
        ema20,
        "EMA20",
        80
    ))

    # EMA50

    candidates.append((
        ema50,
        "EMA50",
        75
    ))

    # ATR fallback

    candidates.append((
        entry - atr * 1.5,
        "ATR",
        60
    ))

    valid = [

        c

        for c in candidates

        if (
            c[0] is not None
            and c[0] > 0
            and c[0] < entry
        )

    ]

    if not valid:

        stop = entry - atr * 1.5

        return round(stop,2),"ATR"

    best = max(valid,key=lambda x:x[0])

    

# --------------------------------------------------
# Minimum ATR stop distance
# Prevent unrealistically tight stops
# --------------------------------------------------

    minimum_stop = entry - (atr * 1.2)

    if best[0] > minimum_stop:

        best = (
            minimum_stop,
            "ATR Minimum",
            best[2]
        )

    # --------------------------------------------------
# Maximum ATR stop distance
# Prevent excessively wide stops
# --------------------------------------------------

    maximum_stop = entry - (atr * 4.0)

    if best[0] < maximum_stop:

        best = (
            maximum_stop,
            "ATR Maximum",
            best[2]
        )

    return round(best[0],2),best[1]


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

        swing_highs,

        fib,

        bollinger,

        weekly_profile=None,

        anchored_profile=None):

    target_candidates=[]

    # Swing Highs

    for _,price in swing_highs:

        if price>current_price:

            target_candidates.append((price,"Swing High",100))

    # HVN

    for zone in volume_profile["HVN_ZONES"]:

        if zone[0]>current_price:

            target_candidates.append((zone[0],"Daily HVN",95))

    # Weekly VAH

    if weekly_profile:

        if weekly_profile["VAH"]>current_price:

            target_candidates.append((weekly_profile["VAH"],"Weekly VAH",92))

    # Anchored VAH

    if anchored_profile:

        if anchored_profile["VAH"]>current_price:

            target_candidates.append((anchored_profile["VAH"],"Anchored VAH",90))

    # Bollinger

    if bollinger["upper"]>current_price:

        target_candidates.append((bollinger["upper"],"Upper Bollinger",85))

    # Fibonacci

    if fib:

        for name,value in fib.items():

            if value>current_price:

                target_candidates.append((value,f"Fib {name}",88))

    if not target_candidates:

        return (

            current_price+atr*2,

            current_price+atr*4,

            current_price+atr*6

        )
    
    # --------------------------------------------------
# Remove invalid target candidates
# --------------------------------------------------

    target_candidates = [

        t

        for t in target_candidates

        if (
            t[0] is not None
            and t[0] > current_price
            and t[0] > 0
        )

    ]

    if not target_candidates:

        return (

            round(current_price + atr * 2, 2),

            round(current_price + atr * 4, 2),

            round(current_price + atr * 6, 2),

            "ATR Extension",

            "ATR Extension",

            "ATR Extension"

        )

# --------------------------------------------------
# Rank targets by technical importance, then price
# --------------------------------------------------

    target_candidates = sorted(
        target_candidates,
        key=lambda x: x[0]
    )

    prices = []

    reasons = []

    TARGET_TOLERANCE = atr * 0.25

    current_zone = None

    for price, reason, priority in target_candidates:

        if current_zone is None:

            current_zone = (price, reason, priority)

            continue

        # Same resistance zone?
        if abs(price - current_zone[0]) <= TARGET_TOLERANCE:

            # Keep the strongest technical level
            if priority > current_zone[2]:

                current_zone = (price, reason, priority)

        else:

            prices.append(current_zone[0])

            reasons.append(current_zone[1])

            current_zone = (price, reason, priority)

    # Save the final zone
    if current_zone:

        prices.append(current_zone[0])

        reasons.append(current_zone[1])

    # --------------------------------------------------
    # Ensure targets are meaningfully spaced apart
    # --------------------------------------------------

    filtered_prices = []
    filtered_reasons = []

    MIN_TARGET_DISTANCE = atr * 0.75

    for price, reason in zip(prices, reasons):

        if not filtered_prices:

            filtered_prices.append(price)
            filtered_reasons.append(reason)
            continue

        if price - filtered_prices[-1] >= MIN_TARGET_DISTANCE:

            filtered_prices.append(price)
            filtered_reasons.append(reason)

    prices = filtered_prices
    reasons = filtered_reasons

    while len(prices)<3:

        prices.append(prices[-1]+atr*2)

        reasons.append("ATR Extension")

    return (

        round(prices[0],2),

        round(prices[1],2),

        round(prices[2],2),

        reasons[0],

        reasons[1],

        reasons[2]

    )

# ==========================================================
# SMART TARGETS V2
# Institutional Zone Target Engine
# ==========================================================

def calculate_smart_targets_v2(
        current_price,
        stop,
        atr,
        resistance_zones):
    
    risk = current_price - stop

    if risk <= 0:
        risk = atr    



    resistance = select_trade_targets(
        current_price,
        stop,
        resistance_zones
    )

    targets = []

    for zone in resistance:

        target_rr = round(
        
            (zone["low"] - current_price)

            / risk,

            2

        )

        targets.append({
        
            "price": round(zone["low"], 2),

            "reason": ", ".join(zone["reasons"]),

            "strength": zone["strength"],

            "confidence": zone["confidence"],

            "rr": target_rr

        })

    # ------------------------------------
    # ATR fallback
    # ------------------------------------

    fallback_multiplier = 2

    while len(targets) < 3:

        if len(targets) == 0:

            price = current_price + atr * fallback_multiplier

        else:

            price = targets[-1]["price"] + atr * 2

        target_rr = round(
        
            (price - current_price) / risk,

            2

        )

        targets.append({
        
            "price": round(price,2),

            "reason": "ATR Extension",

            "strength": 0,

            "confidence": "LOW",

            "rr": target_rr

        })

        fallback_multiplier += 2

    return (

        targets[0],

        targets[1],

        targets[2]

    )

def select_trade_targets(
        current_price,
        stop,
        resistance_zones):

    risk = current_price - stop

    if risk <= 0:
        return []

    resistance = sorted(
        resistance_zones,
        key=lambda z: z["low"]
    )

    valid = []

    for zone in resistance:

        rr = (zone["low"] - current_price) / risk

        zone = zone.copy()
        zone["rr"] = round(rr, 2)

        if rr >= MIN_TARGET_RR:
            valid.append(zone)

    return valid

# ==========================================================
# TRADE PLAN
# ==========================================================

def create_trade_plan(

    df,

    volume_profile,

    weekly_profile,

    anchored_profile,

    support_zones,

    resistance_zones,

    structure,

    swing_highs,

    swing_lows,

    breakout_score,

    acceptance_score,

    final_score,

    account_size=100000,

    risk_pct=0.01
):
    current_price = (
        df["Close"].iloc[-1]
    )

# ======================================================
# TECHNICAL INDICATORS
# ======================================================

    atr = calculate_atr(df)

    bollinger = calculate_bollinger_bands(df)

    fib = calculate_fibonacci_extensions(
        swing_highs,
        swing_lows
    )

    trend = ema_trend_stack(df)

    ema20 = trend["ema20"]

    ema50 = trend["ema50"]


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

    stop, stop_reason = calculate_smart_stop(

        entry,

        atr,

        support_zones, 

        swing_lows,

        ema20,

        ema50,

        bollinger,

        volume_profile
)

    (
    target1,
    target2,
    target3
) = calculate_smart_targets_v2(

    current_price,

    stop,

    atr,

    resistance_zones

)
    
    target1_reason = target1["reason"]
    target2_reason = target2["reason"]
    target3_reason = target3["reason"]

    target1_price = target1["price"]
    target2_price = target2["price"]
    target3_price = target3["price"]

    target1_rr = target1["rr"]
    target2_rr = target2["rr"]
    target3_rr = target3["rr"]

    rr = calculate_rr(
    
        entry,
    
        stop,
    
        target1_price
    )

    shares = position_size(

        account_size,

        risk_pct,

        entry,

        stop
    )

    return {

        "signal": signal,
    
        "setup": setup_type,
    
        "entry": entry,
    
        "stop": stop,
    
        "stop_reason": stop_reason,
    
        "target1": target1_price,

        "target2": target2_price,

        "target3": target3_price,
    
        "target1_reason": target1_reason,
    
        "target2_reason": target2_reason,
    
        "target3_reason": target3_reason,

        "target1_rr": target1_rr,

        "target2_rr": target2_rr,

        "target3_rr": target3_rr,
    
        "rr": rr,
    
        "shares": shares,
    
        "atr": round(atr, 2)
}




# ==========================================================
# BUILD PROFILES
# ==========================================================

def build_profiles(df):

    profiles = multi_timeframe_profiles(df)

    return {

        "vp":
            profiles["daily"]["current"],

        "previous_vp":
            profiles["daily"]["previous"],

        "weekly":
            profiles["weekly"]["current"],

        "previous_weekly":
            profiles["weekly"]["previous"],

        "anchored":
            profiles["anchored"]

    }
# ==========================================================
# BUILD MARKET STRUCTURE
# ==========================================================

def build_market_structure(df):

    swings_h, swings_l = detect_market_swings(df)

    structure = structure_summary(
        swings_h,
        swings_l
    )

    return {

        "swing_highs": swings_h,

        "swing_lows": swings_l,

        "structure": structure

    }

# ==========================================================
# BUILD BREAKOUT ANALYSIS
# ==========================================================

def build_breakout_analysis(
    df,
    vp,
    swings_h,
    swings_l,
    structure
):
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

    

        # ======================================================
    # V2 BREAKOUT ENGINE
    # ======================================================

    breakout_resistance_v2 = (

        find_breakout_resistance(

            df,

            swings_h

        )

    )


    breakout_info_v2 = (

        detect_breakout_stage(

            df,

            breakout_resistance_v2

        )

    )


    breakout_quality_v2 = (

        calculate_breakout_quality_v2(

            breakout_info_v2,

            breakout_rvol,

            structure

        )

    )

    breakout_classification_v2 = (

        classify_breakout_v2(

            breakout_quality_v2

        )

    )

    valid_breakout_v2 = (

        is_valid_breakout_v2(

            breakout_info_v2,

            breakout_quality_v2

        )

    )

    return {

        "breakout_score": breakout_score,

        "acceptance_score": acceptance_score,

        "rvol": rvol,

        "breakout_rvol": breakout_rvol,

        "resistance_score": resistance_score,

        "breakout_resistance_v2": breakout_resistance_v2,

        "breakout_info_v2": breakout_info_v2,

        "breakout_quality_v2": breakout_quality_v2,

        "breakout_classification_v2": breakout_classification_v2,

        "valid_breakout_v2": valid_breakout_v2

    }

# ==========================================================
# BUILD ENTRY ANALYSIS
# ==========================================================

def build_entry_analysis(
    df,
    breakout_info_v2,
    breakout_quality_v2,
    breakout_rvol,
    distance_50ema,
    extension,
    swings_h
):
    
    entry_quality_v2 = (

        calculate_entry_quality_v2(

            breakout_info_v2,

            breakout_rvol,

            distance_50ema,

            extension

        )

    )

    entry_classification_v2 = (

        classify_entry_quality_v2(

            entry_quality_v2

        )

    )

        # ======================================================
    # V2 FINAL BREAKOUT RANK
    # ======================================================

    final_breakout_rank_v2 = round(

        (
            breakout_quality_v2
            *
            0.60
        )

        +

        (
            entry_quality_v2
            *
            0.40
        ),

        2

    )

        # ======================================================
    # V2 BREAKOUT TRADE PLAN
    # ======================================================

    breakout_trade_plan_v2 = (

        create_breakout_trade_plan_v2(

            df["Close"].iloc[-1],

            breakout_info_v2,

            swings_h

        )

    )

    return {

        "entry_quality_v2": entry_quality_v2,

        "entry_classification_v2": entry_classification_v2,

        "final_breakout_rank_v2": final_breakout_rank_v2,

        "breakout_trade_plan_v2": breakout_trade_plan_v2

    }

# ==========================================================
# BUILD FINAL SCORES
# ==========================================================

def build_final_scores(
    df,
    weekly_profile,
    anchored_profile,
    structure,
    breakout_score,
    acceptance_score,
    momentum,
    rvol,
    rs
):
    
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



    classification = classify_signal(
        final
    )

    return {

        "weekly_score": weekly_score,

        "anchored_score": anchored_score,

        "structure_score": structure_score,

        "vp_score": vp_score,

        "final": final,

        "classification": classification

    }

# ==========================================================
# BUILD SCAN RESULT
# ==========================================================

def build_scan_result(
    ticker,
    df,
    vp,
    structure,
    weekly_profile,
    anchored_profile,
    distance_50ema,
    extension,
    distance_200ema,
    distance_to_poc,
    breakout_rvol,
    resistance_score,
    breakout_score,
    acceptance_score,
    breakout_rank,
    breakout_info_v2,
    breakout_quality_v2,
    breakout_classification_v2,
    valid_breakout_v2,
    entry_quality_v2,
    entry_classification_v2,
    final_breakout_rank_v2,
    breakout_trade_plan_v2,
    final,
    classification,
    trade_plan
):
    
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
            breakout_rank,

        "breakout_resistance_v2":
            breakout_info_v2[
                "resistance"
            ],

        "breakout_stage_v2":
            breakout_info_v2[
                "stage"
            ],

        "breakout_distance_v2":
            breakout_info_v2[
                "distance_pct"
            ],

        "breakout_closes_above_v2":
            breakout_info_v2[
                "closes_above"
            ],

        "breakout_retest_v2":
            breakout_info_v2[
                "retest"
            ],

        "breakout_age_v2":
            breakout_info_v2[
                "breakout_age"
            ],

        "breakout_quality_v2":
            breakout_quality_v2,

        "breakout_classification_v2":
            breakout_classification_v2,

        "valid_breakout_v2":
            valid_breakout_v2,

        "entry_quality_v2":
            entry_quality_v2,

        "entry_classification_v2":
            entry_classification_v2,

        "final_breakout_rank_v2":
            final_breakout_rank_v2,

        "breakout_trade_plan_v2":
            breakout_trade_plan_v2
    }

# ==========================================================
# BUILD INDICATORS
# ==========================================================

""" def build_indicators(df, spy_df):

    # <-- Cut & paste the existing indicator code here

    return {
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "atr": atr,
        "rsi": rsi,
        "macd": macd,
        "macd_signal": macd_signal,
        "macd_hist": macd_hist,
        "relative_volume": relative_volume,
        "average_volume": average_volume,
        "relative_strength": relative_strength,
        "distance20": distance20,
        "distance50": distance50,
        "distance200": distance200,
    } """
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



    profiles = build_profiles(df)

    vp = profiles["vp"]

    previous_vp = profiles["previous_vp"]

    weekly_profile = profiles["weekly"]

    previous_weekly = profiles["previous_weekly"]

    anchored_profile = profiles["anchored"]

    if vp is None:
        return None

    market = build_market_structure(df)

    swings_h = market["swing_highs"]

    swings_l = market["swing_lows"]

    structure = market["structure"]

    breakout = build_breakout_analysis(
        df,
        vp,
        swings_h,
        swings_l,
        structure
    )

    breakout_score = breakout["breakout_score"]

    acceptance_score = breakout["acceptance_score"]

    rvol = breakout["rvol"]

    breakout_rvol = breakout["breakout_rvol"]

    resistance_score = breakout["resistance_score"]

    breakout_resistance_v2 = breakout["breakout_resistance_v2"]

    breakout_info_v2 = breakout["breakout_info_v2"]

    breakout_quality_v2 = breakout["breakout_quality_v2"]

    breakout_classification_v2 = breakout["breakout_classification_v2"]

    valid_breakout_v2 = breakout["valid_breakout_v2"]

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

    entry = build_entry_analysis(
        df,
        breakout_info_v2,
        breakout_quality_v2,
        breakout_rvol,
        distance_50ema,
        extension,
        swings_h
    )

    entry_quality_v2 = entry["entry_quality_v2"]

    entry_classification_v2 = entry["entry_classification_v2"]

    final_breakout_rank_v2 = entry["final_breakout_rank_v2"]

    breakout_trade_plan_v2 = entry["breakout_trade_plan_v2"]

    distance_200ema = distance_from_ema(
        df,
        200
    )

    rs = relative_strength_score(
        df,
        spy_df
    )

    atr = calculate_atr(df)

    current_price = df["Close"].iloc[-1]

    bollinger = calculate_bollinger_bands(df)

    fib = calculate_fibonacci_extensions(
    swings_h,
    swings_l
    )

    institutional_levels = build_institutional_levels(

        current_price=current_price,

        volume_profile=vp,

        previous_volume_profile=previous_vp,

        weekly_profile=weekly_profile,

        previous_weekly_profile=previous_weekly,

        anchored_profile=anchored_profile,

        swing_highs=swings_h,

        swing_lows=swings_l,

        fib=fib,

        bollinger=bollinger

    )

    institutional_zones = cluster_institutional_zones(

        institutional_levels,

        atr

    )

    institutional_zones = calculate_zone_strength(

        institutional_zones,

        atr

    )

    institutional_zones = rank_institutional_zones(

        institutional_zones

    )

    # ======================================================
# Separate Support & Resistance Rankings
# ======================================================

    support_zones = sorted(
        (
            z for z in institutional_zones
            if z["direction"] == "Support"
        ),
        key=lambda z: z["ranking_score"],
        reverse=True
    )

    resistance_zones = sorted(
        (
            z for z in institutional_zones
            if z["direction"] == "Resistance"
        ),
        key=lambda z: z["ranking_score"],
        reverse=True
    )


# ======================================================
# Filter zones relative to current price
# ======================================================

    

    valid_supports = [
        z for z in support_zones
        if z["centre"] < current_price
    ]

    valid_resistances = [
        z for z in resistance_zones
        if z["centre"] > current_price
    ]

# ------------------------------------
# Trade-aware ranking
# ------------------------------------

    for zone in valid_supports + valid_resistances:
    
        distance_atr = abs(current_price - zone["centre"]) / max(atr, 0.01)
    
        # 1.0 when close
        # gradually falls to 0.35 by ~8 ATR
        distance_factor = max(
            0.35,
            1.0 - distance_atr / 10.0
        )
    
        zone["trade_score"] = round(
            zone["ranking_score"] * distance_factor,
            2
        )

    valid_supports = sorted(
        valid_supports,
        key=lambda z: z["trade_score"],
        reverse=True
    )

    valid_resistances = sorted(
        valid_resistances,
        key=lambda z: z["trade_score"],
        reverse=True
    )

# ======================================================
# ATR Distance Filter
# ======================================================

    MAX_SUPPORT_ATR = 8
    MAX_RESISTANCE_ATR = 8

    valid_supports = [
        z for z in valid_supports
        if (current_price - z["centre"]) <= (MAX_SUPPORT_ATR * atr)
    ]

    valid_resistances = [
        z for z in valid_resistances
        if (z["centre"] - current_price) <= (MAX_RESISTANCE_ATR * atr)
    ]


# ======================================================
# DEBUG - Top Institutional Zones
# ======================================================

    print("\nTop Valid Supports")

    for zone in valid_supports[:3]:

        print(
            f"{zone['centre']:8.2f}"
            f"  DistATR={(current_price-zone['centre'])/atr:5.2f}"
            f"  Trade={zone['trade_score']:6.1f}"
            f"  Rank={zone['ranking_score']:6}"
            f"  Strength={zone['strength']:5}"
        )

    print("\nTop Valid Resistances")

    for zone in valid_resistances[:3]:

        print(
            f"{zone['centre']:8.2f}"
            f"  DistATR={(zone['centre']-current_price)/atr:5.2f}"
            f"  Trade={zone['trade_score']:6.1f}"
            f"  Rank={zone['ranking_score']:6}"
            f"  Strength={zone['strength']:5}"
        )

    scores = build_final_scores(
        df,
        weekly_profile,
        anchored_profile,
        structure,
        breakout_score,
        acceptance_score,
        momentum,
        rvol,
        rs
    )

    weekly_score = scores["weekly_score"]

    anchored_score = scores["anchored_score"]

    structure_score = scores["structure_score"]

    vp_score = scores["vp_score"]

    final = scores["final"]

    classification = scores["classification"]
    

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

    trade_plan = create_trade_plan(
        df,
        vp,
        weekly_profile,
        anchored_profile,

        valid_supports,
        valid_resistances,

        structure,
        swings_h,
        swings_l,
        breakout_score,
        acceptance_score,
        final
    )

    return build_scan_result(
        ticker,
        df,
        vp,
        structure,
        weekly_profile,
        anchored_profile,
        distance_50ema,
        extension,
        distance_200ema,
        distance_to_poc,
        breakout_rvol,
        resistance_score,
        breakout_score,
        acceptance_score,
        breakout_rank,
        breakout_info_v2,
        breakout_quality_v2,
        breakout_classification_v2,
        valid_breakout_v2,
        entry_quality_v2,
        entry_classification_v2,
        final_breakout_rank_v2,
        breakout_trade_plan_v2,
        final,
        classification,
        trade_plan
)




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

Target1RR: {trade['target1_rr']}

Target1Reason: {trade['target1_reason']}

Target2: {trade['target2']}

Target2RR: {trade['target2_rr']}

Target2Reason: {trade['target2_reason']}

Target3: {trade['target3']}

Target3RR: {trade['target3_rr']}

Target3Reason: {trade['target3_reason']}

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

    # breakouts = [

        # r

        # for r in results

        # if (
            # r["trade"]["setup"] == "POC_BREAKOUT"
        # and
            # r["classification"] in ["A", "B"]
    # )

    #]

    breakouts = [

        r

        for r in results

        if r["valid_breakout_v2"]

    ]



    # breakouts = sorted(

        # breakouts,

        # key=lambda x: x["breakout_rank"],

        # reverse=True

    # )

    breakouts = sorted(

        breakouts,

        key=lambda x:
            x["final_breakout_rank_v2"],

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

V2Resistance: {r['breakout_resistance_v2']}

V2Stage: {r['breakout_stage_v2']}

V2Distance: {r['breakout_distance_v2']}%

V2ClosesAbove: {r['breakout_closes_above_v2']}

V2Retest: {r['breakout_retest_v2']}

V2BreakoutAge: {r['breakout_age_v2']}

V2Quality: {r['breakout_quality_v2']}

V2Classification: {r['breakout_classification_v2']}

EntryQuality: {r['entry_quality_v2']}

EntryClassification: {r['entry_classification_v2']}

FinalBreakoutRank: {r['final_breakout_rank_v2']}

V2ValidSetup: {r['valid_breakout_v2']}

BreakoutRVOL: {r['breakout_rvol']}

DistanceToPOC: {r['distance_to_poc']}%

Distance50EMA: {r['distance_50ema']}%

Extension: {r['extension']}

Setup: {r['trade']['setup']}

Signal: {r['trade']['signal']}

V2Entry: {r['breakout_trade_plan_v2']['entry']}

V2Stop: {r['breakout_trade_plan_v2']['stop']}

V2FixedTarget1: {r['breakout_trade_plan_v2']['target1']}

V2FixedTarget2: {r['breakout_trade_plan_v2']['target2']}

V2FixedRR: {r['breakout_trade_plan_v2']['rr']}

V2NearestResistance: {r['breakout_trade_plan_v2']['nearest_resistance']}

V2NearestResistanceRR: {r['breakout_trade_plan_v2']['nearest_resistance_rr']}

V2PrimaryTarget: {r['breakout_trade_plan_v2']['primary_target']}

V2PrimaryTargetRR: {r['breakout_trade_plan_v2']['primary_target_rr']}

V2RiskPerShare: {r['breakout_trade_plan_v2']['risk_per_share']}

--- OLD TRADE PLAN BELOW ---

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

        if r["valid_breakout_v2"]

    ],

        key=lambda x:
            x["final_breakout_rank_v2"],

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

V2Classification: {r['breakout_classification_v2']}

V2Quality: {r['breakout_quality_v2']}

EntryQuality: {r['entry_quality_v2']}

EntryClassification: {r['entry_classification_v2']}

FinalBreakoutRank: {r['final_breakout_rank_v2']}

V2Stage: {r['breakout_stage_v2']}

V2Resistance: {r['breakout_resistance_v2']}

V2Distance: {r['breakout_distance_v2']}%

V2BreakoutAge: {r['breakout_age_v2']}

V2Retest: {r['breakout_retest_v2']}

BreakoutRVOL: {r['breakout_rvol']}

Distance50EMA: {r['distance_50ema']}%

Extension: {r['extension']}

V2Entry: {r['breakout_trade_plan_v2']['entry']}

V2Stop: {r['breakout_trade_plan_v2']['stop']}

V2Target1: {r['breakout_trade_plan_v2']['target1']}

V2Target2: {r['breakout_trade_plan_v2']['target2']}

V2RR: {r['breakout_trade_plan_v2']['rr']}

V2NearestResistance: {r['breakout_trade_plan_v2']['nearest_resistance']}

V2NearestResistanceRR: {r['breakout_trade_plan_v2']['nearest_resistance_rr']}

V2PrimaryTarget: {r['breakout_trade_plan_v2']['primary_target']}

V2PrimaryTargetRR: {r['breakout_trade_plan_v2']['primary_target_rr']}

===Old entry===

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



