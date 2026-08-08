# ==========================================================
# PROFESSIONAL WILLIAMS VIX FIX (WVF) GREEN SPIKE SCANNER
#
# Strategy:
# Detect ONLY TradingView-style GREEN WVF spikes
#
# Conditions:
# 1. WVF > 7.5
# 2. WVF > Upper Bollinger Band
# 3. WVF > Range High Percentile
#
# Purpose:
# Detect panic capitulation / potential market bottoms
#
# Includes:
# - Progress display
# - CSV export
# - Email notifications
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

# Original TradingView Settings
PD = 22
BBL = 20
MULT = 2.0
LB = 50
PH = 0.85

# Additional Spike Filter
WVF_SPIKE_THRESHOLD = 7.5

SYMBOLS_CSV_FILES = [
    "symbols_large_cap_stocks.csv",
    "symbols_top_etfs.csv"
]

# ==========================================================
# EMAIL SETTINGS
# ==========================================================

ENABLE_EMAIL = True

EMAIL_FROM = "your_email@gmail.com"

# Gmail App Password
EMAIL_PASSWORD = "your_gmail_app_password"

EMAIL_TO = [
    "your_email@gmail.com"
]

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
            f"WVF GREEN SPIKE SCANNER - "
            f"{datetime.now().strftime('%Y-%m-%d')}"
        )

        body = []

        body.append("WILLIAMS VIX FIX GREEN SPIKE REPORT")
        body.append("=" * 70)
        body.append("")

        if not signals:

            body.append("No GREEN WVF spikes found today.")

        else:

            body.append(
                f"Found {len(signals)} GREEN WVF spikes.\n"
            )

            for s in signals:

                body.append(
                    f"""
Symbol      : {s['symbol']}
Price       : ${s['price']}
WVF         : {s['wvf']}
Upper Band  : {s['upper_band']}
Range High  : {s['range_high']}
Date        : {s['date']}
{'-'*50}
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
# WVF CALCULATION
# ==========================================================

def calculate_wvf(df):

    # ======================================================
    # WVF
    # ======================================================

    highest_close = (
        df["Close"]
        .rolling(PD)
        .max()
    )

    wvf = (
        (highest_close - df["Low"])
        / highest_close
    ) * 100

    # ======================================================
    # BOLLINGER BANDS
    # ======================================================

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

    # ======================================================
    # RANGE HIGH
    # ======================================================

    range_high = (
        wvf
        .rolling(LB)
        .max()
    ) * PH

    # ======================================================
    # SAVE TO DATAFRAME
    # ======================================================

    df["WVF"] = wvf
    df["UpperBand"] = upper_band
    df["RangeHigh"] = range_high

    return df

# ==========================================================
# SCAN SYMBOL
# ==========================================================

def scan_symbol(symbol):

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

        if df.empty or len(df) < LB:

            print(
                colored(
                    "❌ No data",
                    "red"
                )
            )

            return None

        # ==================================================
        # CALCULATE WVF
        # ==================================================

        df = calculate_wvf(df)

        latest = df.iloc[-1]

        wvf = latest["WVF"]
        upper_band = latest["UpperBand"]
        range_high = latest["RangeHigh"]

        if np.isnan(wvf):

            print(
                colored(
                    "❌ WVF NaN",
                    "yellow"
                )
            )

            return None

        # ==================================================
        # GREEN SPIKE LOGIC
        # ==================================================

        green_spike = (
            wvf >= WVF_SPIKE_THRESHOLD and
            wvf >= upper_band and
            wvf >= range_high
        )

        if green_spike:

            print(
                colored(
                    f"✅ GREEN SPIKE "
                    f"(WVF {round(wvf,2)})",
                    "green"
                )
            )

            return {
                "symbol": symbol,
                "price": round(latest["Close"], 2),
                "wvf": round(wvf, 2),
                "upper_band": round(upper_band, 2),
                "range_high": round(range_high, 2),
                "date": str(df.index[-1].date())
            }

        else:

            print(
                colored(
                    f"❌ No green spike "
                    f"(WVF {round(wvf,2)})",
                    "white"
                )
            )

            return None

    except Exception as e:

        print(
            colored(
                f"❌ ERROR: {e}",
                "red"
            )
        )

        return None

# ==========================================================
# MAIN
# ==========================================================

def main():

    print("\n" + "=" * 80)

    print("🚀 WVF GREEN SPIKE SCANNER")

    print(
        f"WVF Spike Threshold = "
        f"{WVF_SPIKE_THRESHOLD}"
    )

    print("=" * 80 + "\n")

    symbols = load_symbols()

    print(
        f"Loaded {len(symbols)} symbols\n"
    )

    signals = []

    for idx, symbol in enumerate(symbols, 1):

        print(
            f"[{idx}/{len(symbols)}]",
            end=" "
        )

        result = scan_symbol(symbol)

        if result:
            signals.append(result)

    # ======================================================
    # SORT BY WVF
    # ======================================================

    signals = sorted(
        signals,
        key=lambda x: x["wvf"],
        reverse=True
    )

    # ======================================================
    # RESULTS
    # ======================================================

    print("\n" + "=" * 80)

    print("🔥 GREEN WVF SPIKES")

    print("=" * 80)

    filename = None

    if not signals:

        print(
            colored(
                "\nNo GREEN WVF spikes found.\n",
                "yellow"
            )
        )

    else:

        for s in signals:

            print(
                colored(
                    f"""
Symbol      : {s['symbol']}
Price       : ${s['price']}
WVF         : {s['wvf']}
Upper Band  : {s['upper_band']}
Range High  : {s['range_high']}
Date        : {s['date']}
{'-'*60}
""",
                    "green"
                )
            )

        # ==================================================
        # SAVE CSV
        # ==================================================

        filename = (
            f"wvf_green_spikes_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )

        pd.DataFrame(signals).to_csv(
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
    # SEND EMAIL
    # ======================================================

    send_email(signals, filename)

    print("\n✅ Scan complete.\n")

# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    main()
