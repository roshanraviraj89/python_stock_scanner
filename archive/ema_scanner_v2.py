# Advanced EMA 20/50 Swing Trading Scanner with Email Notifications

# ==========================================================
# ADVANCED EMA 20/50 SWING TRADING SCANNER
# Professional-grade large-cap stock + ETF scanner
# Features:
# - EMA 20 / EMA 50 crossover
# - Weekly trend confirmation
# - Market regime filter (SPY 200MA)
# - ADX sideways market filter
# - RSI momentum filter
# - Volume surge filter
# - ATR-based stop loss
# - Position sizing
# - Ranked signal quality
# - CSV export
# - Email notifications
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

SHORT_EMA = 20
LONG_EMA = 50
MARKET_MA = 200
WEEKLY_EMA = 30
ADX_PERIOD = 14
RSI_PERIOD = 14
ATR_PERIOD = 14

MIN_ADX = 25
MIN_VOLUME = 500000
MIN_VOLUME_SURGE = 1.5
RSI_MIN = 50
RSI_MAX = 65
MAX_EXTENSION_PCT = 8

ACCOUNT_SIZE = 100000
RISK_PER_TRADE = 0.01
ATR_STOP_MULTIPLIER = 2.0

MARKET_SYMBOL = "SPY"

SYMBOLS_CSV_FILES = [

	"symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"
]

# ==========================================================
# EMAIL SETTINGS
# ==========================================================

ENABLE_EMAIL = True
EMAIL_FROM = "stockscanner@gmail.com"
EMAIL_PASSWORD = "nlcz bebr evzu zhiu"
EMAIL_TO = [
    "roshanraviraj89@gmail.com", "roshanraviraj@yahoo.com"
]
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# ==========================================================
# HELPERS
# ==========================================================

def safe_value(val):
    if isinstance(val, pd.Series):
        return val.iloc[0]
    return val
	
def normalize_dataframe(df):
    """Flatten MultiIndex columns from yfinance"""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Remove duplicate columns if any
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
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())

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
    adx = dx.rolling(period).mean()

    return adx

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

    if spy.empty or len(spy) < MARKET_MA:
        return False

    spy["MA200"] = spy["Close"].rolling(MARKET_MA).mean()

    latest_close = safe_value(spy["Close"].iloc[-1])
    latest_ma = safe_value(spy["MA200"].iloc[-1])

    return latest_close > latest_ma

# ==========================================================
# WEEKLY TREND FILTER
# ==========================================================

def weekly_trend_bullish(symbol):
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

        latest_close = safe_value(df["Close"].iloc[-1])
        latest_ema = safe_value(df["EMA30"].iloc[-1])

        return latest_close > latest_ema

    except:
        return False

# ==========================================================
# SIGNAL QUALITY
# ==========================================================

def calculate_signal_quality(rsi, adx, volume_surge, weekly_bullish):
    score = 25  # EMA cross base

    if weekly_bullish:
        score += 20

    if adx > 40:
        score += 15
    elif adx > 30:
        score += 12
    elif adx > 25:
        score += 8

    if 52 <= rsi <= 60:
        score += 15
    elif RSI_MIN <= rsi <= RSI_MAX:
        score += 10

    if volume_surge > 2:
        score += 15
    elif volume_surge > 1.5:
        score += 10

    return min(score, 100)

# ==========================================================
# EMAIL FUNCTION
# ==========================================================

def send_email_notification(signals, csv_filename=None):
    if not ENABLE_EMAIL:
        return

    if not EMAIL_PASSWORD:
        print("❌ EMAIL_PASSWORD environment variable not set.")
        return

    try:
        msg = MIMEMultipart()
        msg["From"] = EMAIL_FROM
        msg["To"] = ", ".join(EMAIL_TO)
        msg["Subject"] = f"🚀 EMA Scanner Report - {len(signals)} BUY Signals - {datetime.now().strftime('%Y-%m-%d')}"

        body = []
        body.append("ADVANCED EMA 20/50 SWING SCANNER REPORT")
        body.append(f"Generated: {datetime.now()}")
        body.append("=" * 60)
        body.append(f"BUY Signals: {len(signals)}")
        body.append("")

        if not signals:
            body.append("No high-probability BUY signals today.")
        else:
            for s in signals:
                body.append(f"BUY: {s['symbol']}")
                body.append(f"Price: ${s['price']}")
                body.append(f"Quality: {s['quality']}/100")
                body.append(f"RSI: {s['rsi']}")
                body.append(f"ADX: {s['adx']}")
                body.append(f"Volume Surge: {s['volume_surge']}x")
                body.append(f"Stop Loss: ${s['stop_loss']}")
                body.append(f"Shares: {s['shares']}")
                body.append(f"Capital Required: ${s['position_value']}")
                body.append("-" * 50)

        body.append("")
        body.append("⚠️ Informational purposes only.")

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

        print(f"✅ Email sent to {', '.join(EMAIL_TO)}")

    except Exception as e:
        print(f"❌ Email failed: {str(e)}")

# ==========================================================
# MAIN SCANNER
# ==========================================================

def scan_symbol(symbol):
    try:
        
		symbol_yf = symbol

        df = yf.download(
    symbol_yf,
    period="1y",
    interval="1d",
    progress=False,
    auto_adjust=True
)

df = normalize_dataframe(df)
		


        if df.empty or len(df) < LONG_EMA:
            return None

        df["EMA20"] = df["Close"].ewm(span=SHORT_EMA).mean()
        df["EMA50"] = df["Close"].ewm(span=LONG_EMA).mean()
        df["EMA200"] = df["Close"].ewm(span=MARKET_MA).mean()
        df["RSI"] = calculate_rsi(df["Close"], RSI_PERIOD)
        df["ATR"] = calculate_atr(df, ATR_PERIOD)
        df["ADX"] = calculate_adx(df, ADX_PERIOD)

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        close = safe_value(latest["Close"])
        volume = safe_value(latest["Volume"])
        avg_volume = df["Volume"].tail(20).mean()

        if volume < MIN_VOLUME:
            return None

        volume_surge = volume / avg_volume if avg_volume > 0 else 0

        bullish_cross = (
            prev["EMA20"] < prev["EMA50"] and
            latest["EMA20"] > latest["EMA50"]
        )

        if not bullish_cross:
            return None

        if close < latest["EMA200"]:
            return None

        if volume_surge < MIN_VOLUME_SURGE:
            return None

        rsi = safe_value(latest["RSI"])
        if np.isnan(rsi) or not (RSI_MIN <= rsi <= RSI_MAX):
            return None

        adx = safe_value(latest["ADX"])
        if np.isnan(adx) or adx < MIN_ADX:
            return None

        extension_pct = ((close - latest["EMA20"]) / latest["EMA20"]) * 100
        if extension_pct > MAX_EXTENSION_PCT:
            return None

        weekly_bullish = weekly_trend_bullish(symbol_yf)
        if not weekly_bullish:
            return None

        atr = safe_value(latest["ATR"])
        stop_loss = close - (atr * ATR_STOP_MULTIPLIER)

        risk_per_share = close - stop_loss
        if risk_per_share <= 0:
            return None

        risk_amount = ACCOUNT_SIZE * RISK_PER_TRADE
        shares = int(risk_amount / risk_per_share)
        position_value = shares * close

        quality = calculate_signal_quality(rsi, adx, volume_surge, weekly_bullish)

        return {
            "symbol": symbol,
            "price": round(close, 2),
            "rsi": round(rsi, 2),
            "adx": round(adx, 2),
            "volume_surge": round(volume_surge, 2),
            "quality": quality,
            "stop_loss": round(stop_loss, 2),
            "shares": shares,
            "position_value": round(position_value, 2),
            "date": df.index[-1].date()
        }

    except Exception as e:
        print(f"{symbol}: ERROR ({e})")
        return None

# ==========================================================
# EXECUTION
# ==========================================================

def main():
    print("\n" + "=" * 80)
    print("🚀 ADVANCED EMA 20/50 SWING SCANNER")
    print("Institutional-grade filtered large-cap scanner")
    print("=" * 80 + "\n")

    if not market_is_bullish():
        print("⚠️ Market regime bearish (SPY below 200MA)")
        print("⚠️ No long trades today.\n")
        return

    symbols = load_symbols()
    print(f"Loaded {len(symbols)} symbols...\n")

    signals = []

    for idx, symbol in enumerate(symbols, 1):
        print(f"[{idx}/{len(symbols)}] Scanning {symbol:8}...", end=" ")

        result = scan_symbol(symbol)

        if result:
            signals.append(result)
            print(colored(f"✅ BUY (Quality {result['quality']}/100)", "green"))
        else:
            print(colored("⚪ No signal", "white"))

    signals = sorted(signals, key=lambda x: x["quality"], reverse=True)

    print("\n" + "=" * 80)
    print("🔥 HIGH PROBABILITY BUY SIGNALS")
    print("=" * 80)

    if not signals:
        print("No high-quality BUY signals today.")
    else:
        for s in signals:
            color = "green" if s["quality"] >= 85 else "yellow"
            print(colored(
                f"""
BUY: {s['symbol']}
Price: ${s['price']}
Quality: {s['quality']}/100
RSI: {s['rsi']}
ADX: {s['adx']}
Volume Surge: {s['volume_surge']}x
Stop Loss: ${s['stop_loss']}
Position Size: {s['shares']} shares
Capital Required: ${s['position_value']}
Date: {s['date']}
{'-' * 60}
                """,
                color
            ))

    filename = None

    if signals:
        df = pd.DataFrame(signals)
        filename = f"ema_scanner_signals_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(filename, index=False)
        print(f"\n✅ Signals saved to {filename}")

    send_email_notification(signals, filename)

    print("\n✅ Scan complete.\n")

# ==========================================================
# RUN
# ==========================================================

if __name__ == "__main__":
    main()

