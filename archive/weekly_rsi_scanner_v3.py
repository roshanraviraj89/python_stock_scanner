import yfinance as yf
import pandas as pd
import numpy as np
from termcolor import colored  # pip install termcolor
import warnings
import logging

# Suppress warnings and yfinance messages for cleaner output
warnings.filterwarnings('ignore')
logging.getLogger('yfinance').setLevel(logging.CRITICAL)

# ==========================================================
# SETTINGS
# ==========================================================
RSI_LENGTH = 14
LOW_LINE = 30         # Daily RSI trigger
WEEKLY_RSI_MAX = 50   # Weekly RSI filter
MA_LENGTH = 40        # 40-week trend filter
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]  # CSVs

# ==========================================================
# LOAD SYMBOLS
# ==========================================================
SYMBOLS = []
for file in SYMBOLS_CSV_FILES:
    try:
        df = pd.read_csv(file)
        SYMBOLS.extend(df["symbol"].dropna().tolist())
    except FileNotFoundError:
        print(f"Warning: {file} not found, skipping...")
SYMBOLS = list(set(SYMBOLS))

# ==========================================================
# WILDER'S RMA
# ==========================================================
def rma(series, length):
    rma_series = pd.Series(index=series.index, dtype="float64")
    rma_series.iloc[:length] = np.nan
    rma_series.iloc[length] = series.iloc[:length].mean()
    for i in range(length + 1, len(series)):
        rma_series.iloc[i] = (rma_series.iloc[i - 1] * (length - 1) + series.iloc[i]) / length
    return rma_series

# ==========================================================
# RSI CALCULATION
# ==========================================================
def calculate_rsi(close, length=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = rma(gain, length)
    avg_loss = rma(loss, length)
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# ==========================================================
# MAIN SCANNER
# ==========================================================
print("\n=========================================")
print("MTF RSI + 40-WEEK TREND SCANNER v6")
print("Weekly RSI filter + Daily RSI trigger + Trend filter")
print("=========================================\n")

signals = []
processed = 0
skipped = 0

for symbol in SYMBOLS:
    try:
        # Handle special tickers for Yahoo Finance
        # Keep .L suffix for London stocks, but convert other dots to hyphens
        if symbol.endswith('.L'):
            symbol_yf = symbol  # Keep London tickers as-is
        else:
            symbol_yf = symbol.replace('.', '-')

        # Download daily data
        df_daily = yf.download(
            symbol_yf,
            period="3y",
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        if df_daily.empty or len(df_daily) < 100:
            # Skip delisted/unavailable
            skipped += 1
            continue

        # -----------------------------
        # Weekly data + RSI + 40-week MA
        # -----------------------------
        df_weekly = df_daily.resample("W-FRI").last()
        df_weekly["RSI"] = calculate_rsi(df_weekly["Close"], RSI_LENGTH)
        df_weekly["MA40"] = df_weekly["Close"].rolling(MA_LENGTH).mean()

        # Extract last weekly values safely
        last_weekly_rsi = df_weekly["RSI"].iloc[-1]
        last_weekly_close = df_weekly["Close"].iloc[-1]
        last_ma40 = df_weekly["MA40"].iloc[-1]

        # Convert Series to scalar if needed
        if isinstance(last_weekly_rsi, pd.Series):
            last_weekly_rsi = last_weekly_rsi.item()
        if isinstance(last_weekly_close, pd.Series):
            last_weekly_close = last_weekly_close.item()
        if isinstance(last_ma40, pd.Series):
            last_ma40 = last_ma40.item()

        # Skip if not enough data
        if np.isnan(last_weekly_rsi) or np.isnan(last_ma40):
            skipped += 1
            continue

        # Weekly trend + RSI filter
        if last_weekly_rsi > WEEKLY_RSI_MAX or last_weekly_close < last_ma40:
            processed += 1
            continue

        # -----------------------------
        # Daily RSI trigger
        # -----------------------------
        df_daily["RSI"] = calculate_rsi(df_daily["Close"], RSI_LENGTH)
        prev_rsi = df_daily["RSI"].iloc[-2]
        curr_rsi = df_daily["RSI"].iloc[-1]

        # Convert Series to scalar if needed
        if isinstance(prev_rsi, pd.Series):
            prev_rsi = prev_rsi.item()
        if isinstance(curr_rsi, pd.Series):
            curr_rsi = curr_rsi.item()

        if prev_rsi < LOW_LINE and curr_rsi > LOW_LINE:
            signal_date = df_daily.index[-1].date()
            # Record signal for ranking
            signals.append({
                "symbol": symbol,
                "weekly_rsi": last_weekly_rsi,
                "prev_rsi": prev_rsi,
                "curr_rsi": curr_rsi,
                "date": signal_date
            })
            print(f"✓ Signal found: {symbol}")
        
        processed += 1

    except Exception as e:
        # Only show error if it's not a typical "no data" error
        if "No data found" not in str(e) and "possibly delisted" not in str(e):
            print(f"{symbol}: ERROR ({e})")
        skipped += 1

# -----------------------------
# OUTPUT: Ranked + Color-coded
# -----------------------------
print(f"\n--- Scan Summary ---")
print(f"Processed: {processed} symbols")
print(f"Skipped: {skipped} symbols")
print(f"Signals found: {len(signals)}")

if not signals:
    print("\nNo BUY signals today.")
else:
    # Rank by lowest weekly RSI (strongest oversold first)
    signals_sorted = sorted(signals, key=lambda x: x["weekly_rsi"])
    print("\n" + "="*80)
    print("BUY SIGNALS (Ranked by Weekly RSI strength):")
    print("="*80 + "\n")
    for s in signals_sorted:
        color = "green" if s["weekly_rsi"] < 35 else "yellow"
        print(colored(
            f"BUY: {s['symbol']:<8}  Weekly RSI: {s['weekly_rsi']:.2f}  "
            f"Prev Daily RSI: {s['prev_rsi']:.2f}  Curr Daily RSI: {s['curr_rsi']:.2f}  "
            f"Date: {s['date']}",
            color
        ))

print("\nScan complete.\n")