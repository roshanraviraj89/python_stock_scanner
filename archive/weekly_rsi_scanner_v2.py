import yfinance as yf
import pandas as pd
import numpy as np

# ==========================================================
# SETTINGS (match TradingView defaults)
# ==========================================================
RSI_LENGTH = 14
LOW_LINE = 30

#SYMBOLS = []
files = [
    "symbols_large_cap_stocks.csv",
    "symbols_top_etfs.csv"
]

SYMBOLS = []

for file in files:
    df = pd.read_csv(file)
    SYMBOLS.extend(df["symbol"].tolist())

SYMBOLS = list(set(SYMBOLS))  # remove duplicates


# ==========================================================
# Wilder's RMA (Pine Script equivalent, safe version)
# ==========================================================
def rma(series, length):
    rma_series = pd.Series(index=series.index, dtype="float64")

    # First value after enough data = SMA
    rma_series.iloc[:length] = np.nan
    rma_series.iloc[length] = series.iloc[:length].mean()

    # Wilder smoothing
    for i in range(length + 1, len(series)):
        rma_series.iloc[i] = (
            (rma_series.iloc[i - 1] * (length - 1) + series.iloc[i])
            / length
        )

    return rma_series

# ==========================================================
# RSI calculation (TradingView logic)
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
print("WEEKLY RSI BUY SIGNALS (Cross Above 30)")
print("Indicator: CM_Ultimate_RSI_MTF (Weekly)")
print("=========================================\n")

signals_found = False

for symbol in SYMBOLS:
    try:
        # Download daily data
        df = yf.download(
            symbol,
            period="3y",
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        if df.empty or len(df) < 100:
            continue

        # Convert daily → weekly (Friday close)
        weekly = df.resample("W-FRI").last()

        # Calculate RSI
        weekly["RSI"] = calculate_rsi(weekly["Close"], RSI_LENGTH)

        # Last two RSI values
        prev_rsi = weekly["RSI"].iloc[-2]
        curr_rsi = weekly["RSI"].iloc[-1]

        # TradingView BUY logic
        if prev_rsi < LOW_LINE and curr_rsi > LOW_LINE:
            signal_date = weekly.index[-1].date()
            signals_found = True

            print(
                f"{symbol:<8}  "
                f"PREV_RSI: {prev_rsi:.2f}  "
                f"RSI: {curr_rsi:.2f}  "
                f"DATE: {signal_date}"
            )

    except Exception as e:
        print(f"{symbol}: ERROR ({e})")

if not signals_found:
    print("No BUY signals this week.")

print("\nScan complete.\n")
