import pandas as pd
import yfinance as yf

from volume_profile_scanner import (
    scan_symbol,
    VP_LOOKBACK
)

# ==========================================================
# LOAD SYMBOLS
# ==========================================================

def load_symbols():

    symbols = []

    csv_files = [

        "symbols_large_cap_stocks.csv",

        "symbols_top_etfs.csv"

    ]

    for csv_file in csv_files:

        try:

            df = pd.read_csv(
                csv_file
            )

            symbols.extend(

                df["symbol"]
                .dropna()
                .tolist()

            )

        except Exception as e:

            print(
                f"Failed loading {csv_file}: {e}"
            )

    symbols = sorted(
        list(set(symbols))
    )

    return symbols


# ==========================================================
# DOWNLOAD STOCK
# ==========================================================

def download_stock(
        ticker,
        period="5y"):

    df = yf.download(
        ticker,
        period=period,
        progress=False
    )

    if isinstance(
            df.columns,
            pd.MultiIndex):

        df.columns = (
            df.columns
            .get_level_values(0)
        )

    return df


# ==========================================================
# SIMULATE TRADE
# ==========================================================

def simulate_trade(

        df,

        signal_idx,

        entry,

        stop,

        target,

        max_holding_days=20):

    future = df.iloc[
        signal_idx + 1:
        signal_idx + 1 + max_holding_days
    ]

    if len(future) == 0:

        return {
            "result": "OPEN",
            "exit_price": entry
        }

    for _, row in future.iterrows():

        if (
            row["Low"] <= stop
            and
            row["High"] >= target
        ):

            return {
                "result": "AMBIGUOUS",
                "exit_price": entry
            }

        if row["Low"] <= stop:

            return {
                "result": "LOSS",
                "exit_price": stop
            }

        if row["High"] >= target:

            return {
                "result": "WIN",
                "exit_price": target
            }

    return {

        "result": "OPEN",

        "exit_price":
            future["Close"].iloc[-1]
    }


# ==========================================================
# HISTORICAL SCAN
# ==========================================================

def generate_historical_signal(

        df_slice,

        spy_slice):

    try:

        return scan_symbol(

            "TEST",

            df_slice,

            spy_slice
        )

    except Exception:

        return None


# ==========================================================
# BACKTEST SYMBOL
# ==========================================================

def backtest_symbol(

        ticker,

        df,

        spy_df):

    trades = []

    start_bar = max(
        VP_LOOKBACK,
        250
    )

    for i in range(

            start_bar,

            len(df) - 20):

        historical_df = (
            df.iloc[:i]
            .copy()
        )

        # ----------------------------------
        # FIX LOOK-AHEAD BIAS
        # ----------------------------------

        spy_slice = (
            spy_df.iloc[:i]
            .copy()
        )

        result = generate_historical_signal(

            historical_df,

            spy_slice
        )

        if result is None:

            continue

        score = result["score"]

        if score < 75:

            continue

        trade = result["trade"]

        outcome = simulate_trade(

            df,

            i,

            trade["entry"],

            trade["stop"],

            trade["target1"]
        )

        risk = (

            trade["entry"]

            -

            trade["stop"]

        )

        reward = (

            outcome["exit_price"]

            -

            trade["entry"]

        )

        r_multiple = (

            reward / risk

            if risk > 0

            else 0

        )

        trades.append({

            "ticker":
                ticker,

            "date":
                df.index[i],

            "score":
                score,
                
            "classification":
                result["classification"],
                
            "setup":
                trade["setup"],

            "distance_50ema":
                result["distance_50ema"],

            "distance_200ema":
                result["distance_200ema"],

            "signal":
                trade["signal"],

            "entry":
                trade["entry"],

            "stop":
                trade["stop"],

            "target":
                trade["target1"],

            "result":
                outcome["result"],

            "r":
                round(
                    r_multiple,
                    2
                )
        })

    return trades


# ==========================================================
# BACKTEST STATS
# ==========================================================

def calculate_backtest_stats(

        trades):

    if len(trades) == 0:

        return None

    wins = [

        t

        for t in trades

        if t["result"] == "WIN"

    ]

    losses = [

        t

        for t in trades

        if t["result"] == "LOSS"

    ]

    win_rate = (

        len(wins)

        / len(trades)

    ) * 100

    total_r = sum(

        t["r"]

        for t in trades

    )

    avg_r = (

        total_r

        / len(trades)

    )

    gross_profit = sum(

        t["r"]

        for t in wins

    )

    gross_loss = abs(

        sum(

            t["r"]

            for t in losses

        )

    )

    profit_factor = (

        gross_profit

        / gross_loss

        if gross_loss > 0

        else 999
    )

    expectancy = avg_r

    return {

        "trades":
            len(trades),

        "win_rate":
            round(
                win_rate,
                2
            ),

        "avg_r":
            round(
                avg_r,
                2
            ),

        "profit_factor":
            round(
                profit_factor,
                2
            ),

        "expectancy":
            round(
                expectancy,
                2
            )
    }


# ==========================================================
# EXPORT BACKTEST
# ==========================================================

def export_backtest(

        trades,

        filename="backtest.csv"):

    pd.DataFrame(
        trades
    ).to_csv(

        filename,

        index=False
    )

    print(
        f"Saved {filename}"
    )



# ==========================================================
# RUN BACKTEST
# ==========================================================

def run_backtest():

    print(
        "Downloading SPY..."
    )

    spy_df = download_stock(
        "SPY"
    )

    symbols = load_symbols()

    print(
        f"Loaded {len(symbols)} symbols"
    )

    all_trades = []

    for idx, ticker in enumerate(
            symbols,
            start=1):

        print(
            f"[{idx}/{len(symbols)}] "
            f"Backtesting {ticker}"
        )

        try:

            df = download_stock(
                ticker
            )

            if len(df) < 300:

                continue

            trades = backtest_symbol(

                ticker,

                df,

                spy_df
            )

            all_trades.extend(
                trades
            )

        except Exception as e:

            print(
                f"{ticker}: {e}"
            )

    stats = calculate_backtest_stats(
        all_trades
    )

    print()

    print("=" * 60)

    print(
        "PORTFOLIO BACKTEST RESULTS"
    )

    print("=" * 60)

    if stats:

        for k, v in stats.items():

            print(
                f"{k}: {v}"
            )

    export_backtest(

        all_trades,

        "backtest.csv"
    )
# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    run_backtest()
