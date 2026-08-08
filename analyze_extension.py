import pandas as pd

# ==========================================================
# LOAD BACKTEST
# ==========================================================

df = pd.read_csv(
    "backtest.csv"
)

# ==========================================================
# CREATE EXTENSION GROUPS
# ==========================================================

def extension_bucket(x):

    if x < 5:

        return "0-5%"

    elif x < 10:

        return "5-10%"

    elif x < 15:

        return "10-15%"

    elif x < 20:

        return "15-20%"

    else:

        return "20%+"

df["extension_group"] = (
    df["distance_50ema"]
    .apply(extension_bucket)
)

# ==========================================================
# ANALYSIS
# ==========================================================

summary = (

    df.groupby(
        "extension_group"
    )

    .agg(

        trades=("r", "count"),

        avg_r=("r", "mean"),

        win_rate=(

            "result",

            lambda x:
            (
                x == "WIN"
            ).mean() * 100

        )

    )

)

summary["avg_r"] = (
    summary["avg_r"]
    .round(2)
)

summary["win_rate"] = (
    summary["win_rate"]
    .round(2)
)

print()

print("=" * 60)

print(
    "DISTANCE FROM 50 EMA ANALYSIS"
)

print("=" * 60)

print(summary)

print()
