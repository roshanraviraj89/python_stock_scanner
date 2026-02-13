import pandas as pd
import numpy as np
from itertools import product
import warnings
warnings.filterwarnings('ignore')

# Import the backtester
from backtest_supertrend import SupertrendBacktester, load_symbols_from_csv

# ==========================================================
# OPTIMIZATION CONFIGURATION
# ==========================================================
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]
BACKTEST_START_DATE = "2022-01-01"
BACKTEST_END_DATE = "2024-12-31"
INITIAL_CAPITAL = 100000

# Parameters to test
ATR_PERIODS = [7, 10, 14]
ATR_MULTIPLIERS = [2.0, 2.5, 3.0, 3.5, 4.0]
STOP_LOSS_MULTIPLIERS = [0.5, 1.0, 1.5, 2.0]

def optimize_parameters(symbols):
    """Find optimal parameters"""
    
    results = []
    total_combinations = len(ATR_PERIODS) * len(ATR_MULTIPLIERS) * len(STOP_LOSS_MULTIPLIERS)
    current = 0
    
    print(f"\n{'='*80}")
    print(f"PARAMETER OPTIMIZATION")
    print(f"Testing {total_combinations} parameter combinations...")
    print(f"{'='*80}\n")
    
    for atr_period, atr_mult, stop_mult in product(ATR_PERIODS, ATR_MULTIPLIERS, STOP_LOSS_MULTIPLIERS):
        current += 1
        print(f"[{current}/{total_combinations}] Testing ATR={atr_period}, Mult={atr_mult}, Stop={stop_mult}...", end=' ')
        
        try:
            backtester = SupertrendBacktester(
                atr_period=atr_period,
                atr_multiplier=atr_mult,
                use_atr=True
            )
            
            # Run quick backtest
            trades = backtester.run_backtest(
                tickers=symbols[:20],  # Test on subset for speed
                start_date=BACKTEST_START_DATE,
                end_date=BACKTEST_END_DATE
            )
            
            if trades and len(trades) > 10:  # Minimum 10 trades
                metrics, _ = backtester.calculate_metrics()
                
                results.append({
                    'atr_period': atr_period,
                    'atr_multiplier': atr_mult,
                    'stop_loss_mult': stop_mult,
                    'total_return': metrics['total_return_pct'],
                    'win_rate': metrics['win_rate'],
                    'profit_factor': metrics['profit_factor'],
                    'sharpe_ratio': metrics['sharpe_ratio'],
                    'max_drawdown': metrics['max_drawdown_pct'],
                    'total_trades': metrics['total_trades'],
                    'score': (metrics['total_return_pct'] * 0.4 + 
                             metrics['win_rate'] * 0.3 + 
                             metrics['profit_factor'] * 10 * 0.3)
                })
                
                print(f"✅ Return: {metrics['total_return_pct']:.1f}%, Win Rate: {metrics['win_rate']:.1f}%")
            else:
                print("⚪ Insufficient trades")
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    # Convert to DataFrame and sort
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('score', ascending=False)
    
    # Print top 10
    print(f"\n{'='*80}")
    print("TOP 10 PARAMETER COMBINATIONS")
    print(f"{'='*80}\n")
    print(df_results.head(10).to_string(index=False))
    
    # Save results
    df_results.to_csv('optimization_results.csv', index=False)
    print(f"\n✅ Full results saved to: optimization_results.csv\n")
    
    return df_results

if __name__ == "__main__":
    symbols = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    optimize_parameters(symbols)