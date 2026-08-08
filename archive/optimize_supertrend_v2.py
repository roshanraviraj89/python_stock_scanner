import pandas as pd
import numpy as np
from itertools import product
import warnings
warnings.filterwarnings('ignore')

# You'll need to import from the improved backtester
import sys
sys.path.append('.')

# ==========================================================
# OPTIMIZATION CONFIGURATION
# ==========================================================
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]
BACKTEST_START_DATE = "2022-01-01"
BACKTEST_END_DATE = "2024-12-31"
INITIAL_CAPITAL = 100000

# Parameters to test
ATR_PERIODS = [7, 10, 14]
ATR_MULTIPLIERS = [2.5, 3.0, 3.5, 4.0]
STOP_LOSS_MULTIPLIERS = [1.0, 1.5, 2.0]
PROFIT_TARGET_RRS = [2.0, 2.5, 3.0]
TRAILING_STOP_MULTIPLIERS = [2.0, 2.5, 3.0]

# Number of stocks to test on (use subset for speed)
TEST_SUBSET_SIZE = 20

def load_symbols_from_csv(csv_files):
    symbols = []
    for file in csv_files:
        try:
            df = pd.read_csv(file)
            if 'symbol' not in df.columns:
                for col in ['Symbol', 'SYMBOL', 'ticker', 'Ticker', 'TICKER']:
                    if col in df.columns:
                        df.rename(columns={col: 'symbol'}, inplace=True)
                        break
            file_symbols = df["symbol"].dropna().astype(str).str.strip().tolist()
            symbols.extend(file_symbols)
        except:
            pass
    return list(set([s.upper() for s in symbols if s and len(s) > 0]))


def optimize_parameters(symbols):
    """Find optimal parameters through grid search"""
    
    # Import the improved backtester
    from backtest_supertrend_v2 import ImprovedSupertrendBacktester
    import backtest_supertrend_v2 as bst
    
    results = []
    total_combinations = (len(ATR_PERIODS) * len(ATR_MULTIPLIERS) * 
                         len(STOP_LOSS_MULTIPLIERS) * len(PROFIT_TARGET_RRS) * 
                         len(TRAILING_STOP_MULTIPLIERS))
    current = 0
    
    print(f"\n{'='*80}")
    print(f"IMPROVED PARAMETER OPTIMIZATION")
    print(f"Testing {total_combinations} parameter combinations...")
    print(f"Testing on {min(TEST_SUBSET_SIZE, len(symbols))} symbols for speed")
    print(f"{'='*80}\n")
    
    test_symbols = symbols[:TEST_SUBSET_SIZE]
    
    for atr_period, atr_mult, stop_mult, profit_rr, trail_mult in product(
        ATR_PERIODS, ATR_MULTIPLIERS, STOP_LOSS_MULTIPLIERS, 
        PROFIT_TARGET_RRS, TRAILING_STOP_MULTIPLIERS
    ):
        current += 1
        
        # Update global parameters
        bst.ATR_PERIOD = atr_period
        bst.ATR_MULTIPLIER = atr_mult
        bst.STOP_LOSS_ATR_MULTIPLIER = stop_mult
        bst.PROFIT_TARGET_RR = profit_rr
        bst.TRAILING_STOP_ATR_MULTIPLIER = trail_mult
        
        print(f"[{current}/{total_combinations}] ATR={atr_period}, Mult={atr_mult:.1f}, " +
              f"Stop={stop_mult:.1f}, Target={profit_rr:.1f}, Trail={trail_mult:.1f}...", end=' ')
        
        try:
            backtester = ImprovedSupertrendBacktester(
                atr_period=atr_period,
                atr_multiplier=atr_mult,
                use_atr=True
            )
            
            # Run backtest
            trades = backtester.run_backtest(
                tickers=test_symbols,
                start_date=BACKTEST_START_DATE,
                end_date=BACKTEST_END_DATE
            )
            
            if trades and len(trades) > 20:  # Minimum 20 trades for statistical significance
                metrics, _ = backtester.calculate_metrics()
                
                # Calculate comprehensive score
                score = (
                    metrics['total_return_pct'] * 0.30 +      # 30% weight on returns
                    metrics['win_rate'] * 0.25 +               # 25% weight on win rate
                    metrics['profit_factor'] * 10 * 0.20 +     # 20% weight on profit factor
                    metrics['sharpe_ratio'] * 10 * 0.15 +      # 15% weight on Sharpe
                    (100 + metrics['max_drawdown_pct']) * 0.10 # 10% weight on drawdown (inverted)
                )
                
                results.append({
                    'atr_period': atr_period,
                    'atr_multiplier': atr_mult,
                    'stop_loss_mult': stop_mult,
                    'profit_target_rr': profit_rr,
                    'trailing_stop_mult': trail_mult,
                    'total_return': metrics['total_return_pct'],
                    'win_rate': metrics['win_rate'],
                    'profit_factor': metrics['profit_factor'],
                    'sharpe_ratio': metrics['sharpe_ratio'],
                    'max_drawdown': metrics['max_drawdown_pct'],
                    'expectancy': metrics['expectancy'],
                    'total_trades': metrics['total_trades'],
                    'score': score
                })
                
                print(f"✅ Return: {metrics['total_return_pct']:.1f}%, WR: {metrics['win_rate']:.1f}%, " +
                      f"PF: {metrics['profit_factor']:.2f}, Score: {score:.1f}")
            else:
                print("⚪ Insufficient trades")
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")
    
    # Convert to DataFrame and sort
    if not results:
        print("\n❌ No valid results found")
        return None
    
    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values('score', ascending=False)
    
    # Print top 20
    print(f"\n{'='*80}")
    print("TOP 20 PARAMETER COMBINATIONS")
    print(f"{'='*80}\n")
    
    # Format for better readability
    top_20 = df_results.head(20).copy()
    top_20['return'] = top_20['total_return'].map('{:.2f}%'.format)
    top_20['win%'] = top_20['win_rate'].map('{:.1f}%'.format)
    top_20['pf'] = top_20['profit_factor'].map('{:.2f}'.format)
    top_20['sharpe'] = top_20['sharpe_ratio'].map('{:.2f}'.format)
    top_20['dd%'] = top_20['max_drawdown'].map('{:.2f}%'.format)
    top_20['expect'] = top_20['expectancy'].map('${:.2f}'.format)
    top_20['score'] = top_20['score'].map('{:.1f}'.format)
    
    display_cols = ['atr_period', 'atr_multiplier', 'stop_loss_mult', 'profit_target_rr', 
                    'trailing_stop_mult', 'return', 'win%', 'pf', 'sharpe', 'dd%', 
                    'expect', 'total_trades', 'score']
    
    print(top_20[display_cols].to_string(index=False))
    
    # Save results
    timestamp = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
    results_file = f'optimization_results_improved_{timestamp}.csv'
    df_results.to_csv(results_file, index=False)
    print(f"\n✅ Full results saved to: {results_file}\n")
    
    # Print best combination details
    best = df_results.iloc[0]
    print(f"{'='*80}")
    print("🏆 BEST PARAMETER COMBINATION")
    print(f"{'='*80}")
    print(f"ATR Period: {best['atr_period']}")
    print(f"ATR Multiplier: {best['atr_multiplier']:.1f}")
    print(f"Stop Loss Multiplier: {best['stop_loss_mult']:.1f}x ATR")
    print(f"Profit Target R/R: {best['profit_target_rr']:.1f}:1")
    print(f"Trailing Stop Multiplier: {best['trailing_stop_mult']:.1f}x ATR")
    print(f"\nExpected Performance:")
    print(f"  Total Return: {best['total_return']:.2f}%")
    print(f"  Win Rate: {best['win_rate']:.2f}%")
    print(f"  Profit Factor: {best['profit_factor']:.2f}")
    print(f"  Sharpe Ratio: {best['sharpe_ratio']:.2f}")
    print(f"  Max Drawdown: {best['max_drawdown']:.2f}%")
    print(f"  Expectancy: ${best['expectancy']:.2f} per trade")
    print(f"  Score: {best['score']:.2f}")
    print(f"{'='*80}\n")
    
    # Generate code to use best parameters
    print("📋 COPY THIS TO YOUR BACKTEST SCRIPT:")
    print("-" * 80)
    print(f"ATR_PERIOD = {int(best['atr_period'])}")
    print(f"ATR_MULTIPLIER = {best['atr_multiplier']:.1f}")
    print(f"STOP_LOSS_ATR_MULTIPLIER = {best['stop_loss_mult']:.1f}")
    print(f"PROFIT_TARGET_RR = {best['profit_target_rr']:.1f}")
    print(f"TRAILING_STOP_ATR_MULTIPLIER = {best['trailing_stop_mult']:.1f}")
    print("-" * 80 + "\n")
    
    return df_results


def compare_parameter_impact(df_results):
    """Analyze which parameters have the most impact"""
    
    if df_results is None or len(df_results) == 0:
        return
    
    print(f"\n{'='*80}")
    print("📊 PARAMETER IMPACT ANALYSIS")
    print(f"{'='*80}\n")
    
    # ATR Period impact
    print("ATR Period Impact:")
    atr_impact = df_results.groupby('atr_period').agg({
        'total_return': 'mean',
        'win_rate': 'mean',
        'profit_factor': 'mean',
        'score': 'mean'
    }).round(2)
    print(atr_impact.to_string())
    print()
    
    # ATR Multiplier impact
    print("ATR Multiplier Impact:")
    mult_impact = df_results.groupby('atr_multiplier').agg({
        'total_return': 'mean',
        'win_rate': 'mean',
        'profit_factor': 'mean',
        'score': 'mean'
    }).round(2)
    print(mult_impact.to_string())
    print()
    
    # Stop Loss impact
    print("Stop Loss Multiplier Impact:")
    stop_impact = df_results.groupby('stop_loss_mult').agg({
        'total_return': 'mean',
        'win_rate': 'mean',
        'profit_factor': 'mean',
        'score': 'mean'
    }).round(2)
    print(stop_impact.to_string())
    print()
    
    # Profit Target impact
    print("Profit Target R/R Impact:")
    target_impact = df_results.groupby('profit_target_rr').agg({
        'total_return': 'mean',
        'win_rate': 'mean',
        'profit_factor': 'mean',
        'score': 'mean'
    }).round(2)
    print(target_impact.to_string())
    print()
    
    print(f"{'='*80}\n")


if __name__ == "__main__":
    
    print("Loading symbols...")
    symbols = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    
    if not symbols:
        print("❌ No symbols loaded")
        exit()
    
    print(f"Loaded {len(symbols)} symbols\n")
    
    # Run optimization
    results_df = optimize_parameters(symbols)
    
    # Analyze parameter impact
    if results_df is not None:
        compare_parameter_impact(results_df)