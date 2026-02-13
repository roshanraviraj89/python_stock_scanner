import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
warnings.filterwarnings('ignore')

# ==========================================================
# BACKTESTING CONFIGURATION
# ==========================================================
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]

# Backtest parameters
BACKTEST_START_DATE = "2022-01-01"  # Start date for backtest
BACKTEST_END_DATE = "2024-12-31"    # End date for backtest
INITIAL_CAPITAL = 100000  # Starting capital
POSITION_SIZE_PCT = 0.1  # 10% of capital per trade
MAX_POSITIONS = 5  # Maximum concurrent positions
COMMISSION = 0.001  # 0.1% commission per trade

# Supertrend parameters
ATR_PERIOD = 10
ATR_MULTIPLIER = 3.0
USE_ATR = True

# Risk management
USE_STOP_LOSS = True
STOP_LOSS_ATR_MULTIPLIER = 1.0  # Stop loss at 1x ATR
USE_TRAILING_STOP = True
TRAILING_STOP_ATR_MULTIPLIER = 2.0  # Trailing stop at 2x ATR
USE_PROFIT_TARGET = True
PROFIT_TARGET_RR = 2.0  # 2:1 Risk/Reward ratio

# ==========================================================
# LOAD SYMBOLS
# ==========================================================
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
        except FileNotFoundError:
            print(f"Warning: {file} not found, skipping...")
    
    return list(set([s.upper() for s in symbols if s and len(s) > 0]))


class SupertrendBacktester:
    """
    Comprehensive backtesting engine for Supertrend strategy
    """
    
    def __init__(self, atr_period=10, atr_multiplier=3.0, use_atr=True):
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_atr = use_atr
        self.trades = []
        self.equity_curve = []
        self.daily_returns = []
    
    def normalize_dataframe(self, df):
        """Normalize DataFrame to handle MultiIndex columns"""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        return df
    
    def calculate_atr(self, df):
        """Calculate Average True Range"""
        high = df['High'].values
        low = df['Low'].values
        close = df['Close'].values
        
        tr = np.zeros(len(df))
        for i in range(1, len(df)):
            hl = high[i] - low[i]
            hc = abs(high[i] - close[i-1])
            lc = abs(low[i] - close[i-1])
            tr[i] = max(hl, hc, lc)
        
        tr[0] = high[0] - low[0]
        atr = pd.Series(tr, index=df.index).rolling(window=self.atr_period).mean()
        return atr
    
    def calculate_supertrend(self, df):
        """Calculate Supertrend indicator"""
        df = df.copy()
        df = self.normalize_dataframe(df)
        
        src = (df['High'] + df['Low']) / 2
        atr = self.calculate_atr(df)
        
        up = src - (self.atr_multiplier * atr)
        dn = src + (self.atr_multiplier * atr)
        
        up_values = up.values.copy()
        dn_values = dn.values.copy()
        trend = np.ones(len(df), dtype=int)
        supertrend = np.zeros(len(df))
        
        close_values = df['Close'].values
        
        for i in range(1, len(df)):
            if close_values[i-1] > up_values[i-1]:
                up_values[i] = max(up_values[i], up_values[i-1])
            
            if close_values[i-1] < dn_values[i-1]:
                dn_values[i] = min(dn_values[i], dn_values[i-1])
            
            if trend[i-1] == -1 and close_values[i] > dn_values[i-1]:
                trend[i] = 1
            elif trend[i-1] == 1 and close_values[i] < up_values[i-1]:
                trend[i] = -1
            else:
                trend[i] = trend[i-1]
            
            if trend[i] == 1:
                supertrend[i] = up_values[i]
            else:
                supertrend[i] = dn_values[i]
        
        df['up'] = up_values
        df['dn'] = dn_values
        df['trend'] = trend
        df['supertrend'] = supertrend
        df['atr'] = atr
        
        # Generate signals
        df['buy_signal'] = False
        df['sell_signal'] = False
        
        for i in range(1, len(df)):
            if trend[i] == 1 and trend[i-1] == -1:
                df.iloc[i, df.columns.get_loc('buy_signal')] = True
            elif trend[i] == -1 and trend[i-1] == 1:
                df.iloc[i, df.columns.get_loc('sell_signal')] = True
        
        return df
    
    def backtest_symbol(self, ticker, start_date, end_date):
        """Backtest a single symbol"""
        try:
            # Download data
            df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)
            
            if df.empty or len(df) < 50:
                return None
            
            # Calculate Supertrend
            df = self.calculate_supertrend(df)
            
            # Initialize position tracking
            position = None
            symbol_trades = []
            
            for i in range(self.atr_period + 1, len(df)):
                current_date = df.index[i]
                current_price = df['Close'].iloc[i]
                current_atr = df['atr'].iloc[i]
                
                # Check for exit conditions if in position
                if position:
                    exit_triggered = False
                    exit_reason = None
                    exit_price = current_price
                    
                    # 1. Supertrend sell signal
                    if df['sell_signal'].iloc[i]:
                        exit_triggered = True
                        exit_reason = 'Supertrend SELL signal'
                    
                    # 2. Stop loss
                    elif USE_STOP_LOSS and current_price <= position['stop_loss']:
                        exit_triggered = True
                        exit_reason = 'Stop Loss'
                        exit_price = position['stop_loss']
                    
                    # 3. Profit target
                    elif USE_PROFIT_TARGET and current_price >= position['profit_target']:
                        exit_triggered = True
                        exit_reason = 'Profit Target'
                        exit_price = position['profit_target']
                    
                    # 4. Update trailing stop
                    elif USE_TRAILING_STOP:
                        new_trailing_stop = current_price - (TRAILING_STOP_ATR_MULTIPLIER * current_atr)
                        if new_trailing_stop > position['stop_loss']:
                            position['stop_loss'] = new_trailing_stop
                        
                        if current_price <= position['stop_loss']:
                            exit_triggered = True
                            exit_reason = 'Trailing Stop'
                            exit_price = position['stop_loss']
                    
                    # Exit position if triggered
                    if exit_triggered:
                        profit_loss = (exit_price - position['entry_price']) * position['shares']
                        profit_loss_pct = ((exit_price - position['entry_price']) / position['entry_price']) * 100
                        
                        # Account for commission
                        commission_cost = (position['entry_price'] * position['shares'] * COMMISSION) + \
                                        (exit_price * position['shares'] * COMMISSION)
                        profit_loss -= commission_cost
                        
                        trade = {
                            'ticker': ticker,
                            'entry_date': position['entry_date'],
                            'entry_price': position['entry_price'],
                            'exit_date': current_date,
                            'exit_price': exit_price,
                            'shares': position['shares'],
                            'position_value': position['entry_price'] * position['shares'],
                            'profit_loss': profit_loss,
                            'profit_loss_pct': profit_loss_pct,
                            'holding_days': (current_date - position['entry_date']).days,
                            'exit_reason': exit_reason,
                            'max_favorable_excursion': position['max_favorable_excursion'],
                            'max_adverse_excursion': position['max_adverse_excursion']
                        }
                        
                        symbol_trades.append(trade)
                        position = None
                
                # Check for entry signal (only if not in position)
                if not position and df['buy_signal'].iloc[i]:
                    # Calculate position size
                    capital_to_use = INITIAL_CAPITAL * POSITION_SIZE_PCT
                    shares = int(capital_to_use / current_price)
                    
                    if shares > 0:
                        # Calculate stop loss and profit target
                        stop_loss = current_price - (STOP_LOSS_ATR_MULTIPLIER * current_atr)
                        risk_per_share = current_price - stop_loss
                        profit_target = current_price + (risk_per_share * PROFIT_TARGET_RR)
                        
                        position = {
                            'entry_date': current_date,
                            'entry_price': current_price,
                            'shares': shares,
                            'stop_loss': stop_loss,
                            'profit_target': profit_target,
                            'max_favorable_excursion': 0,
                            'max_adverse_excursion': 0
                        }
                
                # Update max favorable/adverse excursion
                if position:
                    move_pct = ((current_price - position['entry_price']) / position['entry_price']) * 100
                    position['max_favorable_excursion'] = max(position['max_favorable_excursion'], move_pct)
                    position['max_adverse_excursion'] = min(position['max_adverse_excursion'], move_pct)
            
            return symbol_trades
            
        except Exception as e:
            print(f"Error backtesting {ticker}: {str(e)}")
            return None
    
    def run_backtest(self, tickers, start_date, end_date):
        """Run backtest on all symbols"""
        print(f"\n{'='*80}")
        print(f"BACKTESTING SUPERTREND STRATEGY")
        print(f"Period: {start_date} to {end_date}")
        print(f"Symbols: {len(tickers)}")
        print(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
        print(f"{'='*80}\n")
        
        all_trades = []
        
        for idx, ticker in enumerate(tickers, 1):
            print(f"[{idx}/{len(tickers)}] Backtesting {ticker}...", end=' ')
            
            trades = self.backtest_symbol(ticker, start_date, end_date)
            
            if trades:
                all_trades.extend(trades)
                print(f"✅ {len(trades)} trades")
            else:
                print("⚪ No trades")
        
        self.trades = all_trades
        return all_trades
    
    def calculate_metrics(self):
        """Calculate performance metrics"""
        if not self.trades:
            print("No trades to analyze")
            return None
        
        df_trades = pd.DataFrame(self.trades)
        
        # Basic metrics
        total_trades = len(df_trades)
        winning_trades = len(df_trades[df_trades['profit_loss'] > 0])
        losing_trades = len(df_trades[df_trades['profit_loss'] < 0])
        breakeven_trades = len(df_trades[df_trades['profit_loss'] == 0])
        
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        total_profit = df_trades['profit_loss'].sum()
        total_return_pct = (total_profit / INITIAL_CAPITAL) * 100
        
        avg_profit = df_trades[df_trades['profit_loss'] > 0]['profit_loss'].mean() if winning_trades > 0 else 0
        avg_loss = df_trades[df_trades['profit_loss'] < 0]['profit_loss'].mean() if losing_trades > 0 else 0
        
        profit_factor = abs(df_trades[df_trades['profit_loss'] > 0]['profit_loss'].sum() / 
                           df_trades[df_trades['profit_loss'] < 0]['profit_loss'].sum()) if losing_trades > 0 else float('inf')
        
        avg_holding_days = df_trades['holding_days'].mean()
        
        # Calculate Sharpe Ratio (simplified)
        returns = df_trades['profit_loss_pct'].values
        sharpe_ratio = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else 0
        
        # Max drawdown
        df_trades = df_trades.sort_values('exit_date')
        df_trades['cumulative_pl'] = df_trades['profit_loss'].cumsum()
        df_trades['cumulative_equity'] = INITIAL_CAPITAL + df_trades['cumulative_pl']
        df_trades['running_max'] = df_trades['cumulative_equity'].cummax()
        df_trades['drawdown'] = df_trades['cumulative_equity'] - df_trades['running_max']
        df_trades['drawdown_pct'] = (df_trades['drawdown'] / df_trades['running_max']) * 100
        
        max_drawdown = df_trades['drawdown'].min()
        max_drawdown_pct = df_trades['drawdown_pct'].min()
        
        # Best and worst trades
        best_trade = df_trades.loc[df_trades['profit_loss'].idxmax()] if total_trades > 0 else None
        worst_trade = df_trades.loc[df_trades['profit_loss'].idxmin()] if total_trades > 0 else None
        
        # Consecutive wins/losses
        df_trades['win'] = df_trades['profit_loss'] > 0
        df_trades['streak'] = (df_trades['win'] != df_trades['win'].shift()).cumsum()
        win_streaks = df_trades[df_trades['win']].groupby('streak').size()
        loss_streaks = df_trades[~df_trades['win']].groupby('streak').size()
        
        max_consecutive_wins = win_streaks.max() if len(win_streaks) > 0 else 0
        max_consecutive_losses = loss_streaks.max() if len(loss_streaks) > 0 else 0
        
        # Average MFE and MAE
        avg_mfe = df_trades['max_favorable_excursion'].mean()
        avg_mae = df_trades['max_adverse_excursion'].mean()
        
        metrics = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
            'breakeven_trades': breakeven_trades,
            'win_rate': win_rate,
            'total_profit': total_profit,
            'total_return_pct': total_return_pct,
            'avg_profit': avg_profit,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor,
            'avg_holding_days': avg_holding_days,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown_pct,
            'best_trade': best_trade,
            'worst_trade': worst_trade,
            'max_consecutive_wins': max_consecutive_wins,
            'max_consecutive_losses': max_consecutive_losses,
            'avg_mfe': avg_mfe,
            'avg_mae': avg_mae,
            'final_equity': INITIAL_CAPITAL + total_profit
        }
        
        return metrics, df_trades
    
    def print_results(self, metrics, df_trades):
        """Print detailed backtest results"""
        print(f"\n{'='*80}")
        print("BACKTEST RESULTS")
        print(f"{'='*80}\n")
        
        # Performance Summary
        print("📊 PERFORMANCE SUMMARY")
        print("-" * 80)
        summary_data = [
            ["Initial Capital", f"${INITIAL_CAPITAL:,.2f}"],
            ["Final Equity", f"${metrics['final_equity']:,.2f}"],
            ["Total Profit/Loss", f"${metrics['total_profit']:,.2f}"],
            ["Total Return", f"{metrics['total_return_pct']:.2f}%"],
            ["", ""],
            ["Total Trades", metrics['total_trades']],
            ["Winning Trades", f"{metrics['winning_trades']} ({metrics['win_rate']:.2f}%)"],
            ["Losing Trades", f"{metrics['losing_trades']}"],
            ["Breakeven Trades", f"{metrics['breakeven_trades']}"],
            ["", ""],
            ["Average Profit per Win", f"${metrics['avg_profit']:,.2f}"],
            ["Average Loss per Loss", f"${metrics['avg_loss']:,.2f}"],
            ["Profit Factor", f"{metrics['profit_factor']:.2f}"],
            ["", ""],
            ["Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}"],
            ["Max Drawdown", f"${metrics['max_drawdown']:,.2f} ({metrics['max_drawdown_pct']:.2f}%)"],
            ["Avg Holding Period", f"{metrics['avg_holding_days']:.1f} days"],
            ["", ""],
            ["Max Consecutive Wins", metrics['max_consecutive_wins']],
            ["Max Consecutive Losses", metrics['max_consecutive_losses']],
            ["Avg Max Favorable Excursion", f"{metrics['avg_mfe']:.2f}%"],
            ["Avg Max Adverse Excursion", f"{metrics['avg_mae']:.2f}%"],
        ]
        print(tabulate(summary_data, tablefmt="simple"))
        
        # Best and Worst Trades
        print(f"\n{'='*80}")
        print("🏆 BEST TRADE")
        print("-" * 80)
        best = metrics['best_trade']
        print(f"Ticker: {best['ticker']}")
        print(f"Entry: {best['entry_date'].strftime('%Y-%m-%d')} @ ${best['entry_price']:.2f}")
        print(f"Exit: {best['exit_date'].strftime('%Y-%m-%d')} @ ${best['exit_price']:.2f}")
        print(f"Profit: ${best['profit_loss']:,.2f} ({best['profit_loss_pct']:.2f}%)")
        print(f"Holding Period: {best['holding_days']} days")
        
        print(f"\n{'='*80}")
        print("💔 WORST TRADE")
        print("-" * 80)
        worst = metrics['worst_trade']
        print(f"Ticker: {worst['ticker']}")
        print(f"Entry: {worst['entry_date'].strftime('%Y-%m-%d')} @ ${worst['entry_price']:.2f}")
        print(f"Exit: {worst['exit_date'].strftime('%Y-%m-%d')} @ ${worst['exit_price']:.2f}")
        print(f"Loss: ${worst['profit_loss']:,.2f} ({worst['profit_loss_pct']:.2f}%)")
        print(f"Holding Period: {worst['holding_days']} days")
        
        # Trade distribution by ticker
        print(f"\n{'='*80}")
        print("📈 TRADES BY SYMBOL")
        print("-" * 80)
        ticker_stats = df_trades.groupby('ticker').agg({
            'profit_loss': ['count', 'sum', 'mean'],
            'profit_loss_pct': 'mean'
        }).round(2)
        ticker_stats.columns = ['Trades', 'Total P/L', 'Avg P/L', 'Avg %']
        ticker_stats = ticker_stats.sort_values('Total P/L', ascending=False).head(10)
        print(ticker_stats.to_string())
        
        # Exit reasons
        print(f"\n{'='*80}")
        print("🚪 EXIT REASONS")
        print("-" * 80)
        exit_reasons = df_trades.groupby('exit_reason').agg({
            'profit_loss': ['count', 'sum', 'mean']
        }).round(2)
        exit_reasons.columns = ['Count', 'Total P/L', 'Avg P/L']
        print(exit_reasons.to_string())
        
        print(f"\n{'='*80}\n")
    
    def plot_results(self, df_trades):
        """Create visualization plots"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Supertrend Strategy Backtest Results', fontsize=16, fontweight='bold')
        
        # 1. Equity Curve
        df_trades_sorted = df_trades.sort_values('exit_date')
        df_trades_sorted['cumulative_pl'] = df_trades_sorted['profit_loss'].cumsum()
        df_trades_sorted['equity'] = INITIAL_CAPITAL + df_trades_sorted['cumulative_pl']
        
        axes[0, 0].plot(df_trades_sorted['exit_date'], df_trades_sorted['equity'], linewidth=2, color='#2E86AB')
        axes[0, 0].axhline(y=INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5)
        axes[0, 0].set_title('Equity Curve', fontweight='bold')
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Equity ($)')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # 2. Drawdown
        df_trades_sorted['running_max'] = df_trades_sorted['equity'].cummax()
        df_trades_sorted['drawdown_pct'] = ((df_trades_sorted['equity'] - df_trades_sorted['running_max']) / 
                                            df_trades_sorted['running_max']) * 100
        
        axes[0, 1].fill_between(df_trades_sorted['exit_date'], df_trades_sorted['drawdown_pct'], 0, 
                                color='#A23B72', alpha=0.6)
        axes[0, 1].set_title('Drawdown %', fontweight='bold')
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Drawdown (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Trade Distribution
        profit_trades = df_trades[df_trades['profit_loss'] > 0]['profit_loss_pct']
        loss_trades = df_trades[df_trades['profit_loss'] < 0]['profit_loss_pct']
        
        axes[1, 0].hist([profit_trades, loss_trades], bins=30, label=['Wins', 'Losses'], 
                       color=['#06A77D', '#D00000'], alpha=0.7)
        axes[1, 0].set_title('Trade Distribution', fontweight='bold')
        axes[1, 0].set_xlabel('Return (%)')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Monthly Returns
        df_trades_sorted['year_month'] = df_trades_sorted['exit_date'].dt.to_period('M')
        monthly_returns = df_trades_sorted.groupby('year_month')['profit_loss'].sum()
        
        colors = ['#06A77D' if x > 0 else '#D00000' for x in monthly_returns]
        axes[1, 1].bar(range(len(monthly_returns)), monthly_returns, color=colors, alpha=0.7)
        axes[1, 1].set_title('Monthly P&L', fontweight='bold')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_ylabel('Profit/Loss ($)')
        axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        axes[1, 1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # Rotate x labels
        if len(monthly_returns) > 12:
            axes[1, 1].set_xticks(range(0, len(monthly_returns), 3))
            axes[1, 1].set_xticklabels([str(monthly_returns.index[i]) for i in range(0, len(monthly_returns), 3)], 
                                      rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'backtest_results_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Chart saved to: {filename}")
        
        plt.show()


# ==========================================================
# MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":
    
    print(f"\n{'='*80}")
    print(f"SUPERTREND STRATEGY BACKTESTER")
    print(f"{'='*80}\n")
    
    # Load symbols
    print("Loading symbols...")
    SYMBOLS = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    
    if not SYMBOLS:
        print("❌ No symbols loaded. Please check your CSV files.")
        exit()
    
    # Limit to first 20 symbols for faster testing (remove this for full backtest)
    # SYMBOLS = SYMBOLS[:20]  # Comment out for full backtest
    
    print(f"Loaded {len(SYMBOLS)} symbols\n")
    
    # Initialize backtester
    backtester = SupertrendBacktester(
        atr_period=ATR_PERIOD,
        atr_multiplier=ATR_MULTIPLIER,
        use_atr=USE_ATR
    )
    
    # Run backtest
    trades = backtester.run_backtest(
        tickers=SYMBOLS,
        start_date=BACKTEST_START_DATE,
        end_date=BACKTEST_END_DATE
    )
    
    if not trades:
        print("\n❌ No trades generated during backtest period")
        exit()
    
    # Calculate metrics
    print(f"\n{'='*80}")
    print("Calculating performance metrics...")
    print(f"{'='*80}\n")
    
    metrics, df_trades = backtester.calculate_metrics()
    
    # Print results
    backtester.print_results(metrics, df_trades)
    
    # Save detailed trade log
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    trades_file = f'backtest_trades_{timestamp}.csv'
    df_trades.to_csv(trades_file, index=False)
    print(f"✅ Detailed trade log saved to: {trades_file}")
    
    # Create visualizations
    print("\n📊 Generating charts...")
    backtester.plot_results(df_trades)
    
    # Summary report
    print(f"\n{'='*80}")
    print("BACKTEST SUMMARY")
    print(f"{'='*80}")
    print(f"Period: {BACKTEST_START_DATE} to {BACKTEST_END_DATE}")
    print(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    print(f"Final Equity: ${metrics['final_equity']:,.2f}")
    print(f"Total Return: {metrics['total_return_pct']:.2f}%")
    print(f"Win Rate: {metrics['win_rate']:.2f}%")
    print(f"Profit Factor: {metrics['profit_factor']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown_pct']:.2f}%")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    
    # Performance grade
    print(f"\n{'='*80}")
    if metrics['total_return_pct'] > 20 and metrics['win_rate'] > 50 and metrics['profit_factor'] > 1.5:
        print("🏆 STRATEGY GRADE: EXCELLENT")
        print("This strategy shows strong profitability and risk-adjusted returns!")
    elif metrics['total_return_pct'] > 10 and metrics['win_rate'] > 45:
        print("✅ STRATEGY GRADE: GOOD")
        print("This strategy shows positive results but could be optimized.")
    elif metrics['total_return_pct'] > 0:
        print("⚠️  STRATEGY GRADE: MODERATE")
        print("Strategy is profitable but needs improvement.")
    else:
        print("❌ STRATEGY GRADE: POOR")
        print("Strategy needs significant revision or different parameters.")
    
    print(f"{'='*80}\n")
    
    # Optimization suggestions
    print("💡 OPTIMIZATION SUGGESTIONS:")
    print("-" * 80)
    
    if metrics['win_rate'] < 45:
        print("• Win rate is low - consider tightening entry conditions or adding filters")
    
    if metrics['profit_factor'] < 1.5:
        print("• Profit factor is low - improve risk/reward ratio or exit strategy")
    
    if abs(metrics['max_drawdown_pct']) > 20:
        print("• High drawdown - implement better position sizing or risk management")
    
    if metrics['avg_holding_days'] < 3:
        print("• Very short holding periods - consider if commissions are eating profits")
    
    if metrics['avg_mae'] < -5:
        print("• High adverse excursion - consider tighter stops or better entry timing")
    
    print(f"\n{'='*80}\n")