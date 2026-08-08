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
# BACKTESTING CONFIGURATION (IMPROVED)
# ==========================================================
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]

# Backtest parameters
BACKTEST_START_DATE = "2022-01-01"
BACKTEST_END_DATE = "2024-12-31"
INITIAL_CAPITAL = 100000
POSITION_SIZE_PCT = 0.08  # Reduced from 0.10 to 0.08
MAX_POSITIONS = 5
COMMISSION = 0.001

# Supertrend parameters
ATR_PERIOD = 10
ATR_MULTIPLIER = 3.5  # Optimized from results
USE_ATR = True

# Risk management (IMPROVED)
USE_STOP_LOSS = True
STOP_LOSS_ATR_MULTIPLIER = 1.5  # Increased from 1.0 to 1.5
USE_TRAILING_STOP = True
TRAILING_STOP_ATR_MULTIPLIER = 2.5  # Increased from 2.0 to 2.5
USE_PROFIT_TARGET = True
PROFIT_TARGET_RR = 2.5  # Increased from 2.0 to 2.5
MAX_HOLDING_DAYS = 30  # New: Exit stagnant positions
MIN_PROFIT_FOR_SUPERTREND_EXIT = 0.02  # New: Only exit on signal if 2%+ profit

# Entry filters (NEW)
ENABLE_ENTRY_FILTERS = True
MIN_VOLUME_MULTIPLIER = 1.2  # Volume must be 1.2x average
MAX_RSI_FOR_ENTRY = 70  # Don't buy if RSI > 70
REQUIRE_TREND_ALIGNMENT = True  # Only buy if price > 50 MA
MAX_ATR_PCT_FOR_ENTRY = 0.08  # Skip if ATR > 8% of price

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


class ImprovedSupertrendBacktester:
    """
    Enhanced Supertrend backtester with improved exit strategy and entry filters
    """
    
    def __init__(self, atr_period=10, atr_multiplier=3.0, use_atr=True):
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_atr = use_atr
        self.trades = []
        self.filtered_entries = 0
    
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
    
    def calculate_indicators(self, df):
        """Calculate all technical indicators"""
        df = df.copy()
        df = self.normalize_dataframe(df)
        
        # Supertrend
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
        
        # RSI
        delta = df['Close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss.replace(0, np.nan)
        df['rsi'] = 100 - (100 / (1 + rs))
        df['rsi'].fillna(50, inplace=True)
        
        # Moving Averages
        df['sma20'] = df['Close'].rolling(window=20).mean()
        df['sma50'] = df['Close'].rolling(window=50).mean()
        df['volume_sma20'] = df['Volume'].rolling(window=20).mean()
        
        # ATR percentage
        df['atr_pct'] = (df['atr'] / df['Close']) * 100
        
        # Generate signals
        df['buy_signal'] = False
        df['sell_signal'] = False
        
        for i in range(1, len(df)):
            if trend[i] == 1 and trend[i-1] == -1:
                df.iloc[i, df.columns.get_loc('buy_signal')] = True
            elif trend[i] == -1 and trend[i-1] == 1:
                df.iloc[i, df.columns.get_loc('sell_signal')] = True
        
        return df
    
    def apply_entry_filters(self, df, i):
        """Apply entry filters to reduce false signals"""
        if not ENABLE_ENTRY_FILTERS:
            return True, "No filters applied"
        
        reasons = []
        
        # Filter 1: Volume confirmation
        if df['Volume'].iloc[i] < df['volume_sma20'].iloc[i] * MIN_VOLUME_MULTIPLIER:
            return False, "Low volume"
        
        # Filter 2: RSI overbought check
        if df['rsi'].iloc[i] > MAX_RSI_FOR_ENTRY:
            return False, f"RSI overbought ({df['rsi'].iloc[i]:.1f})"
        
        # Filter 3: Trend alignment (price above 50 MA)
        if REQUIRE_TREND_ALIGNMENT:
            if pd.notna(df['sma50'].iloc[i]) and df['Close'].iloc[i] < df['sma50'].iloc[i]:
                return False, "Price below 50 MA (downtrend)"
        
        # Filter 4: Volatility filter
        if df['atr_pct'].iloc[i] > MAX_ATR_PCT_FOR_ENTRY * 100:
            return False, f"Too volatile (ATR {df['atr_pct'].iloc[i]:.1f}%)"
        
        return True, "All filters passed"
    
    def backtest_symbol(self, ticker, start_date, end_date):
        """Backtest a single symbol with improved exit strategy"""
        try:
            # Download data
            df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)
            
            if df.empty or len(df) < 50:
                return None
            
            # Calculate all indicators
            df = self.calculate_indicators(df)
            
            # Initialize position tracking
            position = None
            symbol_trades = []
            
            for i in range(self.atr_period + 1, len(df)):
                current_date = df.index[i]
                current_price = df['Close'].iloc[i]
                current_atr = df['atr'].iloc[i]
                
                # ========================================
                # EXIT LOGIC (IMPROVED)
                # ========================================
                if position:
                    exit_triggered = False
                    exit_reason = None
                    exit_price = current_price
                    
                    # Track highest price for trailing stop
                    if 'highest_price' not in position:
                        position['highest_price'] = current_price
                    position['highest_price'] = max(position['highest_price'], current_price)
                    
                    # 1. PROFIT TARGET (highest priority)
                    if USE_PROFIT_TARGET and current_price >= position['profit_target']:
                        exit_triggered = True
                        exit_reason = 'Profit Target'
                        exit_price = position['profit_target']
                    
                    # 2. STOP LOSS
                    elif USE_STOP_LOSS and current_price <= position['stop_loss']:
                        exit_triggered = True
                        exit_reason = 'Stop Loss'
                        exit_price = position['stop_loss']
                    
                    # 3. TRAILING STOP (protect profits)
                    elif USE_TRAILING_STOP:
                        new_trailing_stop = position['highest_price'] - (TRAILING_STOP_ATR_MULTIPLIER * current_atr)
                        
                        # Only raise the stop, never lower it
                        if new_trailing_stop > position['stop_loss']:
                            position['stop_loss'] = new_trailing_stop
                        
                        if current_price <= position['stop_loss']:
                            exit_triggered = True
                            exit_reason = 'Trailing Stop'
                            exit_price = position['stop_loss']
                    
                    # 4. TIME-BASED EXIT (prevent holding losers too long)
                    if not exit_triggered:
                        holding_days = (current_date - position['entry_date']).days
                        if holding_days > MAX_HOLDING_DAYS:
                            # Exit if no significant progress
                            if position['highest_price'] / position['entry_price'] < 1.02:
                                exit_triggered = True
                                exit_reason = 'Time Stop (No Progress)'
                                exit_price = current_price
                    
                    # 5. SUPERTREND SELL (only if profitable)
                    if not exit_triggered and df['sell_signal'].iloc[i]:
                        profit_pct = (current_price - position['entry_price']) / position['entry_price']
                        if profit_pct > MIN_PROFIT_FOR_SUPERTREND_EXIT:
                            exit_triggered = True
                            exit_reason = 'Supertrend SELL (Profitable)'
                            exit_price = current_price
                    
                    # Execute exit if triggered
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
                
                # ========================================
                # ENTRY LOGIC (WITH FILTERS)
                # ========================================
                if not position and df['buy_signal'].iloc[i]:
                    # Apply entry filters
                    filter_pass, filter_reason = self.apply_entry_filters(df, i)
                    
                    if not filter_pass:
                        self.filtered_entries += 1
                        continue
                    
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
                            'initial_stop': stop_loss,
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
        print(f"IMPROVED SUPERTREND STRATEGY BACKTEST")
        print(f"Period: {start_date} to {end_date}")
        print(f"Symbols: {len(tickers)}")
        print(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
        print(f"{'='*80}")
        print(f"\nIMPROVEMENTS ENABLED:")
        print(f"  ✓ Entry Filters: {ENABLE_ENTRY_FILTERS}")
        print(f"  ✓ Improved Exit Strategy (Trailing Stops)")
        print(f"  ✓ Time-based Exits (Max {MAX_HOLDING_DAYS} days)")
        print(f"  ✓ Conditional Supertrend Exits (Only if profitable)")
        print(f"  ✓ Wider Stop Loss: {STOP_LOSS_ATR_MULTIPLIER}x ATR")
        print(f"  ✓ Higher Profit Target: {PROFIT_TARGET_RR}:1 R/R")
        print(f"{'='*80}\n")
        
        all_trades = []
        self.filtered_entries = 0
        
        for idx, ticker in enumerate(tickers, 1):
            print(f"[{idx}/{len(tickers)}] Backtesting {ticker}...", end=' ')
            
            trades = self.backtest_symbol(ticker, start_date, end_date)
            
            if trades:
                all_trades.extend(trades)
                print(f"✅ {len(trades)} trades")
            else:
                print("⚪ No trades")
        
        self.trades = all_trades
        print(f"\n{'='*80}")
        print(f"Entry signals filtered out: {self.filtered_entries}")
        print(f"{'='*80}\n")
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
        
        # Calculate Sharpe Ratio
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
        
        # Calculate expectancy
        expectancy = (win_rate/100 * avg_profit) + ((1 - win_rate/100) * avg_loss)
        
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
            'expectancy': expectancy,
            'final_equity': INITIAL_CAPITAL + total_profit
        }
        
        return metrics, df_trades
    
    def print_results(self, metrics, df_trades):
        """Print detailed backtest results with comparison"""
        print(f"\n{'='*80}")
        print("IMPROVED BACKTEST RESULTS")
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
            ["Expectancy per Trade", f"${metrics['expectancy']:,.2f}"],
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
        print(f"Exit Reason: {best['exit_reason']}")
        
        print(f"\n{'='*80}")
        print("💔 WORST TRADE")
        print("-" * 80)
        worst = metrics['worst_trade']
        print(f"Ticker: {worst['ticker']}")
        print(f"Entry: {worst['entry_date'].strftime('%Y-%m-%d')} @ ${worst['entry_price']:.2f}")
        print(f"Exit: {worst['exit_date'].strftime('%Y-%m-%d')} @ ${worst['exit_price']:.2f}")
        print(f"Loss: ${worst['profit_loss']:,.2f} ({worst['profit_loss_pct']:.2f}%)")
        print(f"Holding Period: {worst['holding_days']} days")
        print(f"Exit Reason: {worst['exit_reason']}")
        
        # Trade distribution by ticker
        print(f"\n{'='*80}")
        print("📈 TOP 10 TRADES BY SYMBOL")
        print("-" * 80)
        ticker_stats = df_trades.groupby('ticker').agg({
            'profit_loss': ['count', 'sum', 'mean'],
            'profit_loss_pct': 'mean'
        }).round(2)
        ticker_stats.columns = ['Trades', 'Total P/L', 'Avg P/L', 'Avg %']
        ticker_stats = ticker_stats.sort_values('Total P/L', ascending=False).head(10)
        print(ticker_stats.to_string())
        
        # Exit reasons analysis
        print(f"\n{'='*80}")
        print("🚪 EXIT REASONS BREAKDOWN")
        print("-" * 80)
        exit_stats = df_trades.groupby('exit_reason').agg({
            'profit_loss': ['count', 'sum', 'mean'],
            'profit_loss_pct': 'mean'
        }).round(2)
        exit_stats.columns = ['Count', 'Total P/L ($)', 'Avg P/L ($)', 'Avg %']
        exit_stats = exit_stats.sort_values('Total P/L ($)', ascending=False)
        print(exit_stats.to_string())
        
        print(f"\n{'='*80}\n")
    
    def plot_results(self, df_trades):
        """Create enhanced visualization plots"""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Improved Supertrend Strategy - Backtest Analysis', fontsize=16, fontweight='bold')
        
        # 1. Equity Curve
        df_trades_sorted = df_trades.sort_values('exit_date')
        df_trades_sorted['cumulative_pl'] = df_trades_sorted['profit_loss'].cumsum()
        df_trades_sorted['equity'] = INITIAL_CAPITAL + df_trades_sorted['cumulative_pl']
        
        axes[0, 0].plot(df_trades_sorted['exit_date'], df_trades_sorted['equity'], linewidth=2, color='#2E86AB')
        axes[0, 0].axhline(y=INITIAL_CAPITAL, color='gray', linestyle='--', alpha=0.5, label='Initial Capital')
        axes[0, 0].set_title('Equity Curve', fontweight='bold', fontsize=12)
        axes[0, 0].set_xlabel('Date')
        axes[0, 0].set_ylabel('Equity ($)')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        axes[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # 2. Drawdown
        df_trades_sorted['running_max'] = df_trades_sorted['equity'].cummax()
        df_trades_sorted['drawdown_pct'] = ((df_trades_sorted['equity'] - df_trades_sorted['running_max']) / 
                                            df_trades_sorted['running_max']) * 100
        
        axes[0, 1].fill_between(df_trades_sorted['exit_date'], df_trades_sorted['drawdown_pct'], 0, 
                                color='#A23B72', alpha=0.6)
        axes[0, 1].set_title('Drawdown %', fontweight='bold', fontsize=12)
        axes[0, 1].set_xlabel('Date')
        axes[0, 1].set_ylabel('Drawdown (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Trade Distribution
        profit_trades = df_trades[df_trades['profit_loss'] > 0]['profit_loss_pct']
        loss_trades = df_trades[df_trades['profit_loss'] < 0]['profit_loss_pct']
        
        axes[0, 2].hist([profit_trades, loss_trades], bins=30, label=['Wins', 'Losses'], 
                       color=['#06A77D', '#D00000'], alpha=0.7)
        axes[0, 2].set_title('Trade Distribution', fontweight='bold', fontsize=12)
        axes[0, 2].set_xlabel('Return (%)')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        
        # 4. Monthly Returns
        df_trades_sorted['year_month'] = df_trades_sorted['exit_date'].dt.to_period('M')
        monthly_returns = df_trades_sorted.groupby('year_month')['profit_loss'].sum()
        
        colors = ['#06A77D' if x > 0 else '#D00000' for x in monthly_returns]
        axes[1, 0].bar(range(len(monthly_returns)), monthly_returns, color=colors, alpha=0.7)
        axes[1, 0].set_title('Monthly P&L', fontweight='bold', fontsize=12)
        axes[1, 0].set_xlabel('Month')
        axes[1, 0].set_ylabel('Profit/Loss ($)')
        axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        if len(monthly_returns) > 12:
            axes[1, 0].set_xticks(range(0, len(monthly_returns), 3))
            axes[1, 0].set_xticklabels([str(monthly_returns.index[i]) for i in range(0, len(monthly_returns), 3)], 
                                      rotation=45)
        
        # 5. Exit Reasons Pie Chart
        exit_counts = df_trades['exit_reason'].value_counts()
        colors_pie = ['#06A77D', '#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
        axes[1, 1].pie(exit_counts.values, labels=exit_counts.index, autopct='%1.1f%%',
                      colors=colors_pie[:len(exit_counts)], startangle=90)
        axes[1, 1].set_title('Exit Reasons Distribution', fontweight='bold', fontsize=12)
        
        # 6. Win Rate by Month
        df_trades_sorted['win'] = df_trades_sorted['profit_loss'] > 0
        monthly_win_rate = df_trades_sorted.groupby('year_month').apply(
            lambda x: (x['win'].sum() / len(x) * 100) if len(x) > 0 else 0
        )
        
        axes[1, 2].plot(range(len(monthly_win_rate)), monthly_win_rate, marker='o', 
                       linewidth=2, markersize=4, color='#2E86AB')
        axes[1, 2].axhline(y=50, color='gray', linestyle='--', alpha=0.5, label='50% Win Rate')
        axes[1, 2].set_title('Monthly Win Rate %', fontweight='bold', fontsize=12)
        axes[1, 2].set_xlabel('Month')
        axes[1, 2].set_ylabel('Win Rate (%)')
        axes[1, 2].grid(True, alpha=0.3)
        axes[1, 2].legend()
        axes[1, 2].set_ylim([0, 100])
        
        if len(monthly_win_rate) > 12:
            axes[1, 2].set_xticks(range(0, len(monthly_win_rate), 3))
            axes[1, 2].set_xticklabels([str(monthly_win_rate.index[i]) for i in range(0, len(monthly_win_rate), 3)], 
                                      rotation=45)
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'improved_backtest_results_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Enhanced charts saved to: {filename}")
        
        plt.show()


# ==========================================================
# MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":
    
    print(f"\n{'='*80}")
    print(f"IMPROVED SUPERTREND STRATEGY BACKTESTER")
    print(f"{'='*80}\n")
    
    # Load symbols
    print("Loading symbols...")
    SYMBOLS = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    
    if not SYMBOLS:
        print("❌ No symbols loaded. Please check your CSV files.")
        exit()
    
    print(f"Loaded {len(SYMBOLS)} symbols\n")
    
    # Initialize backtester
    backtester = ImprovedSupertrendBacktester(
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
    trades_file = f'improved_backtest_trades_{timestamp}.csv'
    df_trades.to_csv(trades_file, index=False)
    print(f"✅ Detailed trade log saved to: {trades_file}")
    
    # Create visualizations
    print("\n📊 Generating enhanced charts...")
    backtester.plot_results(df_trades)
    
    # Performance comparison and grading
    print(f"\n{'='*80}")
    print("PERFORMANCE EVALUATION")
    print(f"{'='*80}")
    print(f"Period: {BACKTEST_START_DATE} to {BACKTEST_END_DATE}")
    print(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
    print(f"Final Equity: ${metrics['final_equity']:,.2f}")
    print(f"Total Return: {metrics['total_return_pct']:.2f}%")
    print(f"Annualized Return: {metrics['total_return_pct']/3:.2f}% per year")
    print(f"Win Rate: {metrics['win_rate']:.2f}%")
    print(f"Profit Factor: {metrics['profit_factor']:.2f}")
    print(f"Max Drawdown: {metrics['max_drawdown_pct']:.2f}%")
    print(f"Sharpe Ratio: {metrics['sharpe_ratio']:.2f}")
    print(f"Expectancy: ${metrics['expectancy']:.2f} per trade")
    
    # Calculate improvement metrics
    print(f"\n{'='*80}")
    print("KEY IMPROVEMENTS vs ORIGINAL")
    print(f"{'='*80}")
    
    original_win_rate = 41.32
    original_profit_factor = 1.20
    original_return = 23.37
    
    win_rate_improvement = metrics['win_rate'] - original_win_rate
    pf_improvement = metrics['profit_factor'] - original_profit_factor
    return_improvement = metrics['total_return_pct'] - original_return
    
    print(f"Win Rate: {original_win_rate:.2f}% → {metrics['win_rate']:.2f}% ({win_rate_improvement:+.2f}%)")
    print(f"Profit Factor: {original_profit_factor:.2f} → {metrics['profit_factor']:.2f} ({pf_improvement:+.2f})")
    print(f"Total Return: {original_return:.2f}% → {metrics['total_return_pct']:.2f}% ({return_improvement:+.2f}%)")
    
    # Performance grade
    print(f"\n{'='*80}")
    if metrics['total_return_pct'] > 30 and metrics['win_rate'] > 50 and metrics['profit_factor'] > 1.8:
        print("🏆 STRATEGY GRADE: EXCELLENT")
        print("Strategy shows exceptional profitability and risk management!")
        print("✅ Ready for paper trading consideration")
    elif metrics['total_return_pct'] > 20 and metrics['win_rate'] > 48 and metrics['profit_factor'] > 1.5:
        print("✅ STRATEGY GRADE: VERY GOOD")
        print("Strategy shows strong results with good risk-adjusted returns!")
        print("⚠️  Consider paper trading with small position sizes")
    elif metrics['total_return_pct'] > 15 and metrics['win_rate'] > 45:
        print("✅ STRATEGY GRADE: GOOD")
        print("Strategy is profitable but could benefit from further optimization.")
        print("⚠️  Additional testing recommended before live trading")
    elif metrics['total_return_pct'] > 0:
        print("⚠️  STRATEGY GRADE: MODERATE")
        print("Strategy is profitable but needs improvement.")
        print("❌ More work needed before considering live trading")
    else:
        print("❌ STRATEGY GRADE: POOR")
        print("Strategy needs significant revision.")
    
    print(f"{'='*80}\n")
    
    # Actionable recommendations
    print("💡 NEXT STEPS:")
    print("-" * 80)
    
    if metrics['win_rate'] < 48:
        print("• Win rate still needs improvement - review filtered entry signals")
    else:
        print("✅ Win rate is healthy")
    
    if metrics['profit_factor'] < 1.6:
        print("• Profit factor could be better - consider adjusting profit targets")
    else:
        print("✅ Profit factor is strong")
    
    if abs(metrics['max_drawdown_pct']) > 15:
        print("• Drawdown is significant - consider smaller position sizes")
    else:
        print("✅ Drawdown is well-controlled")
    
    if metrics['avg_holding_days'] < 5:
        print("• Short holding periods - verify commissions aren't eating profits")
    else:
        print("✅ Holding periods are reasonable")
    
    print(f"\n{'='*80}\n")