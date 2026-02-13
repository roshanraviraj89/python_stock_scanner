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
# AGGRESSIVE CONFIGURATION WITH ADVANCED PROFIT-TAKING
# ==========================================================
SYMBOLS_CSV_FILES = ["symbols_large_cap_stocks.csv", "symbols_top_etfs.csv"]

# Backtest parameters
BACKTEST_START_DATE = "2022-01-01"
BACKTEST_END_DATE = "2024-12-31"
INITIAL_CAPITAL = 100000
POSITION_SIZE_PCT = 0.10  # Aggressive 10%
MAX_POSITIONS = 5
COMMISSION = 0.001

# Supertrend parameters (optimized from results)
ATR_PERIOD = 10
ATR_MULTIPLIER = 3.0
USE_ATR = True

# Risk management - AGGRESSIVE
USE_STOP_LOSS = True
STOP_LOSS_ATR_MULTIPLIER = 2.0  # From optimizer
USE_TRAILING_STOP = True
TRAILING_STOP_ATR_MULTIPLIER = 2.5
MAX_HOLDING_DAYS = 45  # Extended from 30

# ADVANCED PROFIT-TAKING STRATEGY
USE_SCALING_OUT = True  # NEW: Enable partial position exits

# Tier 1: Take partial profit early (secure some gains)
TIER1_PERCENT = 0.33  # Sell 33% of position
TIER1_RR_RATIO = 1.5  # At 1.5:1 reward/risk

# Tier 2: Take more profit at good level
TIER2_PERCENT = 0.33  # Sell another 33%
TIER2_RR_RATIO = 2.5  # At 2.5:1 reward/risk

# Tier 3: Let final portion run (remaining 34%)
TIER3_RR_RATIO = 3.5  # Target for final portion

# When to move stop to breakeven
MOVE_TO_BREAKEVEN_AFTER_TIER1 = True

# Aggressive trailing stop after tier 1
AGGRESSIVE_TRAIL_AFTER_TIER1 = True
AGGRESSIVE_TRAIL_MULTIPLIER = 2.0  # Tighter than initial

# Entry filters - RELAXED (for aggressive style)
ENABLE_ENTRY_FILTERS = True
MIN_VOLUME_MULTIPLIER = 1.1      # Very relaxed
MAX_RSI_FOR_ENTRY = 75           # Allow more overbought entries
REQUIRE_TREND_ALIGNMENT = False  # Allow counter-trend trades
MAX_ATR_PCT_FOR_ENTRY = 0.10     # Allow more volatile stocks
MIN_PROFIT_FOR_SUPERTREND_EXIT = 0.015  # Exit on signal if 1.5%+ profit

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


class AggressiveSupertrendBacktester:
    """
    Advanced backtester with tiered profit-taking and aggressive strategy
    """
    
    def __init__(self, atr_period=10, atr_multiplier=3.0, use_atr=True):
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_atr = use_atr
        self.trades = []
        self.partial_exits = []  # Track all partial exits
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
        
        # MACD for momentum
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        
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
        """Apply relaxed entry filters for aggressive strategy"""
        if not ENABLE_ENTRY_FILTERS:
            return True, "No filters applied"
        
        # Filter 1: Volume (very relaxed)
        if df['Volume'].iloc[i] < df['volume_sma20'].iloc[i] * MIN_VOLUME_MULTIPLIER:
            return False, "Low volume"
        
        # Filter 2: RSI (relaxed - allow up to 75)
        if df['rsi'].iloc[i] > MAX_RSI_FOR_ENTRY:
            return False, f"RSI too high ({df['rsi'].iloc[i]:.1f})"
        
        # Filter 3: Trend alignment (DISABLED for aggressive)
        if REQUIRE_TREND_ALIGNMENT:
            if pd.notna(df['sma50'].iloc[i]) and df['Close'].iloc[i] < df['sma50'].iloc[i]:
                return False, "Price below 50 MA"
        
        # Filter 4: Volatility (relaxed)
        if df['atr_pct'].iloc[i] > MAX_ATR_PCT_FOR_ENTRY * 100:
            return False, f"Too volatile"
        
        return True, "All filters passed"
    
    def backtest_symbol(self, ticker, start_date, end_date):
        """Backtest with advanced scaling out strategy"""
        try:
            # Download data
            df = yf.download(ticker, start=start_date, end=end_date, progress=False, auto_adjust=False)
            
            if df.empty or len(df) < 50:
                return None
            
            # Calculate indicators
            df = self.calculate_indicators(df)
            
            # Initialize position tracking
            position = None
            symbol_trades = []
            
            for i in range(self.atr_period + 1, len(df)):
                current_date = df.index[i]
                current_price = df['Close'].iloc[i]
                current_atr = df['atr'].iloc[i]
                
                # ========================================
                # EXIT LOGIC WITH TIERED PROFIT-TAKING
                # ========================================
                if position:
                    exit_triggered = False
                    exit_reason = None
                    exit_price = current_price
                    shares_to_sell = position['remaining_shares']
                    
                    # Track highest price for trailing stop
                    if 'highest_price' not in position:
                        position['highest_price'] = current_price
                    position['highest_price'] = max(position['highest_price'], current_price)
                    
                    # Calculate current profit
                    current_profit_pct = ((current_price - position['entry_price']) / position['entry_price']) * 100
                    
                    # ============================================
                    # TIER 1: Early partial exit (33% at 1.5:1)
                    # ============================================
                    if USE_SCALING_OUT and not position['tier1_sold']:
                        tier1_target = position['entry_price'] + (position['risk_per_share'] * TIER1_RR_RATIO)
                        
                        if current_price >= tier1_target:
                            # Sell Tier 1
                            tier1_shares = int(position['initial_shares'] * TIER1_PERCENT)
                            tier1_profit = (tier1_target - position['entry_price']) * tier1_shares
                            
                            # Record partial exit
                            self.partial_exits.append({
                                'ticker': ticker,
                                'date': current_date,
                                'tier': 1,
                                'shares': tier1_shares,
                                'price': tier1_target,
                                'profit': tier1_profit
                            })
                            
                            position['tier1_sold'] = True
                            position['remaining_shares'] -= tier1_shares
                            position['total_profit'] += tier1_profit
                            
                            # Move stop to breakeven
                            if MOVE_TO_BREAKEVEN_AFTER_TIER1:
                                position['stop_loss'] = position['entry_price']
                            
                            # Switch to aggressive trailing
                            if AGGRESSIVE_TRAIL_AFTER_TIER1:
                                position['trail_multiplier'] = AGGRESSIVE_TRAIL_MULTIPLIER
                            
                            print(f"  └─ TIER 1: Sold {tier1_shares} shares @ ${tier1_target:.2f} (+{TIER1_RR_RATIO}R)")
                    
                    # ============================================
                    # TIER 2: Second partial exit (33% at 2.5:1)
                    # ============================================
                    if USE_SCALING_OUT and position['tier1_sold'] and not position['tier2_sold']:
                        tier2_target = position['entry_price'] + (position['risk_per_share'] * TIER2_RR_RATIO)
                        
                        if current_price >= tier2_target:
                            # Sell Tier 2
                            tier2_shares = int(position['initial_shares'] * TIER2_PERCENT)
                            tier2_profit = (tier2_target - position['entry_price']) * tier2_shares
                            
                            self.partial_exits.append({
                                'ticker': ticker,
                                'date': current_date,
                                'tier': 2,
                                'shares': tier2_shares,
                                'price': tier2_target,
                                'profit': tier2_profit
                            })
                            
                            position['tier2_sold'] = True
                            position['remaining_shares'] -= tier2_shares
                            position['total_profit'] += tier2_profit
                            
                            print(f"  └─ TIER 2: Sold {tier2_shares} shares @ ${tier2_target:.2f} (+{TIER2_RR_RATIO}R)")
                    
                    # ============================================
                    # TIER 3: Final exit (remaining 34% at 3.5:1 or trail)
                    # ============================================
                    if USE_SCALING_OUT and position['tier2_sold']:
                        tier3_target = position['entry_price'] + (position['risk_per_share'] * TIER3_RR_RATIO)
                        
                        if current_price >= tier3_target:
                            # Sell final tier at target
                            exit_triggered = True
                            exit_reason = 'Tier 3 Target (Full Winner)'
                            exit_price = tier3_target
                            shares_to_sell = position['remaining_shares']
                    
                    # ============================================
                    # STOP LOSS (applies to remaining shares)
                    # ============================================
                    if not exit_triggered and USE_STOP_LOSS:
                        if current_price <= position['stop_loss']:
                            exit_triggered = True
                            exit_reason = 'Stop Loss'
                            exit_price = position['stop_loss']
                    
                    # ============================================
                    # TRAILING STOP (dynamic based on tier)
                    # ============================================
                    if not exit_triggered and USE_TRAILING_STOP:
                        trail_mult = position.get('trail_multiplier', TRAILING_STOP_ATR_MULTIPLIER)
                        new_trailing_stop = position['highest_price'] - (trail_mult * current_atr)
                        
                        # Only raise the stop
                        if new_trailing_stop > position['stop_loss']:
                            position['stop_loss'] = new_trailing_stop
                        
                        if current_price <= position['stop_loss']:
                            exit_triggered = True
                            if position.get('tier1_sold'):
                                exit_reason = 'Trailing Stop (Partial Winner)'
                            else:
                                exit_reason = 'Trailing Stop'
                            exit_price = position['stop_loss']
                    
                    # ============================================
                    # TIME-BASED EXIT
                    # ============================================
                    if not exit_triggered:
                        holding_days = (current_date - position['entry_date']).days
                        if holding_days > MAX_HOLDING_DAYS:
                            # Only exit if not making progress
                            if not position.get('tier1_sold'):
                                if position['highest_price'] / position['entry_price'] < 1.02:
                                    exit_triggered = True
                                    exit_reason = 'Time Stop (No Progress)'
                                    exit_price = current_price
                    
                    # ============================================
                    # SUPERTREND SELL (only if profitable)
                    # ============================================
                    if not exit_triggered and df['sell_signal'].iloc[i]:
                        profit_pct = (current_price - position['entry_price']) / position['entry_price']
                        if profit_pct > MIN_PROFIT_FOR_SUPERTREND_EXIT:
                            exit_triggered = True
                            exit_reason = 'Supertrend SELL (Profitable)'
                            exit_price = current_price
                    
                    # ============================================
                    # EXECUTE FINAL EXIT
                    # ============================================
                    if exit_triggered and position['remaining_shares'] > 0:
                        final_profit = (exit_price - position['entry_price']) * position['remaining_shares']
                        total_profit = position['total_profit'] + final_profit
                        
                        # Account for commission on ALL exits
                        num_exits = 1 + sum([position.get('tier1_sold', False), 
                                            position.get('tier2_sold', False)])
                        commission_cost = (position['entry_price'] * position['initial_shares'] * COMMISSION)
                        commission_cost += (exit_price * shares_to_sell * COMMISSION)
                        
                        # Add commission for partial exits
                        for partial in self.partial_exits:
                            if partial['ticker'] == ticker:
                                commission_cost += (partial['price'] * partial['shares'] * COMMISSION)
                        
                        total_profit -= commission_cost
                        
                        total_profit_pct = ((total_profit) / 
                                          (position['entry_price'] * position['initial_shares'])) * 100
                        
                        trade = {
                            'ticker': ticker,
                            'entry_date': position['entry_date'],
                            'entry_price': position['entry_price'],
                            'exit_date': current_date,
                            'exit_price': exit_price,
                            'initial_shares': position['initial_shares'],
                            'final_shares_sold': shares_to_sell,
                            'position_value': position['entry_price'] * position['initial_shares'],
                            'profit_loss': total_profit,
                            'profit_loss_pct': total_profit_pct,
                            'holding_days': (current_date - position['entry_date']).days,
                            'exit_reason': exit_reason,
                            'tier1_sold': position.get('tier1_sold', False),
                            'tier2_sold': position.get('tier2_sold', False),
                            'max_favorable_excursion': position['max_favorable_excursion'],
                            'max_adverse_excursion': position['max_adverse_excursion'],
                            'scaling_used': position.get('tier1_sold', False)
                        }
                        
                        symbol_trades.append(trade)
                        position = None
                
                # ========================================
                # ENTRY LOGIC (WITH RELAXED FILTERS)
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
                        # Calculate stop loss and profit targets
                        stop_loss = current_price - (STOP_LOSS_ATR_MULTIPLIER * current_atr)
                        risk_per_share = current_price - stop_loss
                        
                        position = {
                            'entry_date': current_date,
                            'entry_price': current_price,
                            'initial_shares': shares,
                            'remaining_shares': shares,
                            'stop_loss': stop_loss,
                            'risk_per_share': risk_per_share,
                            'tier1_sold': False,
                            'tier2_sold': False,
                            'total_profit': 0,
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
        print(f"AGGRESSIVE SUPERTREND STRATEGY WITH TIERED PROFIT-TAKING")
        print(f"Period: {start_date} to {end_date}")
        print(f"Symbols: {len(tickers)}")
        print(f"Initial Capital: ${INITIAL_CAPITAL:,.2f}")
        print(f"{'='*80}")
        print(f"\nAGGRESSIVE FEATURES ENABLED:")
        print(f"  ✓ Scaling Out: {TIER1_PERCENT*100:.0f}% @ {TIER1_RR_RATIO}R, " +
              f"{TIER2_PERCENT*100:.0f}% @ {TIER2_RR_RATIO}R, Remainder @ {TIER3_RR_RATIO}R+")
        print(f"  ✓ Breakeven Stop After Tier 1")
        print(f"  ✓ Aggressive Trailing After Tier 1 ({AGGRESSIVE_TRAIL_MULTIPLIER}x)")
        print(f"  ✓ Relaxed Entry Filters (More Trades)")
        print(f"  ✓ Counter-Trend Trades Allowed")
        print(f"  ✓ Extended Holding Period ({MAX_HOLDING_DAYS} days)")
        print(f"{'='*80}\n")
        
        all_trades = []
        self.filtered_entries = 0
        self.partial_exits = []
        
        for idx, ticker in enumerate(tickers, 1):
            print(f"[{idx}/{len(tickers)}] Backtesting {ticker}...", end=' ')
            
            trades = self.backtest_symbol(ticker, start_date, end_date)
            
            if trades:
                all_trades.extend(trades)
                scaling_trades = len([t for t in trades if t.get('scaling_used')])
                print(f"✅ {len(trades)} trades ({scaling_trades} with scaling)")
            else:
                print("⚪ No trades")
        
        self.trades = all_trades
        print(f"\n{'='*80}")
        print(f"Partial exits executed: {len(self.partial_exits)}")
        print(f"Entry signals filtered: {self.filtered_entries}")
        print(f"{'='*80}\n")
        return all_trades
    
    def calculate_metrics(self):
        """Calculate performance metrics including scaling analysis"""
        if not self.trades:
            print("No trades to analyze")
            return None
        
        df_trades = pd.DataFrame(self.trades)
        
        # Basic metrics
        total_trades = len(df_trades)
        winning_trades = len(df_trades[df_trades['profit_loss'] > 0])
        losing_trades = len(df_trades[df_trades['profit_loss'] < 0])
        
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
        
        total_profit = df_trades['profit_loss'].sum()
        total_return_pct = (total_profit / INITIAL_CAPITAL) * 100
        
        avg_profit = df_trades[df_trades['profit_loss'] > 0]['profit_loss'].mean() if winning_trades > 0 else 0
        avg_loss = df_trades[df_trades['profit_loss'] < 0]['profit_loss'].mean() if losing_trades > 0 else 0
        
        profit_factor = abs(df_trades[df_trades['profit_loss'] > 0]['profit_loss'].sum() / 
                           df_trades[df_trades['profit_loss'] < 0]['profit_loss'].sum()) if losing_trades > 0 else float('inf')
        
        avg_holding_days = df_trades['holding_days'].mean()
        
        # Sharpe Ratio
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
        
        # Best and worst
        best_trade = df_trades.loc[df_trades['profit_loss'].idxmax()] if total_trades > 0 else None
        worst_trade = df_trades.loc[df_trades['profit_loss'].idxmin()] if total_trades > 0 else None
        
        # Consecutive wins/losses
        df_trades['win'] = df_trades['profit_loss'] > 0
        df_trades['streak'] = (df_trades['win'] != df_trades['win'].shift()).cumsum()
        win_streaks = df_trades[df_trades['win']].groupby('streak').size()
        loss_streaks = df_trades[~df_trades['win']].groupby('streak').size()
        
        max_consecutive_wins = win_streaks.max() if len(win_streaks) > 0 else 0
        max_consecutive_losses = loss_streaks.max() if len(loss_streaks) > 0 else 0
        
        # MFE and MAE
        avg_mfe = df_trades['max_favorable_excursion'].mean()
        avg_mae = df_trades['max_adverse_excursion'].mean()
        
        # Expectancy
        expectancy = (win_rate/100 * avg_profit) + ((1 - win_rate/100) * avg_loss)
        
        # Scaling statistics
        trades_with_scaling = len(df_trades[df_trades['scaling_used']])
        scaling_pct = (trades_with_scaling / total_trades * 100) if total_trades > 0 else 0
        
        # Tier analysis
        tier1_exits = len([p for p in self.partial_exits if p['tier'] == 1])
        tier2_exits = len([p for p in self.partial_exits if p['tier'] == 2])
        
        metrics = {
            'total_trades': total_trades,
            'winning_trades': winning_trades,
            'losing_trades': losing_trades,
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
            'final_equity': INITIAL_CAPITAL + total_profit,
            'trades_with_scaling': trades_with_scaling,
            'scaling_pct': scaling_pct,
            'tier1_exits': tier1_exits,
            'tier2_exits': tier2_exits
        }
        
        return metrics, df_trades
    
    def print_results(self, metrics, df_trades):
        """Print detailed results with scaling analysis"""
        print(f"\n{'='*80}")
        print("AGGRESSIVE STRATEGY RESULTS WITH TIERED PROFIT-TAKING")
        print(f"{'='*80}\n")
        
        # Performance Summary
        print("📊 PERFORMANCE SUMMARY")
        print("-" * 80)
        summary_data = [
            ["Initial Capital", f"${INITIAL_CAPITAL:,.2f}"],
            ["Final Equity", f"${metrics['final_equity']:,.2f}"],
            ["Total Profit/Loss", f"${metrics['total_profit']:,.2f}"],
            ["Total Return", f"{metrics['total_return_pct']:.2f}%"],
            ["Annualized Return", f"{metrics['total_return_pct']/3:.2f}%"],
            ["", ""],
            ["Total Trades", metrics['total_trades']],
            ["Winning Trades", f"{metrics['winning_trades']} ({metrics['win_rate']:.2f}%)"],
            ["Losing Trades", f"{metrics['losing_trades']}"],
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
            ["Avg Max Favorable", f"{metrics['avg_mfe']:.2f}%"],
            ["Avg Max Adverse", f"{metrics['avg_mae']:.2f}%"],
        ]
        print(tabulate(summary_data, tablefmt="simple"))
        
        # Scaling Analysis
        print(f"\n{'='*80}")
        print("🎯 SCALING OUT ANALYSIS")
        print("-" * 80)
        scaling_data = [
            ["Trades Using Scaling", f"{metrics['trades_with_scaling']} ({metrics['scaling_pct']:.1f}%)"],
            ["Tier 1 Exits (33% @ 1.5R)", metrics['tier1_exits']],
            ["Tier 2 Exits (33% @ 2.5R)", metrics['tier2_exits']],
            ["Full Winners (All Tiers)", metrics['tier2_exits']],
        ]
        print(tabulate(scaling_data, tablefmt="simple"))
        
        # Calculate scaling impact
        scaling_trades = df_trades[df_trades['scaling_used']]
        non_scaling_trades = df_trades[~df_trades['scaling_used']]
        
        if len(scaling_trades) > 0 and len(non_scaling_trades) > 0:
            print(f"\n📊 SCALING IMPACT:")
            print(f"Trades WITH scaling:    Avg P/L: ${scaling_trades['profit_loss'].mean():,.2f}, " +
                  f"Win Rate: {len(scaling_trades[scaling_trades['profit_loss'] > 0]) / len(scaling_trades) * 100:.1f}%")
            print(f"Trades WITHOUT scaling: Avg P/L: ${non_scaling_trades['profit_loss'].mean():,.2f}, " +
                  f"Win Rate: {len(non_scaling_trades[non_scaling_trades['profit_loss'] > 0]) / len(non_scaling_trades) * 100:.1f}%")
        
        # Exit reasons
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
        
        # Best trades
        print(f"\n{'='*80}")
        print("🏆 BEST TRADE")
        print("-" * 80)
        best = metrics['best_trade']
        print(f"Ticker: {best['ticker']}")
        print(f"Entry: {best['entry_date'].strftime('%Y-%m-%d')} @ ${best['entry_price']:.2f}")
        print(f"Exit: {best['exit_date'].strftime('%Y-%m-%d')} @ ${best['exit_price']:.2f}")
        print(f"Profit: ${best['profit_loss']:,.2f} ({best['profit_loss_pct']:.2f}%)")
        print(f"Scaling Used: {'Yes' if best['scaling_used'] else 'No'}")
        if best['scaling_used']:
            print(f"  Tier 1: {'✓' if best['tier1_sold'] else '✗'}")
            print(f"  Tier 2: {'✓' if best['tier2_sold'] else '✗'}")
        
        print(f"\n{'='*80}\n")
    
    def plot_results(self, df_trades):
        """Create visualizations"""
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('Aggressive Strategy with Tiered Profit-Taking - Results', 
                     fontsize=16, fontweight='bold')
        
        # 1. Equity Curve
        df_trades_sorted = df_trades.sort_values('exit_date')
        df_trades_sorted['cumulative_pl'] = df_trades_sorted['profit_loss'].cumsum()
        df_trades_sorted['equity'] = INITIAL_CAPITAL + df_trades_sorted['cumulative_pl']
        
        axes[0, 0].plot(df_trades_sorted['exit_date'], df_trades_sorted['equity'], 
                       linewidth=2, color='#2E86AB', label='Equity')
        axes[0, 0].axhline(y=INITIAL_CAPITAL, color='gray', linestyle='--', 
                          alpha=0.5, label='Initial')
        axes[0, 0].set_title('Equity Curve', fontweight='bold')
        axes[0, 0].set_ylabel('Equity ($)')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        # 2. Drawdown
        df_trades_sorted['running_max'] = df_trades_sorted['equity'].cummax()
        df_trades_sorted['drawdown_pct'] = ((df_trades_sorted['equity'] - df_trades_sorted['running_max']) / 
                                            df_trades_sorted['running_max']) * 100
        
        axes[0, 1].fill_between(df_trades_sorted['exit_date'], df_trades_sorted['drawdown_pct'], 0, 
                                color='#A23B72', alpha=0.6)
        axes[0, 1].set_title('Drawdown %', fontweight='bold')
        axes[0, 1].set_ylabel('Drawdown (%)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Trade Distribution
        profit_trades = df_trades[df_trades['profit_loss'] > 0]['profit_loss_pct']
        loss_trades = df_trades[df_trades['profit_loss'] < 0]['profit_loss_pct']
        
        axes[0, 2].hist([profit_trades, loss_trades], bins=30, 
                       label=['Wins', 'Losses'], 
                       color=['#06A77D', '#D00000'], alpha=0.7)
        axes[0, 2].set_title('Return Distribution', fontweight='bold')
        axes[0, 2].set_xlabel('Return (%)')
        axes[0, 2].set_ylabel('Frequency')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        
        # 4. Scaling Impact
        scaling_profits = df_trades[df_trades['scaling_used']]['profit_loss']
        non_scaling_profits = df_trades[~df_trades['scaling_used']]['profit_loss']
        
        data_to_plot = [scaling_profits, non_scaling_profits]
        labels = [f'With Scaling\n(n={len(scaling_profits)})', 
                 f'No Scaling\n(n={len(non_scaling_profits)})']
        
        bp = axes[1, 0].boxplot(data_to_plot, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], ['#06A77D', '#2E86AB']):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        
        axes[1, 0].set_title('Profit Distribution: Scaling vs No Scaling', fontweight='bold')
        axes[1, 0].set_ylabel('Profit/Loss ($)')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        axes[1, 0].axhline(y=0, color='red', linestyle='--', linewidth=1)
        
        # 5. Exit Reasons
        exit_counts = df_trades['exit_reason'].value_counts()
        colors_pie = ['#06A77D', '#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A4C93']
        axes[1, 1].pie(exit_counts.values, labels=exit_counts.index, autopct='%1.1f%%',
                      colors=colors_pie[:len(exit_counts)], startangle=90)
        axes[1, 1].set_title('Exit Reasons', fontweight='bold')
        
        # 6. Monthly Returns
        df_trades_sorted['year_month'] = df_trades_sorted['exit_date'].dt.to_period('M')
        monthly_returns = df_trades_sorted.groupby('year_month')['profit_loss'].sum()
        
        colors = ['#06A77D' if x > 0 else '#D00000' for x in monthly_returns]
        axes[1, 2].bar(range(len(monthly_returns)), monthly_returns, color=colors, alpha=0.7)
        axes[1, 2].set_title('Monthly P&L', fontweight='bold')
        axes[1, 2].set_xlabel('Month')
        axes[1, 2].set_ylabel('Profit/Loss ($)')
        axes[1, 2].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        axes[1, 2].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        if len(monthly_returns) > 12:
            axes[1, 2].set_xticks(range(0, len(monthly_returns), 3))
            axes[1, 2].set_xticklabels([str(monthly_returns.index[i]) for i in range(0, len(monthly_returns), 3)], 
                                      rotation=45)
        
        plt.tight_layout()
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'aggressive_strategy_results_{timestamp}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"✅ Charts saved to: {filename}")
        
        plt.show()


# ==========================================================
# MAIN EXECUTION
# ==========================================================
if __name__ == "__main__":
    
    print(f"\n{'='*80}")
    print(f"AGGRESSIVE SUPERTREND STRATEGY - TIERED PROFIT-TAKING")
    print(f"{'='*80}\n")
    
    # Load symbols
    print("Loading symbols...")
    SYMBOLS = load_symbols_from_csv(SYMBOLS_CSV_FILES)
    
    if not SYMBOLS:
        print("❌ No symbols loaded")
        exit()
    
    print(f"Loaded {len(SYMBOLS)} symbols\n")
    
    # Initialize backtester
    backtester = AggressiveSupertrendBacktester(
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
        print("\n❌ No trades generated")
        exit()
    
    # Calculate metrics
    metrics, df_trades = backtester.calculate_metrics()
    
    # Print results
    backtester.print_results(metrics, df_trades)
    
    # Save trade log
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    trades_file = f'aggressive_trades_{timestamp}.csv'
    df_trades.to_csv(trades_file, index=False)
    print(f"✅ Trade log saved to: {trades_file}")
    
    # Save partial exits log
    if backtester.partial_exits:
        partials_file = f'partial_exits_{timestamp}.csv'
        pd.DataFrame(backtester.partial_exits).to_csv(partials_file, index=False)
        print(f"✅ Partial exits log saved to: {partials_file}")
    
    # Create visualizations
    print("\n📊 Generating charts...")
    backtester.plot_results(df_trades)
    
    # Performance evaluation
    print(f"\n{'='*80}")
    print("PERFORMANCE GRADE")
    print(f"{'='*80}")
    
    if metrics['total_return_pct'] > 25 and metrics['profit_factor'] > 1.7:
        print("🏆 STRATEGY GRADE: EXCELLENT")
        print("Aggressive strategy with scaling is working very well!")
    elif metrics['total_return_pct'] > 18 and metrics['profit_factor'] > 1.5:
        print("✅ STRATEGY GRADE: VERY GOOD")
        print("Strong performance with good risk management!")
    elif metrics['total_return_pct'] > 12:
        print("✅ STRATEGY GRADE: GOOD")
        print("Profitable but room for optimization")
    else:
        print("⚠️  STRATEGY GRADE: NEEDS WORK")
    
    print(f"\nTotal Return: {metrics['total_return_pct']:.2f}%")
    print(f"Win Rate: {metrics['win_rate']:.2f}%")
    print(f"Profit Factor: {metrics['profit_factor']:.2f}")
    print(f"Scaling Used: {metrics['scaling_pct']:.1f}% of trades")
    print(f"{'='*80}\n")


