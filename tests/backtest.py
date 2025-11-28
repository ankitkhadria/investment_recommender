

"""
Backtesting Module for the AI Investment Recommender System.

This module allows running the investment agents against historical data
to evaluate their performance and prove efficacy.

Usage:
    python -m tests.backtest --ticker AAPL --start 2023-01-01 --end 2024-01-01
"""

import argparse
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import json

import numpy as np
import pandas as pd
import yfinance as yf
from tqdm import tqdm

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from investment_agent.tools.technical import calculate_technical_indicators
from investment_agent.tools.risk import calculate_risk_metrics, check_risk_guardrails


class BacktestEngine:
    """Engine for backtesting investment strategies."""
    
    def __init__(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        initial_capital: float = 100000,
        position_size_pct: float = 0.10,
        stop_loss_pct: float = 0.05,
        take_profit_pct: float = 0.15,
    ):
        """
        Initialize the backtest engine.
        
        Args:
            ticker: Stock ticker symbol
            start_date: Backtest start date (YYYY-MM-DD)
            end_date: Backtest end date (YYYY-MM-DD)
            initial_capital: Starting capital
            position_size_pct: Max position size as % of capital
            stop_loss_pct: Stop loss percentage
            take_profit_pct: Take profit percentage
        """
        self.ticker = ticker.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        self.position_size_pct = position_size_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        
        # State
        self.capital = initial_capital
        self.shares = 0
        self.entry_price = 0
        self.trades: List[Dict] = []
        self.portfolio_history: List[Dict] = []
        
    def fetch_data(self) -> pd.DataFrame:
        """Fetch historical data for backtesting."""
        stock = yf.Ticker(self.ticker)
        
        # Fetch extra data before start for indicator calculation
        start_dt = datetime.strptime(self.start_date, "%Y-%m-%d")
        extended_start = (start_dt - timedelta(days=300)).strftime("%Y-%m-%d")
        
        df = stock.history(start=extended_start, end=self.end_date)
        return df
    
    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators for the entire period."""
        
        # Moving Averages
        df["SMA_20"] = df["Close"].rolling(window=20).mean()
        df["SMA_50"] = df["Close"].rolling(window=50).mean()
        df["SMA_200"] = df["Close"].rolling(window=200).mean()
        df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
        
        # RSI
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
        
        # MACD
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
        
        # Bollinger Bands
        df["BB_Middle"] = df["Close"].rolling(window=20).mean()
        df["BB_Std"] = df["Close"].rolling(window=20).std()
        df["BB_Upper"] = df["BB_Middle"] + (df["BB_Std"] * 2)
        df["BB_Lower"] = df["BB_Middle"] - (df["BB_Std"] * 2)
        
        return df
    
    def generate_signal(self, row: pd.Series, prev_row: pd.Series = None) -> str:
        """
        Generate trading signal based on technical indicators.
        
        This simulates what the Quant agent would do.
        """
        signals = []
        
        # RSI signals
        if row["RSI"] < 30:
            signals.append(("BUY", 0.3))
        elif row["RSI"] > 70:
            signals.append(("SELL", 0.3))
        
        # MACD signals
        if row["MACD"] > row["MACD_Signal"] and row["MACD_Histogram"] > 0:
            signals.append(("BUY", 0.25))
        elif row["MACD"] < row["MACD_Signal"] and row["MACD_Histogram"] < 0:
            signals.append(("SELL", 0.25))
        
        # Moving Average signals
        if row["Close"] > row["SMA_50"] > row["SMA_200"]:
            signals.append(("BUY", 0.25))
        elif row["Close"] < row["SMA_50"] < row["SMA_200"]:
            signals.append(("SELL", 0.25))
        
        # Bollinger Band signals
        if row["Close"] < row["BB_Lower"]:
            signals.append(("BUY", 0.15))
        elif row["Close"] > row["BB_Upper"]:
            signals.append(("SELL", 0.15))
        
        # Golden Cross / Death Cross
        if prev_row is not None:
            if prev_row["SMA_50"] < prev_row["SMA_200"] and row["SMA_50"] > row["SMA_200"]:
                signals.append(("BUY", 0.5))  # Golden Cross
            elif prev_row["SMA_50"] > prev_row["SMA_200"] and row["SMA_50"] < row["SMA_200"]:
                signals.append(("SELL", 0.5))  # Death Cross
        
        # Aggregate signals
        buy_weight = sum(w for s, w in signals if s == "BUY")
        sell_weight = sum(w for s, w in signals if s == "SELL")
        
        if buy_weight > 0.5 and buy_weight > sell_weight:
            return "BUY"
        elif sell_weight > 0.5 and sell_weight > buy_weight:
            return "SELL"
        return "HOLD"
    
    def run_backtest(self) -> Dict:
        """Run the backtest and return results."""
        
        print(f"\n{'='*60}")
        print(f"Backtesting {self.ticker}")
        print(f"Period: {self.start_date} to {self.end_date}")
        print(f"Initial Capital: ${self.initial_capital:,.2f}")
        print(f"{'='*60}\n")
        
        # Fetch and prepare data
        df = self.fetch_data()
        df = self.calculate_indicators(df)
        
        # Filter to backtest period
        df = df[df.index >= self.start_date]
        
        print(f"Trading days: {len(df)}")
        
        prev_row = None
        
        for date, row in tqdm(df.iterrows(), total=len(df), desc="Simulating"):
            current_price = row["Close"]
            
            # Check stop loss / take profit for existing position
            if self.shares > 0:
                pnl_pct = (current_price - self.entry_price) / self.entry_price
                
                if pnl_pct <= -self.stop_loss_pct:
                    # Stop loss triggered
                    self._close_position(date, current_price, "Stop Loss")
                elif pnl_pct >= self.take_profit_pct:
                    # Take profit triggered
                    self._close_position(date, current_price, "Take Profit")
            
            # Generate signal
            signal = self.generate_signal(row, prev_row)
            
            # Execute signal
            if signal == "BUY" and self.shares == 0:
                self._open_position(date, current_price)
            elif signal == "SELL" and self.shares > 0:
                self._close_position(date, current_price, "Signal")
            
            # Record portfolio value
            portfolio_value = self.capital + (self.shares * current_price)
            self.portfolio_history.append({
                "date": date,
                "capital": self.capital,
                "shares": self.shares,
                "price": current_price,
                "portfolio_value": portfolio_value,
                "signal": signal,
            })
            
            prev_row = row
        
        # Close any remaining position at end
        if self.shares > 0:
            final_price = df.iloc[-1]["Close"]
            self._close_position(df.index[-1], final_price, "End of Period")
        
        return self._calculate_results(df)
    
    def _open_position(self, date, price: float):
        """Open a new position."""
        position_value = self.capital * self.position_size_pct
        self.shares = int(position_value / price)
        cost = self.shares * price
        self.capital -= cost
        self.entry_price = price
        
        self.trades.append({
            "date": str(date),
            "type": "BUY",
            "price": price,
            "shares": self.shares,
            "value": cost,
        })
    
    def _close_position(self, date, price: float, reason: str):
        """Close existing position."""
        proceeds = self.shares * price
        pnl = proceeds - (self.shares * self.entry_price)
        pnl_pct = (price - self.entry_price) / self.entry_price * 100
        
        self.capital += proceeds
        
        self.trades.append({
            "date": str(date),
            "type": "SELL",
            "reason": reason,
            "price": price,
            "shares": self.shares,
            "value": proceeds,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
        })
        
        self.shares = 0
        self.entry_price = 0
    
    def _calculate_results(self, df: pd.DataFrame) -> Dict:
        """Calculate backtest results and metrics."""
        
        portfolio_df = pd.DataFrame(self.portfolio_history)
        
        # Final portfolio value
        final_value = portfolio_df.iloc[-1]["portfolio_value"]
        total_return = (final_value - self.initial_capital) / self.initial_capital * 100
        
        # Calculate metrics
        portfolio_df["daily_return"] = portfolio_df["portfolio_value"].pct_change()
        
        # Sharpe Ratio (annualized)
        daily_std = portfolio_df["daily_return"].std()
        daily_mean = portfolio_df["daily_return"].mean()
        sharpe_ratio = (daily_mean * 252 - 0.05) / (daily_std * np.sqrt(252)) if daily_std > 0 else 0
        
        # Max Drawdown
        portfolio_df["cummax"] = portfolio_df["portfolio_value"].expanding().max()
        portfolio_df["drawdown"] = (portfolio_df["portfolio_value"] - portfolio_df["cummax"]) / portfolio_df["cummax"]
        max_drawdown = portfolio_df["drawdown"].min() * 100
        
        # Win rate
        sell_trades = [t for t in self.trades if t["type"] == "SELL"]
        winning_trades = [t for t in sell_trades if t.get("pnl", 0) > 0]
        win_rate = len(winning_trades) / len(sell_trades) * 100 if sell_trades else 0
        
        # Average P&L
        avg_pnl = np.mean([t.get("pnl", 0) for t in sell_trades]) if sell_trades else 0
        avg_pnl_pct = np.mean([t.get("pnl_pct", 0) for t in sell_trades]) if sell_trades else 0
        
        # Buy and Hold comparison
        buy_hold_return = (df.iloc[-1]["Close"] - df.iloc[0]["Close"]) / df.iloc[0]["Close"] * 100
        
        results = {
            "ticker": self.ticker,
            "period": f"{self.start_date} to {self.end_date}",
            "trading_days": len(df),
            "initial_capital": self.initial_capital,
            "final_value": round(final_value, 2),
            "total_return": round(total_return, 2),
            "buy_hold_return": round(buy_hold_return, 2),
            "alpha": round(total_return - buy_hold_return, 2),
            "sharpe_ratio": round(sharpe_ratio, 3),
            "max_drawdown": round(max_drawdown, 2),
            "total_trades": len(sell_trades),
            "winning_trades": len(winning_trades),
            "losing_trades": len(sell_trades) - len(winning_trades),
            "win_rate": round(win_rate, 2),
            "avg_pnl": round(avg_pnl, 2),
            "avg_pnl_pct": round(avg_pnl_pct, 2),
            "trades": self.trades,
        }
        
        return results
    
    def print_results(self, results: Dict):
        """Print formatted results."""
        
        print(f"\n{'='*60}")
        print("BACKTEST RESULTS")
        print(f"{'='*60}")
        print(f"\nTicker: {results['ticker']}")
        print(f"Period: {results['period']}")
        print(f"Trading Days: {results['trading_days']}")
        
        print(f"\n--- Performance ---")
        print(f"Initial Capital:    ${results['initial_capital']:>15,.2f}")
        print(f"Final Value:        ${results['final_value']:>15,.2f}")
        print(f"Total Return:       {results['total_return']:>15.2f}%")
        print(f"Buy & Hold Return:  {results['buy_hold_return']:>15.2f}%")
        print(f"Alpha:              {results['alpha']:>15.2f}%")
        
        print(f"\n--- Risk Metrics ---")
        print(f"Sharpe Ratio:       {results['sharpe_ratio']:>15.3f}")
        print(f"Max Drawdown:       {results['max_drawdown']:>15.2f}%")
        
        print(f"\n--- Trade Statistics ---")
        print(f"Total Trades:       {results['total_trades']:>15}")
        print(f"Winning Trades:     {results['winning_trades']:>15}")
        print(f"Losing Trades:      {results['losing_trades']:>15}")
        print(f"Win Rate:           {results['win_rate']:>15.2f}%")
        print(f"Avg P&L:            ${results['avg_pnl']:>15,.2f}")
        print(f"Avg P&L %:          {results['avg_pnl_pct']:>15.2f}%")
        
        print(f"\n{'='*60}")
        
        # Print trades
        if results['trades']:
            print("\n--- Trade Log ---")
            for trade in results['trades'][:10]:  # Show first 10 trades
                if trade['type'] == 'BUY':
                    print(f"{trade['date']}: BUY {trade['shares']} @ ${trade['price']:.2f}")
                else:
                    pnl = trade.get('pnl', 0)
                    reason = trade.get('reason', 'Signal')
                    print(f"{trade['date']}: SELL {trade['shares']} @ ${trade['price']:.2f} "
                          f"| P&L: ${pnl:+,.2f} ({trade.get('pnl_pct', 0):+.1f}%) [{reason}]")
            
            if len(results['trades']) > 10:
                print(f"... and {len(results['trades']) - 10} more trades")
    
    def save_results(self, results: Dict, filename: str = None):
        """Save results to JSON file."""
        if filename is None:
            filename = f"backtest_{self.ticker}_{self.start_date}_{self.end_date}.json"
        
        with open(filename, "w") as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\nResults saved to: {filename}")


def main():
    """Main entry point for backtesting."""
    parser = argparse.ArgumentParser(description="Backtest the AI Investment Recommender")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Stock ticker symbol")
    parser.add_argument("--start", type=str, default="2023-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2024-01-01", help="End date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=100000, help="Initial capital")
    parser.add_argument("--position-size", type=float, default=0.10, help="Position size as decimal")
    parser.add_argument("--stop-loss", type=float, default=0.05, help="Stop loss as decimal")
    parser.add_argument("--take-profit", type=float, default=0.15, help="Take profit as decimal")
    parser.add_argument("--save", action="store_true", help="Save results to JSON file")
    
    args = parser.parse_args()
    
    engine = BacktestEngine(
        ticker=args.ticker,
        start_date=args.start,
        end_date=args.end,
        initial_capital=args.capital,
        position_size_pct=args.position_size,
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
    )
    
    results = engine.run_backtest()
    engine.print_results(results)
    
    if args.save:
        engine.save_results(results)


if __name__ == "__main__":
    main()
