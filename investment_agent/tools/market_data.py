

"""Market data tools using Yahoo Finance and other data sources."""

from datetime import datetime, date, timedelta
from typing import Any, Dict, Optional

import pandas as pd
import yfinance as yf


def _safe_serialize(value: Any) -> Any:
    """Convert value to JSON-serializable format."""
    if value is None:
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if hasattr(value, 'item'):  # numpy types
        return value.item()
    if pd.isna(value):
        return None
    return value


def get_stock_data(
    ticker: str,
    period: str = "1y",
    interval: str = "1d"
) -> Dict[str, Any]:
    """Fetch OHLCV (Open, High, Low, Close, Volume) stock data.
    
    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'GOOGL')
        period: Data period - valid options: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max
        interval: Data interval - valid options: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo
        
    Returns:
        Dictionary containing OHLCV data and metadata
    """
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period, interval=interval)
        
        if hist.empty:
            return {
                "status": "error",
                "message": f"No data found for ticker {ticker}",
                "ticker": ticker
            }
        
        # Convert to dictionary format for agent consumption
        latest = hist.iloc[-1]
        prev_close = hist.iloc[-2]["Close"] if len(hist) > 1 else latest["Close"]
        change = latest["Close"] - prev_close
        change_pct = (change / prev_close) * 100
        
        return {
            "status": "success",
            "ticker": ticker.upper(),
            "latest_price": round(latest["Close"], 2),
            "open": round(latest["Open"], 2),
            "high": round(latest["High"], 2),
            "low": round(latest["Low"], 2),
            "close": round(latest["Close"], 2),
            "volume": int(latest["Volume"]),
            "change": round(change, 2),
            "change_percent": round(change_pct, 2),
            "period_high": round(hist["High"].max(), 2),
            "period_low": round(hist["Low"].min(), 2),
            "avg_volume": int(hist["Volume"].mean()),
            "data_points": len(hist),
            "start_date": hist.index[0].strftime("%Y-%m-%d"),
            "end_date": hist.index[-1].strftime("%Y-%m-%d"),
            "price_history": [
                {
                    "date": idx.strftime("%Y-%m-%d"),
                    "open": round(row["Open"], 2),
                    "high": round(row["High"], 2),
                    "low": round(row["Low"], 2),
                    "close": round(row["Close"], 2),
                    "volume": int(row["Volume"])
                }
                for idx, row in hist.tail(30).iterrows()  # Last 30 data points
            ]
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def get_company_info(ticker: str) -> Dict[str, Any]:
    """Get comprehensive company information.
    
    Args:
        ticker: Stock ticker symbol
        
    Returns:
        Dictionary containing company information
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        if not info or "symbol" not in info:
            return {
                "status": "error",
                "message": f"Company info not found for {ticker}",
                "ticker": ticker
            }
        
        return {
            "status": "success",
            "ticker": ticker.upper(),
            "name": info.get("longName", info.get("shortName", "N/A")),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "description": info.get("longBusinessSummary", "N/A")[:500] + "..." if info.get("longBusinessSummary") else "N/A",
            "website": info.get("website", "N/A"),
            "country": info.get("country", "N/A"),
            "employees": info.get("fullTimeEmployees", "N/A"),
            "market_cap": info.get("marketCap", 0),
            "market_cap_formatted": _format_market_cap(info.get("marketCap", 0)),
            "pe_ratio": round(info.get("trailingPE", 0), 2) if info.get("trailingPE") else "N/A",
            "forward_pe": round(info.get("forwardPE", 0), 2) if info.get("forwardPE") else "N/A",
            "peg_ratio": round(info.get("pegRatio", 0), 2) if info.get("pegRatio") else "N/A",
            "price_to_book": round(info.get("priceToBook", 0), 2) if info.get("priceToBook") else "N/A",
            "dividend_yield": round(info.get("dividendYield", 0) * 100, 2) if info.get("dividendYield") else 0,
            "beta": round(info.get("beta", 0), 2) if info.get("beta") else "N/A",
            "52_week_high": info.get("fiftyTwoWeekHigh", "N/A"),
            "52_week_low": info.get("fiftyTwoWeekLow", "N/A"),
            "50_day_avg": round(info.get("fiftyDayAverage", 0), 2) if info.get("fiftyDayAverage") else "N/A",
            "200_day_avg": round(info.get("twoHundredDayAverage", 0), 2) if info.get("twoHundredDayAverage") else "N/A",
            "analyst_target": info.get("targetMeanPrice", "N/A"),
            "analyst_recommendation": info.get("recommendationKey", "N/A"),
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def get_financial_statements(ticker: str) -> Dict[str, Any]:
    """Get financial statements (income statement, balance sheet, cash flow).
    
    Args:
        ticker: Stock ticker symbol
        
    Returns:
        Dictionary containing key financial metrics
    """
    try:
        stock = yf.Ticker(ticker)
        
        # Get financial data
        income_stmt = stock.income_stmt
        balance_sheet = stock.balance_sheet
        cash_flow = stock.cashflow
        
        result = {
            "status": "success",
            "ticker": ticker.upper(),
            "income_statement": {},
            "balance_sheet": {},
            "cash_flow": {},
        }
        
        # Extract key income statement metrics
        if not income_stmt.empty:
            latest = income_stmt.iloc[:, 0]  # Most recent period
            result["income_statement"] = {
                "total_revenue": _safe_get(latest, "Total Revenue"),
                "gross_profit": _safe_get(latest, "Gross Profit"),
                "operating_income": _safe_get(latest, "Operating Income"),
                "net_income": _safe_get(latest, "Net Income"),
                "ebitda": _safe_get(latest, "EBITDA"),
                "eps_basic": _safe_get(latest, "Basic EPS"),
                "eps_diluted": _safe_get(latest, "Diluted EPS"),
            }
        
        # Extract key balance sheet metrics
        if not balance_sheet.empty:
            latest = balance_sheet.iloc[:, 0]
            result["balance_sheet"] = {
                "total_assets": _safe_get(latest, "Total Assets"),
                "total_liabilities": _safe_get(latest, "Total Liabilities Net Minority Interest"),
                "total_equity": _safe_get(latest, "Stockholders Equity"),
                "cash_and_equivalents": _safe_get(latest, "Cash And Cash Equivalents"),
                "total_debt": _safe_get(latest, "Total Debt"),
                "current_assets": _safe_get(latest, "Current Assets"),
                "current_liabilities": _safe_get(latest, "Current Liabilities"),
            }
        
        # Extract key cash flow metrics
        if not cash_flow.empty:
            latest = cash_flow.iloc[:, 0]
            result["cash_flow"] = {
                "operating_cash_flow": _safe_get(latest, "Operating Cash Flow"),
                "investing_cash_flow": _safe_get(latest, "Investing Cash Flow"),
                "financing_cash_flow": _safe_get(latest, "Financing Cash Flow"),
                "free_cash_flow": _safe_get(latest, "Free Cash Flow"),
                "capital_expenditure": _safe_get(latest, "Capital Expenditure"),
            }
        
        return result
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def get_earnings_history(ticker: str) -> Dict[str, Any]:
    """Get earnings history and upcoming earnings dates.
    
    Args:
        ticker: Stock ticker symbol
        
    Returns:
        Dictionary containing earnings history and calendar
    """
    try:
        stock = yf.Ticker(ticker)
        
        result = {
            "status": "success",
            "ticker": ticker.upper(),
            "earnings_history": [],
            "next_earnings_date": None,
        }
        
        # Get earnings history
        earnings = stock.earnings_history
        if earnings is not None and not earnings.empty:
            result["earnings_history"] = [
                {
                    "date": _safe_serialize(row.get("Earnings Date", "N/A")),
                    "eps_estimate": _safe_serialize(row.get("EPS Estimate")),
                    "eps_actual": _safe_serialize(row.get("Reported EPS")),
                    "surprise_percent": _safe_serialize(row.get("Surprise(%)")),
                }
                for _, row in earnings.tail(8).iterrows()
            ]
        
        # Get earnings calendar
        try:
            calendar = stock.calendar
            if calendar is not None:
                if isinstance(calendar, dict):
                    earnings_date = calendar.get("Earnings Date", [None])[0] if calendar.get("Earnings Date") else None
                    result["next_earnings_date"] = _safe_serialize(earnings_date)
        except Exception:
            pass
        
        return result
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def _format_market_cap(value: int) -> str:
    """Format market cap with appropriate suffix."""
    if not value:
        return "N/A"
    if value >= 1e12:
        return f"${value / 1e12:.2f}T"
    elif value >= 1e9:
        return f"${value / 1e9:.2f}B"
    elif value >= 1e6:
        return f"${value / 1e6:.2f}M"
    return f"${value:,.0f}"


def _safe_get(series: pd.Series, key: str) -> Optional[float]:
    """Safely get a value from a pandas Series."""
    try:
        value = series.get(key)
        if pd.isna(value):
            return None
        return round(float(value), 2)
    except Exception:
        return None
