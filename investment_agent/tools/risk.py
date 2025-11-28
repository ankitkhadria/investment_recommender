

"""Risk analysis and management tools."""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import yfinance as yf

from ..config import config


def calculate_risk_metrics(ticker: str, period: str = "1y", benchmark: str = "^GSPC") -> Dict[str, Any]:
    """Calculate comprehensive risk metrics for a stock.
    
    Args:
        ticker: Stock ticker symbol
        period: Data period for analysis
        benchmark: Benchmark index for comparison (default: S&P 500)
        
    Returns:
        Dictionary containing risk metrics
    """
    try:
        # Fetch stock data
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        
        if df.empty:
            return {
                "status": "error",
                "message": f"No data found for {ticker}",
                "ticker": ticker
            }
        
        # Fetch benchmark data
        bench = yf.Ticker(benchmark)
        bench_df = bench.history(period=period)
        
        # Calculate returns
        df["Returns"] = df["Close"].pct_change()
        
        result = {
            "status": "success",
            "ticker": ticker.upper(),
            "analysis_period": period,
            "data_points": len(df),
        }
        
        # Basic volatility metrics
        daily_volatility = df["Returns"].std()
        annual_volatility = daily_volatility * np.sqrt(252)
        
        result["volatility"] = {
            "daily": round(daily_volatility * 100, 4),
            "annualized": round(annual_volatility * 100, 2),
            "interpretation": _interpret_volatility(annual_volatility),
        }
        
        # Beta calculation
        if not bench_df.empty:
            bench_df["Returns"] = bench_df["Close"].pct_change()
            
            # Align dates
            merged = pd.merge(
                df["Returns"].reset_index(),
                bench_df["Returns"].reset_index(),
                on="Date",
                suffixes=("_stock", "_bench")
            ).dropna()
            
            if len(merged) > 20:
                covariance = merged["Returns_stock"].cov(merged["Returns_bench"])
                benchmark_variance = merged["Returns_bench"].var()
                beta = covariance / benchmark_variance if benchmark_variance != 0 else 1
                
                # Alpha calculation (Jensen's Alpha)
                risk_free_rate = 0.05 / 252  # Approximate daily risk-free rate
                stock_return = merged["Returns_stock"].mean()
                bench_return = merged["Returns_bench"].mean()
                alpha = (stock_return - risk_free_rate) - beta * (bench_return - risk_free_rate)
                annual_alpha = alpha * 252
                
                result["beta"] = {
                    "value": round(beta, 3),
                    "interpretation": _interpret_beta(beta),
                }
                
                result["alpha"] = {
                    "daily": round(alpha * 100, 4),
                    "annualized": round(annual_alpha * 100, 2),
                    "interpretation": "Outperforming" if annual_alpha > 0 else "Underperforming",
                }
        
        # Sharpe Ratio
        risk_free_rate = 0.05  # Approximate annual risk-free rate
        excess_returns = df["Returns"].mean() * 252 - risk_free_rate
        sharpe_ratio = excess_returns / annual_volatility if annual_volatility != 0 else 0
        
        result["sharpe_ratio"] = {
            "value": round(sharpe_ratio, 3),
            "interpretation": _interpret_sharpe(sharpe_ratio),
        }
        
        # Sortino Ratio (only downside volatility)
        negative_returns = df["Returns"][df["Returns"] < 0]
        downside_volatility = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else annual_volatility
        sortino_ratio = excess_returns / downside_volatility if downside_volatility != 0 else 0
        
        result["sortino_ratio"] = {
            "value": round(sortino_ratio, 3),
            "interpretation": "Good" if sortino_ratio > 1 else "Average" if sortino_ratio > 0 else "Poor",
        }
        
        # Maximum Drawdown
        cumulative_returns = (1 + df["Returns"]).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdowns = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdowns.min()
        
        result["max_drawdown"] = {
            "value": round(max_drawdown * 100, 2),
            "interpretation": _interpret_drawdown(max_drawdown),
        }
        
        # Value at Risk (VaR) - 95% confidence
        var_95 = np.percentile(df["Returns"].dropna(), 5)
        
        result["var_95"] = {
            "daily": round(var_95 * 100, 2),
            "interpretation": f"95% confidence daily loss will not exceed {abs(round(var_95 * 100, 2))}%",
        }
        
        # Calmar Ratio
        annual_return = df["Returns"].mean() * 252
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        result["calmar_ratio"] = {
            "value": round(calmar_ratio, 3),
            "interpretation": "Good" if calmar_ratio > 1 else "Average" if calmar_ratio > 0.5 else "Poor",
        }
        
        # Overall Risk Score (0-100, higher = more risky)
        risk_score = _calculate_risk_score(result)
        result["overall_risk_score"] = {
            "value": risk_score,
            "level": _risk_level(risk_score),
        }
        
        return result
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def check_risk_guardrails(ticker: str) -> Dict[str, Any]:
    """Check if a stock passes risk guardrails.
    
    Args:
        ticker: Stock ticker symbol
        
    Returns:
        Dictionary containing guardrail check results
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        guardrails = config.risk_guardrails
        checks = []
        passed_all = True
        
        # Check minimum stock price (penny stock filter)
        current_price = info.get("currentPrice") or info.get("regularMarketPrice", 0)
        if current_price < guardrails.min_stock_price:
            checks.append({
                "check": "Penny Stock Filter",
                "passed": False,
                "reason": f"Price ${current_price} is below minimum ${guardrails.min_stock_price}",
                "severity": "HIGH"
            })
            passed_all = False
        else:
            checks.append({
                "check": "Penny Stock Filter",
                "passed": True,
                "reason": f"Price ${current_price} is above minimum ${guardrails.min_stock_price}",
                "severity": "NONE"
            })
        
        # Check Beta
        beta = info.get("beta", 1)
        beta_str = f"{beta:.2f}" if beta else "N/A"
        if beta and beta > guardrails.max_beta:
            checks.append({
                "check": "Beta Check",
                "passed": False,
                "reason": f"Beta {beta_str} exceeds maximum {guardrails.max_beta}",
                "severity": "HIGH"
            })
            passed_all = False
        else:
            checks.append({
                "check": "Beta Check",
                "passed": True,
                "reason": f"Beta {beta_str} is within acceptable range",
                "severity": "NONE"
            })
        
        # Check Market Cap
        market_cap = info.get("marketCap", 0)
        market_cap_billions = market_cap / 1e9 if market_cap else 0
        if market_cap_billions < guardrails.min_market_cap:
            checks.append({
                "check": "Market Cap Filter",
                "passed": False,
                "reason": f"Market cap ${market_cap_billions:.2f}B is below minimum ${guardrails.min_market_cap}B",
                "severity": "MEDIUM"
            })
            passed_all = False
        else:
            checks.append({
                "check": "Market Cap Filter",
                "passed": True,
                "reason": f"Market cap ${market_cap_billions:.2f}B meets minimum requirement",
                "severity": "NONE"
            })
        
        # Check historical drawdown
        hist = stock.history(period="1y")
        if not hist.empty:
            cumulative_returns = (1 + hist["Close"].pct_change()).cumprod()
            running_max = cumulative_returns.expanding().max()
            drawdowns = (cumulative_returns - running_max) / running_max
            max_drawdown = abs(drawdowns.min())
            
            if max_drawdown > guardrails.max_drawdown:
                checks.append({
                    "check": "Maximum Drawdown",
                    "passed": False,
                    "reason": f"Max drawdown {max_drawdown*100:.1f}% exceeds limit {guardrails.max_drawdown*100:.1f}%",
                    "severity": "MEDIUM"
                })
                passed_all = False
            else:
                checks.append({
                    "check": "Maximum Drawdown",
                    "passed": True,
                    "reason": f"Max drawdown {max_drawdown*100:.1f}% is within limits",
                    "severity": "NONE"
                })
        
        return {
            "status": "success",
            "ticker": ticker.upper(),
            "passed_all_checks": passed_all,
            "checks": checks,
            "recommendation": "APPROVED for consideration" if passed_all else "FLAGGED for risk concerns",
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def calculate_position_size(
    ticker: str,
    portfolio_value: float,
    risk_per_trade: float = 0.02,
    stop_loss_pct: float = 0.05
) -> Dict[str, Any]:
    """Calculate recommended position size based on risk parameters.
    
    Args:
        ticker: Stock ticker symbol
        portfolio_value: Total portfolio value
        risk_per_trade: Maximum risk per trade as decimal (default 2%)
        stop_loss_pct: Stop loss percentage as decimal (default 5%)
        
    Returns:
        Dictionary containing position size recommendations
    """
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        current_price = info.get("currentPrice") or info.get("regularMarketPrice", 0)
        
        if not current_price:
            return {
                "status": "error",
                "message": "Could not get current price",
                "ticker": ticker
            }
        
        # Calculate maximum risk amount
        max_risk_amount = portfolio_value * risk_per_trade
        
        # Calculate position size based on stop loss
        risk_per_share = current_price * stop_loss_pct
        max_shares = int(max_risk_amount / risk_per_share) if risk_per_share > 0 else 0
        position_value = max_shares * current_price
        position_pct = (position_value / portfolio_value) * 100 if portfolio_value > 0 else 0
        
        # Volatility-adjusted position size
        hist = stock.history(period="3mo")
        if not hist.empty:
            daily_vol = hist["Close"].pct_change().std()
            annual_vol = daily_vol * np.sqrt(252)
            
            # Reduce position for high volatility stocks
            vol_adjustment = min(1.0, 0.20 / annual_vol) if annual_vol > 0.20 else 1.0
            adjusted_shares = int(max_shares * vol_adjustment)
            adjusted_value = adjusted_shares * current_price
        else:
            vol_adjustment = 1.0
            adjusted_shares = max_shares
            adjusted_value = position_value
        
        return {
            "status": "success",
            "ticker": ticker.upper(),
            "current_price": round(current_price, 2),
            "portfolio_value": round(portfolio_value, 2),
            "risk_parameters": {
                "risk_per_trade": f"{risk_per_trade * 100}%",
                "stop_loss": f"{stop_loss_pct * 100}%",
            },
            "position_sizing": {
                "max_risk_amount": round(max_risk_amount, 2),
                "standard_shares": max_shares,
                "standard_value": round(position_value, 2),
                "standard_pct_of_portfolio": round(position_pct, 2),
            },
            "volatility_adjusted": {
                "adjustment_factor": round(vol_adjustment, 2),
                "recommended_shares": adjusted_shares,
                "recommended_value": round(adjusted_value, 2),
                "pct_of_portfolio": round((adjusted_value / portfolio_value) * 100, 2) if portfolio_value > 0 else 0,
            },
            "stop_loss_price": round(current_price * (1 - stop_loss_pct), 2),
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def _interpret_volatility(annual_vol: float) -> str:
    """Interpret annualized volatility."""
    if annual_vol < 0.15:
        return "Low volatility - stable stock"
    elif annual_vol < 0.25:
        return "Moderate volatility - typical for market"
    elif annual_vol < 0.40:
        return "High volatility - expect significant swings"
    else:
        return "Very high volatility - extremely risky"


def _interpret_beta(beta: float) -> str:
    """Interpret beta value."""
    if beta < 0:
        return "Negative correlation with market - hedge potential"
    elif beta < 0.5:
        return "Low beta - less volatile than market"
    elif beta < 1.0:
        return "Below market volatility"
    elif beta < 1.5:
        return "Slightly above market volatility"
    elif beta < 2.0:
        return "High beta - significantly more volatile"
    else:
        return "Very high beta - extreme volatility"


def _interpret_sharpe(sharpe: float) -> str:
    """Interpret Sharpe ratio."""
    if sharpe < 0:
        return "Negative - underperforming risk-free rate"
    elif sharpe < 0.5:
        return "Poor risk-adjusted returns"
    elif sharpe < 1.0:
        return "Acceptable risk-adjusted returns"
    elif sharpe < 2.0:
        return "Good risk-adjusted returns"
    else:
        return "Excellent risk-adjusted returns"


def _interpret_drawdown(drawdown: float) -> str:
    """Interpret maximum drawdown."""
    dd = abs(drawdown)
    if dd < 0.10:
        return "Low drawdown - stable performance"
    elif dd < 0.20:
        return "Moderate drawdown - normal for equities"
    elif dd < 0.30:
        return "Significant drawdown - elevated risk"
    elif dd < 0.50:
        return "High drawdown - substantial risk"
    else:
        return "Severe drawdown - extreme risk"


def _calculate_risk_score(metrics: Dict[str, Any]) -> int:
    """Calculate overall risk score from 0-100."""
    score = 50  # Start neutral
    
    # Adjust for volatility
    vol = metrics.get("volatility", {}).get("annualized", 20)
    if vol > 40:
        score += 20
    elif vol > 25:
        score += 10
    elif vol < 15:
        score -= 10
    
    # Adjust for beta
    beta = metrics.get("beta", {}).get("value", 1)
    if beta:
        if beta > 2:
            score += 15
        elif beta > 1.5:
            score += 10
        elif beta < 0.5:
            score -= 5
    
    # Adjust for max drawdown
    dd = abs(metrics.get("max_drawdown", {}).get("value", 20))
    if dd > 50:
        score += 15
    elif dd > 30:
        score += 10
    elif dd < 10:
        score -= 5
    
    # Adjust for Sharpe ratio
    sharpe = metrics.get("sharpe_ratio", {}).get("value", 0)
    if sharpe < 0:
        score += 10
    elif sharpe > 1:
        score -= 10
    
    return max(0, min(100, score))


def _risk_level(score: int) -> str:
    """Convert risk score to risk level."""
    if score < 30:
        return "LOW"
    elif score < 50:
        return "MODERATE"
    elif score < 70:
        return "HIGH"
    else:
        return "VERY HIGH"
