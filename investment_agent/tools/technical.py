

"""Technical analysis tools using pandas-ta."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

try:
    import pandas_ta as ta
except ImportError:
    ta = None


def calculate_technical_indicators(
    ticker: str,
    period: str = "1y"
) -> Dict[str, Any]:
    """Calculate comprehensive technical indicators for a stock.
    
    Args:
        ticker: Stock ticker symbol
        period: Data period for analysis
        
    Returns:
        Dictionary containing technical indicators and signals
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
        
        result = {
            "status": "success",
            "ticker": ticker.upper(),
            "current_price": round(df["Close"].iloc[-1], 2),
            "indicators": {},
            "signals": [],
            "overall_signal": "NEUTRAL",
            "signal_strength": 0.0,
        }
        
        # Calculate Moving Averages
        df["SMA_20"] = df["Close"].rolling(window=20).mean()
        df["SMA_50"] = df["Close"].rolling(window=50).mean()
        df["SMA_200"] = df["Close"].rolling(window=200).mean()
        df["EMA_12"] = df["Close"].ewm(span=12, adjust=False).mean()
        df["EMA_26"] = df["Close"].ewm(span=26, adjust=False).mean()
        
        result["indicators"]["moving_averages"] = {
            "sma_20": round(df["SMA_20"].iloc[-1], 2) if not pd.isna(df["SMA_20"].iloc[-1]) else None,
            "sma_50": round(df["SMA_50"].iloc[-1], 2) if not pd.isna(df["SMA_50"].iloc[-1]) else None,
            "sma_200": round(df["SMA_200"].iloc[-1], 2) if not pd.isna(df["SMA_200"].iloc[-1]) else None,
            "ema_12": round(df["EMA_12"].iloc[-1], 2) if not pd.isna(df["EMA_12"].iloc[-1]) else None,
            "ema_26": round(df["EMA_26"].iloc[-1], 2) if not pd.isna(df["EMA_26"].iloc[-1]) else None,
        }
        
        # RSI (Relative Strength Index)
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
        rsi_value = df["RSI"].iloc[-1]
        
        result["indicators"]["rsi"] = {
            "value": round(rsi_value, 2) if not pd.isna(rsi_value) else None,
            "interpretation": _interpret_rsi(rsi_value),
        }
        
        # MACD
        df["MACD"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
        df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
        
        macd = df["MACD"].iloc[-1]
        macd_signal = df["MACD_Signal"].iloc[-1]
        macd_hist = df["MACD_Histogram"].iloc[-1]
        
        result["indicators"]["macd"] = {
            "macd": round(macd, 4) if not pd.isna(macd) else None,
            "signal": round(macd_signal, 4) if not pd.isna(macd_signal) else None,
            "histogram": round(macd_hist, 4) if not pd.isna(macd_hist) else None,
            "interpretation": _interpret_macd(macd, macd_signal, macd_hist),
        }
        
        # Bollinger Bands
        df["BB_Middle"] = df["Close"].rolling(window=20).mean()
        df["BB_Std"] = df["Close"].rolling(window=20).std()
        df["BB_Upper"] = df["BB_Middle"] + (df["BB_Std"] * 2)
        df["BB_Lower"] = df["BB_Middle"] - (df["BB_Std"] * 2)
        
        current_price = df["Close"].iloc[-1]
        bb_upper = df["BB_Upper"].iloc[-1]
        bb_lower = df["BB_Lower"].iloc[-1]
        bb_middle = df["BB_Middle"].iloc[-1]
        
        result["indicators"]["bollinger_bands"] = {
            "upper": round(bb_upper, 2) if not pd.isna(bb_upper) else None,
            "middle": round(bb_middle, 2) if not pd.isna(bb_middle) else None,
            "lower": round(bb_lower, 2) if not pd.isna(bb_lower) else None,
            "bandwidth": round((bb_upper - bb_lower) / bb_middle * 100, 2) if not pd.isna(bb_middle) and bb_middle != 0 else None,
            "position": _bb_position(current_price, bb_upper, bb_lower, bb_middle),
        }
        
        # Stochastic Oscillator
        low_14 = df["Low"].rolling(window=14).min()
        high_14 = df["High"].rolling(window=14).max()
        df["Stoch_K"] = ((df["Close"] - low_14) / (high_14 - low_14)) * 100
        df["Stoch_D"] = df["Stoch_K"].rolling(window=3).mean()
        
        stoch_k = df["Stoch_K"].iloc[-1]
        stoch_d = df["Stoch_D"].iloc[-1]
        
        result["indicators"]["stochastic"] = {
            "k": round(stoch_k, 2) if not pd.isna(stoch_k) else None,
            "d": round(stoch_d, 2) if not pd.isna(stoch_d) else None,
            "interpretation": _interpret_stochastic(stoch_k, stoch_d),
        }
        
        # Volume Analysis
        df["Volume_SMA"] = df["Volume"].rolling(window=20).mean()
        volume_ratio = df["Volume"].iloc[-1] / df["Volume_SMA"].iloc[-1] if df["Volume_SMA"].iloc[-1] > 0 else 1
        
        result["indicators"]["volume"] = {
            "current": int(df["Volume"].iloc[-1]),
            "average_20d": int(df["Volume_SMA"].iloc[-1]) if not pd.isna(df["Volume_SMA"].iloc[-1]) else None,
            "ratio": round(volume_ratio, 2),
            "interpretation": "High volume" if volume_ratio > 1.5 else "Normal volume" if volume_ratio > 0.5 else "Low volume",
        }
        
        # ATR (Average True Range) for volatility
        high_low = df["High"] - df["Low"]
        high_close = np.abs(df["High"] - df["Close"].shift())
        low_close = np.abs(df["Low"] - df["Close"].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df["ATR"] = tr.rolling(window=14).mean()
        
        atr = df["ATR"].iloc[-1]
        atr_percent = (atr / current_price) * 100 if current_price > 0 else 0
        
        result["indicators"]["atr"] = {
            "value": round(atr, 2) if not pd.isna(atr) else None,
            "percent": round(atr_percent, 2),
            "volatility_level": "High" if atr_percent > 3 else "Medium" if atr_percent > 1.5 else "Low",
        }
        
        # Generate signals
        signals = _generate_signals(df, result["indicators"])
        result["signals"] = signals
        result["overall_signal"], result["signal_strength"] = _calculate_overall_signal(signals)
        
        return result
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def detect_chart_patterns(ticker: str, period: str = "6mo") -> Dict[str, Any]:
    """Detect common chart patterns.
    
    Args:
        ticker: Stock ticker symbol
        period: Data period for pattern detection
        
    Returns:
        Dictionary containing detected patterns
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        
        if df.empty:
            return {
                "status": "error",
                "message": f"No data found for {ticker}",
                "ticker": ticker
            }
        
        patterns = []
        
        # Golden Cross / Death Cross detection
        df["SMA_50"] = df["Close"].rolling(window=50).mean()
        df["SMA_200"] = df["Close"].rolling(window=200).mean()
        
        if len(df) > 200:
            # Check for recent crossover (last 5 days)
            for i in range(-5, 0):
                if (df["SMA_50"].iloc[i-1] < df["SMA_200"].iloc[i-1] and 
                    df["SMA_50"].iloc[i] > df["SMA_200"].iloc[i]):
                    patterns.append({
                        "pattern": "Golden Cross",
                        "signal": "BULLISH",
                        "description": "50-day SMA crossed above 200-day SMA - strong bullish signal",
                        "date": df.index[i].strftime("%Y-%m-%d"),
                        "confidence": 0.8
                    })
                    break
                elif (df["SMA_50"].iloc[i-1] > df["SMA_200"].iloc[i-1] and 
                      df["SMA_50"].iloc[i] < df["SMA_200"].iloc[i]):
                    patterns.append({
                        "pattern": "Death Cross",
                        "signal": "BEARISH",
                        "description": "50-day SMA crossed below 200-day SMA - strong bearish signal",
                        "date": df.index[i].strftime("%Y-%m-%d"),
                        "confidence": 0.8
                    })
                    break
        
        # Trend analysis
        sma_50 = df["SMA_50"].iloc[-1]
        sma_200 = df["SMA_200"].iloc[-1]
        current_price = df["Close"].iloc[-1]
        
        if not pd.isna(sma_50) and not pd.isna(sma_200):
            if current_price > sma_50 > sma_200:
                patterns.append({
                    "pattern": "Strong Uptrend",
                    "signal": "BULLISH",
                    "description": "Price above both 50 and 200 SMA with 50 above 200",
                    "confidence": 0.7
                })
            elif current_price < sma_50 < sma_200:
                patterns.append({
                    "pattern": "Strong Downtrend",
                    "signal": "BEARISH",
                    "description": "Price below both 50 and 200 SMA with 50 below 200",
                    "confidence": 0.7
                })
        
        # RSI Divergence (simplified)
        delta = df["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["RSI"] = 100 - (100 / (1 + rs))
        
        rsi = df["RSI"].iloc[-1]
        if rsi < 30 and df["Close"].iloc[-1] > df["Close"].iloc[-5]:
            patterns.append({
                "pattern": "Bullish RSI Divergence",
                "signal": "BULLISH",
                "description": "RSI oversold while price making higher lows",
                "confidence": 0.6
            })
        elif rsi > 70 and df["Close"].iloc[-1] < df["Close"].iloc[-5]:
            patterns.append({
                "pattern": "Bearish RSI Divergence",
                "signal": "BEARISH", 
                "description": "RSI overbought while price making lower highs",
                "confidence": 0.6
            })
        
        return {
            "status": "success",
            "ticker": ticker.upper(),
            "patterns_detected": len(patterns),
            "patterns": patterns,
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def get_support_resistance_levels(ticker: str, period: str = "1y") -> Dict[str, Any]:
    """Calculate support and resistance levels.
    
    Args:
        ticker: Stock ticker symbol
        period: Data period for analysis
        
    Returns:
        Dictionary containing support and resistance levels
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period)
        
        if df.empty:
            return {
                "status": "error",
                "message": f"No data found for {ticker}",
                "ticker": ticker
            }
        
        current_price = df["Close"].iloc[-1]
        
        # Find pivot points
        pivots = []
        for i in range(2, len(df) - 2):
            if df["High"].iloc[i] > df["High"].iloc[i-1] and df["High"].iloc[i] > df["High"].iloc[i-2] and \
               df["High"].iloc[i] > df["High"].iloc[i+1] and df["High"].iloc[i] > df["High"].iloc[i+2]:
                pivots.append({"type": "resistance", "price": df["High"].iloc[i]})
            if df["Low"].iloc[i] < df["Low"].iloc[i-1] and df["Low"].iloc[i] < df["Low"].iloc[i-2] and \
               df["Low"].iloc[i] < df["Low"].iloc[i+1] and df["Low"].iloc[i] < df["Low"].iloc[i+2]:
                pivots.append({"type": "support", "price": df["Low"].iloc[i]})
        
        # Cluster nearby levels
        support_levels = sorted([p["price"] for p in pivots if p["type"] == "support" and p["price"] < current_price])
        resistance_levels = sorted([p["price"] for p in pivots if p["type"] == "resistance" and p["price"] > current_price])
        
        # Take top 3 nearest levels
        nearest_support = support_levels[-3:] if len(support_levels) >= 3 else support_levels
        nearest_resistance = resistance_levels[:3] if len(resistance_levels) >= 3 else resistance_levels
        
        # 52-week levels
        week_52_high = df["High"].max()
        week_52_low = df["Low"].min()
        
        return {
            "status": "success",
            "ticker": ticker.upper(),
            "current_price": round(current_price, 2),
            "support_levels": [round(s, 2) for s in nearest_support],
            "resistance_levels": [round(r, 2) for r in nearest_resistance],
            "52_week_high": round(week_52_high, 2),
            "52_week_low": round(week_52_low, 2),
            "distance_to_52w_high": round((week_52_high - current_price) / current_price * 100, 2),
            "distance_to_52w_low": round((current_price - week_52_low) / current_price * 100, 2),
        }
        
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "ticker": ticker
        }


def _interpret_rsi(rsi: float) -> str:
    """Interpret RSI value."""
    if pd.isna(rsi):
        return "N/A"
    if rsi > 70:
        return "Overbought - potential sell signal"
    elif rsi > 60:
        return "Bullish momentum"
    elif rsi > 40:
        return "Neutral"
    elif rsi > 30:
        return "Bearish momentum"
    else:
        return "Oversold - potential buy signal"


def _interpret_macd(macd: float, signal: float, histogram: float) -> str:
    """Interpret MACD values."""
    if pd.isna(macd) or pd.isna(signal):
        return "N/A"
    
    if macd > signal and histogram > 0:
        if histogram > abs(macd * 0.1):
            return "Strong bullish momentum"
        return "Bullish momentum"
    elif macd < signal and histogram < 0:
        if abs(histogram) > abs(macd * 0.1):
            return "Strong bearish momentum"
        return "Bearish momentum"
    return "Neutral - potential crossover"


def _interpret_stochastic(k: float, d: float) -> str:
    """Interpret Stochastic Oscillator values."""
    if pd.isna(k) or pd.isna(d):
        return "N/A"
    
    if k > 80 and d > 80:
        return "Overbought territory"
    elif k < 20 and d < 20:
        return "Oversold territory"
    elif k > d:
        return "Bullish momentum"
    else:
        return "Bearish momentum"


def _bb_position(price: float, upper: float, lower: float, middle: float) -> str:
    """Determine price position within Bollinger Bands."""
    if pd.isna(upper) or pd.isna(lower):
        return "N/A"
    
    if price > upper:
        return "Above upper band - overbought"
    elif price > middle:
        return "Upper half - bullish"
    elif price > lower:
        return "Lower half - bearish"
    else:
        return "Below lower band - oversold"


def _generate_signals(df: pd.DataFrame, indicators: Dict) -> List[Dict]:
    """Generate trading signals from indicators."""
    signals = []
    
    # RSI signals
    rsi = indicators.get("rsi", {}).get("value")
    if rsi is not None:
        if rsi < 30:
            signals.append({"type": "RSI", "signal": "BUY", "reason": f"RSI at {rsi} indicates oversold conditions", "weight": 0.2})
        elif rsi > 70:
            signals.append({"type": "RSI", "signal": "SELL", "reason": f"RSI at {rsi} indicates overbought conditions", "weight": 0.2})
    
    # MACD signals
    macd = indicators.get("macd", {})
    if macd.get("histogram") is not None:
        if macd["macd"] > macd["signal"] and macd["histogram"] > 0:
            signals.append({"type": "MACD", "signal": "BUY", "reason": "MACD bullish crossover with positive histogram", "weight": 0.25})
        elif macd["macd"] < macd["signal"] and macd["histogram"] < 0:
            signals.append({"type": "MACD", "signal": "SELL", "reason": "MACD bearish crossover with negative histogram", "weight": 0.25})
    
    # Moving Average signals
    ma = indicators.get("moving_averages", {})
    if ma.get("sma_50") and ma.get("sma_200"):
        current_price = df["Close"].iloc[-1]
        if current_price > ma["sma_50"] > ma["sma_200"]:
            signals.append({"type": "MA", "signal": "BUY", "reason": "Price above 50 & 200 SMA - strong uptrend", "weight": 0.3})
        elif current_price < ma["sma_50"] < ma["sma_200"]:
            signals.append({"type": "MA", "signal": "SELL", "reason": "Price below 50 & 200 SMA - strong downtrend", "weight": 0.3})
    
    # Bollinger Band signals
    bb = indicators.get("bollinger_bands", {})
    if bb.get("lower") and bb.get("upper"):
        current_price = df["Close"].iloc[-1]
        if current_price < bb["lower"]:
            signals.append({"type": "BB", "signal": "BUY", "reason": "Price below lower Bollinger Band - oversold", "weight": 0.15})
        elif current_price > bb["upper"]:
            signals.append({"type": "BB", "signal": "SELL", "reason": "Price above upper Bollinger Band - overbought", "weight": 0.15})
    
    return signals


def _calculate_overall_signal(signals: List[Dict]) -> tuple:
    """Calculate overall signal from individual signals."""
    if not signals:
        return "HOLD", 0.0
    
    buy_weight = sum(s["weight"] for s in signals if s["signal"] == "BUY")
    sell_weight = sum(s["weight"] for s in signals if s["signal"] == "SELL")
    
    total_weight = buy_weight + sell_weight
    if total_weight == 0:
        return "HOLD", 0.0
    
    if buy_weight > sell_weight:
        return "BUY", round(buy_weight / total_weight, 2)
    elif sell_weight > buy_weight:
        return "SELL", round(sell_weight / total_weight, 2)
    else:
        return "HOLD", 0.5
