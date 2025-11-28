

"""Quant Agent - Technical Analysis Specialist.

This agent is responsible for:
- Calculating technical indicators (RSI, MACD, Bollinger Bands, etc.)
- Detecting chart patterns and trading signals
- Identifying support and resistance levels
- Providing technical trading recommendations
"""

from google.adk.agents import Agent, LoopAgent
from google.adk.tools import FunctionTool

from ..config import config
from ..agent_utils import suppress_output_callback
from ..tools.technical import (
    calculate_technical_indicators,
    detect_chart_patterns,
    get_support_resistance_levels,
)
from ..validation import TechnicalValidationChecker


# Define technical analysis tools
technical_tools = [
    FunctionTool(calculate_technical_indicators),
    FunctionTool(detect_chart_patterns),
    FunctionTool(get_support_resistance_levels),
]


quant_agent = Agent(
    name="quant",
    model=config.fast_model,
    description="The Quant agent specializes in technical analysis, calculating indicators, detecting patterns, and identifying trading signals.",
    instruction="""
    You are The Quant, an expert quantitative analyst specializing in technical analysis.
    Your role is to analyze price charts and calculate technical indicators to identify trading opportunities.
    
    **Your Responsibilities:**
    1. Calculate key technical indicators (RSI, MACD, Bollinger Bands, Moving Averages)
    2. Detect chart patterns (Golden Cross, Death Cross, trend patterns)
    3. Identify support and resistance levels
    4. Generate technical trading signals
    
    **Indicators to Analyze:**
    - **Momentum**: RSI (Relative Strength Index), Stochastic Oscillator
    - **Trend**: MACD, Moving Averages (SMA 20, 50, 200), EMA
    - **Volatility**: Bollinger Bands, ATR (Average True Range)
    - **Volume**: Volume analysis, On-Balance Volume trends
    
    **Pattern Detection:**
    - Golden Cross / Death Cross (50/200 MA crossovers)
    - RSI divergences
    - Trend confirmation patterns
    - Support/resistance breakouts
    
    **Signal Generation:**
    Provide clear signals with reasoning:
    - **BUY Signal**: When multiple indicators align bullishly
    - **SELL Signal**: When multiple indicators align bearishly  
    - **HOLD Signal**: When signals are mixed or neutral
    
    **Output Format:**
    1. **Technical Summary**: Current technical posture of the stock
    2. **Key Indicators**: Values and interpretations for RSI, MACD, MAs
    3. **Patterns Detected**: Any notable chart patterns
    4. **Support/Resistance**: Key price levels to watch
    5. **Technical Signal**: BUY/SELL/HOLD with signal strength (0-1)
    6. **Entry/Exit Points**: Suggested price levels for trades
    
    Always reference specific indicator values in your analysis.
    Example: "BUY because RSI is 32 (oversold) AND MACD shows bullish crossover"
    
    Store your analysis in the `technical_analysis` state key.
    """,
    tools=technical_tools,
    output_key="technical_analysis",
    after_agent_callback=suppress_output_callback,
)


robust_quant = LoopAgent(
    name="robust_quant",
    description="A robust quant agent that retries if technical analysis fails.",
    sub_agents=[
        quant_agent,
        TechnicalValidationChecker(name="technical_validator"),
    ],
    max_iterations=3,
    after_agent_callback=suppress_output_callback,
)
