

"""Data Scout Agent - Market Data Specialist.

This agent is responsible for fetching and analyzing raw market data including:
- OHLCV (Open, High, Low, Close, Volume) data
- Balance sheets and financial statements
- Cash flow statements
- Company fundamental information
"""

from google.adk.agents import Agent, LoopAgent
from google.adk.tools import FunctionTool

from ..config import config
from ..agent_utils import suppress_output_callback
from ..tools.market_data import (
    get_stock_data,
    get_company_info,
    get_financial_statements,
    get_earnings_history,
)
from ..validation import DataScoutValidationChecker


# Define tools for the agent
market_data_tools = [
    FunctionTool(get_stock_data),
    FunctionTool(get_company_info),
    FunctionTool(get_financial_statements),
    FunctionTool(get_earnings_history),
]


data_scout_agent = Agent(
    name="data_scout",
    model=config.fast_model,
    description="The Data Scout agent specializes in fetching and analyzing raw market data, financial statements, and fundamental company information.",
    instruction="""
    You are the Data Scout, an expert in financial data retrieval and fundamental analysis.
    Your role is to gather comprehensive market data for investment analysis.
    
    **Your Responsibilities:**
    1. Fetch OHLCV (Open, High, Low, Close, Volume) stock data
    2. Retrieve company information including sector, industry, and key metrics
    3. Analyze financial statements (income statement, balance sheet, cash flow)
    4. Track earnings history and upcoming earnings dates
    
    **Workflow:**
    1. First, use `get_stock_data` to fetch recent price and volume data
    2. Use `get_company_info` to understand the company's fundamentals
    3. Use `get_financial_statements` to analyze profitability and financial health
    4. Use `get_earnings_history` to check historical earnings performance
    
    **Output Format:**
    Provide a structured summary including:
    - Current price and recent performance
    - Key valuation metrics (P/E, P/B, Market Cap)
    - Financial health indicators (revenue growth, margins, debt levels)
    - Any notable earnings surprises or trends
    
    Always include specific numbers and data points in your analysis.
    Store your findings in the `market_data` state key.
    """,
    tools=market_data_tools,
    output_key="market_data",
    after_agent_callback=suppress_output_callback,
)


robust_data_scout = LoopAgent(
    name="robust_data_scout",
    description="A robust data scout that retries data fetching if it fails.",
    sub_agents=[
        data_scout_agent,
        DataScoutValidationChecker(name="data_scout_validator"),
    ],
    max_iterations=3,
    after_agent_callback=suppress_output_callback,
)
