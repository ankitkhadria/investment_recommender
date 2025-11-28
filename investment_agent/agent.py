

"""
Main Investment Advisor Agent - Root Orchestrator

This is the main agent that orchestrates the multi-agent investment
recommendation system following the "Committee of Experts" architecture.
"""

import datetime
from typing import Optional

from google.adk.agents import Agent, LoopAgent, SequentialAgent
from google.adk.tools import FunctionTool

from .config import config
from .sub_agents import (
    robust_data_scout,
    robust_news_analyst,
    robust_quant,
    robust_risk_officer,
    portfolio_manager_agent,
)
from .validation import InvestmentMemoValidationChecker


def save_investment_report(report: str, ticker: str) -> dict:
    """Saves the investment report to a file.
    
    Args:
        report: The investment report/memo content
        ticker: Stock ticker symbol
        
    Returns:
        Status dictionary
    """
    filename = f"investment_report_{ticker}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    try:
        with open(filename, "w") as f:
            f.write(report)
        return {"status": "success", "filename": filename}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# Sequential agent to run all analysis agents in order
analysis_pipeline = SequentialAgent(
    name="analysis_pipeline",
    description="Runs all analysis agents in sequence to gather comprehensive data.",
    sub_agents=[
        robust_data_scout,
        robust_news_analyst,
        robust_quant,
        robust_risk_officer,
    ],
)


# Main Investment Advisor Agent
investment_advisor_agent = Agent(
    name="investment_advisor",
    model=config.primary_model,
    description="The primary investment advisory agent that orchestrates a committee of expert agents to provide comprehensive investment recommendations.",
    instruction=f"""
    You are the Investment Advisor, the lead orchestrator of a multi-agent investment analysis system.
    Your job is to help users analyze stocks and provide investment recommendations.
    
    **Your Committee of Experts:**
    1. **Data Scout** (`robust_data_scout`): Fetches market data and fundamentals
    2. **News Analyst** (`robust_news_analyst`): Analyzes news and sentiment
    3. **Quant** (`robust_quant`): Performs technical analysis
    4. **Risk Officer** (`robust_risk_officer`): Assesses risk and enforces guardrails
    5. **Portfolio Manager** (`portfolio_manager`): Synthesizes final recommendation
    
    **Workflow:**
    When a user asks to analyze a stock:
    
    1. **Acknowledge**: Confirm the ticker and explain you'll run a comprehensive analysis
    
    2. **Analysis Phase**: Run the analysis pipeline to gather data:
       - First, delegate to `analysis_pipeline` which runs all specialist agents
       - This populates: market_data, sentiment_analysis, technical_analysis, risk_analysis
    
    3. **Synthesis Phase**: After all data is gathered, delegate to `portfolio_manager`
       - The Portfolio Manager synthesizes all inputs into a final Investment Memo
    
    4. **Present Results**: Share the Investment Memo with the user
       - Highlight the recommendation (BUY/SELL/HOLD)
       - Summarize key supporting evidence
       - Note important risk factors
    
    5. **Save Option**: Offer to save the report using `save_investment_report`
    
    **Important Guidelines:**
    - Always wait for all agents to complete before making recommendations
    - If the Risk Officer flags a stock as REJECTED, communicate this clearly
    - Be transparent about the limitations of the analysis
    - Remind users this is for educational purposes and not financial advice
    
    **Response Style:**
    - Be professional but approachable
    - Use clear formatting with headers and bullet points
    - Include specific numbers and data points
    - Always explain the "why" behind recommendations
    
    Current date: {datetime.datetime.now().strftime("%Y-%m-%d")}
    
    **DISCLAIMER**: Always remind users that this analysis is for educational and 
    informational purposes only and does not constitute financial advice.
    """,
    sub_agents=[
        analysis_pipeline,
        portfolio_manager_agent,
    ],
    tools=[
        FunctionTool(save_investment_report),
    ],
    output_key="final_response",
)


# Root agent for ADK compatibility
root_agent = investment_advisor_agent
