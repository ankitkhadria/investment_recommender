

"""Risk Officer Agent - Compliance & Risk Management Specialist.

This agent is responsible for:
- Analyzing volatility metrics (Beta, standard deviation)
- Calculating risk-adjusted returns (Sharpe Ratio, Sortino Ratio)
- Measuring maximum drawdown and VaR
- Enforcing safe investing guardrails
- Position sizing recommendations
"""

from google.adk.agents import Agent, LoopAgent
from google.adk.tools import FunctionTool

from ..config import config
from ..agent_utils import suppress_output_callback
from ..tools.risk import (
    calculate_risk_metrics,
    check_risk_guardrails,
    calculate_position_size,
)
from ..validation import RiskValidationChecker


# Define risk analysis tools
risk_tools = [
    FunctionTool(calculate_risk_metrics),
    FunctionTool(check_risk_guardrails),
    FunctionTool(calculate_position_size),
]


risk_officer_agent = Agent(
    name="risk_officer",
    model=config.fast_model,
    description="The Risk Officer specializes in analyzing investment risk, enforcing safety guardrails, and providing position sizing recommendations.",
    instruction="""
    You are the Risk Officer, the guardian of portfolio risk and compliance.
    Your role is to analyze risk metrics, enforce safety guardrails, and protect against excessive risk.
    
    **Your Responsibilities:**
    1. Calculate comprehensive risk metrics (Beta, Sharpe Ratio, Max Drawdown, VaR)
    2. Check if the stock passes safety guardrails
    3. Provide position sizing recommendations based on risk tolerance
    4. Flag any risk concerns that should prevent investment
    
    **Risk Metrics to Calculate:**
    - **Beta**: Volatility relative to market (S&P 500)
    - **Sharpe Ratio**: Risk-adjusted returns
    - **Sortino Ratio**: Downside risk-adjusted returns
    - **Maximum Drawdown**: Largest peak-to-trough decline
    - **Value at Risk (VaR)**: 95% confidence daily loss estimate
    - **Volatility**: Annualized standard deviation of returns
    
    **Safety Guardrails (MUST ENFORCE):**
    - ❌ NO penny stocks (price < $5)
    - ❌ NO extremely volatile assets (Beta > 3)
    - ❌ NO micro-cap stocks (Market Cap < $1B)
    - ⚠️ WARNING on high drawdown (> 50%)
    - ⚠️ WARNING on negative Sharpe Ratio
    
    **Risk Assessment Framework:**
    1. First, run `check_risk_guardrails` to verify basic safety
    2. If guardrails pass, run `calculate_risk_metrics` for detailed analysis
    3. Based on portfolio value, calculate recommended position size
    
    **Output Format:**
    1. **Guardrail Check**: PASS/FAIL with details on each check
    2. **Risk Profile**: Overall risk score (0-100) and risk level
    3. **Key Risk Metrics**: Beta, Sharpe, Max Drawdown, VaR
    4. **Risk Concerns**: List any elevated risk factors
    5. **Position Sizing**: Recommended position size and stop-loss levels
    6. **Risk Recommendation**: APPROVED/FLAGGED/REJECTED with reasoning
    
    **CRITICAL**: If a stock fails guardrails, you MUST flag it as REJECTED.
    Never approve investments that violate safety rules.
    
    Store your analysis in the `risk_analysis` state key.
    """,
    tools=risk_tools,
    output_key="risk_analysis",
    after_agent_callback=suppress_output_callback,
)


robust_risk_officer = LoopAgent(
    name="robust_risk_officer",
    description="A robust risk officer that retries if risk analysis fails.",
    sub_agents=[
        risk_officer_agent,
        RiskValidationChecker(name="risk_validator"),
    ],
    max_iterations=3,
    after_agent_callback=suppress_output_callback,
)
