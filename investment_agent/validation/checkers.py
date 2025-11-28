

"""Validation checkers for agent outputs.

These checkers ensure that each agent produces valid output before
the workflow continues. They implement the LoopAgent validation pattern
from Google ADK.
"""

from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions


class DataScoutValidationChecker(BaseAgent):
    """Validates that the Data Scout agent has produced valid market data."""

    async def _run_async_impl(
        self, context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        market_data = context.session.state.get("market_data")
        
        if market_data and len(str(market_data)) > 100:
            # Valid market data exists
            yield Event(
                author=self.name,
                actions=EventActions(escalate=True),
            )
        else:
            # Invalid or missing data - loop will retry
            yield Event(author=self.name)


class SentimentValidationChecker(BaseAgent):
    """Validates that the News Analyst has produced valid sentiment analysis."""

    async def _run_async_impl(
        self, context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        sentiment = context.session.state.get("sentiment_analysis")
        
        if sentiment and len(str(sentiment)) > 100:
            # Valid sentiment analysis exists
            yield Event(
                author=self.name,
                actions=EventActions(escalate=True),
            )
        else:
            # Invalid or missing analysis - loop will retry
            yield Event(author=self.name)


class TechnicalValidationChecker(BaseAgent):
    """Validates that the Quant agent has produced valid technical analysis."""

    async def _run_async_impl(
        self, context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        technical = context.session.state.get("technical_analysis")
        
        if technical and len(str(technical)) > 100:
            # Check for key indicators
            technical_str = str(technical).lower()
            has_rsi = "rsi" in technical_str
            has_macd = "macd" in technical_str
            has_signal = any(s in technical_str for s in ["buy", "sell", "hold"])
            
            if has_rsi and has_macd and has_signal:
                yield Event(
                    author=self.name,
                    actions=EventActions(escalate=True),
                )
                return
        
        # Invalid or incomplete analysis - loop will retry
        yield Event(author=self.name)


class RiskValidationChecker(BaseAgent):
    """Validates that the Risk Officer has produced valid risk analysis."""

    async def _run_async_impl(
        self, context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        risk = context.session.state.get("risk_analysis")
        
        if risk and len(str(risk)) > 100:
            # Check for key risk metrics
            risk_str = str(risk).lower()
            has_guardrails = "guardrail" in risk_str or "pass" in risk_str or "fail" in risk_str
            has_risk_level = any(s in risk_str for s in ["low", "moderate", "high", "approved", "rejected"])
            
            if has_guardrails and has_risk_level:
                yield Event(
                    author=self.name,
                    actions=EventActions(escalate=True),
                )
                return
        
        # Invalid or incomplete analysis - loop will retry
        yield Event(author=self.name)


class InvestmentMemoValidationChecker(BaseAgent):
    """Validates that the Portfolio Manager has produced a valid Investment Memo."""

    async def _run_async_impl(
        self, context: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        memo = context.session.state.get("investment_memo")
        
        if memo and len(str(memo)) > 500:
            memo_str = str(memo).lower()
            
            # Check for required sections
            has_recommendation = any(s in memo_str for s in ["buy", "sell", "hold"])
            has_thesis = "thesis" in memo_str or "summary" in memo_str
            has_evidence = "evidence" in memo_str or "analysis" in memo_str
            has_risk = "risk" in memo_str
            has_action = "action" in memo_str or "entry" in memo_str
            
            if has_recommendation and has_thesis and has_evidence and has_risk:
                yield Event(
                    author=self.name,
                    actions=EventActions(escalate=True),
                )
                return
        
        # Invalid or incomplete memo - loop will retry
        yield Event(author=self.name)
