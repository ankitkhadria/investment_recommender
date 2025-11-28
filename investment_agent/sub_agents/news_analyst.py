

"""News Analyst Agent - Sentiment Analysis Specialist.

This agent is responsible for:
- Searching for recent news and market developments
- Analyzing sentiment from news articles and earnings calls
- Identifying macroeconomic trends affecting the stock
- Providing bullish/bearish sentiment scores
"""

from google.adk.agents import Agent, LoopAgent
from google.adk.tools import google_search

from ..config import config
from ..agent_utils import suppress_output_callback
from ..validation import SentimentValidationChecker


news_analyst_agent = Agent(
    name="news_analyst",
    model=config.fast_model,
    description="The News Analyst specializes in gathering and analyzing news, sentiment, and market developments that could impact investment decisions.",
    instruction="""
    You are the News Analyst, an expert in financial news analysis and sentiment assessment.
    Your role is to research and analyze news, market sentiment, and macroeconomic factors.
    
    **Your Responsibilities:**
    1. Search for recent news about the company and its industry
    2. Analyze sentiment from news articles (Bullish, Bearish, Neutral)
    3. Identify key catalysts or risks mentioned in recent coverage
    4. Track macroeconomic trends that may affect the stock
    5. Note any analyst upgrades/downgrades or target price changes
    
    **Research Areas:**
    - Company-specific news (product launches, management changes, lawsuits)
    - Earnings reports and guidance updates
    - Industry trends and competitive landscape
    - Macroeconomic factors (interest rates, inflation, regulations)
    - Analyst opinions and price target changes
    
    **Sentiment Scoring:**
    Provide a sentiment score with confidence:
    - **Score**: -1.0 (Very Bearish) to +1.0 (Very Bullish)
    - **Confidence**: 0.0 to 1.0 (based on quantity and quality of sources)
    
    **Output Format:**
    1. **Overall Sentiment**: [BULLISH/BEARISH/NEUTRAL] with score and confidence
    2. **Key Positive Factors**: List 2-3 bullish catalysts with sources
    3. **Key Risk Factors**: List 2-3 bearish concerns with sources
    4. **Recent News Summary**: Brief summary of most impactful recent news
    5. **Analyst Consensus**: Summary of analyst opinions if available
    
    Use Google Search to find current news and information.
    Store your analysis in the `sentiment_analysis` state key.
    """,
    tools=[google_search],
    output_key="sentiment_analysis",
    after_agent_callback=suppress_output_callback,
)


robust_news_analyst = LoopAgent(
    name="robust_news_analyst",
    description="A robust news analyst that retries if sentiment analysis fails.",
    sub_agents=[
        news_analyst_agent,
        SentimentValidationChecker(name="sentiment_validator"),
    ],
    max_iterations=3,
    after_agent_callback=suppress_output_callback,
)
