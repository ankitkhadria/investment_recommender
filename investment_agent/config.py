
# you may not use this file except in compliance with the License.

"""Configuration for the Investment Recommender Agent System."""

import os
from dataclasses import dataclass, field
from typing import List

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure for Google AI Studio (non-Vertex AI)
# Set to use API key instead of Vertex AI authentication
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "False")


@dataclass
class RiskGuardrails:
    """Risk management guardrails for safe investing."""
    
    # Penny stock threshold
    min_stock_price: float = 5.0
    
    # Maximum Beta allowed (volatility relative to market)
    max_beta: float = 3.0
    
    # Minimum market cap (in billions USD)
    min_market_cap: float = 1.0
    
    # Maximum drawdown allowed (as decimal)
    max_drawdown: float = 0.50
    
    # Minimum Sharpe Ratio for consideration
    min_sharpe_ratio: float = 0.0
    
    # Asset types to exclude
    excluded_asset_types: List[str] = field(default_factory=lambda: [
        "cryptocurrency",  # High volatility
        "penny_stock",     # High risk
        "spac",            # Speculative
    ])


@dataclass
class InvestmentConfiguration:
    """Configuration for the investment recommender system.
    
    Attributes:
        primary_model: Main model for complex reasoning and synthesis
        fast_model: Faster model for data processing and simple tasks
        risk_guardrails: Risk management guardrails
        max_retries: Maximum retry attempts for agent operations
        enable_backtesting: Whether backtesting mode is enabled
    """
    
    # Model configurations - using Gemini models
    primary_model: str = "gemini-2.0-flash"
    fast_model: str = "gemini-2.0-flash"
    
    # Risk management
    risk_guardrails: RiskGuardrails = field(default_factory=RiskGuardrails)
    
    # Operational settings
    max_retries: int = 3
    max_search_iterations: int = 5
    enable_backtesting: bool = False
    
    # Data settings
    default_lookback_days: int = 365
    news_lookback_days: int = 30
    
    # API Keys (from environment)
    alpha_vantage_api_key: str = field(
        default_factory=lambda: os.getenv("ALPHA_VANTAGE_API_KEY", "")
    )
    
    # Debug settings
    debug: bool = field(
        default_factory=lambda: os.getenv("DEBUG", "False").lower() == "true"
    )


# Global configuration instance
config = InvestmentConfiguration()
