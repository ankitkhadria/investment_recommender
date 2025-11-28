

"""Sub-agents package for the Investment Recommender System."""

from .data_scout import data_scout_agent, robust_data_scout
from .news_analyst import news_analyst_agent, robust_news_analyst
from .quant import quant_agent, robust_quant
from .risk_officer import risk_officer_agent, robust_risk_officer
from .portfolio_manager import portfolio_manager_agent

__all__ = [
    "data_scout_agent",
    "robust_data_scout",
    "news_analyst_agent", 
    "robust_news_analyst",
    "quant_agent",
    "robust_quant",
    "risk_officer_agent",
    "robust_risk_officer",
    "portfolio_manager_agent",
]
