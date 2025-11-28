

"""Tools package for the Investment Agent."""

from .market_data import (
    get_stock_data,
    get_company_info,
    get_financial_statements,
    get_earnings_history,
)
from .technical import (
    calculate_technical_indicators,
    detect_chart_patterns,
    get_support_resistance_levels,
)
from .risk import (
    calculate_risk_metrics,
    check_risk_guardrails,
    calculate_position_size,
)

__all__ = [
    # Market Data
    "get_stock_data",
    "get_company_info", 
    "get_financial_statements",
    "get_earnings_history",
    # Technical Analysis
    "calculate_technical_indicators",
    "detect_chart_patterns",
    "get_support_resistance_levels",
    # Risk Management
    "calculate_risk_metrics",
    "check_risk_guardrails",
    "calculate_position_size",
]
