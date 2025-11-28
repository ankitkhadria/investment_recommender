
# you may not use this file except in compliance with the License.

"""Utility functions for the investment agent system."""

from typing import Any, Dict
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse


def suppress_output_callback(callback_context: CallbackContext) -> LlmResponse | None:
    """Callback to suppress intermediate agent outputs.
    
    Used for sub-agents whose output should not be shown to the user directly,
    but rather processed by the parent agent.
    """
    return None


def format_currency(value: float, currency: str = "USD") -> str:
    """Format a value as currency."""
    if currency == "USD":
        return f"${value:,.2f}"
    return f"{value:,.2f} {currency}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a value as percentage."""
    return f"{value * 100:.{decimals}f}%"


def format_large_number(value: float) -> str:
    """Format large numbers with K, M, B suffixes."""
    if value >= 1e12:
        return f"${value / 1e12:.2f}T"
    elif value >= 1e9:
        return f"${value / 1e9:.2f}B"
    elif value >= 1e6:
        return f"${value / 1e6:.2f}M"
    elif value >= 1e3:
        return f"${value / 1e3:.2f}K"
    return f"${value:.2f}"


def calculate_confidence_score(signals: Dict[str, Any]) -> float:
    """Calculate overall confidence score from multiple signals.
    
    Args:
        signals: Dictionary of signal names to their values
        
    Returns:
        Confidence score between 0 and 1
    """
    if not signals:
        return 0.0
    
    # Weight different signal sources
    weights = {
        "technical": 0.25,
        "fundamental": 0.30,
        "sentiment": 0.20,
        "risk": 0.25,
    }
    
    total_weight = 0
    weighted_score = 0
    
    for signal_type, weight in weights.items():
        if signal_type in signals and signals[signal_type] is not None:
            score = signals[signal_type]
            if isinstance(score, (int, float)):
                weighted_score += score * weight
                total_weight += weight
    
    if total_weight == 0:
        return 0.5  # Neutral confidence if no valid signals
    
    return weighted_score / total_weight
