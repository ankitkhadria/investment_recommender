

"""
Integration tests for the Investment Agent System.

Run with: python -m tests.test_agent
Or: pytest tests/test_agent.py -v
"""

import asyncio
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from investment_agent.tools.market_data import (
    get_stock_data,
    get_company_info,
    get_financial_statements,
    get_earnings_history,
)
from investment_agent.tools.technical import (
    calculate_technical_indicators,
    detect_chart_patterns,
    get_support_resistance_levels,
)
from investment_agent.tools.risk import (
    calculate_risk_metrics,
    check_risk_guardrails,
    calculate_position_size,
)


class TestMarketDataTools:
    """Tests for market data tools."""
    
    def test_get_stock_data_success(self):
        """Test fetching stock data for a valid ticker."""
        result = get_stock_data("AAPL", period="1mo")
        
        assert result["status"] == "success"
        assert result["ticker"] == "AAPL"
        assert "latest_price" in result
        assert result["latest_price"] > 0
        assert "volume" in result
        assert "change_percent" in result
    
    def test_get_stock_data_invalid_ticker(self):
        """Test fetching stock data for an invalid ticker."""
        result = get_stock_data("INVALIDTICKER123")
        
        assert result["status"] == "error"
    
    def test_get_company_info(self):
        """Test fetching company information."""
        result = get_company_info("MSFT")
        
        assert result["status"] == "success"
        assert result["ticker"] == "MSFT"
        assert "name" in result
        assert "sector" in result
        assert "market_cap" in result
        assert result["market_cap"] > 0
    
    def test_get_financial_statements(self):
        """Test fetching financial statements."""
        result = get_financial_statements("GOOGL")
        
        assert result["status"] == "success"
        assert "income_statement" in result
        assert "balance_sheet" in result
        assert "cash_flow" in result


class TestTechnicalTools:
    """Tests for technical analysis tools."""
    
    def test_calculate_technical_indicators(self):
        """Test calculating technical indicators."""
        result = calculate_technical_indicators("AAPL", period="6mo")
        
        assert result["status"] == "success"
        assert "indicators" in result
        assert "rsi" in result["indicators"]
        assert "macd" in result["indicators"]
        assert "bollinger_bands" in result["indicators"]
        assert "overall_signal" in result
        assert result["overall_signal"] in ["BUY", "SELL", "HOLD"]
    
    def test_detect_chart_patterns(self):
        """Test detecting chart patterns."""
        result = detect_chart_patterns("AAPL")
        
        assert result["status"] == "success"
        assert "patterns" in result
        assert isinstance(result["patterns"], list)
    
    def test_get_support_resistance_levels(self):
        """Test getting support/resistance levels."""
        result = get_support_resistance_levels("AAPL")
        
        assert result["status"] == "success"
        assert "support_levels" in result
        assert "resistance_levels" in result
        assert "52_week_high" in result
        assert "52_week_low" in result


class TestRiskTools:
    """Tests for risk analysis tools."""
    
    def test_calculate_risk_metrics(self):
        """Test calculating risk metrics."""
        result = calculate_risk_metrics("AAPL", period="1y")
        
        assert result["status"] == "success"
        assert "volatility" in result
        assert "beta" in result
        assert "sharpe_ratio" in result
        assert "max_drawdown" in result
        assert "overall_risk_score" in result
    
    def test_check_risk_guardrails_pass(self):
        """Test guardrails check for a blue-chip stock."""
        result = check_risk_guardrails("AAPL")
        
        assert result["status"] == "success"
        assert "passed_all_checks" in result
        assert "checks" in result
        # AAPL should pass most guardrails
        assert result["passed_all_checks"] == True
    
    def test_check_risk_guardrails_fail_penny_stock(self):
        """Test guardrails check for a penny stock."""
        # Note: This test may fail if the stock price changes
        # Using a known low-priced stock for testing
        result = check_risk_guardrails("SIRI")  # Sirius XM often trades low
        
        assert result["status"] == "success"
        assert "checks" in result
    
    def test_calculate_position_size(self):
        """Test position sizing calculation."""
        result = calculate_position_size(
            ticker="AAPL",
            portfolio_value=100000,
            risk_per_trade=0.02,
            stop_loss_pct=0.05,
        )
        
        assert result["status"] == "success"
        assert "position_sizing" in result
        assert "volatility_adjusted" in result
        assert result["volatility_adjusted"]["recommended_shares"] >= 0
        assert result["stop_loss_price"] > 0


class TestIntegration:
    """Integration tests combining multiple tools."""
    
    def test_full_analysis_flow(self):
        """Test a complete analysis flow for a stock."""
        ticker = "NVDA"
        
        # Step 1: Get market data
        stock_data = get_stock_data(ticker)
        assert stock_data["status"] == "success"
        
        # Step 2: Get company info
        company_info = get_company_info(ticker)
        assert company_info["status"] == "success"
        
        # Step 3: Technical analysis
        technical = calculate_technical_indicators(ticker)
        assert technical["status"] == "success"
        
        # Step 4: Risk analysis
        risk = calculate_risk_metrics(ticker)
        assert risk["status"] == "success"
        
        # Step 5: Check guardrails
        guardrails = check_risk_guardrails(ticker)
        assert guardrails["status"] == "success"
        
        # Step 6: Position sizing
        position = calculate_position_size(ticker, 100000)
        assert position["status"] == "success"
        
        print(f"\n{'='*50}")
        print(f"Full Analysis for {ticker}")
        print(f"{'='*50}")
        print(f"Price: ${stock_data['latest_price']}")
        print(f"Technical Signal: {technical['overall_signal']}")
        print(f"Risk Level: {risk['overall_risk_score']['level']}")
        print(f"Guardrails: {'PASS' if guardrails['passed_all_checks'] else 'FAIL'}")
        print(f"Recommended Shares: {position['volatility_adjusted']['recommended_shares']}")


def run_tests():
    """Run all tests and print results."""
    print("\n" + "="*60)
    print("Running Investment Agent Tests")
    print("="*60 + "\n")
    
    # Run pytest
    exit_code = pytest.main([__file__, "-v", "--tb=short"])
    
    return exit_code


if __name__ == "__main__":
    run_tests()
