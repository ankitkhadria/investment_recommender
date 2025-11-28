

"""
Test the ADK agent integration.

Run with: python -m tests.test_adk_agent
"""

import asyncio
import sys
import os

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.mark.asyncio
async def test_agent():
    """Test the investment advisor agent with a sample query."""
    
    print("\n" + "="*60)
    print("Testing Investment Advisor Agent")
    print("="*60 + "\n")
    
    try:
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types
        from investment_agent import root_agent
        
        # Create session service and runner
        session_service = InMemorySessionService()
        runner = Runner(
            agent=root_agent,
            app_name="investment_advisor_test",
            session_service=session_service,
        )
        
        # Create a session
        session = await session_service.create_session(
            app_name="investment_advisor_test",
            user_id="test_user",
        )
        
        # Test query - must be a Content object, not a string
        test_query = "Analyze AAPL stock and give me an investment recommendation"
        content = types.Content(role="user", parts=[types.Part(text=test_query)])
        
        print(f"Query: {test_query}\n")
        print("-" * 60)
        
        # Run the agent
        async for event in runner.run_async(
            user_id="test_user",
            session_id=session.id,
            new_message=content,
        ):
            if hasattr(event, 'content') and event.content:
                print(event.content)
        
        print("\n" + "="*60)
        print("Agent test completed successfully!")
        print("="*60)
        
    except ImportError as e:
        print(f"Note: Google ADK not installed. Skipping agent test.")
        print(f"Install with: pip install google-adk")
        print(f"\nError details: {e}")
        
        # Run basic tool tests instead
        print("\nRunning basic tool tests instead...")
        await test_tools()


@pytest.mark.asyncio
async def test_tools():
    """Test the underlying tools without ADK."""
    
    from investment_agent.tools.market_data import get_stock_data, get_company_info
    from investment_agent.tools.technical import calculate_technical_indicators
    from investment_agent.tools.risk import calculate_risk_metrics, check_risk_guardrails
    
    ticker = "AAPL"
    
    print(f"\nAnalyzing {ticker}...\n")
    
    # Test market data
    print("1. Fetching market data...")
    stock_data = get_stock_data(ticker)
    if stock_data["status"] == "success":
        print(f"   ✓ Current Price: ${stock_data['latest_price']}")
        print(f"   ✓ Change: {stock_data['change_percent']:+.2f}%")
    
    # Test company info
    print("\n2. Fetching company info...")
    company = get_company_info(ticker)
    if company["status"] == "success":
        print(f"   ✓ Company: {company['name']}")
        print(f"   ✓ Sector: {company['sector']}")
        print(f"   ✓ Market Cap: {company['market_cap_formatted']}")
    
    # Test technical analysis
    print("\n3. Running technical analysis...")
    technical = calculate_technical_indicators(ticker)
    if technical["status"] == "success":
        rsi = technical['indicators'].get('rsi', {}).get('value', 'N/A')
        print(f"   ✓ RSI: {rsi}")
        print(f"   ✓ Signal: {technical['overall_signal']}")
        print(f"   ✓ Signal Strength: {technical['signal_strength']:.0%}")
    
    # Test risk analysis
    print("\n4. Running risk analysis...")
    risk = calculate_risk_metrics(ticker)
    if risk["status"] == "success":
        print(f"   ✓ Beta: {risk['beta']['value']}")
        print(f"   ✓ Sharpe Ratio: {risk['sharpe_ratio']['value']}")
        print(f"   ✓ Risk Level: {risk['overall_risk_score']['level']}")
    
    # Test guardrails
    print("\n5. Checking risk guardrails...")
    guardrails = check_risk_guardrails(ticker)
    if guardrails["status"] == "success":
        status = "✓ PASSED" if guardrails['passed_all_checks'] else "✗ FAILED"
        print(f"   {status}")
        for check in guardrails['checks']:
            icon = "✓" if check['passed'] else "✗"
            print(f"     {icon} {check['check']}: {check['reason']}")
    
    print("\n" + "="*60)
    print("All tool tests completed!")
    print("="*60)


if __name__ == "__main__":
    asyncio.run(test_agent())
