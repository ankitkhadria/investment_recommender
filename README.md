# Multi-Agent Investment Recommender

A production-grade, multi-agent AI system that analyzes financial markets to provide investment recommendations. Built with Google Gemini and LangGraph orchestration.

![Architecture](./docs/architecture.svg)

## 🏗️ Architecture

The system uses a **"Committee of Experts"** architecture with five specialized agents:

```
┌─────────────────────────────────────────────────────────────────┐
│                    PORTFOLIO MANAGER (Synthesis Agent)          │
│                    Aggregates all insights → Final Decision     │
└─────────────────────────────┬───────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          │                   │                   │
          ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│   DATA SCOUT    │ │  NEWS ANALYST   │ │     QUANT       │
│  (Market Data)  │ │  (Sentiment)    │ │ (Technical)     │
│   yfinance      │ │ Google Search   │ │  pandas-ta      │
└─────────────────┘ └─────────────────┘ └─────────────────┘
          │                   │                   │
          └───────────────────┼───────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  RISK OFFICER   │
                    │  (Compliance)   │
                    │   Guardrails    │
                    └─────────────────┘
```

### Agent Responsibilities

| Agent | Role | Tools |
|-------|------|-------|
| **Data Scout** | Fetches OHLCV data, balance sheets, cash flow | yfinance, Pandas |
| **News Analyst** | Searches news, analyzes sentiment (Bullish/Bearish) | Google Search Grounding |
| **Quant** | Calculates RSI, MACD, Bollinger Bands, detects patterns | pandas-ta |
| **Risk Officer** | Analyzes Beta, Sharpe Ratio, drawdown, enforces guardrails | Custom risk models |
| **Portfolio Manager** | Synthesizes all inputs → Buy/Sell/Hold with Investment Memo | LangGraph orchestration |

## 🚀 Features

- **Explainability**: Every decision references specific data points
  - *"Buy because RSI is 35 AND CEO sentiment is positive"*
- **Backtesting Module**: Run agents against historical data to prove efficacy
- **Async Execution**: Real-time performance with parallel agent execution
- **Grounded Responses**: All recommendations backed by verifiable data

## 📦 Tech Stack

- **Core LLM**: Google Gemini 1.5 Pro (via Vertex AI)
- **Orchestration**: LangGraph (Google Agent patterns)
- **Data Sources**: Yahoo Finance, Google Search, AlphaVantage
- **Backend**: Python, FastAPI
- **Frontend**: Streamlit

## 🛠️ Installation

### Prerequisites

- Python 3.10+
- Gemini API
- AlphaVantage API key

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/ankitkhadria/ai-investment-recommender.git
cd ai-investment-recommender
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your credentials
```
## 🎮 Usage

### Run with ADK Web Interface
```bash
adk web
```


### Run FastAPI Server
```bash
uvicorn app.api:app --reload --port 8000
```

### Run Analysis for a Stock
```python
from investment_agent import analyze_stock

result = await analyze_stock("AAPL")
print(result.recommendation)  # BUY, SELL, or HOLD
print(result.investment_memo)  # Detailed explanation
```

## 📊 Backtesting

```bash
python -m tests.backtest --ticker AAPL --start 2023-01-01 --end 2024-01-01
```

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=investment_agent --cov-report=html

# Run specific test
python -m tests.test_agent
```

## 📁 Project Structure

```
ai_investment/
├── investment_agent/          # Main agent package
│   ├── __init__.py
│   ├── agent.py              # Root orchestrator agent
│   ├── config.py             # Configuration settings
│   ├── tools/                # Custom tools for agents
│   │   ├── market_data.py    # yfinance wrapper
│   │   ├── technical.py      # Technical indicators
│   │   └── risk.py           # Risk calculations
│   ├── sub_agents/           # Specialized agents
│   │   ├── data_scout.py
│   │   ├── news_analyst.py
│   │   ├── quant.py
│   │   ├── risk_officer.py
│   │   └── portfolio_manager.py
│   └── validation/           # Output validators
├── app/                      # Web applications
│   ├── api.py               # FastAPI backend
│   └── streamlit_app.py     # Streamlit frontend
├── tests/                   # Test suite
│   ├── test_agent.py
│   └── backtest.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 🔒 Risk Guardrails

The Risk Officer enforces these safety rules:
- ❌ No penny stocks (< $5)
- ❌ No extremely volatile assets (Beta > 3)
- ❌ Position size limits based on volatility
- ⚠️ Warning on high drawdown securities

## Acknowledgments

- Inspired by [Google ADK Samples](https://github.com/google/adk-samples)
