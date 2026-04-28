# Alternative Data Equity Research

**Can free alternative data predict consumer equity returns? Mostly no but I did find something else**

Python · SQLite · scikit-learn · Plotly · Streamlit

---

## Project overview

I wanted to test the question: can you build a useful equity signal for the consumer/retail sector using only free alternative data — Google Trends, news sentiment, and hiring-search volume?  The study covers 10 large-cap stocks over four years (2022–2026).

The short answer to my question was - no, you cannot.  Google Trends, news sentiment, and job search data contribute 0% feature importance in the machine learning models, and the composite signal.  However, while testing my question I found something else, which is that the technical features I'd built as controls (volatility, RSI, distance from moving averages) were doing all the work — and they pointed the wrong way for momentum. Inverting them into a contrarian signal produced a long-only backtest of +205% over four years at a 0.61 Sharpe.

So the project ended up being two things: a clean negative result on free alt data, and a working mean-reversion signal on consumer/retail names. 

> **Portfolio context:** This project sits alongside: [equity-trading-cost-analysis](https://github.com/rosesparrow/equity-trading-cost-analysis) (execution analytics) and [execution-quality-db](https://github.com/rosesparrow/execution-quality-db) (SQL and database design) — together they cover the research-to-execution pipeline.

## Universe

| Ticker | Company | Segment |
|--------|---------|---------|
| AMZN | Amazon | E-commerce |
| WMT | Walmart | Defensive Retail |
| TGT | Target | Mid-market Retail |
| NKE | Nike | Brand / Apparel |
| LVMUY | LVMH | Luxury |
| ITX.MC | Inditex | Fast Fashion |
| MELI | MercadoLibre | EM E-commerce |
| COST | Costco | Value Retail |
| ULTA | Ulta Beauty | Specialty Retail |
| BKNG | Booking Holdings | Travel / Discretionary |

Ten consumer/retail large caps spread across sub-sectors. Small enough to debug, big enough to run a quintile backtest on.

## Phases

| Phase | Focus | Output |
|-------|-------|------------|
| 1. Data collection | Price data, Google Trends, news sentiment, job trends | SQLite database with 10,000+ daily price records, 4,300+ weekly trend records |
| 2. Feature engineering | 46 features per stock per day across five signal categories | Momentum, sentiment, brand trends, hiring momentum, relative strength |
| 3. Statistical analysis | Information coefficient, signal decay, quintile backtests | IC analysis showing weak/negative predictive power for alt data signals |
| 4. Machine learning | Linear regression and Random Forest with time-series cross-validation | Feature importance confirming price/volatility features dominate; alt data features at 0% |
| 5. Signal pivot | Contrarian (mean reversion) signal built from technical features only | +205% total return, 0.61 Sharpe ratio over four years |
| 6. Dashboard | Interactive Streamlit app for signal exploration and backtest visualisation | Live signal heatmap, stock deep-dive, contrarian opportunities |

## Key findings

### What didn't work

The original hypothesis: Google Trends brand interest, news sentiment, and hiring search momentum would predict relative equity returns — was not supported by the data.

- **News sentiment** contributed 0% feature importance. The free-tier NewsAPI limitation (one month of history, 100 requests per day) meant only 224 sentiment records were available against 10,000+ price records. The data was simply not enough to be useful.
- **Google Trends (brand search)** contributed 0% feature importance. Weekly frequency created a mismatch against daily price data, and brand search interest showed no lead-lag relationship with returns.
- **Job trends (hiring searches)** contributed 0% feature importance. Same weekly frequency limitation, and hiring momentum proved to be a trailing rather than leading indicator.

### What did work

When the original momentum-based composite signal was tested, it showed a **negative** correlation with forward returns — the bottom quintile outperformed the top quintile. This inversion suggested mean reversion rather than momentum was the dominant regime in consumer/retail equities over this period (2022–2026, covering the post-COVID demand reset, inflation shock, rate cycle, and the AI-driven concentration in mega-caps).

Rebuilding the signal as a contrarian (mean reversion) strategy using only the features that showed predictive power produced a viable result:

| Component | Weight | Logic |
|-----------|--------|-------|
| Volatility (20-day) | 25% | High volatility = reversion potential |
| RSI-14 | 25% | Oversold = buy, overbought = sell |
| Price vs MA-20 | 20% | Far below moving average = buy |
| Price vs MA-50 | 20% | Far below moving average = buy |
| Relative strength | 10% | Weak relative performer = reversion candidate |

**Contrarian long-only performance (2022–2026):** +205% total return, +34% annualised, 0.61 Sharpe.  Roughly double the original momentum composite.

### How to read this

The result is consistent with the behavioural finance literature on mean reversion in retail-heavy sectors: consumer stocks tend to overshoot on both sentiment extremes, creating systematic reversion opportunities. The failure of the alternative data signals likely reflects data quality constraints (free-tier limitations) rather than a fundamental absence of signal — paid alternative data providers that deliver daily granularity and years of history would enable a more rigorous test.

## Stack

| Component | Technology |
|-----------|-----------|
| Language | Python (pandas, numpy, scikit-learn) |
| Database | SQLite |
| Data sources | yfinance (prices), pytrends (Google Trends), NewsAPI (sentiment) |
| ML models | Linear Regression, Random Forest with time-series cross-validation |
| Visualisation | Plotly, Streamlit |
| Statistical methods | Spearman IC, signal decay analysis, quintile backtesting, turnover analysis |

## Repository layout

```
├── data_collection.py           # Phase 1: price, trends, sentiment, job data pipeline
├── feature_engineering.py       # Phase 2: 46-feature signal construction
├── statistical_analysis.py      # Phase 3: IC, signal decay, quintile backtests
├── machine_learning.py          # Phase 4: Linear Reg + Random Forest
├── contrarian_signal.py         # Phase 5: Mean reversion signal rebuild
├── dashboard.py                 # Phase 6: Streamlit interactive dashboard
├── config.py                    # Universe, parameters, paths
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (phases 1–5)
python data_collection.py
python feature_engineering.py
python statistical_analysis.py
python machine_learning.py
python contrarian_signal.py

# Launch the interactive dashboard
streamlit run dashboard.py
```

## Caveats

- **Free-tier data**: the alt-data finding is bounded by what the free APIs let me see. A real test needs paid data.
- **Single sector, ten names**: the mean-reversion result may not transfer to other sectors or regimes. Tech, energy, financials would each behave differently.
- **No transaction costs**: backtest returns are gross of slippage, commissions, and market impact.
- **Survivorship bias**: all ten names survived the period.
- **Backtest, not live**: the contrarian signal is research-only. 

---

*Part of a portfolio on quantitative equity research and alt data.*
