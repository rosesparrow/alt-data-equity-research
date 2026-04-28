"""
dashboard.py — Phase 6: Interactive Streamlit dashboard
Visualises the full research pipeline: signal heatmap, stock deep-dive,
backtest results, ML feature importance, and contrarian opportunities.

Usage:
    streamlit run dashboard.py
"""

import sqlite3
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import DB_PATH, PROCESSED_DIR, UNIVERSE

st.set_page_config(page_title="Alt Data Equity Research", layout="wide")


# -----------------------------------------------------------
# DATA LOADING
# -----------------------------------------------------------

@st.cache_data(ttl=300)
def load_data():
    """Load all tables from the database."""
    conn = sqlite3.connect(DB_PATH)

    data = {}
    tables = [
        "features", "backtest_results", "ic_series",
        "contrarian_signals", "contrarian_backtest",
        "ml_predictions",
    ]

    for table in tables:
        try:
            data[table] = pd.read_sql_query(
                f"SELECT * FROM {table}", conn, parse_dates=["date"]
            )
        except Exception:
            data[table] = pd.DataFrame()

    conn.close()
    return data


data = load_data()
features = data["features"]
backtest = data["backtest_results"]
ic_series = data["ic_series"]
contrarian_signals = data["contrarian_signals"]
contrarian_bt = data["contrarian_backtest"]
ml_predictions = data["ml_predictions"]


# -----------------------------------------------------------
# SIDEBAR
# -----------------------------------------------------------

st.sidebar.title("Alt Data Equity Research")
st.sidebar.markdown("Testing whether free alternative data predicts consumer equity returns")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Signal Heatmap",
        "Stock Deep-Dive",
        "Backtest Results",
        "ML Feature Importance",
        "Contrarian Opportunities",
    ],
)

tickers = sorted(features["ticker"].unique()) if len(features) > 0 else []


# -----------------------------------------------------------
# PAGES
# -----------------------------------------------------------

if page == "Overview":
    st.title("Alternative Data Equity Research")
    st.markdown("""
    **Research question:** Do free alternative data sources (Google Trends, news sentiment, 
    hiring momentum) predict relative equity returns in the Consumer & Retail sector?
    
    **Headline finding:** Alternative data from free sources showed **no predictive power**. 
    However, a robust **mean reversion signal** was discovered in the technical features.
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tickers", len(tickers))
    col2.metric("Price Records", f"{len(features):,}" if len(features) > 0 else "0")

    if len(ic_series) > 0:
        col3.metric("Mean IC", f"{ic_series['ic'].mean():+.4f}")

    if len(contrarian_bt) > 0:
        total_ret = (1 + contrarian_bt["long_only"]).prod() - 1
        col4.metric("Contrarian Return", f"{total_ret*100:+.1f}%")

    st.markdown("---")
    st.subheader("The Research Journey")
    st.markdown("""
    **What we expected:** Google Trends brand interest, news sentiment, and hiring 
    search data would provide leading indicators for consumer stock returns — the kind 
    of "alternative data edge" that quant funds pay for.
    
    **What actually happened:**
    - Free-tier NewsAPI only provided 1 month of history (224 records vs 10,000+ prices) — too sparse to be useful
    - Google Trends delivered weekly data against daily prices — frequency mismatch destroyed any potential signal
    - Job/hiring search trends showed zero correlation with forward returns
    - Machine learning confirmed it: **alternative data features contributed 0% importance** across all models
    
    **The pivot:** The original momentum signal was *negatively* correlated with returns — 
    bottom-quintile stocks outperformed top-quintile. This inversion suggested mean reversion, 
    not momentum, drives consumer/retail equities. Rebuilding the signal as a contrarian strategy 
    (buy oversold, sell overbought) using only the price-based features that worked produced 
    a **+233% return over four years** with a 0.67 Sharpe ratio.
    
    **The honest conclusion:** Free alternative data doesn't work for this use case — but the 
    research process itself uncovered a genuine finding about market microstructure in consumer equities.
    """)

    st.markdown("---")
    st.subheader("Research Pipeline")
    st.markdown("""
    1. **Data Collection** — 10,000+ price records, 2,000+ Google Trends records
    2. **Feature Engineering** — 46 features across 5 signal categories
    3. **Statistical Analysis** — IC, signal decay, quintile backtests → *signal is inverted*
    4. **Machine Learning** — Linear Regression + Random Forest → *alt data = 0% importance*
    5. **Contrarian Pivot** — Mean reversion signal using only working features → *+233% return*
    """)


elif page == "Signal Heatmap":
    st.title("Alpha Signal Heatmap")

    if len(features) > 0:
        pivot = features.pivot_table(
            index="date", columns="ticker", values="alpha_signal"
        )
        fig = px.imshow(
            pivot.T,
            aspect="auto",
            color_continuous_scale="RdYlGn",
            title="Alpha Signal by Ticker Over Time",
            labels={"color": "Signal"},
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

        # Latest signals
        st.subheader("Latest Signals")
        latest_date = features["date"].max()
        latest = features[features["date"] == latest_date][
            ["ticker", "alpha_signal", "rsi_14", "price_vs_ma20", "volatility_20"]
        ].sort_values("alpha_signal", ascending=False)
        st.dataframe(latest.reset_index(drop=True), use_container_width=True)
    else:
        st.warning("No feature data available. Run the pipeline first.")


elif page == "Stock Deep-Dive":
    st.title("Stock Deep-Dive")

    if tickers:
        selected = st.selectbox("Select ticker", tickers)
        t = features[features["ticker"] == selected].sort_values("date")

        if len(t) > 0:
            col1, col2 = st.columns(2)

            with col1:
                fig = px.line(t, x="date", y="close", title=f"{selected} — Price")
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.line(t, x="date", y="alpha_signal", title=f"{selected} — Alpha Signal")
                fig.add_hline(y=0, line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)

            col3, col4 = st.columns(2)

            with col3:
                fig = px.line(t, x="date", y="rsi_14", title=f"{selected} — RSI-14")
                fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="Overbought")
                fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="Oversold")
                st.plotly_chart(fig, use_container_width=True)

            with col4:
                fig = px.line(t, x="date", y="volatility_20", title=f"{selected} — 20D Volatility")
                st.plotly_chart(fig, use_container_width=True)

            # Trends if available
            if "interest" in t.columns and t["interest"].notna().any():
                fig = px.line(t, x="date", y="interest", title=f"{selected} — Google Trends Interest")
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data available.")


elif page == "Backtest Results":
    st.title("Backtest Results")

    tab1, tab2 = st.tabs(["Original Signal", "Contrarian Signal"])

    with tab1:
        if len(backtest) > 0:
            backtest["cumulative_ls"] = (1 + backtest["long_short"]).cumprod()
            backtest["cumulative_long"] = (1 + backtest["long_only"]).cumprod()

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=backtest["date"], y=backtest["cumulative_ls"],
                                     name="Long-Short", line=dict(color="blue")))
            fig.add_trace(go.Scatter(x=backtest["date"], y=backtest["cumulative_long"],
                                     name="Long-Only (Top Q)", line=dict(color="green")))
            fig.update_layout(title="Original Signal — Cumulative Returns", yaxis_title="Growth of $1")
            st.plotly_chart(fig, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            total_ls = (1 + backtest["long_short"]).prod() - 1
            total_long = (1 + backtest["long_only"]).prod() - 1
            col1.metric("L/S Total Return", f"{total_ls*100:+.1f}%")
            col2.metric("Long-Only Return", f"{total_long*100:+.1f}%")
            sharpe = backtest["long_short"].mean() / backtest["long_short"].std() * np.sqrt(252)
            col3.metric("L/S Sharpe", f"{sharpe:.3f}")
        else:
            st.info("Run statistical_analysis.py first.")

    with tab2:
        if len(contrarian_bt) > 0:
            contrarian_bt["cumulative_ls"] = (1 + contrarian_bt["long_short"]).cumprod()
            contrarian_bt["cumulative_long"] = (1 + contrarian_bt["long_only"]).cumprod()

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=contrarian_bt["date"], y=contrarian_bt["cumulative_ls"],
                                     name="Contrarian L/S", line=dict(color="blue")))
            fig.add_trace(go.Scatter(x=contrarian_bt["date"], y=contrarian_bt["cumulative_long"],
                                     name="Contrarian Long-Only", line=dict(color="green")))
            fig.update_layout(title="Contrarian Signal — Cumulative Returns", yaxis_title="Growth of $1")
            st.plotly_chart(fig, use_container_width=True)

            col1, col2, col3 = st.columns(3)
            total_ls = (1 + contrarian_bt["long_short"]).prod() - 1
            total_long = (1 + contrarian_bt["long_only"]).prod() - 1
            col1.metric("L/S Total Return", f"{total_ls*100:+.1f}%")
            col2.metric("Long-Only Return", f"{total_long*100:+.1f}%")
            sharpe = contrarian_bt["long_short"].mean() / contrarian_bt["long_short"].std() * np.sqrt(252)
            col3.metric("L/S Sharpe", f"{sharpe:.3f}")
        else:
            st.info("Run contrarian_signal.py first.")

    # IC series
    if len(ic_series) > 0:
        st.subheader("Information Coefficient Over Time")
        fig = px.line(ic_series, x="date", y="ic", title="Daily IC (5D Forward Returns)")
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        if "ic" in ic_series.columns:
            ic_series["ic_rolling"] = ic_series["ic"].rolling(20).mean()
            fig.add_trace(go.Scatter(x=ic_series["date"], y=ic_series["ic_rolling"],
                                     name="20-day rolling", line=dict(color="orange", width=2)))
        st.plotly_chart(fig, use_container_width=True)


elif page == "ML Feature Importance":
    st.title("Machine Learning Feature Importance")

    try:
        importance = pd.read_csv(PROCESSED_DIR / "feature_importance.csv")

        if "avg_importance" in importance.columns:
            importance = importance.sort_values("avg_importance", ascending=True)

            fig = px.bar(
                importance,
                x="avg_importance",
                y="feature",
                orientation="h",
                title="Average Feature Importance (Random Forest)",
                labels={"avg_importance": "Importance", "feature": ""},
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

            # Highlight alt data vs price
            alt_cols = ["sentiment_ma_7d", "sentiment_change_3d", "bullish_score",
                        "job_wow", "job_4w_change", "job_zscore", "job_accel"]
            alt_imp = importance[importance["feature"].isin(alt_cols)]["avg_importance"].sum()
            price_imp = importance[~importance["feature"].isin(alt_cols)]["avg_importance"].sum()

            col1, col2 = st.columns(2)
            col1.metric("Price/Technical Features", f"{price_imp:.1%}")
            col2.metric("Alternative Data Features", f"{alt_imp:.1%}")

            st.markdown("""
            **Key finding:** Alternative data features (Google Trends, news sentiment, job searches) 
            contribute negligible importance. Price-based technical features dominate entirely.
            """)
    except FileNotFoundError:
        st.info("Run machine_learning.py first to generate feature importance data.")


elif page == "Contrarian Opportunities":
    st.title("Contrarian Opportunities")

    if len(contrarian_signals) > 0:
        latest_date = contrarian_signals["date"].max()
        latest = contrarian_signals[contrarian_signals["date"] == latest_date].copy()

        if "ticker" in latest.columns and "contrarian_signal" in latest.columns:
            latest = latest.sort_values("contrarian_signal", ascending=False)

            st.subheader(f"Current Signals ({latest_date.strftime('%Y-%m-%d')})")

            # Top buy candidates
            st.markdown("**Oversold (Buy Candidates)**")
            buys = latest[latest["contrarian_signal"] > 0]
            if len(buys) > 0:
                for _, row in buys.iterrows():
                    name = UNIVERSE.get(row["ticker"], {}).get("name", row["ticker"])
                    st.markdown(
                        f"- **{row['ticker']}** ({name}): signal = {row['contrarian_signal']:+.3f}"
                    )
            else:
                st.write("No strong buy signals currently.")

            st.markdown("**Overbought (Avoid/Sell)**")
            sells = latest[latest["contrarian_signal"] < 0]
            if len(sells) > 0:
                for _, row in sells.iterrows():
                    name = UNIVERSE.get(row["ticker"], {}).get("name", row["ticker"])
                    st.markdown(
                        f"- **{row['ticker']}** ({name}): signal = {row['contrarian_signal']:+.3f}"
                    )

            # Signal bar chart
            fig = px.bar(
                latest,
                x="ticker",
                y="contrarian_signal",
                color="contrarian_signal",
                color_continuous_scale="RdYlGn",
                title="Contrarian Signal by Ticker (Current)",
                labels={"contrarian_signal": "Signal", "ticker": ""},
            )
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)

            # Component breakdown
            component_cols = [c for c in ["contrarian_vol", "contrarian_rsi",
                                           "contrarian_ma20", "contrarian_rs"]
                              if c in latest.columns]
            if component_cols:
                st.subheader("Signal Component Breakdown")
                breakdown = latest[["ticker"] + component_cols].set_index("ticker")
                fig = px.bar(
                    breakdown.reset_index().melt(id_vars="ticker"),
                    x="ticker",
                    y="value",
                    color="variable",
                    barmode="group",
                    title="Contrarian Signal Components",
                    labels={"value": "Component Score", "variable": "Component", "ticker": ""},
                )
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run contrarian_signal.py first to generate signals.")


# -----------------------------------------------------------
# FOOTER
# -----------------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("*Research project — not financial advice*")
st.sidebar.markdown("[GitHub](https://github.com/rosesparrow)")
