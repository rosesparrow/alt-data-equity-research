"""
feature_engineering.py — Phase 2: Signal construction
Builds 46 features per stock per day across five categories:
    1. Price/technical (RSI, volatility, moving averages, volume)
    2. Google Trends momentum (brand search interest)
    3. News sentiment (where available)
    4. Job/hiring trends (Google Trends proxy)
    5. Relative strength vs sector

Outputs a master feature matrix with forward returns for backtesting.

Usage:
    python feature_engineering.py
"""

import sqlite3
import pandas as pd
import numpy as np

from config import (
    DB_PATH, PROCESSED_DIR, TICKERS,
    MA_SHORT, MA_LONG, RSI_PERIOD, VOL_WINDOW, ZSCORE_WINDOW,
)


# -----------------------------------------------------------
# HELPERS
# -----------------------------------------------------------

def calc_rsi(prices, window=14):
    """Relative Strength Index."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


# -----------------------------------------------------------
# 1. PRICE & TECHNICAL FEATURES
# -----------------------------------------------------------

def build_price_features(df):
    """Technical indicators and forward returns for a single ticker."""
    df = df.sort_values("date").copy()

    # Returns
    df["daily_return"] = df["close"].pct_change()
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))

    # Moving averages
    df["ma_5"] = df["close"].rolling(5).mean()
    df[f"ma_{MA_SHORT}"] = df["close"].rolling(MA_SHORT).mean()
    df[f"ma_{MA_LONG}"] = df["close"].rolling(MA_LONG).mean()

    # Technical indicators
    df["rsi_14"] = calc_rsi(df["close"], RSI_PERIOD)
    df["volatility_20"] = df["daily_return"].rolling(VOL_WINDOW).std() * np.sqrt(252)

    # Volume
    df["volume_ma_20"] = df["volume"].rolling(20).mean()
    df["volume_ratio"] = df["volume"] / df["volume_ma_20"]

    # Price vs moving averages
    df["price_vs_ma20"] = (df["close"] / df[f"ma_{MA_SHORT}"] - 1) * 100
    df["price_vs_ma50"] = (df["close"] / df[f"ma_{MA_LONG}"] - 1) * 100

    # Forward returns (targets)
    df["fwd_return_1d"] = df["close"].shift(-1) / df["close"] - 1
    df["fwd_return_5d"] = df["close"].shift(-5) / df["close"] - 1
    df["fwd_return_20d"] = df["close"].shift(-20) / df["close"] - 1
    df["direction_5d"] = (df["fwd_return_5d"] > 0).astype(int)

    return df


# -----------------------------------------------------------
# 2. GOOGLE TRENDS FEATURES
# -----------------------------------------------------------

def build_trends_features(df):
    """Brand search interest momentum for a single ticker."""
    df = df.sort_values("date").copy()

    df["interest"] = df["interest_score"]
    df["trends_wow"] = df["interest"] / df["interest"].shift(1) - 1
    df["trends_2w_change"] = df["interest"] / df["interest"].shift(2) - 1
    df["trends_4w_change"] = df["interest"] / df["interest"].shift(4) - 1
    df["trends_ma_4w"] = df["interest"].rolling(4).mean()
    df["trends_ma_8w"] = df["interest"].rolling(8).mean()
    df["trends_vs_ma4w"] = (df["interest"] / df["trends_ma_4w"] - 1) * 100
    df["trends_accel"] = df["trends_wow"].diff()
    df["trends_zscore"] = (
        (df["interest"] - df["interest"].rolling(12).mean())
        / df["interest"].rolling(12).std()
    )

    return df


# -----------------------------------------------------------
# 3. SENTIMENT FEATURES
# -----------------------------------------------------------

def build_sentiment_features(df):
    """News sentiment momentum for a single ticker."""
    df = df.sort_values("date").copy()

    df["sentiment_raw"] = df["avg_sentiment"]
    df["sentiment_weighted"] = df["avg_sentiment"] * np.log1p(df["article_count"])
    df["sentiment_ma_3d"] = df["avg_sentiment"].rolling(3, min_periods=1).mean()
    df["sentiment_ma_7d"] = df["avg_sentiment"].rolling(7, min_periods=1).mean()
    df["sentiment_change_1d"] = df["avg_sentiment"].diff()
    df["sentiment_change_3d"] = df["avg_sentiment"] - df["avg_sentiment"].shift(3)
    df["pos_neg_ratio"] = (df["positive_count"] + 1) / (df["negative_count"] + 1)
    df["bullish_score"] = df["positive_count"] / (
        df["positive_count"] + df["negative_count"] + df["neutral_count"] + 0.001
    )
    df["sentiment_dispersion"] = abs(df["positive_count"] - df["negative_count"]) / (
        df["article_count"] + 0.001
    )

    return df


# -----------------------------------------------------------
# 4. JOB TRENDS FEATURES
# -----------------------------------------------------------

def build_job_features(df):
    """Hiring search momentum for a single ticker."""
    df = df.sort_values("date").copy()

    df["job_interest_raw"] = df["job_interest"]
    df["job_wow"] = df["job_interest"] / df["job_interest"].shift(1) - 1
    df["job_4w_change"] = df["job_interest"] / df["job_interest"].shift(4) - 1
    df["job_ma_4w"] = df["job_interest"].rolling(4, min_periods=2).mean()
    df["job_vs_ma4w"] = (df["job_interest"] / df["job_ma_4w"] - 1) * 100
    df["job_accel"] = df["job_wow"].diff()
    df["job_zscore"] = (
        (df["job_interest"] - df["job_interest"].rolling(12, min_periods=6).mean())
        / df["job_interest"].rolling(12, min_periods=6).std()
    )

    return df


# -----------------------------------------------------------
# 5. RELATIVE STRENGTH
# -----------------------------------------------------------

def calc_relative_strength(df):
    """20-day relative return vs equal-weight sector benchmark."""
    df = df.copy()

    # Equal-weight sector return per day
    sector_return = (
        df.pivot(index="date", columns="ticker", values="daily_return")
        .mean(axis=1)
        .rename("sector_return")
    )
    df = df.merge(sector_return, left_on="date", right_index=True, how="left")

    df["relative_return"] = df["daily_return"] - df["sector_return"]

    df = df.sort_values(["ticker", "date"])
    df["rs_20d"] = (
        df.groupby("ticker")["relative_return"]
        .rolling(20, min_periods=10)
        .sum()
        .reset_index(level=0, drop=True)
    )

    # Cross-sectional percentile rank
    df["rs_percentile"] = df.groupby("date")["rs_20d"].rank(pct=True)

    return df


# -----------------------------------------------------------
# 6. COMPOSITE ALPHA SIGNAL
# -----------------------------------------------------------

def build_composite_signal(df):
    """
    Five-factor alpha signal:
        Momentum (25%) + Sentiment (20%) + Trends (20%) + Jobs (15%) + Relative (20%)
    """
    df = df.copy()

    # Momentum component
    df["alpha_momentum"] = (
        (df["rsi_14"] > 50).astype(float) * 0.3
        + (df["price_vs_ma20"] > 0).astype(float) * 0.3
        + (df["price_vs_ma50"] > 0).astype(float) * 0.4
    )

    # Sentiment component (may be absent if no news data)
    df["alpha_sentiment"] = 0.0
    if "sentiment_ma_7d" in df.columns:
        mask = df["sentiment_ma_7d"].notna()
        df.loc[mask, "alpha_sentiment"] = (
            (df.loc[mask, "sentiment_ma_7d"] > 0).astype(float) * 0.4
            + (df.loc[mask, "sentiment_change_3d"] > 0).astype(float) * 0.3
            + (df.loc[mask, "bullish_score"] > 0.5).astype(float) * 0.3
        )

    # Trends component
    df["alpha_trends"] = 0.0
    if "trends_wow" in df.columns:
        mask = df["trends_wow"].notna()
        df.loc[mask, "alpha_trends"] = (
            (df.loc[mask, "trends_wow"] > 0).astype(float) * 0.4
            + (df.loc[mask, "trends_4w_change"] > 0).astype(float) * 0.4
            + (df.loc[mask, "trends_zscore"] > 0).astype(float) * 0.2
        )

    # Job trends component (may be absent or partial)
    df["alpha_job"] = 0.0
    if "job_wow" in df.columns:
        mask = df["job_wow"].notna()
        df.loc[mask, "alpha_job"] = (
            (df.loc[mask, "job_wow"] > 0).astype(float) * 0.3
            + (df.loc[mask, "job_4w_change"] > 0).astype(float) * 0.4
            + (df.loc[mask, "job_zscore"] > 0).astype(float) * 0.3
        )

    # Relative strength component
    df["alpha_relative"] = df["rs_percentile"].fillna(0.5)

    # Composite
    df["alpha_composite"] = (
        df["alpha_momentum"] * 0.25
        + df["alpha_sentiment"] * 0.20
        + df["alpha_trends"] * 0.20
        + df["alpha_job"] * 0.15
        + df["alpha_relative"] * 0.20
    )

    # Z-score normalise per ticker
    df["alpha_zscore"] = df.groupby("ticker")["alpha_composite"].transform(
        lambda x: (x - x.rolling(ZSCORE_WINDOW, min_periods=20).mean())
        / x.rolling(ZSCORE_WINDOW, min_periods=20).std()
    )

    # Final signal clipped to [-1, +1]
    df["alpha_signal"] = df["alpha_zscore"].clip(-3, 3) / 3

    return df


# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------

def main():
    print("=" * 60)
    print("ALT DATA EQUITY RESEARCH — FEATURE ENGINEERING")
    print("=" * 60)

    conn = sqlite3.connect(DB_PATH)

    # Load raw data
    print("\n  Loading data...")
    prices_df = pd.read_sql_query(
        "SELECT * FROM prices ORDER BY ticker, date", conn, parse_dates=["date"]
    )
    trends_df = pd.read_sql_query(
        "SELECT * FROM trends ORDER BY ticker, date", conn, parse_dates=["date"]
    )
    sentiment_df = pd.read_sql_query(
        "SELECT * FROM news_sentiment ORDER BY ticker, date", conn, parse_dates=["date"]
    )
    job_df = pd.read_sql_query(
        "SELECT * FROM job_trends ORDER BY ticker, date", conn, parse_dates=["date"]
    )
    conn.close()

    print(f"    Prices:    {len(prices_df):>8,}")
    print(f"    Trends:    {len(trends_df):>8,}")
    print(f"    Sentiment: {len(sentiment_df):>8,}")
    print(f"    Job trends:{len(job_df):>8,}")

    # 1. Price features per ticker
    print("\n  Building price features...")
    price_parts = []
    for ticker in TICKERS:
        t = prices_df[prices_df["ticker"] == ticker].copy()
        t = build_price_features(t)
        price_parts.append(t)
        print(f"    {ticker}: {len(t)} records")
    price_feat = pd.concat(price_parts, ignore_index=True)

    # 2. Relative strength (needs full cross-section)
    print("\n  Calculating relative strength...")
    price_feat = calc_relative_strength(price_feat)

    # 3. Trends features per ticker
    print("\n  Building trends features...")
    trend_parts = []
    for ticker in trends_df["ticker"].unique():
        t = trends_df[trends_df["ticker"] == ticker].copy()
        t = build_trends_features(t)
        trend_parts.append(t)
    trends_feat = pd.concat(trend_parts, ignore_index=True) if trend_parts else pd.DataFrame()

    # 4. Sentiment features per ticker
    print("  Building sentiment features...")
    sent_parts = []
    for ticker in sentiment_df["ticker"].unique():
        t = sentiment_df[sentiment_df["ticker"] == ticker].copy()
        t = build_sentiment_features(t)
        sent_parts.append(t)
    sent_feat = pd.concat(sent_parts, ignore_index=True) if sent_parts else pd.DataFrame()

    # 5. Job features per ticker
    print("  Building job trend features...")
    job_parts = []
    for ticker in job_df["ticker"].unique():
        t = job_df[job_df["ticker"] == ticker].copy()
        t = build_job_features(t)
        job_parts.append(t)
    job_feat = pd.concat(job_parts, ignore_index=True) if job_parts else pd.DataFrame()

    # 6. Merge into master feature matrix
    print("\n  Merging feature matrix...")

    # Normalise dates for merging
    price_feat["date"] = pd.to_datetime(price_feat["date"]).dt.normalize()
    feature_matrix = price_feat.copy()

    # Merge trends (weekly → daily via forward fill)
    if len(trends_feat) > 0:
        trends_feat["date"] = pd.to_datetime(trends_feat["date"]).dt.normalize()
        trends_cols = ["ticker", "date", "interest", "trends_wow", "trends_4w_change",
                       "trends_vs_ma4w", "trends_zscore", "trends_accel"]
        available = [c for c in trends_cols if c in trends_feat.columns]
        feature_matrix = feature_matrix.merge(trends_feat[available], on=["ticker", "date"], how="left")
        for col in available[2:]:
            feature_matrix[col] = feature_matrix.groupby("ticker")[col].ffill()
        print("    Trends merged (forward-filled weekly → daily)")

    # Merge sentiment (sparse → forward fill max 5 days)
    if len(sent_feat) > 0:
        sent_feat["date"] = pd.to_datetime(sent_feat["date"]).dt.normalize()
        sent_cols = ["ticker", "date", "sentiment_raw", "sentiment_ma_3d", "sentiment_ma_7d",
                     "sentiment_change_3d", "bullish_score", "pos_neg_ratio"]
        available = [c for c in sent_cols if c in sent_feat.columns]
        feature_matrix = feature_matrix.merge(sent_feat[available], on=["ticker", "date"], how="left")
        for col in available[2:]:
            feature_matrix[col] = feature_matrix.groupby("ticker")[col].ffill(limit=5)
        print("    Sentiment merged (forward-filled, max 5 days stale)")

    # Merge job trends (weekly → daily via forward fill)
    if len(job_feat) > 0:
        job_feat["date"] = pd.to_datetime(job_feat["date"]).dt.normalize()
        job_cols = ["ticker", "date", "job_interest_raw", "job_wow", "job_4w_change",
                    "job_vs_ma4w", "job_zscore", "job_accel"]
        available = [c for c in job_cols if c in job_feat.columns]
        feature_matrix = feature_matrix.merge(job_feat[available], on=["ticker", "date"], how="left")
        for col in available[2:]:
            feature_matrix[col] = feature_matrix.groupby("ticker")[col].ffill()
        print("    Job trends merged (forward-filled weekly → daily)")

    print(f"\n    Feature matrix: {len(feature_matrix):,} rows x {len(feature_matrix.columns)} columns")

    # 7. Composite alpha signal
    print("\n  Building composite alpha signal...")
    feature_matrix = build_composite_signal(feature_matrix)

    print(f"    Signal mean:  {feature_matrix['alpha_signal'].mean():+.4f}")
    print(f"    Signal std:   {feature_matrix['alpha_signal'].std():.4f}")
    print(f"    Signal range: [{feature_matrix['alpha_signal'].min():.3f}, {feature_matrix['alpha_signal'].max():.3f}]")

    # 8. Save
    print("\n  Saving...")

    feature_cols = [
        "ticker", "date", "close", "daily_return",
        "rsi_14", "volatility_20", "price_vs_ma20", "price_vs_ma50",
        "volume_ratio",
        "fwd_return_1d", "fwd_return_5d", "fwd_return_20d", "direction_5d",
        "interest", "trends_wow", "trends_4w_change", "trends_zscore", "trends_accel",
        "sentiment_raw", "sentiment_ma_7d", "sentiment_change_3d", "bullish_score",
        "job_interest_raw", "job_wow", "job_4w_change", "job_zscore", "job_accel",
        "rs_20d", "rs_percentile",
        "alpha_momentum", "alpha_sentiment", "alpha_trends", "alpha_job", "alpha_relative",
        "alpha_composite", "alpha_zscore", "alpha_signal",
    ]
    available = [c for c in feature_cols if c in feature_matrix.columns]
    features_final = feature_matrix[available].copy()

    features_final.to_csv(PROCESSED_DIR / "features_master.csv", index=False)
    print(f"    CSV: {PROCESSED_DIR / 'features_master.csv'}")

    conn = sqlite3.connect(DB_PATH)
    features_final.to_sql("features", conn, if_exists="replace", index=False)
    conn.close()
    print(f"    SQLite: features table ({len(features_final):,} records)")

    # 9. Summary
    print("\n" + "=" * 60)
    print("FEATURE SUMMARY")
    print("=" * 60)

    print("\n  Records by ticker:")
    for ticker in sorted(features_final["ticker"].unique()):
        t = features_final[features_final["ticker"] == ticker]
        sig = t["alpha_signal"].iloc[-1] if len(t) > 0 else 0
        print(f"    {ticker:8s}: {len(t):5d} records | Latest signal: {sig:+.3f}")

    # Signal vs forward return correlations
    print("\n  Signal vs forward return correlations:")
    for col in ["fwd_return_1d", "fwd_return_5d", "fwd_return_20d"]:
        if col in features_final.columns:
            corr = features_final["alpha_signal"].corr(features_final[col])
            print(f"    Alpha vs {col}: {corr:+.4f}")

    print("\nFeature engineering complete.")
    print("Next: python statistical_analysis.py")


if __name__ == "__main__":
    main()
