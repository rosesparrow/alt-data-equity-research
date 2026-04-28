"""
data_collection.py — Phase 1: Multi-source data pipeline
Collects price data, Google Trends, news sentiment, and job search trends
for the consumer/retail equity universe.

Sources:
    - yfinance: daily OHLCV + fundamentals
    - pytrends: weekly Google Trends brand interest + hiring searches
    - NewsAPI: news sentiment (free tier, ~1 month history)

Usage:
    python data_collection.py

    For news sentiment, set your API key first:
    export NEWSAPI_KEY="your_key_here"
"""

import sqlite3
import os
import time
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from datetime import datetime, timedelta

from config import (
    DB_PATH, DATA_DIR, TICKERS, UNIVERSE,
    BRAND_SEARCH_TERMS, JOB_SEARCH_TERMS,
    START_DATE, END_DATE,
)


# -----------------------------------------------------------
# DATABASE SETUP
# -----------------------------------------------------------

def init_database():
    """Create SQLite tables for raw data storage."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute('''
        CREATE TABLE IF NOT EXISTS prices (
            ticker TEXT NOT NULL,
            date DATE NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            market_cap REAL,
            pe_ratio REAL,
            PRIMARY KEY (ticker, date)
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS trends (
            ticker TEXT NOT NULL,
            date DATE NOT NULL,
            search_term TEXT NOT NULL,
            interest_score INTEGER,
            is_partial INTEGER DEFAULT 0,
            PRIMARY KEY (ticker, date)
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS job_trends (
            ticker TEXT NOT NULL,
            date DATE NOT NULL,
            job_interest REAL,
            PRIMARY KEY (ticker, date)
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS news_sentiment (
            ticker TEXT NOT NULL,
            date DATE NOT NULL,
            article_count INTEGER,
            avg_sentiment REAL,
            positive_count INTEGER,
            negative_count INTEGER,
            neutral_count INTEGER,
            source_count INTEGER,
            PRIMARY KEY (ticker, date)
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS news_articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            published_at TEXT,
            title TEXT,
            source TEXT,
            sentiment_score REAL,
            url TEXT
        )
    ''')

    cur.execute('''
        CREATE TABLE IF NOT EXISTS collection_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT,
            ticker TEXT,
            records INTEGER,
            status TEXT,
            error TEXT,
            timestamp TEXT DEFAULT (datetime('now'))
        )
    ''')

    conn.commit()
    conn.close()
    print("Database initialised")


def log_collection(source, ticker, records, status, error=None, conn=None):
    """Write a row to the collection_log table."""
    close_after = False
    if conn is None:
        conn = sqlite3.connect(DB_PATH)
        close_after = True
    conn.execute(
        "INSERT INTO collection_log (source, ticker, records, status, error) VALUES (?,?,?,?,?)",
        (source, ticker, records, status, error),
    )
    if close_after:
        conn.commit()
        conn.close()


# -----------------------------------------------------------
# 1. PRICE DATA (yfinance)
# -----------------------------------------------------------

def collect_prices():
    """Fetch daily OHLCV and fundamentals for all tickers."""
    print("\n" + "=" * 60)
    print("1. PRICE DATA (yfinance)")
    print("=" * 60)

    conn = sqlite3.connect(DB_PATH)
    total = 0

    for ticker in TICKERS:
        try:
            print(f"  {ticker}...", end=" ")
            t = yf.Ticker(ticker)
            hist = t.history(start=START_DATE, end=END_DATE)

            if hist.empty:
                print("no data")
                log_collection("yfinance", ticker, 0, "FAILED", "No data", conn)
                continue

            info = t.info
            mcap = info.get("marketCap")
            pe = info.get("trailingPE", info.get("forwardPE"))

            for date, row in hist.iterrows():
                conn.execute(
                    """INSERT OR REPLACE INTO prices
                       (ticker, date, open, high, low, close, volume, market_cap, pe_ratio)
                       VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        ticker,
                        date.strftime("%Y-%m-%d"),
                        round(row["Open"], 4),
                        round(row["High"], 4),
                        round(row["Low"], 4),
                        round(row["Close"], 4),
                        int(row["Volume"]),
                        mcap,
                        pe,
                    ),
                )

            n = len(hist)
            total += n
            print(f"{n} records")
            log_collection("yfinance", ticker, n, "OK", conn=conn)

        except Exception as e:
            print(f"error: {e}")
            log_collection("yfinance", ticker, 0, "FAILED", str(e), conn)

        time.sleep(0.5)

    conn.commit()
    conn.close()
    print(f"  Total price records: {total:,}")
    return total


# -----------------------------------------------------------
# 2. GOOGLE TRENDS — BRAND INTEREST (pytrends)
# -----------------------------------------------------------

def collect_trends():
    """Fetch weekly Google Trends interest scores for brand search terms."""
    print("\n" + "=" * 60)
    print("2. GOOGLE TRENDS — BRAND INTEREST")
    print("=" * 60)

    try:
        from pytrends.request import TrendReq
    except ImportError:
        print("  pytrends not installed — run: pip install pytrends")
        return 0

    pytrends = TrendReq(hl="en-US", tz=360)
    conn = sqlite3.connect(DB_PATH)
    total = 0

    for ticker, term in BRAND_SEARCH_TERMS.items():
        try:
            print(f"  {ticker} ('{term}')...", end=" ")
            timeframe = f"{START_DATE} {END_DATE}"
            pytrends.build_payload([term], cat=0, timeframe=timeframe, geo="", gprop="")
            df = pytrends.interest_over_time()

            if df.empty:
                print("no data")
                log_collection("pytrends_brand", ticker, 0, "FAILED", "Empty", conn)
                time.sleep(2)
                continue

            n = 0
            for date, row in df.iterrows():
                conn.execute(
                    """INSERT OR REPLACE INTO trends
                       (ticker, date, search_term, interest_score, is_partial)
                       VALUES (?,?,?,?,?)""",
                    (
                        ticker,
                        date.strftime("%Y-%m-%d"),
                        term,
                        int(row[term]),
                        int(row.get("isPartial", False)),
                    ),
                )
                n += 1

            total += n
            print(f"{n} records")
            log_collection("pytrends_brand", ticker, n, "OK", conn=conn)

        except Exception as e:
            print(f"error: {e}")
            log_collection("pytrends_brand", ticker, 0, "FAILED", str(e), conn)

        time.sleep(2)

    conn.commit()
    conn.close()
    print(f"  Total trend records: {total:,}")
    return total


# -----------------------------------------------------------
# 3. GOOGLE TRENDS — JOB / HIRING SEARCHES
# -----------------------------------------------------------

def collect_job_trends():
    """Fetch weekly Google Trends for hiring-related searches per ticker."""
    print("\n" + "=" * 60)
    print("3. GOOGLE TRENDS — JOB / HIRING SEARCHES")
    print("=" * 60)

    try:
        from pytrends.request import TrendReq
    except ImportError:
        print("  pytrends not installed — run: pip install pytrends")
        return 0

    pytrends = TrendReq(hl="en-US", tz=360)
    conn = sqlite3.connect(DB_PATH)
    total = 0

    for ticker, terms in JOB_SEARCH_TERMS.items():
        try:
            print(f"  {ticker}...", end=" ")
            all_scores = []

            for term in terms:
                timeframe = f"{START_DATE} {END_DATE}"
                pytrends.build_payload([term], cat=0, timeframe=timeframe, geo="", gprop="")
                df = pytrends.interest_over_time()

                if not df.empty:
                    scores = df[[term]].copy()
                    scores.index.name = "date"
                    scores = scores.reset_index()
                    scores = scores.rename(columns={term: "score"})
                    all_scores.append(scores[["date", "score"]])

                time.sleep(1.5)

            if not all_scores:
                print("no data")
                log_collection("pytrends_jobs", ticker, 0, "FAILED", "Empty", conn)
                continue

            combined = pd.concat(all_scores)
            avg = combined.groupby("date")["score"].mean().reset_index()

            n = 0
            for _, row in avg.iterrows():
                conn.execute(
                    """INSERT OR REPLACE INTO job_trends (ticker, date, job_interest)
                       VALUES (?,?,?)""",
                    (ticker, row["date"].strftime("%Y-%m-%d"), round(row["score"], 2)),
                )
                n += 1

            total += n
            print(f"{n} records")
            log_collection("pytrends_jobs", ticker, n, "OK", conn=conn)

        except Exception as e:
            print(f"error: {e}")
            log_collection("pytrends_jobs", ticker, 0, "FAILED", str(e), conn)

        time.sleep(2)

    conn.commit()
    conn.close()
    print(f"  Total job trend records: {total:,}")
    return total


# -----------------------------------------------------------
# 4. NEWS SENTIMENT (NewsAPI free tier)
# -----------------------------------------------------------

POSITIVE_WORDS = [
    "growth", "profit", "beat", "strong", "gain", "surge", "rally",
    "bullish", "upgrade", "outperform", "record", "success", "expansion",
    "innovation",
]
NEGATIVE_WORDS = [
    "loss", "miss", "decline", "weak", "fall", "drop", "bearish",
    "downgrade", "underperform", "cut", "layoff", "debt", "crisis",
    "lawsuit", "recall",
]


def _score_text(text):
    """Simple keyword-based sentiment scoring (-0.5, 0, +0.5)."""
    text = text.lower()
    pos = sum(1 for w in POSITIVE_WORDS if w in text)
    neg = sum(1 for w in NEGATIVE_WORDS if w in text)
    if pos > neg:
        return 0.5
    elif neg > pos:
        return -0.5
    return 0.0


def collect_news(api_key=None):
    """Fetch news articles and compute daily sentiment per ticker."""
    print("\n" + "=" * 60)
    print("4. NEWS SENTIMENT (NewsAPI)")
    print("=" * 60)

    if not api_key:
        print("  No NEWSAPI_KEY set — skipping news collection")
        print("  Get a free key at https://newsapi.org")
        return 0

    conn = sqlite3.connect(DB_PATH)
    total = 0
    from_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

    for ticker in TICKERS:
        try:
            name = UNIVERSE[ticker]["name"]
            print(f"  {ticker} ({name})...", end=" ")

            query = f"({name} OR {ticker}) AND (stock OR earnings OR revenue OR growth)"
            params = {
                "q": query,
                "from": from_date,
                "language": "en",
                "sortBy": "relevancy",
                "pageSize": 100,
                "apiKey": api_key,
            }

            resp = requests.get(
                "https://newsapi.org/v2/everything", params=params, timeout=30
            )

            if resp.status_code == 429:
                print("rate limited")
                log_collection("newsapi", ticker, 0, "RATE_LIMITED", conn=conn)
                continue
            if resp.status_code != 200:
                print(f"HTTP {resp.status_code}")
                log_collection("newsapi", ticker, 0, "FAILED", f"HTTP {resp.status_code}", conn)
                continue

            articles = resp.json().get("articles", [])

            # Aggregate by date
            daily = {}
            for art in articles:
                title = art.get("title") or ""
                desc = art.get("description") or ""
                published = (art.get("publishedAt") or "")[:10]
                if not published:
                    continue

                score = _score_text(title + " " + desc)
                source_name = (art.get("source") or {}).get("name", "Unknown")

                if published not in daily:
                    daily[published] = {
                        "scores": [], "pos": 0, "neg": 0, "neu": 0, "sources": set()
                    }

                daily[published]["scores"].append(score)
                daily[published]["sources"].add(source_name)
                if score > 0:
                    daily[published]["pos"] += 1
                elif score < 0:
                    daily[published]["neg"] += 1
                else:
                    daily[published]["neu"] += 1

                # Store individual article
                conn.execute(
                    """INSERT INTO news_articles
                       (ticker, published_at, title, source, sentiment_score, url)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        ticker,
                        art.get("publishedAt"),
                        title[:255],
                        source_name,
                        score,
                        (art.get("url") or "")[:500],
                    ),
                )

            # Store daily aggregates
            n = 0
            for date_str, agg in daily.items():
                conn.execute(
                    """INSERT OR REPLACE INTO news_sentiment
                       (ticker, date, article_count, avg_sentiment,
                        positive_count, negative_count, neutral_count, source_count)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    (
                        ticker,
                        date_str,
                        len(agg["scores"]),
                        round(np.mean(agg["scores"]), 4) if agg["scores"] else 0,
                        agg["pos"],
                        agg["neg"],
                        agg["neu"],
                        len(agg["sources"]),
                    ),
                )
                n += 1

            total += n
            print(f"{len(articles)} articles, {n} daily records")
            log_collection("newsapi", ticker, n, "OK", conn=conn)

        except Exception as e:
            print(f"error: {e}")
            log_collection("newsapi", ticker, 0, "FAILED", str(e), conn)

        time.sleep(1)

    conn.commit()
    conn.close()
    print(f"  Total sentiment records: {total:,}")
    return total


# -----------------------------------------------------------
# SUMMARY
# -----------------------------------------------------------

def print_summary():
    """Print record counts and date ranges from the database."""
    conn = sqlite3.connect(DB_PATH)

    tables = ["prices", "trends", "job_trends", "news_sentiment", "news_articles"]
    print("\n" + "=" * 60)
    print("COLLECTION SUMMARY")
    print("=" * 60)

    for table in tables:
        try:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            print(f"  {table:20s} {count:>8,} records")
        except Exception:
            print(f"  {table:20s}    (table not found)")

    print("\n  Price date ranges:")
    rows = conn.execute(
        "SELECT ticker, MIN(date), MAX(date), COUNT(*) FROM prices GROUP BY ticker"
    ).fetchall()
    for ticker, mn, mx, n in rows:
        print(f"    {ticker:8s} {mn} → {mx}  ({n} days)")

    conn.close()


# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------

def main():
    print("=" * 60)
    print("ALT DATA EQUITY RESEARCH — DATA COLLECTION")
    print("=" * 60)
    print(f"  Universe:   {len(TICKERS)} tickers")
    print(f"  Date range: {START_DATE} → {END_DATE}")
    print(f"  Database:   {DB_PATH}")

    init_database()

    newsapi_key = os.environ.get("NEWSAPI_KEY")

    collect_prices()
    collect_trends()
    collect_job_trends()
    collect_news(newsapi_key)

    print_summary()

    print("\nData collection complete.")
    print("Next: python feature_engineering.py")


if __name__ == "__main__":
    main()
