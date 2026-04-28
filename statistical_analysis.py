"""
statistical_analysis.py — Phase 3: Signal testing and backtesting
Tests whether the composite alpha signal predicts forward returns:
    1. Signal-return correlations across horizons
    2. Information coefficient (IC) time series
    3. Signal decay analysis
    4. Quintile portfolio backtest
    5. Turnover analysis

Usage:
    python statistical_analysis.py
"""

import sqlite3
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from config import DB_PATH, PROCESSED_DIR, N_QUINTILES


# -----------------------------------------------------------
# HELPERS
# -----------------------------------------------------------

def calc_perf_metrics(returns):
    """Standard performance metrics for a return series."""
    returns = returns.dropna()
    if len(returns) == 0:
        return {}

    total_ret = (1 + returns).prod() - 1
    n_days = len(returns)
    ann_ret = (1 + total_ret) ** (252 / n_days) - 1
    ann_vol = returns.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0

    cumret = (1 + returns).cumprod()
    running_max = cumret.expanding().max()
    max_dd = ((cumret - running_max) / running_max).min()

    win_rate = (returns > 0).mean()

    return {
        "total_return": total_ret,
        "ann_return": ann_ret,
        "ann_volatility": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
    }


def print_metrics(metrics, label):
    """Pretty-print performance metrics."""
    print(f"\n  {label}:")
    print(f"    Total return:  {metrics['total_return']*100:+.2f}%")
    print(f"    Ann. return:   {metrics['ann_return']*100:+.2f}%")
    print(f"    Ann. vol:      {metrics['ann_volatility']*100:.2f}%")
    print(f"    Sharpe ratio:  {metrics['sharpe']:.3f}")
    print(f"    Max drawdown:  {metrics['max_drawdown']*100:.2f}%")
    print(f"    Win rate:      {metrics['win_rate']*100:.1f}%")


# -----------------------------------------------------------
# 1. SIGNAL-RETURN CORRELATIONS
# -----------------------------------------------------------

def calc_correlations(df):
    """Pearson correlation between each signal component and forward returns."""
    signals = {
        "Alpha Composite": "alpha_signal",
        "Alpha Momentum": "alpha_momentum",
        "Alpha Sentiment": "alpha_sentiment",
        "Alpha Trends": "alpha_trends",
        "Alpha Relative": "alpha_relative",
        "RSI-14": "rsi_14",
        "Trends WoW": "trends_wow",
    }

    horizons = {
        "1D": "fwd_return_1d",
        "5D": "fwd_return_5d",
        "20D": "fwd_return_20d",
    }

    results = []
    for sig_name, sig_col in signals.items():
        if sig_col not in df.columns:
            continue
        row = {"Signal": sig_name}
        for horiz_name, horiz_col in horizons.items():
            if horiz_col in df.columns:
                row[f"{horiz_name}_Corr"] = df[sig_col].corr(df[horiz_col])
        results.append(row)

    return pd.DataFrame(results)


# -----------------------------------------------------------
# 2. INFORMATION COEFFICIENT (IC)
# -----------------------------------------------------------

def calc_ic_series(df, signal_col="alpha_signal", return_col="fwd_return_5d"):
    """Daily cross-sectional Spearman rank correlation (the standard IC measure)."""
    records = []
    for date in sorted(df["date"].unique()):
        day = df[df["date"] == date]
        if len(day) < 3:
            continue
        ic = day[signal_col].corr(day[return_col], method="spearman")
        if not np.isnan(ic):
            records.append({"date": date, "ic": ic, "n_stocks": len(day)})
    return pd.DataFrame(records)


# -----------------------------------------------------------
# 3. SIGNAL DECAY
# -----------------------------------------------------------

def calc_signal_decay(df, signal_col="alpha_signal"):
    """IC at multiple forward-return horizons to see how fast signal fades."""
    horizons = [1, 2, 3, 5, 10, 20, 40, 60]
    results = []

    for h in horizons:
        col = f"_fwd_{h}d"
        df[col] = df.groupby("ticker")["close"].shift(-h) / df["close"] - 1
        valid = df[df[col].notna()]

        ics = []
        for date in valid["date"].unique():
            day = valid[valid["date"] == date]
            if len(day) >= 3:
                ic = day[signal_col].corr(day[col], method="spearman")
                if not np.isnan(ic):
                    ics.append(ic)

        if ics:
            results.append({
                "horizon_days": h,
                "mean_ic": np.mean(ics),
                "std_ic": np.std(ics),
                "ir": np.mean(ics) / np.std(ics) if np.std(ics) > 0 else 0,
                "obs": len(ics),
            })

        df.drop(columns=[col], inplace=True)

    return pd.DataFrame(results)


# -----------------------------------------------------------
# 4. QUINTILE BACKTEST
# -----------------------------------------------------------

def quintile_backtest(df, signal_col="alpha_signal", return_col="fwd_return_5d"):
    """Long top quintile, short bottom quintile, daily rebalance."""
    records = []

    for date in sorted(df["date"].unique()):
        day = df[df["date"] == date].copy()
        if len(day) < N_QUINTILES * 2:
            continue

        day["rank"] = pd.qcut(day[signal_col], N_QUINTILES, labels=False, duplicates="drop")
        q_rets = day.groupby("rank")[return_col].mean()

        if len(q_rets) < N_QUINTILES:
            continue

        long_ret = q_rets.iloc[-1]
        short_ret = q_rets.iloc[0]

        records.append({
            "date": date,
            "long_short": long_ret - short_ret,
            "long_only": long_ret,
            "short_only": -short_ret,
            "q1": q_rets.iloc[0],
            "q5": q_rets.iloc[-1],
            "n_stocks": len(day),
        })

    return pd.DataFrame(records)


# -----------------------------------------------------------
# 5. TURNOVER
# -----------------------------------------------------------

def calc_turnover(df, signal_col="alpha_signal"):
    """Daily turnover of the top-quintile portfolio."""
    dates = sorted(df["date"].unique())
    turnovers = []

    for i in range(1, len(dates)):
        prev = df[df["date"] == dates[i - 1]]
        curr = df[df["date"] == dates[i]]

        n = max(1, len(prev) // N_QUINTILES)
        prev_top = set(prev.nlargest(n, signal_col)["ticker"])
        curr_top = set(curr.nlargest(n, signal_col)["ticker"])

        if prev_top:
            turnovers.append(1 - len(prev_top & curr_top) / len(prev_top))

    return turnovers


# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------

def main():
    print("=" * 60)
    print("ALT DATA EQUITY RESEARCH — STATISTICAL ANALYSIS")
    print("=" * 60)

    # Load features
    print("\n  Loading features...")
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM features", conn, parse_dates=["date"])
    conn.close()

    analysis = df[df["fwd_return_5d"].notna() & df["alpha_signal"].notna()].copy()
    print(f"    {len(analysis):,} records with valid signals and 5D forward returns")

    # 1. Correlations
    print("\n" + "=" * 60)
    print("1. SIGNAL-RETURN CORRELATIONS")
    print("=" * 60)

    corr_df = calc_correlations(analysis)
    print()
    for _, row in corr_df.iterrows():
        parts = [f"{row['Signal']:20s}"]
        for col in ["1D_Corr", "5D_Corr", "20D_Corr"]:
            if col in row:
                parts.append(f"{col[:2]}: {row[col]:+.4f}")
        print("  " + "  ".join(parts))

    # 2. IC analysis
    print("\n" + "=" * 60)
    print("2. INFORMATION COEFFICIENT (IC)")
    print("=" * 60)

    ic_df = calc_ic_series(analysis)

    if len(ic_df) > 0:
        print(f"\n    Mean IC:      {ic_df['ic'].mean():+.4f}")
        print(f"    Std IC:       {ic_df['ic'].std():.4f}")
        print(f"    IR (IC/Std):  {ic_df['ic'].mean() / ic_df['ic'].std():.4f}")
        print(f"    % positive:   {(ic_df['ic'] > 0).mean() * 100:.1f}%")
        t_stat = ic_df["ic"].mean() / (ic_df["ic"].std() / np.sqrt(len(ic_df)))
        print(f"    T-stat:       {t_stat:.3f}")
        print(f"    Observations: {len(ic_df)} days")

        ann_ir = ic_df["ic"].mean() / ic_df["ic"].std() * np.sqrt(252)
        print(f"    Ann. IR:      {ann_ir:.3f}")

        # IC by year
        ic_df["year"] = pd.to_datetime(ic_df["date"]).dt.year
        print("\n    IC by year:")
        by_year = ic_df.groupby("year")["ic"].agg(["mean", "std", "count"])
        by_year["ir"] = by_year["mean"] / by_year["std"]
        for year, row in by_year.iterrows():
            print(f"      {year}: mean={row['mean']:+.4f}  std={row['std']:.4f}  ir={row['ir']:.4f}  n={int(row['count'])}")

    # 3. Signal decay
    print("\n" + "=" * 60)
    print("3. SIGNAL DECAY")
    print("=" * 60)

    decay_df = calc_signal_decay(analysis)
    print()
    for _, row in decay_df.iterrows():
        print(f"    {int(row['horizon_days']):3d}D:  IC={row['mean_ic']:+.4f}  IR={row['ir']:.4f}  n={int(row['obs'])}")

    if len(decay_df) > 0:
        best = decay_df.loc[decay_df["ir"].abs().idxmax()]
        print(f"\n    Best horizon: {int(best['horizon_days'])}D (IR = {best['ir']:.3f})")

    # 4. Quintile backtest
    print("\n" + "=" * 60)
    print("4. QUINTILE BACKTEST")
    print("=" * 60)

    bt_df = quintile_backtest(analysis)

    if len(bt_df) > 0:
        print(f"\n    Period: {bt_df['date'].min()} to {bt_df['date'].max()}")
        print(f"    Days: {len(bt_df)}")

        ls_metrics = calc_perf_metrics(bt_df["long_short"])
        long_metrics = calc_perf_metrics(bt_df["long_only"])

        print_metrics(ls_metrics, "Long-Short (Q5 - Q1)")
        print_metrics(long_metrics, "Long-Only (Top Quintile)")

        # Quintile spread
        print(f"\n    Q1 (bottom) mean return: {bt_df['q1'].mean()*100:+.4f}%")
        print(f"    Q5 (top) mean return:    {bt_df['q5'].mean()*100:+.4f}%")
        spread = bt_df["q5"].mean() - bt_df["q1"].mean()
        print(f"    Spread (Q5 - Q1):        {spread*100:.4f}% per 5D period")

    # 5. Turnover
    print("\n" + "=" * 60)
    print("5. PORTFOLIO TURNOVER")
    print("=" * 60)

    turnovers = calc_turnover(analysis)
    if turnovers:
        print(f"\n    Mean daily turnover:  {np.mean(turnovers)*100:.1f}%")
        print(f"    Median:              {np.median(turnovers)*100:.1f}%")
        print(f"    Est. annual:         {np.mean(turnovers)*252*100:.0f}%")

    # Save results
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    bt_df.to_csv(PROCESSED_DIR / "backtest_results.csv", index=False)
    ic_df.to_csv(PROCESSED_DIR / "ic_series.csv", index=False)
    print(f"    CSV: backtest_results.csv, ic_series.csv")

    conn = sqlite3.connect(DB_PATH)
    bt_df.to_sql("backtest_results", conn, if_exists="replace", index=False)
    ic_df.to_sql("ic_series", conn, if_exists="replace", index=False)
    conn.close()
    print(f"    SQLite: backtest_results, ic_series tables")

    # Summary
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)

    if len(ic_df) > 0 and len(bt_df) > 0:
        print(f"""
    Mean IC is {ic_df['ic'].mean():+.4f} — {'weak positive' if ic_df['ic'].mean() > 0 else 'negative'} predictive power.
    {'Signal is INVERTED — bottom quintile outperforms top.' if bt_df['q1'].mean() > bt_df['q5'].mean() else 'Signal direction is correct — top quintile outperforms.'}
    This {'supports' if bt_df['q1'].mean() > bt_df['q5'].mean() else 'contradicts'} a contrarian (mean reversion) approach.
    """)

    print("Statistical analysis complete.")
    print("Next: python machine_learning.py")


if __name__ == "__main__":
    main()
