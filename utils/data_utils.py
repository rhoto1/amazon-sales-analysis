"""
Shared data engineering utilities.
"""
import pandas as pd
import numpy as np


def missing_summary(df):
    """Return a DataFrame summarizing missing values per column."""
    total = df.isnull().sum()
    pct = (total / len(df) * 100).round(2)
    dtypes = df.dtypes
    return (
        pd.DataFrame({"missing": total, "pct_missing": pct, "dtype": dtypes})
        .query("missing > 0")
        .sort_values("pct_missing", ascending=False)
    )


def detect_outliers_iqr(series, multiplier=1.5):
    """Return boolean mask of IQR outliers."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - multiplier * iqr) | (series > q3 + multiplier * iqr)


def winsorize_column(series, lower=0.01, upper=0.99):
    """Clip values to the given percentiles."""
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lo, hi)


def parse_dates_flexible(series):
    """Parse dates trying common formats."""
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m-%d-%Y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return pd.to_datetime(series, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(series, infer_datetime_format=True)


def format_currency(value, prefix="$"):
    """Format a number as currency string."""
    if abs(value) >= 1e9:
        return f"{prefix}{value/1e9:.1f}B"
    elif abs(value) >= 1e6:
        return f"{prefix}{value/1e6:.1f}M"
    elif abs(value) >= 1e3:
        return f"{prefix}{value/1e3:.1f}K"
    return f"{prefix}{value:,.0f}"


def format_pct(value, decimals=1):
    """Format a decimal as percentage string."""
    return f"{value * 100:.{decimals}f}%"
