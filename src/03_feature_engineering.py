"""
Stage 3: Feature engineering for the inflation model.

Transforms the merged level-data panel into model-ready features:
  - Level series      -> percent change (e.g. commodity prices, FX rates)
  - Rate/yield series  -> first difference (e.g. Treasury yields, SOFR)
  - Flow series        -> expressed as a ratio to nominal GDP
  - A handful of series are passed through unchanged (already rates/levels
    that are meaningful in their own units, e.g. Fed target rate bounds)

Some series are natively quarterly or annual and were forward-filled to
monthly in Stage 1; for those, a "block" transform is used instead of a
naive month-over-month transform, so the change is computed only once per
actual reporting period rather than being repeated across filled months.

Input:  data/processed/merged_data_corr_ready.xlsx
Output: data/processed/transformed_for_inflation_model.xlsx
"""

import re

import numpy as np
import pandas as pd

from config import MERGED_DATA_CORR_READY_FILE, MODEL_INPUT_FILE

GDP_COL = "GDP Nominal"

LEVEL_TO_PCT = [
    "Brent Oil", "ISM Manufacturing PMI", "Gold Price Index", "Crude Oil Future",
    "M2", "Quasi Liquidity", "US Personal Consumption Core", "CPI",
    "Composite Consumer Confidence", "Personal Consumption Expenditur",
    "PCE Ex Food Energy", "Nominal Broad U.S. Dollar Index",
    "Canadian Dollars to U.S. Dollar", "PPI", "PPI Retail Trade Industries",
    "PPI Total Manufacturing Industr", "U.S. Dollars to Euro",
    "Japanese Yen to U.S. Dollar", "Chinese Yuan Renminbi to U.S. D",
    "S&P Index", "VIX Index", "Unemployment", "US Real GDP Growth", "Population",
]

LEVEL_TO_DIFF = [
    "Breakeven Inflation Rates", "SOFR Rate", "Interest Rates Long-Term",
    "Debt as Percent of Gross Domest", "Market Yield on U.S. Treasury 2",
    "Market Yield on U.S. Treasury 1", "Market Yield on U.S. Treasury 3",
]

TO_GDP = [
    "Tax Revenue", "FDI", "Net Cashflow of Corporates", "Federal reserve bonds",
    "Budget Deficit or Surplus", "Retail Food Services Sales",
    "US Gross Private Domestic I", "Import of goods and Services",
    "Exports of goods and Services", "Federal Debt Total Public Debt",
    "Federal reserve Securities", "US corporate Profits - Net Prof",
    "Corporate Total Return Value Un",
]

PASS_THROUGH_LEVELS = [
    "Federal Reserve Target Rate Low",
    "Federal Reserve Target Rate hig",
    "House price change",
]

# Series that are natively quarterly/annual and were forward-filled to monthly
# in Stage 1; these need a "block" transform instead of a plain pct_change/diff.
QUARTERLY_PCT = {"US Real GDP Growth"}
YEARLY_PCT = {"Population"}
QUARTERLY_DIFF = {"Debt as Percent of Gross Domest"}


def clean_name(name: str) -> str:
    name = re.sub(r"\s+", "_", name.strip())
    return re.sub(r"[^\w_]+", "", name)


def pct_change(series: pd.Series, periods: int = 1) -> pd.Series:
    return series.astype(float).pct_change(periods=periods)


def diff(series: pd.Series, periods: int = 1) -> pd.Series:
    return series.astype(float).diff(periods=periods)


def to_gdp_ratio(numerator: pd.Series, gdp: pd.Series) -> pd.Series:
    return numerator.astype(float) / gdp.astype(float)


def _block_peer_index(n: int, block: int) -> np.ndarray:
    """For each row, find the index of the first row in the *next* reporting block."""
    idx = np.arange(n)
    block_id = idx // block
    next_block_first = (block_id + 1) * block
    return np.where(next_block_first < n, next_block_first, n - 1)


def block_pct_change(series: pd.Series, block: int) -> pd.Series:
    """Percent change computed once per `block`-sized reporting period, not per row."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    peer = _block_peer_index(len(values), block)
    out = (values.to_numpy()[peer] / values.to_numpy()) - 1.0
    out[~np.isfinite(out)] = np.nan
    return pd.Series(out, index=series.index)


def block_diff(series: pd.Series, block: int) -> pd.Series:
    """First difference computed once per `block`-sized reporting period."""
    values = pd.to_numeric(series, errors="coerce").astype(float)
    peer = _block_peer_index(len(values), block)
    out = values.to_numpy()[peer] - values.to_numpy()
    out[~np.isfinite(out)] = np.nan
    return pd.Series(out, index=series.index)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)

    if "No." in df.columns:
        X["t"] = df["No."]

    if GDP_COL in df.columns:
        X["gdp_nominal_pct"] = block_pct_change(df[GDP_COL], block=3)

    for col in LEVEL_TO_PCT:
        if col in df.columns and col not in (QUARTERLY_PCT | YEARLY_PCT):
            X[clean_name(col) + "_pct"] = pct_change(df[col])

    for col in LEVEL_TO_DIFF:
        if col in df.columns and col not in QUARTERLY_DIFF:
            X[clean_name(col) + "_diff"] = diff(df[col])

    if GDP_COL in df.columns:
        for col in TO_GDP:
            if col in df.columns:
                X[clean_name(col) + "_to_gdp"] = to_gdp_ratio(df[col], df[GDP_COL])

    for col in QUARTERLY_PCT:
        if col in df.columns:
            X[clean_name(col) + "_pct"] = block_pct_change(df[col], block=3)

    for col in YEARLY_PCT:
        if col in df.columns:
            X[clean_name(col) + "_pct"] = block_pct_change(df[col], block=12)

    for col in QUARTERLY_DIFF:
        if col in df.columns:
            X[clean_name(col) + "_diff"] = block_diff(df[col], block=3)

    for col in PASS_THROUGH_LEVELS:
        if col in df.columns:
            X[clean_name(col)] = pd.to_numeric(df[col], errors="coerce")

    return X


def main():
    df = pd.read_excel(MERGED_DATA_CORR_READY_FILE)
    X = build_features(df)
    X.to_excel(MODEL_INPUT_FILE, index=False)

    print(f"Saved: {MODEL_INPUT_FILE}")
    print(f"Transformed columns: {len(X.columns)}")
    print(X.columns.tolist())


if __name__ == "__main__":
    main()
