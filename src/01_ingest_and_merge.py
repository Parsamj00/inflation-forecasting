"""
Stage 1: Ingest and merge raw macro/financial time series.

Reads ~48 individual time series (one per sheet) from the raw source
workbook, resamples each to a common monthly frequency using the
appropriate aggregation rule (mean, sum, or last-value) for its native
interval (daily / weekly / monthly / quarterly / annual), rescales units
to a common base, and merges everything into a single monthly panel.

Input:  data/raw/Data Source.xlsx   (not included in this repo, see README)
Output: data/processed/merged_data.xlsx
"""

import pandas as pd

from config import RAW_SOURCE_FILE, MERGED_DATA_FILE


class SeriesMeta:
    """Metadata describing how to resample and rescale one input series."""

    def __init__(self, name, aggregation, interval, unit_scale):
        self.name = name
        self.aggregation = aggregation   # "mean" | "agg" (sum) | "none" (last value)
        self.interval = interval         # "daily" | "weekly" | "monthly" | "quarterly" | "annually"
        self.unit_scale = unit_scale     # "million" | "billion" | "percentage" | "index" | "none"


SERIES_META = [
    SeriesMeta("GDP Nominal", "mean", "quarterly", "million"),
    SeriesMeta("Brent Oil", "mean", "daily", "none"),
    SeriesMeta("Tax Revenue", "mean", "quarterly", "billion"),
    SeriesMeta("US Personal Consumption Core", "none", "monthly", "index"),
    SeriesMeta("FDI", "mean", "annually", "million"),
    SeriesMeta("ISM Manufacturing PMI", "none", "monthly", "index"),
    SeriesMeta("Federal Reserve Target Rate Low", "none", "monthly", "percentage"),
    SeriesMeta("Net Cashflow of Corporates", "mean", "quarterly", "billion"),
    SeriesMeta("House price change", "none", "monthly", "percentage"),
    SeriesMeta("Federal Reserve Target Rate hig", "none", "monthly", "percentage"),
    SeriesMeta("Federal reserve bonds", "none", "monthly", "million"),
    SeriesMeta("Gold Price Index", "mean", "daily", "none"),
    SeriesMeta("Crude Oil Future", "mean", "daily", "none"),
    SeriesMeta("US Real GDP Growth", "mean", "quarterly", "percentage"),
    SeriesMeta("VIX Index", "mean", "daily", "percentage"),
    SeriesMeta("Breakeven Inflation Rates", "mean", "daily", "percentage"),
    SeriesMeta("Retail Food Services Sales", "none", "monthly", "billion"),
    SeriesMeta("SOFR Rate", "mean", "daily", "percentage"),
    SeriesMeta("M2", "none", "monthly", "billion"),
    SeriesMeta("Quasi Liquidity", "none", "monthly", "billion"),
    SeriesMeta("CPI", "none", "monthly", "index"),
    SeriesMeta("Budget Deficit or Surplus", "none", "monthly", "billion"),
    SeriesMeta("US Gross Private Domestic I", "mean", "quarterly", "billion"),
    SeriesMeta("Unemployment", "none", "monthly", "percentage"),
    SeriesMeta("Composite Consumer Confidence", "none", "monthly", "index"),
    SeriesMeta("Interest Rates Long-Term", "none", "monthly", "percentage"),
    SeriesMeta("Import of goods and Services", "mean", "quarterly", "billion"),
    SeriesMeta("Exports of goods and Services", "mean", "quarterly", "billion"),
    SeriesMeta("Personal Consumption Expenditur", "none", "monthly", "billion"),
    SeriesMeta("Federal Debt Total Public Debt", "mean", "quarterly", "million"),
    SeriesMeta("Debt as Percent of Gross Domest", "mean", "quarterly", "percentage"),
    SeriesMeta("PCE Ex Food Energy", "none", "monthly", "billion"),
    SeriesMeta("Market Yield on U.S. Treasury 2", "mean", "daily", "percentage"),
    SeriesMeta("Market Yield on U.S. Treasury 1", "mean", "daily", "percentage"),
    SeriesMeta("Nominal Broad U.S. Dollar Index", "mean", "daily", "index"),
    SeriesMeta("Canadian Dollars to U.S. Dollar", "mean", "daily", "index"),
    SeriesMeta("PPI", "none", "monthly", "index"),
    SeriesMeta("PPI Retail Trade Industries", "mean", "monthly", "index"),
    SeriesMeta("PPI Total Manufacturing Industr", "none", "monthly", "index"),
    SeriesMeta("U.S. Dollars to Euro", "mean", "daily", "index"),
    SeriesMeta("Japanese Yen to U.S. Dollar", "mean", "daily", "index"),
    SeriesMeta("Chinese Yuan Renminbi to U.S. D", "mean", "daily", "index"),
    SeriesMeta("Market Yield on U.S. Treasury 3", "mean", "daily", "percentage"),
    SeriesMeta("Population", "none", "annually", "index"),
    SeriesMeta("Federal reserve Securities", "mean", "weekly", "million"),
    SeriesMeta("S&P Index", "mean", "daily", "index"),
    SeriesMeta("US corporate Profits - Net Prof", "mean", "quarterly", "billion"),
    SeriesMeta("Corporate Total Return Value Un", "mean", "daily", "index"),
]

UNIT_SCALE_FACTORS = {
    "million": 1.0 / 1_000.0,
    "billion": 1.0,
    "none": 1.0 / 1_000_000_000.0,
    "percentage": 1.0 / 100.0,
    "index": 1.0,
}


def load_series_from_sheet(source_file, meta: SeriesMeta) -> pd.Series:
    """Load a single named sheet, expecting date in column 0 and value in column 1."""
    sheet = pd.read_excel(source_file, sheet_name=meta.name, header=0)
    sheet = sheet.iloc[:, :2]

    date_col, value_col = sheet.columns[0], sheet.columns[1]
    sheet = sheet.dropna(subset=[date_col, value_col])
    sheet[date_col] = pd.to_datetime(sheet[date_col])
    sheet = sheet.set_index(date_col).sort_index()

    series = sheet[value_col]
    series.name = meta.name
    return series


def resample_to_monthly(series: pd.Series, meta: SeriesMeta) -> pd.Series:
    """Resample a series to month-end frequency using the rule implied by its metadata."""
    rule = {"agg": "sum", "mean": "mean"}.get(meta.aggregation, "last")

    if meta.interval in ("daily", "weekly", "monthly"):
        monthly = getattr(series.resample("ME"), rule)()
    elif meta.interval == "quarterly":
        quarterly = getattr(series.resample("QE"), rule)()
        monthly = (quarterly / 3.0).resample("ME").ffill()
    elif meta.interval == "annually":
        yearly = getattr(series.resample("YE"), rule)()
        monthly = (yearly / 12.0).resample("ME").ffill()
    else:
        monthly = series

    monthly.name = meta.name
    return monthly


def rescale(series: pd.Series, meta: SeriesMeta) -> pd.Series:
    """Convert a series to numeric and apply its unit scale factor."""
    numeric = pd.to_numeric(series, errors="coerce")
    factor = UNIT_SCALE_FACTORS.get(meta.unit_scale, 1.0)
    return numeric * factor


def build_merged_panel(source_file) -> pd.DataFrame:
    monthly_series = []
    for meta in SERIES_META:
        raw = load_series_from_sheet(source_file, meta)
        monthly = resample_to_monthly(raw, meta)
        scaled = rescale(monthly, meta)
        monthly_series.append(scaled)

    merged = pd.concat(monthly_series, axis=1, join="outer").sort_index()
    merged = merged.dropna(how="any")

    # Trim to the first date where every series has a value
    full_rows = merged.notna().all(axis=1)
    if full_rows.any():
        merged = merged.loc[full_rows.idxmax():]

    return merged


def main():
    merged = build_merged_panel(RAW_SOURCE_FILE)
    merged.to_excel(MERGED_DATA_FILE, index=True)
    print(f"Merged panel saved to: {MERGED_DATA_FILE}")
    print(f"Shape: {merged.shape}")


if __name__ == "__main__":
    main()
