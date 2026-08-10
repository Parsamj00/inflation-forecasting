"""
Stage 2: Descriptive statistics and correlation matrix.

Takes the merged monthly panel from Stage 1, adds a simple row index,
and produces both descriptive statistics and a full correlation matrix
across all variables. Useful as an exploratory check before feature
engineering (Stage 3) and modeling.

Input:  data/processed/merged_data.xlsx
Output: data/processed/merged_data_corr_ready.xlsx
        data/processed/corr_matrix.xlsx
"""

import pandas as pd

from config import MERGED_DATA_FILE, MERGED_DATA_CORR_READY_FILE, CORR_MATRIX_FILE


def main():
    df = pd.read_excel(MERGED_DATA_FILE)
    print(df.head())
    print(df.dtypes)

    df["Date"] = pd.to_datetime(df["Date"])
    df = df.drop(columns=["Date"])

    df.insert(0, "No.", range(1, len(df) + 1))
    df.to_excel(MERGED_DATA_CORR_READY_FILE, index=False)

    numeric_df = df.drop(columns=["No."]).select_dtypes(include="number")

    desc_df = numeric_df.describe().T
    desc_df.index.name = "variable"
    desc_df = desc_df.reset_index()

    corr_df = numeric_df.corr()
    corr_df.index.name = "variable"
    corr_df = corr_df.reset_index()

    with pd.ExcelWriter(CORR_MATRIX_FILE, engine="xlsxwriter") as writer:
        desc_df.to_excel(writer, sheet_name="describe", index=False)
        corr_df.to_excel(writer, sheet_name="correlation", index=False)

    print(f"Correlation-ready data saved to: {MERGED_DATA_CORR_READY_FILE}")
    print(f"Correlation matrix saved to: {CORR_MATRIX_FILE}")


if __name__ == "__main__":
    main()
