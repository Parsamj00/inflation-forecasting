"""
Shared feature definitions used across all models.

Centralizing this list avoids having the same 40+ column names repeated
and drifting out of sync across eight separate model scripts.
"""

import numpy as np
import pandas as pd

from config import MODEL_INPUT_FILE

TARGET_COL = "CPI_pct"

FEATURE_COLS = [
    "gdp_nominal_pct",
    "Brent_Oil_pct",
    "Gold_Price_Index_pct",
    "Crude_Oil_Future_pct",
    "Nominal_Broad_US_Dollar_Index_pct",
    "Canadian_Dollars_to_US_Dollar_pct",
    "US_Dollars_to_Euro_pct",
    "Japanese_Yen_to_US_Dollar_pct",
    "Chinese_Yuan_Renminbi_to_US_D_pct",
    "Retail_Food_Services_Sales_to_gdp",
    "SP_Index_pct",
    "PPI_pct",
    "PPI_Retail_Trade_Industries_pct",
    "PPI_Total_Manufacturing_Industr_pct",
    "Personal_Consumption_Expenditur_pct",
    "PCE_Ex_Food_Energy_pct",
    "VIX_Index_pct",
    "SOFR_Rate_diff",
    "Federal_Reserve_Target_Rate_Low",
    "Federal_Reserve_Target_Rate_hig",
    "Market_Yield_on_US_Treasury_1_diff",
    "Market_Yield_on_US_Treasury_2_diff",
    "Market_Yield_on_US_Treasury_3_diff",
    "Tax_Revenue_to_gdp",
    "FDI_to_gdp",
    "Net_Cashflow_of_Corporates_to_gdp",
    "Federal_reserve_bonds_to_gdp",
    "Federal_reserve_Securities_to_gdp",
    "Budget_Deficit_or_Surplus_to_gdp",
    "US_Gross_Private_Domestic_I_to_gdp",
    "Import_of_goods_and_Services_to_gdp",
    "Exports_of_goods_and_Services_to_gdp",
    "US_corporate_Profits__Net_Prof_to_gdp",
    "Corporate_Total_Return_Value_Un_to_gdp",
    "ISM_Manufacturing_PMI_pct",
    "Unemployment_pct",
    "Breakeven_Inflation_Rates_diff",
    "Composite_Consumer_Confidence_pct",
    "Interest_Rates_LongTerm_diff",
    "US_Real_GDP_Growth_pct",
    "M2_pct",
    "Quasi_Liquidity_pct",
    "Federal_Debt_Total_Public_Debt_to_gdp",
    "Debt_as_Percent_of_Gross_Domest_diff",
    "Population_pct",
]


def load_model_data(feature_cols=None, target_col=TARGET_COL):
    """
    Load the Stage 3 output and return clean (X, y) numpy arrays plus the
    filtered DataFrame, ready for any sklearn/statsmodels estimator.

    Rows with inf or NaN in either the target or any selected feature are
    dropped, matching the original scripts' handling.
    """
    cols = feature_cols if feature_cols is not None else FEATURE_COLS
    df = pd.read_excel(MODEL_INPUT_FILE)

    model_df = df[[target_col] + cols].replace([np.inf, -np.inf], np.nan).dropna()
    X = model_df[cols].to_numpy()
    y = model_df[target_col].to_numpy()

    return X, y, model_df
