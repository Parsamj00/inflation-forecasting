"""
Ridge regression (L2 penalty) with a fixed, manually chosen alpha,
on robustly scaled features. See ridge_cv.py for the cross-validated
alpha-selection version.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import REPORTS_DIR
from features import FEATURE_COLS, load_model_data
from report_utils import build_pdf_report, plot_coefficients

ALPHA = 10.0


def main():
    X, y, _ = load_model_data()

    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("ridge", Ridge(alpha=ALPHA, fit_intercept=True)),
    ])
    pipe.fit(X, y)

    ridge = pipe.named_steps["ridge"]
    r2_train = pipe.score(X, y)
    coef_series = pd.Series(ridge.coef_, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)

    plot_path = REPORTS_DIR / "ridge_coefficients.png"
    plot_coefficients(coef_series, "Ridge Coefficients (Robustly Scaled Features)", plot_path)

    build_pdf_report(
        pdf_path=str(REPORTS_DIR / "ridge_regression_report.pdf"),
        title="Ridge Regression Results",
        intro_text=(
            "Ridge regression estimated on robustly scaled explanatory variables "
            "(median and IQR scaling) to reduce sensitivity to outliers."
        ),
        stat_lines=[
            f"<b>Alpha (\u03bb):</b> {ALPHA}",
            f"<b>Intercept:</b> {ridge.intercept_:.6f}",
            f"<b>R\u00b2 (training sample):</b> {r2_train:.6f}",
        ],
        plot_path=plot_path,
        coef_series=coef_series,
    )


if __name__ == "__main__":
    main()
