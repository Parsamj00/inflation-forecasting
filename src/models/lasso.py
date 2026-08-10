"""
Lasso regression (L1 penalty) with a fixed, manually chosen alpha.
Unlike Ridge, Lasso can shrink coefficients exactly to zero, giving a
form of automatic feature selection. See lasso_cv.py for the
cross-validated alpha-selection version.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import REPORTS_DIR
from features import FEATURE_COLS, load_model_data
from report_utils import build_pdf_report, plot_coefficients

ALPHA = 0.000048


def main():
    X, y, _ = load_model_data()

    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("lasso", Lasso(alpha=ALPHA, fit_intercept=True, max_iter=20000)),
    ])
    pipe.fit(X, y)

    lasso = pipe.named_steps["lasso"]
    r2_train = pipe.score(X, y)
    coef_series = pd.Series(lasso.coef_, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)
    n_zero = int((coef_series == 0).sum())

    plot_path = REPORTS_DIR / "lasso_coefficients.png"
    plot_coefficients(coef_series, "Lasso Coefficients (Robustly Scaled Features)", plot_path)

    build_pdf_report(
        pdf_path=str(REPORTS_DIR / "lasso_regression_report.pdf"),
        title="Lasso Regression Results",
        intro_text=(
            "Lasso regression (L1 penalty) estimated on robustly scaled explanatory "
            "variables (median and IQR scaling) to reduce sensitivity to outliers. "
            "Lasso can set some coefficients exactly to zero (feature selection)."
        ),
        stat_lines=[
            f"<b>Alpha (\u03bb):</b> {ALPHA}",
            f"<b>Intercept:</b> {lasso.intercept_:.6f}",
            f"<b>R\u00b2 (training sample):</b> {r2_train:.6f}",
            f"<b>Zero coefficients:</b> {n_zero} / {len(FEATURE_COLS)}",
        ],
        plot_path=plot_path,
        coef_series=coef_series,
    )


if __name__ == "__main__":
    main()
