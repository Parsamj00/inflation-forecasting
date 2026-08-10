"""
Lasso regression with alpha selected via TimeSeriesSplit cross-validation
on the training set, evaluated on a held-out test set.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import REPORTS_DIR
from features import FEATURE_COLS, load_model_data
from report_utils import build_pdf_report, plot_coefficients

ALPHAS = np.logspace(-4, 4, 100)


def main():
    X, y, _ = load_model_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    cv = TimeSeriesSplit(n_splits=5)
    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("lasso", LassoCV(alphas=ALPHAS, cv=cv, fit_intercept=True)),
    ])
    pipe.fit(X_train, y_train)

    lasso = pipe.named_steps["lasso"]
    r2_train = pipe.score(X_train, y_train)
    r2_test = pipe.score(X_test, y_test)
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()

    coef_series = pd.Series(lasso.coef_, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)
    n_zero = int((coef_series == 0).sum())

    plot_path = REPORTS_DIR / "lassoCV_coefficients.png"
    plot_coefficients(coef_series, "LassoCV Coefficients (Robustly Scaled Features)", plot_path)

    build_pdf_report(
        pdf_path=str(REPORTS_DIR / "lassoCV_regression_report.pdf"),
        title="LassoCV Regression Results",
        intro_text=(
            "Lasso regression (L1 penalty) with alpha selected via time-series "
            "cross-validation on robustly scaled explanatory variables."
        ),
        stat_lines=[
            f"<b>Selected alpha (\u03bb):</b> {lasso.alpha_:.6g}",
            f"<b>Intercept:</b> {lasso.intercept_:.6f}",
            f"<b>R\u00b2 (train sample):</b> {r2_train:.6f}",
            f"<b>R\u00b2 (test sample):</b> {r2_test:.6f}",
            f"<b>Mean CV R\u00b2 (TimeSeriesSplit, train only):</b> {cv_r2:.6f}",
            f"<b>Zero coefficients:</b> {n_zero} / {len(FEATURE_COLS)}",
        ],
        plot_path=plot_path,
        coef_series=coef_series,
    )


if __name__ == "__main__":
    main()
