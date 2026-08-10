"""
Elastic Net regression with both alpha and l1_ratio selected via
5-fold cross-validation.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import REPORTS_DIR
from features import FEATURE_COLS, load_model_data
from report_utils import build_pdf_report, plot_coefficients

ALPHAS = np.logspace(-4, 1, 60)
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]


def main():
    X, y, _ = load_model_data()

    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("enet", ElasticNetCV(alphas=ALPHAS, l1_ratio=L1_RATIOS, cv=5, max_iter=20000, random_state=42)),
    ])
    pipe.fit(X, y)

    enet = pipe.named_steps["enet"]
    r2_train = pipe.score(X, y)
    cv_r2 = cross_val_score(pipe, X, y, cv=5, scoring="r2").mean()

    coef_series = pd.Series(enet.coef_, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)
    n_zero = int((coef_series == 0).sum())

    plot_path = REPORTS_DIR / "elasticnetCV_coefficients.png"
    plot_coefficients(coef_series, "Elastic Net CV Coefficients (Robustly Scaled Features)", plot_path)

    build_pdf_report(
        pdf_path=str(REPORTS_DIR / "elasticnetCV_regression_report.pdf"),
        title="Elastic Net Regression Results (Cross-Validated)",
        intro_text=(
            "Elastic Net regression (combined L1 + L2 regularization) estimated on "
            "robustly scaled explanatory variables. Hyperparameters (alpha and "
            "l1_ratio) were selected via 5-fold cross-validation."
        ),
        stat_lines=[
            f"<b>Selected alpha (\u03bb):</b> {enet.alpha_:.6g}",
            f"<b>Selected l1_ratio:</b> {enet.l1_ratio_:.3f}",
            f"<b>Intercept:</b> {enet.intercept_:.6f}",
            f"<b>R\u00b2 (train sample):</b> {r2_train:.6f}",
            f"<b>Mean CV R\u00b2 (5-fold):</b> {cv_r2:.6f}",
            f"<b>Zero coefficients:</b> {n_zero} / {len(FEATURE_COLS)}",
        ],
        plot_path=plot_path,
        coef_series=coef_series,
    )


if __name__ == "__main__":
    main()
