"""
Elastic Net regression (combined L1 + L2 penalty) with fixed, manually
chosen alpha and l1_ratio. See elastic_net_cv.py for the
cross-validated hyperparameter-selection version.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import REPORTS_DIR
from features import FEATURE_COLS, load_model_data
from report_utils import build_pdf_report, plot_coefficients

ALPHA = 0.000024
L1_RATIO = 0.5


def main():
    X, y, _ = load_model_data()

    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("enet", ElasticNet(alpha=ALPHA, l1_ratio=L1_RATIO, fit_intercept=True, max_iter=20000)),
    ])
    pipe.fit(X, y)

    enet = pipe.named_steps["enet"]
    r2_train = pipe.score(X, y)
    coef_series = pd.Series(enet.coef_, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)
    n_zero = int((coef_series == 0).sum())

    plot_path = REPORTS_DIR / "elasticnet_coefficients.png"
    plot_coefficients(coef_series, "Elastic Net Coefficients (Robustly Scaled Features)", plot_path)

    build_pdf_report(
        pdf_path=str(REPORTS_DIR / "elasticnet_regression_report.pdf"),
        title="Elastic Net Regression Results (Fixed Hyperparameters)",
        intro_text=(
            "Elastic Net regression (combined L1 + L2 regularization) estimated on "
            "robustly scaled explanatory variables. Hyperparameters (alpha and "
            "l1_ratio) were chosen manually."
        ),
        stat_lines=[
            f"<b>Alpha (\u03bb):</b> {ALPHA}",
            f"<b>l1_ratio:</b> {L1_RATIO}",
            f"<b>Intercept:</b> {enet.intercept_:.6f}",
            f"<b>R\u00b2 (training sample):</b> {r2_train:.6f}",
            f"<b>Zero coefficients:</b> {n_zero} / {len(FEATURE_COLS)}",
        ],
        plot_path=plot_path,
        coef_series=coef_series,
    )


if __name__ == "__main__":
    main()
