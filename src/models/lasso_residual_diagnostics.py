"""
LassoCV with a full residual diagnostics suite: residuals vs fitted,
a Q-Q plot against the normal distribution, a residual histogram, and
residuals plotted over a synthetic monthly time index (the merged panel
itself does not retain a date column past Stage 2, so a placeholder
quarterly index starting 2006-12-30 is used purely to visualize
residual behaviour over time, not to make any calendar-specific claim).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LassoCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import REPORTS_DIR
from features import FEATURE_COLS, load_model_data
from report_utils import build_pdf_report, plot_coefficients

ALPHAS = np.logspace(-4, 1, 60)
SYNTHETIC_START_DATE = "2006-12-30"
SYNTHETIC_FREQ = "QE"  # change to "ME" if the underlying series is monthly, not quarterly


def main():
    X, y, _ = load_model_data()

    pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("lasso", LassoCV(alphas=ALPHAS, cv=5, max_iter=20000, random_state=42)),
    ])
    pipe.fit(X, y)

    lasso = pipe.named_steps["lasso"]
    r2_train = pipe.score(X, y)
    cv_r2 = cross_val_score(pipe, X, y, scoring="r2").mean()

    coef_series = pd.Series(lasso.coef_, index=FEATURE_COLS).sort_values(key=np.abs, ascending=False)
    n_zero = int((coef_series == 0).sum())

    y_hat = pipe.predict(X)
    resid = y - y_hat
    time_index = pd.date_range(start=SYNTHETIC_START_DATE, periods=len(y), freq=SYNTHETIC_FREQ)

    coef_plot_path = REPORTS_DIR / "lassoCV_diag_coefficients.png"
    plot_coefficients(coef_series, "Lasso Coefficients (Robustly Scaled Features)", coef_plot_path)

    resid_vs_fitted_path = REPORTS_DIR / "residuals_vs_fitted.png"
    plt.figure(figsize=(9, 6))
    plt.scatter(y_hat, resid, alpha=0.7)
    plt.axhline(0, color="black", linewidth=1)
    plt.title("Residuals vs Fitted (LassoCV)")
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals (y - \u0177)")
    plt.tight_layout()
    plt.savefig(resid_vs_fitted_path, dpi=300)
    plt.close()

    qq_path = REPORTS_DIR / "residuals_qq.png"
    plt.figure(figsize=(7, 7))
    stats.probplot(resid, dist="norm", plot=plt)
    plt.title("Q\u2013Q Plot of Residuals (Normal reference)")
    plt.tight_layout()
    plt.savefig(qq_path, dpi=300)
    plt.close()

    hist_path = REPORTS_DIR / "residuals_hist.png"
    plt.figure(figsize=(9, 6))
    plt.hist(resid, bins=30)
    plt.axvline(0, color="black", linewidth=1)
    plt.title("Histogram of Residuals")
    plt.xlabel("Residual")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(hist_path, dpi=300)
    plt.close()

    time_path = REPORTS_DIR / "residuals_over_time.png"
    plt.figure(figsize=(11, 4))
    plt.plot(time_index, resid, linewidth=1)
    plt.axhline(0, color="black", linewidth=1)
    plt.title(f"Residuals Over Time (synthetic index, start {SYNTHETIC_START_DATE})")
    plt.xlabel("Time")
    plt.ylabel("Residual (y - \u0177)")
    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    plt.tight_layout()
    plt.savefig(time_path, dpi=300)
    plt.close()

    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image, Paragraph, PageBreak, Spacer

    styles = getSampleStyleSheet()
    extra = [
        PageBreak(),
        Paragraph("Residual Diagnostics", styles["Heading2"]),
        Spacer(1, 10),
        Paragraph("Residuals vs Fitted", styles["Heading3"]),
        Image(str(resid_vs_fitted_path), width=440, height=320),
        Spacer(1, 12),
        Paragraph("Q\u2013Q Plot", styles["Heading3"]),
        Image(str(qq_path), width=360, height=360),
        Spacer(1, 12),
        Paragraph("Residual Histogram", styles["Heading3"]),
        Image(str(hist_path), width=440, height=320),
        Spacer(1, 12),
        Paragraph("Residuals Over Time (synthetic index)", styles["Heading3"]),
        Image(str(time_path), width=440, height=220),
        PageBreak(),
    ]

    build_pdf_report(
        pdf_path=str(REPORTS_DIR / "lassoCV_diagnostics_report.pdf"),
        title="LassoCV Regression Results with Residual Diagnostics",
        intro_text=(
            "Lasso regression (L1 penalty) estimated on robustly scaled explanatory "
            "variables, with a full residual diagnostics suite to check the model's "
            "assumptions (constant variance, approximate normality, no obvious "
            "structure remaining over time)."
        ),
        stat_lines=[
            f"<b>Selected alpha (\u03bb):</b> {lasso.alpha_:.6g}",
            f"<b>Intercept:</b> {lasso.intercept_:.6f}",
            f"<b>R\u00b2 (training sample):</b> {r2_train:.6f}",
            f"<b>Mean CV R\u00b2:</b> {cv_r2:.6f}",
            f"<b>Zero coefficients:</b> {n_zero} / {len(FEATURE_COLS)}",
        ],
        plot_path=coef_plot_path,
        coef_series=coef_series,
        extra_elements=extra,
    )


if __name__ == "__main__":
    main()
