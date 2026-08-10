"""
Baseline OLS regression of CPI percent change on the full engineered
feature set, using min-max scaled predictors. Produces the standard
statsmodels summary plus coefficient, actual-vs-fitted, and
residuals-vs-fitted plots.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import statsmodels.api as sm
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer
from sklearn.preprocessing import MinMaxScaler

from config import REPORTS_DIR
from features import FEATURE_COLS, TARGET_COL, load_model_data


def main():
    X, y, model_df = load_model_data()

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(model_df[FEATURE_COLS])
    X_scaled_df = pd.DataFrame(X_scaled, columns=FEATURE_COLS, index=model_df.index)
    X_sm = sm.add_constant(X_scaled_df)

    results = sm.OLS(model_df[TARGET_COL], X_sm).fit()
    print(results.summary())

    coef = results.params.drop("const", errors="ignore")
    coef_sorted = coef.reindex(coef.abs().sort_values(ascending=False).index)

    coef_plot_path = REPORTS_DIR / "ols_coefficients.png"
    plt.figure(figsize=(10, 8))
    coef_sorted.plot(kind="barh")
    plt.axvline(0, linewidth=1)
    plt.title("OLS Coefficients (sorted by |value|)")
    plt.xlabel("Coefficient")
    plt.ylabel("Variable")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(coef_plot_path, dpi=300)
    plt.close()

    fitted = results.fittedvalues
    avf_plot_path = REPORTS_DIR / "ols_actual_vs_fitted.png"
    plt.figure(figsize=(7, 6))
    plt.scatter(fitted, model_df[TARGET_COL])
    plt.title("Actual vs Fitted")
    plt.xlabel("Fitted values")
    plt.ylabel("Actual values")
    plt.tight_layout()
    plt.savefig(avf_plot_path, dpi=300)
    plt.close()

    resid = results.resid
    rvf_plot_path = REPORTS_DIR / "ols_residuals_vs_fitted.png"
    plt.figure(figsize=(7, 6))
    plt.scatter(fitted, resid)
    plt.axhline(0, linewidth=1)
    plt.title("Residuals vs Fitted")
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.tight_layout()
    plt.savefig(rvf_plot_path, dpi=300)
    plt.close()

    pdf_path = REPORTS_DIR / "ols_regression_report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=landscape(A4))
    styles = getSampleStyleSheet()
    elements = [
        Paragraph("OLS Regression Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph(f"<b>Dependent variable:</b> {TARGET_COL}", styles["Normal"]),
        Paragraph(f"<b>Observations used:</b> {len(model_df)}", styles["Normal"]),
        Paragraph(f"<b>Number of predictors:</b> {len(FEATURE_COLS)}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph("Model Summary (statsmodels)", styles["Heading2"]),
        Spacer(1, 6),
        Preformatted(results.summary().as_text(), styles["Code"]),
        PageBreak(),
        Paragraph("Visualizations", styles["Heading2"]),
        Spacer(1, 10),
        Paragraph("1) Coefficients (sorted by absolute value)", styles["Normal"]),
        Spacer(1, 6),
        Image(str(coef_plot_path), width=440, height=340),
        Spacer(1, 12),
        Paragraph("2) Actual vs Fitted", styles["Normal"]),
        Spacer(1, 6),
        Image(str(avf_plot_path), width=380, height=320),
        Spacer(1, 12),
        Paragraph("3) Residuals vs Fitted", styles["Normal"]),
        Spacer(1, 6),
        Image(str(rvf_plot_path), width=380, height=320),
    ]
    doc.build(elements)
    print(f"PDF report saved to: {pdf_path}")


if __name__ == "__main__":
    main()
