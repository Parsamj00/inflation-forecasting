"""
Random Forest regression as a non-linear benchmark against the
regularized linear models. Reports train/test R^2, 5-fold CV R^2 on
the full sample, MAE, RMSE, and feature importances.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from config import REPORTS_DIR
from features import FEATURE_COLS, load_model_data

N_ESTIMATORS = 1600
RANDOM_STATE = 42


def main():
    X, y, model_df = load_model_data()
    X_df = model_df[FEATURE_COLS]
    y_series = model_df["CPI_pct"]

    X_train, X_test, y_train, y_test = train_test_split(X_df, y_series, test_size=0.2, random_state=RANDOM_STATE)

    rf = RandomForestRegressor(
        n_estimators=N_ESTIMATORS, max_depth=None, min_samples_split=2, min_samples_leaf=1,
        max_features="sqrt", bootstrap=True, random_state=RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred_train = rf.predict(X_train)
    y_pred_test = rf.predict(X_test)

    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    rmse_test = mean_squared_error(y_test, y_pred_test) ** 0.5

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_r2 = float(cross_val_score(rf, X_df, y_series, cv=cv, scoring="r2", n_jobs=-1).mean())

    importance = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)

    imp_plot_path = REPORTS_DIR / "rf_feature_importance.png"
    plt.figure(figsize=(10, 8))
    importance.head(25).sort_values().plot(kind="barh")
    plt.title("Random Forest Feature Importance (Top 25)")
    plt.xlabel("Importance")
    plt.ylabel("Variable")
    plt.tight_layout()
    plt.savefig(imp_plot_path, dpi=300)
    plt.close()

    avp_plot_path = REPORTS_DIR / "rf_actual_vs_predicted.png"
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, y_pred_test)
    plt.title("Actual vs Predicted (Test Set)")
    plt.xlabel("Actual CPI_pct")
    plt.ylabel("Predicted CPI_pct")
    plt.tight_layout()
    plt.savefig(avp_plot_path, dpi=300)
    plt.close()

    resid_plot_path = REPORTS_DIR / "rf_residuals_vs_predicted.png"
    resid_test = y_test - y_pred_test
    plt.figure(figsize=(7, 6))
    plt.scatter(y_pred_test, resid_test)
    plt.axhline(0, linewidth=1)
    plt.title("Residuals vs Predicted (Test Set)")
    plt.xlabel("Predicted CPI_pct")
    plt.ylabel("Residuals")
    plt.tight_layout()
    plt.savefig(resid_plot_path, dpi=300)
    plt.close()

    pdf_path = REPORTS_DIR / "random_forest_report.pdf"
    styles = getSampleStyleSheet()
    code_style = styles["Code"]
    code_style.fontSize = 9
    code_style.leading = 10

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
    elements = [
        Paragraph("Random Forest Regression Report", styles["Title"]),
        Spacer(1, 10),
        Paragraph("<b>Dependent variable:</b> CPI_pct", styles["Normal"]),
        Paragraph(f"<b>Observations used:</b> {len(model_df)}", styles["Normal"]),
        Paragraph(f"<b>Number of predictors:</b> {len(FEATURE_COLS)}", styles["Normal"]),
        Spacer(1, 8),
        Paragraph("<b>Model settings:</b>", styles["Normal"]),
        Paragraph(
            f"n_estimators={N_ESTIMATORS}, max_features='sqrt', bootstrap=True, random_state={RANDOM_STATE}",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph("<b>Performance:</b>", styles["Normal"]),
        Paragraph(f"R\u00b2 (train): {r2_train:.6f}", styles["Normal"]),
        Paragraph(f"R\u00b2 (test): {r2_test:.6f}", styles["Normal"]),
        Paragraph(f"Mean CV R\u00b2 (5-fold): {cv_r2:.6f}", styles["Normal"]),
        Paragraph(f"MAE (test): {mae_test:.6f}", styles["Normal"]),
        Paragraph(f"RMSE (test): {rmse_test:.6f}", styles["Normal"]),
        Spacer(1, 14),
        Paragraph("Top Feature Importances (Top 25)", styles["Heading2"]),
        Preformatted("\n".join(f"{k}: {v:.6f}" for k, v in importance.head(25).items()), code_style),
        PageBreak(),
        Paragraph("Visualizations", styles["Heading2"]),
        Spacer(1, 10),
        Paragraph("1) Feature Importance (Top 25)", styles["Normal"]),
        Spacer(1, 6),
        Image(str(imp_plot_path), width=560, height=400),
        Spacer(1, 14),
        Paragraph("2) Actual vs Predicted (Test Set)", styles["Normal"]),
        Spacer(1, 6),
        Image(str(avp_plot_path), width=450, height=360),
        Spacer(1, 14),
        Paragraph("3) Residuals vs Predicted (Test Set)", styles["Normal"]),
        Spacer(1, 6),
        Image(str(resid_plot_path), width=450, height=360),
    ]
    doc.build(elements)
    print(f"PDF report saved to: {pdf_path}")


if __name__ == "__main__":
    main()
