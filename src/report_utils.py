"""
Shared plotting and PDF reporting helpers.

Each model script produces a coefficient/importance plot and a short PDF
summary. Factoring the boilerplate out here keeps every model script
focused on the modeling logic itself.
"""

import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)


def plot_coefficients(coef_series: pd.Series, title: str, out_path):
    plt.figure(figsize=(10, 8))
    coef_series.plot(kind="barh")
    plt.axvline(0, color="black", linewidth=1)
    plt.title(title)
    plt.xlabel("Coefficient")
    plt.ylabel("Variable")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def coefficient_table(coef_series: pd.Series, chunk_size: int = 25):
    """Build a list of reportlab Table elements, paginated to avoid overflow."""
    header = [["Variable", "Coefficient"]]
    rows = [[var, f"{val:.8f}"] for var, val in coef_series.items()]

    elements = []
    for i in range(0, len(rows), chunk_size):
        chunk = header + rows[i:i + chunk_size]
        table = Table(chunk, hAlign="LEFT", colWidths=[320, 120], repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        elements.append(table)
        if i + chunk_size < len(rows):
            elements.append(PageBreak())
    return elements


def build_pdf_report(pdf_path, title, intro_text, stat_lines, plot_path,
                      coef_series=None, extra_elements=None):
    """
    Build a standard one-model PDF report: title, intro paragraph, key stats,
    a coefficient/importance plot, and (optionally) a full coefficient table.
    """
    doc = SimpleDocTemplate(pdf_path, pagesize=A4)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph(title, styles["Title"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(intro_text, styles["Normal"]))
    elements.append(Spacer(1, 10))

    for line in stat_lines:
        elements.append(Paragraph(line, styles["Normal"]))
    elements.append(Spacer(1, 12))

    if plot_path is not None:
        elements.append(Paragraph("Coefficient / Importance Visualization", styles["Heading2"]))
        elements.append(Spacer(1, 8))
        elements.append(Image(str(plot_path), width=440, height=320))
        elements.append(Spacer(1, 12))

    if extra_elements:
        elements.extend(extra_elements)

    if coef_series is not None:
        elements.append(Paragraph("Coefficient Estimates", styles["Heading2"]))
        elements.append(Spacer(1, 8))
        elements.extend(coefficient_table(coef_series))

    doc.build(elements)
    print(f"PDF report saved to: {pdf_path}")
