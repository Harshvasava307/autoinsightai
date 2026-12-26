"""Automated executive PDF report generator powered by ReportLab."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from reporting.report_builder import ReportContent


def _hex(value: str, fallback: str = "#2457D6"):
    try:
        return colors.HexColor(value)
    except Exception:
        return colors.HexColor(fallback)


def _fmt_cell(value) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if value is None or (not isinstance(value, (list, dict, tuple)) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        if value == 0:
            return "0"
        if abs(value) >= 0.001:
            return f"{value:,.2f}" if abs(value) >= 100 else f"{value:,.3f}".rstrip("0").rstrip(".")
        return f"{value:.4g}"
    text = str(value)
    return text if len(text) <= 36 else f"{text[:33]}..."


def _make_pdf_table(
    df: pd.DataFrame,
    accent,
    page_width: float,
    max_rows: int = 18,
    max_cols: int = 8,
    include_index: bool = False,
) -> Table:
    work = df.reset_index().rename(columns={"index": "item"}) if include_index else df.copy()
    if len(work.columns) > max_cols:
        work = work.iloc[:, :max_cols]
    if len(work) > max_rows:
        work = work.head(max_rows)

    headers = [str(c)[:22] for c in work.columns]
    data = [headers] + [[_fmt_cell(v) for v in row] for row in work.itertuples(index=False, name=None)]

    col_count = max(len(headers), 1)
    col_width = page_width / col_count
    table = Table(data, colWidths=[col_width] * col_count, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), accent),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                ("FONTSIZE", (0, 1), (-1, -1), 7.2),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F6FA")]),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#DCE2EC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _make_bar_drawing(title: str, labels: list[str], values: list[float], accent, width: float) -> Drawing | None:
    if not labels or not values:
        return None
    d = Drawing(width, 180)
    d.add(String(0, 166, title[:65], fontName="Helvetica-Bold", fontSize=9.5, fillColor=colors.HexColor("#172033")))
    chart = VerticalBarChart()
    chart.x = 46
    chart.y = 32
    chart.width = width - 64
    chart.height = 122
    chart.data = [values]
    chart.bars[0].fillColor = accent
    chart.bars[0].strokeWidth = 0
    chart.categoryAxis.categoryNames = [str(lbl)[:12] for lbl in labels]
    chart.categoryAxis.labels.fontSize = 6.8
    chart.categoryAxis.labels.angle = 20
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.valueAxis.labels.fontSize = 7
    chart.valueAxis.valueMin = 0 if min(values) >= 0 else min(values) * 1.1
    d.add(chart)
    return d


def _make_hbar_drawing(title: str, labels: list[str], values: list[float], accent, width: float) -> Drawing | None:
    if not labels or not values:
        return None
    d = Drawing(width, 175)
    d.add(String(0, 161, title[:65], fontName="Helvetica-Bold", fontSize=9.5, fillColor=colors.HexColor("#172033")))
    chart = HorizontalBarChart()
    chart.x = 95
    chart.y = 22
    chart.width = width - 115
    chart.height = 126
    chart.data = [list(reversed(values))]
    chart.bars[0].fillColor = accent
    chart.bars[0].strokeWidth = 0
    chart.categoryAxis.categoryNames = [str(lbl)[:18] for lbl in reversed(labels)]
    chart.categoryAxis.labels.fontSize = 7.2
    chart.valueAxis.labels.fontSize = 7
    chart.valueAxis.valueMin = 0
    d.add(chart)
    return d


def _make_line_drawing(title: str, periods: list[str], values: list[float], accent, width: float) -> Drawing | None:
    if len(periods) < 2 or len(values) < 2:
        return None
    d = Drawing(width, 175)
    d.add(String(0, 161, title[:65], fontName="Helvetica-Bold", fontSize=9.5, fillColor=colors.HexColor("#172033")))
    chart = LinePlot()
    chart.x = 48
    chart.y = 28
    chart.width = width - 68
    chart.height = 120
    pts = [(float(i), float(v)) for i, v in enumerate(values)]
    chart.data = [pts]
    chart.lines[0].strokeColor = accent
    chart.lines[0].strokeWidth = 2
    chart.xValueAxis.valueMin = 0
    chart.xValueAxis.valueMax = len(periods) - 1
    chart.xValueAxis.valueStep = max(1, len(periods) // 6)
    chart.xValueAxis.labelTextFormat = lambda x: periods[int(round(x))] if 0 <= int(round(x)) < len(periods) else ""
    chart.xValueAxis.labels.fontSize = 7
    chart.yValueAxis.labels.fontSize = 7
    d.add(chart)
    return d


def _make_pie_drawing(title: str, labels: list[str], values: list[float], width: float) -> Drawing | None:
    clean = [(str(l)[:14], float(v)) for l, v in zip(labels, values) if v > 0]
    if len(clean) < 2:
        return None
    palette = [
        colors.HexColor("#2457D6"),
        colors.HexColor("#0EA5E9"),
        colors.HexColor("#10B981"),
        colors.HexColor("#F59E0B"),
        colors.HexColor("#8B5CF6"),
        colors.HexColor("#EF4444"),
    ]
    d = Drawing(width, 165)
    d.add(String(0, 150, title[:65], fontName="Helvetica-Bold", fontSize=9.5, fillColor=colors.HexColor("#172033")))
    pie = Pie()
    pie.x = 40
    pie.y = 22
    pie.width = 110
    pie.height = 110
    pie.data = [v for _, v in clean[:6]]
    pie.labels = [f"{l}" for l, _ in clean[:6]]
    pie.sideLabels = True
    pie.slices.fontSize = 7.2
    for idx in range(len(pie.data)):
        pie.slices[idx].fillColor = palette[idx % len(palette)]
        pie.slices[idx].strokeColor = colors.white
        pie.slices[idx].strokeWidth = 0.8
    d.add(pie)
    return d


def _draw_footer(canvas, doc, report: ReportContent):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.55 * inch, 0.35 * inch, f"AutoInsight AI  ·  {report.dataset_name}  ·  {report.generated_at}")
    canvas.drawRightString(A4[0] - 0.55 * inch, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(report: ReportContent, output_path: str | Path) -> Path:
    """Render a ReportContent payload into a formatted executive PDF with vector charts."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    accent = _hex(report.template.accent_hex)
    margin = 0.55 * inch
    usable_width = A4[0] - 2 * margin

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], textColor=colors.white,
        fontName="Helvetica-Bold", fontSize=18, leading=22, alignment=0, spaceAfter=2,
    )
    sub_style = ParagraphStyle(
        "ReportSub", parent=styles["Normal"], textColor=colors.HexColor("#E2E8F0"),
        fontSize=9, leading=12,
    )
    h2_style = ParagraphStyle(
        "SectionH2", parent=styles["Heading2"], textColor=accent,
        fontName="Helvetica-Bold", fontSize=12, spaceBefore=12, spaceAfter=5,
    )
    h3_style = ParagraphStyle(
        "SectionH3", parent=styles["Heading3"], textColor=colors.HexColor("#172033"),
        fontName="Helvetica-Bold", fontSize=9.5, spaceBefore=8, spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"], fontSize=8.8, leading=12.5, textColor=colors.HexColor("#1E293B"),
    )
    caveat_style = ParagraphStyle(
        "Caveat", parent=styles["Normal"], fontSize=8, leading=11, textColor=colors.HexColor("#9A3412"),
    )

    story = []

    # Branded header banner.
    org_line = f"{report.company}  ·  " if report.company else ""
    banner_data = [
        [Paragraph(report.title, title_style)],
        [Paragraph(f"{org_line}{report.subtitle}<br/>Prepared by {report.author}  ·  Generated {report.generated_at}", sub_style)],
    ]
    banner = Table(banner_data, colWidths=[usable_width])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), accent),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 14),
                ("TOPPADDING", (0, 0), (0, 0), 12),
                ("BOTTOMPADDING", (0, 1), (0, 1), 12),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # KPI card grid (up to 3 per row).
    if report.kpis:
        kpi_cells = []
        row = []
        for idx, kpi in enumerate(report.kpis):
            cell_content = (
                f"<font size='7' color='#64748B'>{kpi['label'].upper()}</font><br/>"
                f"<font size='13' color='{report.template.accent_hex}'><b>{kpi['value']}</b></font><br/>"
                f"<font size='6.8' color='#94A3B8'>{kpi['sub']}</font>"
            )
            row.append(Paragraph(cell_content, body_style))
            if len(row) == 3 or idx == len(report.kpis) - 1:
                while len(row) < 3:
                    row.append(Paragraph("", body_style))
                kpi_cells.append(row)
                row = []
        kpi_table = Table(kpi_cells, colWidths=[usable_width / 3] * 3)
        kpi_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE2EC")),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DCE2EC")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(kpi_table)
        story.append(Spacer(1, 8))

    # Executive summary & key highlights.
    story.append(Paragraph("Executive Summary", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#DCE2EC")))
    story.append(Spacer(1, 4))
    story.append(Paragraph(report.executive_summary, body_style))

    if report.highlights:
        story.append(Paragraph("Key Automated Highlights", h3_style))
        for item in report.highlights[:10]:
            story.append(Paragraph(f"• {item}", body_style))

    # Business performance tables + native vector charts.
    if not report.overall_summary.empty:
        story.append(Paragraph("Business Performance Overview", h2_style))
        story.append(_make_pdf_table(report.overall_summary, accent, usable_width))

    if report.grouped_tables:
        first_title, first_df = next(iter(report.grouped_tables.items()))
        if not first_df.empty and len(first_df.columns) >= 2:
            val_col = "mean" if first_title.lower().startswith("average") else "sum"
            if val_col in first_df.columns:
                labels = first_df.iloc[:8, 0].astype(str).tolist()
                vals = [float(v) for v in first_df[val_col].head(8).tolist()]
                story.append(Spacer(1, 6))
                drawing = _make_bar_drawing(first_title, labels, vals, accent, usable_width)
                if drawing:
                    story.append(drawing)
                if len(labels) >= 2 and all(v >= 0 for v in vals):
                    pie = _make_pie_drawing(f"Share Breakdown: {first_title}", labels, vals, usable_width)
                    if pie:
                        story.append(Spacer(1, 4))
                        story.append(pie)

        for title, tbl in list(report.grouped_tables.items())[:5]:
            story.append(Paragraph(title, h3_style))
            story.append(_make_pdf_table(tbl, accent, usable_width, max_rows=12))

    # Monthly trends chart + table.
    if report.trend_tables:
        story.append(Paragraph("Time Trends", h2_style))
        for title, tbl in list(report.trend_tables.items())[:2]:
            val_col = "mean" if "average" in title.lower() else "sum"
            if "period" in tbl.columns and val_col in tbl.columns and len(tbl) >= 2:
                drawing = _make_line_drawing(
                    title,
                    tbl["period"].astype(str).tolist(),
                    [float(v) for v in tbl[val_col].tolist()],
                    accent,
                    usable_width,
                )
                if drawing:
                    story.append(drawing)
            story.append(Paragraph(title, h3_style))
            story.append(_make_pdf_table(tbl, accent, usable_width, max_rows=18))

    # Statistical findings.
    if not report.statistics.empty:
        story.append(Paragraph("Descriptive Statistics", h2_style))
        cols = [c for c in ["column", "count", "mean", "median", "std_dev", "min", "max", "skewness"] if c in report.statistics.columns]
        story.append(_make_pdf_table(report.statistics[cols], accent, usable_width))

    if not report.percentiles.empty:
        story.append(Paragraph("Numeric Percentiles", h3_style))
        story.append(_make_pdf_table(report.percentiles, accent, usable_width))

    if not report.outlier_summary.empty:
        story.append(Paragraph("Outlier Detection Summary (IQR & Z-score)", h2_style))
        story.append(_make_pdf_table(report.outlier_summary, accent, usable_width))

    if not report.correlation_pairs.empty:
        story.append(Paragraph("Correlation Analysis (Pearson & Spearman)", h2_style))
        corr_cols = [c for c in ["variable_1", "variable_2", "pearson_r", "pearson_p", "spearman_rho", "strength", "direction"] if c in report.correlation_pairs.columns]
        story.append(_make_pdf_table(report.correlation_pairs[corr_cols], accent, usable_width, max_rows=12))

    if report.cross_tables:
        story.append(Paragraph("Cross-Analysis & Pivot Summaries", h2_style))
        for title, tbl in list(report.cross_tables.items())[:3]:
            story.append(Paragraph(title, h3_style))
            story.append(_make_pdf_table(tbl, accent, usable_width, max_rows=12, max_cols=7))

    # Machine learning results.
    if report.ml_summary:
        ml = report.ml_summary
        story.append(Paragraph("Machine Learning & Predictive Analytics", h2_style))
        metrics_line = ", ".join(f"{k.replace('_', ' ').title()}: {v}" for k, v in ml["metrics"].items())
        story.append(
            Paragraph(
                f"<b>Task:</b> {ml['task_type'].title()}  ·  <b>Target:</b> {ml.get('target') or 'Unsupervised'}  ·  "
                f"<b>Best model:</b> {ml['best_model_name']}<br/>"
                f"<b>Validation split:</b> {ml['n_train']} train / {ml['n_test']} test"
                f"{'  ·  ' + str(ml['cv_folds']) + '-fold CV' if ml['cv_folds'] else ''}<br/>"
                f"<b>Hold-out metrics:</b> {metrics_line}",
                body_style,
            )
        )
        lb = ml.get("leaderboard")
        if lb is not None and not lb.empty:
            story.append(Paragraph("Model Comparison Leaderboard", h3_style))
            story.append(_make_pdf_table(lb, accent, usable_width))

        fi = ml.get("feature_importance")
        if fi is not None and not fi.empty:
            top_fi = fi.head(8)
            drawing = _make_hbar_drawing(
                "Top Influential Variables (%)",
                top_fi["feature"].astype(str).tolist(),
                [float(v) for v in top_fi["importance_pct"].tolist()],
                accent,
                usable_width,
            )
            if drawing:
                story.append(Spacer(1, 6))
                story.append(drawing)

    # Caveats callout box.
    if report.warnings:
        story.append(Spacer(1, 10))
        caveat_html = "<b>Important Limitations & Validation Notes</b><br/>" + "<br/>".join(
            f"• {w}" for w in report.warnings[:6]
        )
        box = Table([[Paragraph(caveat_html, caveat_style)]], colWidths=[usable_width])
        box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7ED")),
                    ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#FDBA74")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(box)

    if not report.schema_table.empty:
        story.append(Paragraph("Detected Schema Summary", h2_style))
        s_cols = [c for c in ["column", "physical_type", "inferred_type", "semantic_role", "missing", "unique", "key_hint"] if c in report.schema_table.columns]
        story.append(_make_pdf_table(report.schema_table[s_cols], accent, usable_width, max_rows=30))

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=0.6 * inch,
        title=report.title,
        author=report.author,
    )
    doc.build(
        story,
        onFirstPage=lambda c, d: _draw_footer(c, d, report),
        onLaterPages=lambda c, d: _draw_footer(c, d, report),
    )
    return path
