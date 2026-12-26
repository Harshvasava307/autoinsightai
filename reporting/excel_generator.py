"""Automated Excel business intelligence workbook generator powered by OpenPyXL."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from reporting.report_builder import ReportContent

_THIN = Side(border_style="thin", color="DCE2EC")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)


def _clean_hex(value: str) -> str:
    return value.lstrip("#").upper() if value else "2457D6"


def _write_dataframe(
    ws,
    df: pd.DataFrame,
    start_row: int,
    title: str | None,
    accent_hex: str,
    include_index: bool = False,
) -> tuple[int, int, int]:
    """Write a styled DataFrame table and return (header_row, data_start_row, next_row)."""
    work = df.reset_index().rename(columns={"index": "variable"}) if include_index else df
    row_cursor = start_row
    if title:
        title_cell = ws.cell(row=row_cursor, column=1, value=title)
        title_cell.font = Font(name="Segoe UI", size=11, bold=True, color=accent_hex)
        row_cursor += 1

    header_row = row_cursor
    header_fill = PatternFill("solid", fgColor=accent_hex)
    header_font = Font(name="Segoe UI", size=9.5, bold=True, color="FFFFFF")
    alt_fill = PatternFill("solid", fgColor="F4F6FA")

    for col_idx, col_name in enumerate(work.columns, start=1):
        cell = ws.cell(row=header_row, column=col_idx, value=str(col_name))
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = _BORDER

    data_start = header_row + 1
    for r_offset, row_vals in enumerate(work.itertuples(index=False, name=None)):
        excel_row = data_start + r_offset
        fill = alt_fill if r_offset % 2 == 1 else None
        for c_idx, val in enumerate(row_vals, start=1):
            if isinstance(val, bool):
                out_val = "Yes" if val else "No"
            elif val is None or (not isinstance(val, (list, dict, tuple)) and pd.isna(val)):
                out_val = None
            elif hasattr(val, "item"):
                out_val = val.item()
            else:
                out_val = val
            cell = ws.cell(row=excel_row, column=c_idx, value=out_val)
            cell.font = Font(name="Segoe UI", size=9.5, color="172033")
            cell.border = _BORDER
            if fill is not None:
                cell.fill = fill
            if isinstance(out_val, float):
                cell.number_format = "#,##0.00"

    next_row = data_start + len(work) + 2
    return header_row, data_start, next_row


def _autofit_columns(ws, max_width: int = 42, min_width: int = 10):
    for col_cells in ws.columns:
        max_len = min_width
        col_letter = get_column_letter(col_cells[0].column)
        for cell in col_cells:
            if cell.value is not None:
                max_len = max(max_len, min(len(str(cell.value)) + 3, max_width))
        ws.column_dimensions[col_letter].width = max_len


def generate_excel_report(
    report: ReportContent,
    output_path: str | Path,
    raw_df: pd.DataFrame | None = None,
    include_raw_data: bool = True,
    max_raw_rows: int = 5000,
) -> Path:
    """Generate a formatted multi-sheet Excel BI workbook with native charts."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    accent = _clean_hex(report.template.accent_hex)

    wb = Workbook()
    ws_exec = wb.active
    ws_exec.title = "Executive Summary"
    ws_exec.views.sheetView[0].showGridLines = False

    # Banner.
    ws_exec.merge_cells("A1:F1")
    banner = ws_exec["A1"]
    banner.value = report.title
    banner.fill = PatternFill("solid", fgColor=accent)
    banner.font = Font(name="Segoe UI", size=16, bold=True, color="FFFFFF")
    banner.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_exec.row_dimensions[1].height = 34

    meta_text = f"{report.company + '  ·  ' if report.company else ''}{report.subtitle}  ·  Generated {report.generated_at} by {report.author}"
    ws_exec.merge_cells("A2:F2")
    meta = ws_exec["A2"]
    meta.value = meta_text
    meta.fill = PatternFill("solid", fgColor="E9EFFB")
    meta.font = Font(name="Segoe UI", size=9.5, color="284A83")
    meta.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_exec.row_dimensions[2].height = 20

    # KPI cards row.
    row_idx = 4
    for idx, kpi in enumerate(report.kpis[:6]):
        col = idx + 1
        lbl = ws_exec.cell(row=row_idx, column=col, value=kpi["label"].upper())
        val = ws_exec.cell(row=row_idx + 1, column=col, value=kpi["value"])
        sub = ws_exec.cell(row=row_idx + 2, column=col, value=kpi["sub"])
        for c in (lbl, val, sub):
            c.fill = PatternFill("solid", fgColor="F8FAFC")
            c.alignment = Alignment(horizontal="center", vertical="center")
            c.border = _BORDER
        lbl.font = Font(name="Segoe UI", size=8, bold=True, color="64748B")
        val.font = Font(name="Segoe UI", size=14, bold=True, color=accent)
        sub.font = Font(name="Segoe UI", size=8, color="94A3B8")
    ws_exec.row_dimensions[row_idx + 1].height = 26

    # Executive summary narrative.
    row_idx = 8
    ws_exec.cell(row=row_idx, column=1, value="Executive Summary").font = Font(
        name="Segoe UI", size=12, bold=True, color=accent
    )
    ws_exec.merge_cells(start_row=row_idx + 1, start_column=1, end_row=row_idx + 1, end_column=6)
    summary_cell = ws_exec.cell(row=row_idx + 1, column=1, value=report.executive_summary)
    summary_cell.alignment = Alignment(wrap_text=True, vertical="top")
    summary_cell.font = Font(name="Segoe UI", size=10, color="1E293B")
    ws_exec.row_dimensions[row_idx + 1].height = 54

    row_idx += 3
    if report.highlights:
        ws_exec.cell(row=row_idx, column=1, value="Key Automated Highlights").font = Font(
            name="Segoe UI", size=11, bold=True, color=accent
        )
        row_idx += 1
        for h in report.highlights[:12]:
            ws_exec.merge_cells(start_row=row_idx, start_column=1, end_row=row_idx, end_column=6)
            c = ws_exec.cell(row=row_idx, column=1, value=f"• {h}")
            c.font = Font(name="Segoe UI", size=9.5, color="172033")
            row_idx += 1

    if report.warnings:
        row_idx += 1
        ws_exec.cell(row=row_idx, column=1, value="Limitations & Validation Caveats").font = Font(
            name="Segoe UI", size=11, bold=True, color="9A3412"
        )
        row_idx += 1
        for w in report.warnings[:8]:
            ws_exec.merge_cells(start_row=row_idx, start_column=1, end_row=row_idx, end_column=6)
            c = ws_exec.cell(row=row_idx, column=1, value=f"! {w}")
            c.fill = PatternFill("solid", fgColor="FFF7ED")
            c.font = Font(name="Segoe UI", size=9, color="9A3412")
            row_idx += 1

    for col in range(1, 7):
        ws_exec.column_dimensions[get_column_letter(col)].width = 22

    # Business Performance sheet (+ BarChart).
    if not report.overall_summary.empty or report.grouped_tables:
        ws = wb.create_sheet("Business Performance")
        cursor = 1
        if not report.overall_summary.empty:
            _, _, cursor = _write_dataframe(ws, report.overall_summary, cursor, "Overall Numeric Summary", accent)
        first_chart_done = False
        for title, tbl in report.grouped_tables.items():
            h_row, d_start, next_cursor = _write_dataframe(ws, tbl, cursor, title, accent)
            if not first_chart_done and not tbl.empty and len(tbl) >= 2:
                val_col_name = "mean" if title.lower().startswith("average") else "sum"
                if val_col_name in tbl.columns:
                    val_col_idx = list(tbl.columns).index(val_col_name) + 1
                    chart = BarChart()
                    chart.title = title
                    chart.y_axis.title = val_col_name.title()
                    chart.style = 10
                    data_ref = Reference(ws, min_col=val_col_idx, min_row=h_row, max_row=d_start + len(tbl) - 1)
                    cats_ref = Reference(ws, min_col=1, min_row=d_start, max_row=d_start + len(tbl) - 1)
                    chart.add_data(data_ref, titles_from_data=True)
                    chart.set_categories(cats_ref)
                    chart.legend = None
                    chart.width = 16
                    chart.height = 8.5
                    ws.add_chart(chart, f"J{h_row}")
                    first_chart_done = True
            cursor = next_cursor
        _autofit_columns(ws)

    # Monthly Trends sheet (+ LineChart).
    if report.trend_tables:
        ws = wb.create_sheet("Monthly Trends")
        cursor = 1
        for title, tbl in report.trend_tables.items():
            h_row, d_start, next_cursor = _write_dataframe(ws, tbl, cursor, title, accent)
            val_col_name = "mean" if "average" in title.lower() else "sum"
            if val_col_name in tbl.columns and len(tbl) >= 2:
                val_col_idx = list(tbl.columns).index(val_col_name) + 1
                chart = LineChart()
                chart.title = title
                chart.style = 12
                data_ref = Reference(ws, min_col=val_col_idx, min_row=h_row, max_row=d_start + len(tbl) - 1)
                cats_ref = Reference(ws, min_col=1, min_row=d_start, max_row=d_start + len(tbl) - 1)
                chart.add_data(data_ref, titles_from_data=True)
                chart.set_categories(cats_ref)
                chart.legend = None
                chart.width = 16
                chart.height = 8.5
                ws.add_chart(chart, f"J{h_row}")
            cursor = next_cursor
        _autofit_columns(ws)

    # Statistics & Schema sheet.
    if not report.statistics.empty or not report.percentiles.empty or not report.schema_table.empty:
        ws = wb.create_sheet("Statistics & Schema")
        cursor = 1
        if not report.statistics.empty:
            _, _, cursor = _write_dataframe(ws, report.statistics, cursor, "Descriptive Statistics", accent)
        if not report.percentiles.empty:
            _, _, cursor = _write_dataframe(ws, report.percentiles, cursor, "Percentiles (P1-P99)", accent)
        if not report.schema_table.empty:
            _write_dataframe(ws, report.schema_table, cursor, "Detected Schema & Roles", accent)
        _autofit_columns(ws)

    # Outliers sheet.
    if not report.outlier_summary.empty:
        ws = wb.create_sheet("Outliers")
        _, _, cursor = _write_dataframe(ws, report.outlier_summary, 1, "Outlier Summary (IQR & Z-score)", accent)
        if not report.outlier_observations.empty:
            _write_dataframe(ws, report.outlier_observations, cursor, "Unusual Observations", accent)
        _autofit_columns(ws)

    # Correlations sheet (+ color scale on Pearson matrix).
    if not report.correlation_pairs.empty or not report.pearson_matrix.empty:
        ws = wb.create_sheet("Correlations")
        cursor = 1
        if not report.correlation_pairs.empty:
            _, _, cursor = _write_dataframe(ws, report.correlation_pairs, cursor, "Pairwise Correlations", accent)
        if not report.pearson_matrix.empty:
            h_row, d_start, _ = _write_dataframe(
                ws, report.pearson_matrix, cursor, "Pearson Correlation Matrix", accent, include_index=True
            )
            n_cols = len(report.pearson_matrix.columns)
            n_rows = len(report.pearson_matrix)
            if n_cols >= 2 and n_rows >= 2:
                rng = f"B{d_start}:{get_column_letter(1 + n_cols)}{d_start + n_rows - 1}"
                ws.conditional_formatting.add(
                    rng,
                    ColorScaleRule(
                        start_type="num", start_value=-1, start_color="EF4444",
                        mid_type="num", mid_value=0, mid_color="FFFFFF",
                        end_type="num", end_value=1, end_color="2563EB",
                    ),
                )
        _autofit_columns(ws)

    # Cross Analysis sheet.
    if report.cross_tables:
        ws = wb.create_sheet("Cross Analysis")
        cursor = 1
        for title, tbl in report.cross_tables.items():
            _, _, cursor = _write_dataframe(ws, tbl, cursor, title, accent)
        _autofit_columns(ws)

    # Machine Learning sheet (+ Feature Importance chart).
    if report.ml_summary:
        ml = report.ml_summary
        ws = wb.create_sheet("ML Results")
        meta_df = pd.DataFrame(
            [
                {"Item": "Task Type", "Value": ml["task_type"].title()},
                {"Item": "Target Variable", "Value": ml.get("target") or "(Unsupervised)"},
                {"Item": "Best Model", "Value": ml["best_model_name"]},
                {"Item": "Train / Test Rows", "Value": f"{ml['n_train']} / {ml['n_test']}"},
                {"Item": "Cross-Validation Folds", "Value": ml["cv_folds"] or "Not run"},
            ]
            + [{"Item": f"Metric: {k}", "Value": v} for k, v in ml["metrics"].items()]
        )
        _, _, cursor = _write_dataframe(ws, meta_df, 1, "ML Experiment Overview", accent)

        lb = ml.get("leaderboard")
        if lb is not None and not lb.empty:
            _, _, cursor = _write_dataframe(ws, lb, cursor, "Model Comparison Leaderboard", accent)

        fi = ml.get("feature_importance")
        if fi is not None and not fi.empty:
            h_row, d_start, cursor = _write_dataframe(ws, fi, cursor, "Feature Importance", accent)
            if len(fi) >= 2:
                chart = BarChart()
                chart.title = "Feature Importance (%)"
                chart.style = 10
                data_ref = Reference(ws, min_col=3, min_row=h_row, max_row=d_start + min(len(fi), 12) - 1)
                cats_ref = Reference(ws, min_col=1, min_row=d_start, max_row=d_start + min(len(fi), 12) - 1)
                chart.add_data(data_ref, titles_from_data=True)
                chart.set_categories(cats_ref)
                chart.legend = None
                chart.width = 15
                chart.height = 8
                ws.add_chart(chart, f"F{h_row}")

        cm = ml.get("confusion_matrix")
        if cm is not None and not cm.empty:
            _write_dataframe(ws, cm, cursor, "Confusion Matrix", accent, include_index=True)
        _autofit_columns(ws)

    # Optional Raw Data sheet.
    if include_raw_data and raw_df is not None and not raw_df.empty:
        ws_raw = wb.create_sheet("Raw Data")
        trimmed = raw_df.head(max_raw_rows)
        _write_dataframe(ws_raw, trimmed, 1, None, accent)
        ws_raw.freeze_panes = "A2"
        _autofit_columns(ws_raw, max_width=32)

    wb.save(str(path))
    return path
