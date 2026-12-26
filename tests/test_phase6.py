from pathlib import Path
import tempfile
from openpyxl import load_workbook
import pandas as pd

from engines import run_ml_experiment
from reporting import (
    REPORT_TEMPLATES,
    build_report_content,
    generate_excel_report,
    generate_pdf_report,
)
from tests.test_phase3 import _sample_sales_df
from tests.test_phase5 import _synthetic_car_sales


def test_report_templates_build_expected_sections():
    df = _sample_sales_df()
    exec_report = build_report_content(df, dataset_name="BMW Sales", template_key="executive")
    assert exec_report.executive_summary
    assert len(exec_report.kpis) >= 3
    assert exec_report.statistics.empty
    assert exec_report.grouped_tables

    tech_report = build_report_content(df, dataset_name="BMW Sales", template_key="technical_analytics")
    assert not tech_report.statistics.empty
    assert not tech_report.grouped_tables
    assert set(REPORT_TEMPLATES.keys()) == {"full_bi", "executive", "sales_performance", "technical_analytics"}


def test_pdf_and_excel_generation_with_ml_results():
    df = _synthetic_car_sales(60)
    ml_exp = run_ml_experiment(df, task_type="regression", target_col="Price", dataset_name="Car Sales")
    report = build_report_content(
        df,
        dataset_name="Car Sales",
        ml_experiment=ml_exp,
        template_key="full_bi",
        company="AutoInsight Corp",
        author="QA Suite",
    )
    assert report.ml_summary is not None
    assert "AutoInsight Corp" == report.company
    assert any("causation" in w.lower() for w in report.warnings)

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = generate_pdf_report(report, Path(tmpdir) / "car_sales_report.pdf")
        assert pdf_path.exists()
        raw_bytes = pdf_path.read_bytes()
        assert raw_bytes.startswith(b"%PDF-")
        assert len(raw_bytes) > 5000

        xlsx_path = generate_excel_report(report, Path(tmpdir) / "car_sales_report.xlsx", raw_df=df)
        assert xlsx_path.exists()
        wb = load_workbook(xlsx_path)
        for expected_sheet in ("Executive Summary", "Business Performance", "Statistics & Schema", "Outliers", "Correlations", "ML Results", "Raw Data"):
            assert expected_sheet in wb.sheetnames, f"Missing sheet: {expected_sheet}"
        # Ensure native charts were embedded in Excel workbook.
        assert len(wb["Business Performance"]._charts) >= 1
        assert len(wb["ML Results"]._charts) >= 1


def test_pdf_and_excel_with_sales_trends_and_empty_df():
    sales_df = _sample_sales_df()
    sales_report = build_report_content(sales_df, dataset_name="BMW Sales", template_key="sales_performance")
    assert sales_report.trend_tables

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = generate_pdf_report(sales_report, Path(tmpdir) / "sales.pdf")
        xlsx_path = generate_excel_report(sales_report, Path(tmpdir) / "sales.xlsx", raw_df=sales_df)
        assert pdf_path.exists() and pdf_path.stat().st_size > 5000
        wb = load_workbook(xlsx_path)
        assert "Monthly Trends" in wb.sheetnames
        assert len(wb["Monthly Trends"]._charts) >= 1

        empty_report = build_report_content(pd.DataFrame(), dataset_name="Empty", template_key="full_bi")
        e_pdf = generate_pdf_report(empty_report, Path(tmpdir) / "empty.pdf")
        e_xlsx = generate_excel_report(empty_report, Path(tmpdir) / "empty.xlsx")
        assert e_pdf.exists() and e_xlsx.exists()
