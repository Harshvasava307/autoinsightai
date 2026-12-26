"""PySide6 one-click PDF & Excel automated business reporting panel."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from reporting import (
    REPORT_TEMPLATES,
    build_report_content,
    generate_excel_report,
    generate_pdf_report,
)


class ReportPanel(QWidget):
    """One-click PDF and Excel business intelligence report generator UI."""

    def __init__(self, ml_experiment_provider=None, parent=None):
        super().__init__(parent)
        self._df: pd.DataFrame | None = None
        self._dataset_name = "Dataset"
        self._analysis_result = None
        self._ml_experiment_provider = ml_experiment_provider
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        form = QFormLayout()
        self.template_combo = QComboBox()
        for key, tpl in REPORT_TEMPLATES.items():
            self.template_combo.addItem(tpl.label, key)
        self.template_combo.currentIndexChanged.connect(self.refresh_preview)
        form.addRow(QLabel("Report template"), self.template_combo)

        self.template_desc = QLabel("")
        self.template_desc.setStyleSheet("color: #64748B; font-size: 9pt;")
        self.template_desc.setWordWrap(True)
        form.addRow(QLabel(""), self.template_desc)

        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("Auto-generated from dataset & template")
        self.title_input.editingFinished.connect(self.refresh_preview)
        form.addRow(QLabel("Custom title"), self.title_input)

        self.company_input = QLineEdit()
        self.company_input.setPlaceholderText("Optional organization / company name")
        self.company_input.editingFinished.connect(self.refresh_preview)
        form.addRow(QLabel("Organization"), self.company_input)

        self.author_input = QLineEdit("AutoInsight AI")
        self.author_input.editingFinished.connect(self.refresh_preview)
        form.addRow(QLabel("Prepared by"), self.author_input)

        opts_row = QHBoxLayout()
        self.include_raw_cb = QCheckBox("Include Raw Data sheet in Excel")
        self.include_raw_cb.setChecked(True)
        opts_row.addWidget(self.include_raw_cb)
        opts_row.addStretch()
        form.addRow(QLabel("Options"), opts_row)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.pdf_btn = QPushButton("Export PDF Report")
        self.pdf_btn.setObjectName("primaryButton")
        self.pdf_btn.clicked.connect(self._export_pdf)
        btn_row.addWidget(self.pdf_btn)

        self.excel_btn = QPushButton("Export Excel Report")
        self.excel_btn.setObjectName("primaryButton")
        self.excel_btn.clicked.connect(self._export_excel)
        btn_row.addWidget(self.excel_btn)

        self.both_btn = QPushButton("Export Both (PDF + Excel)")
        self.both_btn.clicked.connect(self._export_both)
        btn_row.addWidget(self.both_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        layout.addWidget(QLabel("Executive report preview"))
        self.preview_view = QPlainTextEdit()
        self.preview_view.setReadOnly(True)
        layout.addWidget(self.preview_view, 1)

        self._set_buttons_enabled(False)

    def _set_buttons_enabled(self, enabled: bool):
        self.pdf_btn.setEnabled(enabled)
        self.excel_btn.setEnabled(enabled)
        self.both_btn.setEnabled(enabled)

    def set_dataset(self, df: pd.DataFrame, dataset_name: str, analysis_result=None):
        """Attach the active dataset and Phase 3 analysis results."""
        self._df = df
        self._dataset_name = dataset_name
        self._analysis_result = analysis_result
        self._set_buttons_enabled(True)
        self.refresh_preview()

    def _current_report(self):
        key = self.template_combo.currentData() or "full_bi"
        tpl = REPORT_TEMPLATES[key]
        self.template_desc.setText(tpl.description)
        ml_exp = self._ml_experiment_provider() if callable(self._ml_experiment_provider) else None
        return build_report_content(
            self._df,
            dataset_name=self._dataset_name,
            analysis_result=self._analysis_result,
            ml_experiment=ml_exp,
            template_key=key,
            custom_title=self.title_input.text().strip() or None,
            company=self.company_input.text().strip(),
            author=self.author_input.text().strip() or "AutoInsight AI",
            include_ml=ml_exp is not None,
        )

    def refresh_preview(self):
        key = self.template_combo.currentData() or "full_bi"
        self.template_desc.setText(REPORT_TEMPLATES[key].description)
        if self._df is None:
            self.preview_view.setPlainText("Import a dataset to preview and export automated PDF/Excel reports.")
            return
        report = self._current_report()
        self.preview_view.setPlainText(report.preview_text())

    def _safe_stem(self) -> str:
        return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in self._dataset_name).strip("_") or "report"

    def _export_pdf(self):
        if self._df is None:
            return
        default = Path("exports") / f"{self._safe_stem()}_report.pdf"
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF report", str(default), "PDF document (*.pdf)")
        if not path:
            return
        try:
            saved = generate_pdf_report(self._current_report(), path)
            QMessageBox.information(self, "PDF exported", f"Saved PDF report to:\n{saved}")
        except Exception as exc:
            QMessageBox.critical(self, "PDF export failed", str(exc))

    def _export_excel(self):
        if self._df is None:
            return
        default = Path("exports") / f"{self._safe_stem()}_report.xlsx"
        path, _ = QFileDialog.getSaveFileName(self, "Save Excel report", str(default), "Excel workbook (*.xlsx)")
        if not path:
            return
        try:
            saved = generate_excel_report(
                self._current_report(),
                path,
                raw_df=self._df,
                include_raw_data=self.include_raw_cb.isChecked(),
            )
            QMessageBox.information(self, "Excel exported", f"Saved Excel report to:\n{saved}")
        except Exception as exc:
            QMessageBox.critical(self, "Excel export failed", str(exc))

    def _export_both(self):
        if self._df is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Select output folder", str(Path("exports")))
        if not folder:
            return
        try:
            report = self._current_report()
            stem = self._safe_stem()
            pdf_path = generate_pdf_report(report, Path(folder) / f"{stem}_report.pdf")
            xlsx_path = generate_excel_report(
                report,
                Path(folder) / f"{stem}_report.xlsx",
                raw_df=self._df,
                include_raw_data=self.include_raw_cb.isChecked(),
            )
            QMessageBox.information(
                self,
                "Reports exported",
                f"Saved both business reports:\n• {pdf_path}\n• {xlsx_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
