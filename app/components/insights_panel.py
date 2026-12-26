"""PySide6 AI-Powered Insights, Recommendations & Natural-Language Q&A panel."""

from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from engines.insights_engine import Insight, InsightBriefing, generate_insights
from engines.qa_engine import answer_question, suggest_questions


def _fill_table(table: QTableWidget, df: pd.DataFrame | None):
    table.clear()
    if df is None or len(df.columns) == 0:
        table.setRowCount(0)
        table.setColumnCount(0)
        return
    table.setRowCount(len(df))
    table.setColumnCount(len(df.columns))
    table.setHorizontalHeaderLabels([str(c) for c in df.columns])
    for r_idx, (_, row) in enumerate(df.iterrows()):
        for c_idx, val in enumerate(row):
            if isinstance(val, bool):
                text = "Yes" if val else "No"
            elif val is None or (not isinstance(val, (list, dict, tuple)) and pd.isna(val)):
                text = ""
            elif isinstance(val, float):
                text = "0" if val == 0 else (f"{val:,.4f}".rstrip("0").rstrip(".") if abs(val) >= 0.001 else f"{val:.6g}")
            else:
                text = str(val)
            item = QTableWidgetItem(text)
            item.setFlags(item.flags() ^ Qt.ItemIsEditable)
            table.setItem(r_idx, c_idx, item)
    table.resizeColumnsToContents()


class InsightsPanel(QWidget):
    """Displays prioritized evidence-grounded insights plus natural-language Q&A."""

    def __init__(self, ml_experiment_provider=None, parent=None):
        super().__init__(parent)
        self._df: pd.DataFrame | None = None
        self._dataset_name = "Dataset"
        self._analysis_result = None
        self._ml_experiment_provider = ml_experiment_provider
        self._briefing: InsightBriefing | None = None
        self._visible_insights: list[Insight] = []
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_insights_tab(), "Insights & recommendations")
        self.tabs.addTab(self._build_qa_tab(), "Ask your data")
        layout.addWidget(self.tabs)

    def _build_insights_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Priority"))
        self.priority_filter = QComboBox()
        self.priority_filter.addItems(["All", "Critical", "High", "Medium", "Low"])
        self.priority_filter.currentTextChanged.connect(self._apply_insight_filters)
        bar.addWidget(self.priority_filter)

        bar.addWidget(QLabel("Category"))
        self.category_filter = QComboBox()
        self.category_filter.addItems(["All", "Performance", "Trend", "Anomaly", "Distribution", "Correlation", "Data Quality", "Predictive ML"])
        self.category_filter.currentTextChanged.connect(self._apply_insight_filters)
        bar.addWidget(self.category_filter)

        bar.addStretch()
        refresh_btn = QPushButton("Refresh insights")
        refresh_btn.clicked.connect(self.refresh_insights)
        bar.addWidget(refresh_btn)
        layout.addLayout(bar)

        self.exec_summary = QPlainTextEdit()
        self.exec_summary.setReadOnly(True)
        self.exec_summary.setMaximumHeight(110)
        layout.addWidget(self.exec_summary)

        splitter = QSplitter(Qt.Vertical)
        self.insights_table = QTableWidget()
        self.insights_table.setAlternatingRowColors(True)
        self.insights_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.insights_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.insights_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.insights_table.horizontalHeader().setStretchLastSection(True)
        self.insights_table.currentCellChanged.connect(self._on_insight_selected)
        splitter.addWidget(self.insights_table)

        self.detail_view = QPlainTextEdit()
        self.detail_view.setReadOnly(True)
        splitter.addWidget(self.detail_view)
        splitter.setSizes([250, 170])
        layout.addWidget(splitter, 1)
        return panel

    def _build_qa_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        suggest_row = QHBoxLayout()
        suggest_row.addWidget(QLabel("Suggested:"))
        self.suggestion_combo = QComboBox()
        suggest_row.addWidget(self.suggestion_combo, 1)
        use_btn = QPushButton("Use question")
        use_btn.setObjectName("primaryButton")
        use_btn.clicked.connect(self._use_suggestion)
        suggest_row.addWidget(use_btn)
        layout.addLayout(suggest_row)

        splitter = QSplitter(Qt.Vertical)
        self.qa_answer_view = QPlainTextEdit()
        self.qa_answer_view.setReadOnly(True)
        splitter.addWidget(self.qa_answer_view)

        self.qa_table = QTableWidget()
        self.qa_table.setAlternatingRowColors(True)
        self.qa_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.qa_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.qa_table.horizontalHeader().setStretchLastSection(True)
        splitter.addWidget(self.qa_table)
        splitter.setSizes([200, 220])
        layout.addWidget(splitter, 1)
        return panel

    def set_dataset(self, df: pd.DataFrame, dataset_name: str, analysis_result=None):
        self._df = df
        self._dataset_name = dataset_name
        self._analysis_result = analysis_result
        self.refresh_insights()

        self.suggestion_combo.clear()
        self.suggestion_combo.addItems(suggest_questions(df, analysis_result))
        self.qa_answer_view.setPlainText(
            f"Ready to answer grounded questions about '{dataset_name}'. "
            "All answers are computed directly from your uploaded dataset."
        )
        _fill_table(self.qa_table, None)

    def refresh_insights(self):
        if self._df is None:
            return
        ml_exp = self._ml_experiment_provider() if callable(self._ml_experiment_provider) else None
        self._briefing = generate_insights(
            self._df,
            dataset_name=self._dataset_name,
            analysis_result=self._analysis_result,
            ml_experiment=ml_exp,
        )
        self.exec_summary.setPlainText(self._briefing.executive_summary)
        self._apply_insight_filters()

    def _apply_insight_filters(self):
        if self._briefing is None:
            return
        p_filter = self.priority_filter.currentText()
        c_filter = self.category_filter.currentText()
        self._visible_insights = [
            ins
            for ins in self._briefing.insights
            if (p_filter == "All" or ins.priority == p_filter)
            and (c_filter == "All" or ins.category == c_filter)
        ]
        df_view = pd.DataFrame(
            [
                {
                    "priority": ins.priority,
                    "score": ins.score,
                    "category": ins.category,
                    "title": ins.title,
                    "summary": ins.summary,
                }
                for ins in self._visible_insights
            ]
        )
        _fill_table(self.insights_table, df_view)
        if self._visible_insights:
            self.insights_table.selectRow(0)
            self._show_insight_detail(self._visible_insights[0])
        else:
            self.detail_view.setPlainText("No insights match the selected filters.")

    def _on_insight_selected(self, row: int, _col: int, _prev_row: int, _prev_col: int):
        if 0 <= row < len(self._visible_insights):
            self._show_insight_detail(self._visible_insights[row])

    def _show_insight_detail(self, ins: Insight):
        self.detail_view.setPlainText(
            f"[{ins.priority.upper()} · Score {ins.score}/100] {ins.title}  ({ins.category})\n\n"
            f"Business explanation:\n{ins.explanation}\n\n"
            f"Grounded evidence:\n{ins.evidence}\n\n"
            f"Recommended action:\n{ins.recommendation}"
        )

    def _use_suggestion(self):
        q = self.suggestion_combo.currentText()
        if q:
            self.ask_current_question(q)

    def ask_current_question(self, question: str = ""):
        if self._df is None:
            return
        question = (question or self.suggestion_combo.currentText()).strip()
        ml_exp = self._ml_experiment_provider() if callable(self._ml_experiment_provider) else None
        resp = answer_question(
            question,
            self._df,
            dataset_name=self._dataset_name,
            analysis_result=self._analysis_result,
            ml_experiment=ml_exp,
        )
        status_tag = "GROUNDED ANSWER" if resp.grounded else "UNSUPPORTED / CLARIFICATION NEEDED"
        self.qa_answer_view.setPlainText(
            f"Q: {resp.question}\n"
            f"[{status_tag}]\n\n"
            f"{resp.answer}\n\n"
            f"Evidence: {resp.evidence_note}"
        )
        _fill_table(self.qa_table, resp.table)
