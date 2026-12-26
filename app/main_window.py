import pandas as pd
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QFileDialog, QComboBox, QTableWidget, QTableWidgetItem, QTabWidget,
    QPlainTextEdit, QMessageBox, QHeaderView, QSplitter, QProgressBar
)
from core.config import APP_VERSION, load_config, save_config
from core.data_loader import load_files
from core.data_profiler import profile_dataframe
from core.logging_config import get_logger
from core.relationship_detector import detect_relationships
from core.schema_detector import detect_schema, classify_dataset
from engines.analysis_engine import run_full_analysis
from app.components.dashboard_panel import DashboardPanel
from app.components.insights_panel import InsightsPanel
from app.components.report_panel import ReportPanel
from app.styles import APP_STYLE
from app.workers import WorkflowWorker

log = get_logger("ui")

class MainWindow(QMainWindow):
    def __init__(self, config=None):
        super().__init__()
        self.setWindowTitle(f"AutoInsight AI v{APP_VERSION} — Data Workspace")
        self.resize(1380, 880)
        self.config = config if config is not None else load_config()
        self.datasets = {}
        self.dataset_sources = {}
        self.analysis_results = {}
        self._agg_tables = {}
        self._dist_tables = {}
        self._corr_tables = {}
        self._cross_tables = {}
        self._worker_thread = None
        self._worker = None
        self._build_ui()
        self._apply_config_defaults()
        self.setStyleSheet(APP_STYLE)

    def _build_ui(self):
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(22, 18, 22, 20)
        layout.setSpacing(14)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("AutoInsight AI")
        title.setObjectName("title")
        subtitle = QLabel("Automated data understanding and analytics")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()
        self.run_all_button = QPushButton("▶  Run Full Workflow")
        self.run_all_button.clicked.connect(self.run_background_workflow)
        self.run_all_button.setEnabled(False)
        header.addWidget(self.run_all_button)

        self.upload_button = QPushButton("＋  Import CSV / Excel")
        self.upload_button.setObjectName("primaryButton")
        self.upload_button.clicked.connect(self.import_files)
        header.addWidget(self.upload_button)
        layout.addLayout(header)

        self.status = QLabel("No data loaded. Import CSV or Excel files to begin.")
        self.status.setObjectName("status")
        layout.addWidget(self.status)

        progress_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        progress_row.addWidget(self.progress_bar, 1)

        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.cancel_background_workflow)
        progress_row.addWidget(self.cancel_button)
        layout.addLayout(progress_row)

        selector_row = QHBoxLayout()
        selector_row.addWidget(QLabel("Active dataset"))
        self.dataset_selector = QComboBox()
        self.dataset_selector.currentTextChanged.connect(self.show_dataset)
        selector_row.addWidget(self.dataset_selector, 1)
        layout.addLayout(selector_row)

        self.tabs = QTabWidget()
        self.preview_table = self._new_table()
        self.tabs.addTab(self.preview_table, "Data preview")

        self.profile_view = QPlainTextEdit()
        self.profile_view.setReadOnly(True)
        self.tabs.addTab(self.profile_view, "Data profile")

        self.schema_table = self._new_table()
        self.tabs.addTab(self.schema_table, "Schema & roles")

        self.dataset_type_view = QPlainTextEdit()
        self.dataset_type_view.setReadOnly(True)
        self.tabs.addTab(self.dataset_type_view, "Dataset classification")

        self.relationship_table = self._new_table()
        self.tabs.addTab(self.relationship_table, "Relationships")

        self.analytics_tabs = self._build_analytics_tabs()
        self.tabs.addTab(self.analytics_tabs, "Analytics")

        self.dashboard_panel = DashboardPanel(self)
        self.tabs.addTab(self.dashboard_panel, "Dashboard")

        self.insights_panel = InsightsPanel(parent=self)
        self.tabs.addTab(self.insights_panel, "AI Insights")

        self.report_panel = ReportPanel(parent=self)
        self.tabs.addTab(self.report_panel, "Reports")

        layout.addWidget(self.tabs, 1)
        footer = QLabel(f"AUTOINSIGHT AI v{APP_VERSION}  ·  AUTOMATED DATA ANALYTICS WORKSPACE")
        footer.setObjectName("footer")
        layout.addWidget(footer)
        self.setCentralWidget(central)

    def _apply_config_defaults(self):
        self.dashboard_panel.dash_palette.setCurrentText(self.config.default_palette)
        self.dashboard_panel.dash_template.setCurrentText(self.config.default_theme)
        self.report_panel.author_input.setText(self.config.author_name)
        self.report_panel.company_input.setText(self.config.organization)
        self.report_panel.include_raw_cb.setChecked(self.config.include_raw_in_excel)
        idx = self.report_panel.template_combo.findData(self.config.default_report_template)
        if idx >= 0:
            self.report_panel.template_combo.setCurrentIndex(idx)

    def _build_analytics_tabs(self):
        tabs = QTabWidget()

        self.highlights_view = QPlainTextEdit()
        self.highlights_view.setReadOnly(True)
        tabs.addTab(self.highlights_view, "Highlights")

        self.stats_table = self._new_table()
        tabs.addTab(self.stats_table, "Statistics")

        agg_panel, self.agg_selector, self.agg_table = self._new_selector_table_panel("Analysis view")
        self.agg_selector.currentTextChanged.connect(
            lambda key: self._populate_table(self.agg_table, self._agg_tables.get(key))
        )
        tabs.addTab(agg_panel, "Aggregations & trends")

        dist_panel, self.dist_selector, self.dist_table = self._new_selector_table_panel("Distribution view")
        self.dist_selector.currentTextChanged.connect(
            lambda key: self._populate_table(self.dist_table, self._dist_tables.get(key))
        )
        tabs.addTab(dist_panel, "Distributions")

        outlier_split = QSplitter(Qt.Vertical)
        self.outlier_summary_table = self._new_table()
        self.outlier_records_table = self._new_table()
        outlier_split.addWidget(self.outlier_summary_table)
        outlier_split.addWidget(self.outlier_records_table)
        outlier_split.setSizes([240, 320])
        tabs.addTab(outlier_split, "Outliers")

        corr_panel, self.corr_selector, self.corr_table = self._new_selector_table_panel("Correlation view")
        self.corr_selector.currentTextChanged.connect(
            lambda key: self._populate_table(self.corr_table, self._corr_tables.get(key), show_index=key != "Pairwise summary")
        )
        tabs.addTab(corr_panel, "Correlations")

        cross_panel, self.cross_selector, self.cross_table = self._new_selector_table_panel("Cross analysis view")
        self.cross_selector.currentTextChanged.connect(
            lambda key: self._populate_table(self.cross_table, self._cross_tables.get(key))
        )
        tabs.addTab(cross_panel, "Cross analysis")

        return tabs

    def _new_selector_table_panel(self, label_text):
        panel = QWidget()
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(8)
        row = QHBoxLayout()
        row.addWidget(QLabel(label_text))
        combo = QComboBox()
        row.addWidget(combo, 1)
        vbox.addLayout(row)
        table = self._new_table()
        vbox.addWidget(table, 1)
        return panel, combo, table

    def _new_table(self):
        table = QTableWidget()
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setStretchLastSection(True)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        return table

    def import_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select data files", "",
            "Data files (*.csv *.xlsx *.xls);;CSV files (*.csv);;Excel files (*.xlsx *.xls)"
        )
        if not paths:
            return
        try:
            loaded = load_files(paths)
            self.datasets.update(loaded)
            for p in paths:
                self.config.add_recent_file(p)
            save_config(self.config)
            for name in loaded:
                self.analysis_results.pop(name, None)
                self.dataset_sources[name] = paths[0] if len(paths) == 1 else ", ".join(paths)
            self.dataset_selector.blockSignals(True)
            self.dataset_selector.clear()
            self.dataset_selector.addItems(list(self.datasets.keys()))
            self.dataset_selector.blockSignals(False)
            self.run_all_button.setEnabled(True)
            if self.dataset_selector.count():
                self.dataset_selector.setCurrentIndex(self.dataset_selector.count() - 1)
                self.show_dataset(self.dataset_selector.currentText())
            self._refresh_relationships()
            self.status.setText(f"Loaded {len(loaded)} dataset(s) from {len(paths)} file(s).")
        except Exception as exc:
            log.exception("Import failed")
            QMessageBox.critical(self, "Import failed", str(exc))

    def run_background_workflow(self):
        name = self.dataset_selector.currentText()
        if not name or name not in self.datasets:
            return
        if self._worker_thread is not None:
            return

        df = self.datasets[name]
        self._worker_thread = QThread(self)
        self._worker = WorkflowWorker(df, name, config=self.config)
        self._worker.moveToThread(self._worker_thread)

        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_workflow_progress)
        self._worker.finished.connect(self._on_workflow_finished)
        self._worker.cancelled.connect(self._on_workflow_cancelled)
        self._worker.failed.connect(self._on_workflow_failed)
        self._worker.finished.connect(self._cleanup_worker)
        self._worker.cancelled.connect(self._cleanup_worker)
        self._worker.failed.connect(self._cleanup_worker)

        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.cancel_button.setVisible(True)
        self.run_all_button.setEnabled(False)
        self.upload_button.setEnabled(False)
        self._worker_thread.start()

    def cancel_background_workflow(self):
        if self._worker is not None:
            self._worker.cancel()
            self.status.setText("Cancelling analysis workflow...")

    def _on_workflow_progress(self, pct: int, message: str):
        self.progress_bar.setValue(pct)
        self.status.setText(message)

    def _on_workflow_finished(self, wf_result):
        name = wf_result.dataset_name
        self.datasets[name] = wf_result.dataframe
        self.analysis_results[name] = wf_result.analysis_result
        self.show_dataset(name)
        self.status.setText(
            f"{name}  ·  Automated workflow complete in {wf_result.total_sec:.2f}s  ·  {len(wf_result.insights_briefing.insights)} insights"
        )

    def _on_workflow_cancelled(self, message: str):
        self.status.setText(message)

    def _on_workflow_failed(self, error_text: str):
        self.status.setText("Automated workflow failed.")
        QMessageBox.critical(self, "Workflow failed", error_text)

    def _cleanup_worker(self):
        self.progress_bar.setVisible(False)
        self.cancel_button.setVisible(False)
        self.run_all_button.setEnabled(bool(self.datasets))
        self.upload_button.setEnabled(True)
        if self._worker_thread is not None:
            self._worker_thread.quit()
            self._worker_thread.wait(2000)
            self._worker_thread = None
        self._worker = None

    def show_dataset(self, name):
        if not name or name not in self.datasets:
            return
        df = self.datasets[name]
        self.run_all_button.setEnabled(True)
        self._populate_table(self.preview_table, df.head(self.config.max_preview_rows))
        self.profile_view.setPlainText(profile_dataframe(df, name))

        result = self.analysis_results.get(name)
        if result is None:
            schema = detect_schema(df)
            classification = classify_dataset(df, schema)
            result = run_full_analysis(
                df,
                dataset_name=name,
                schema=schema,
                classification=classification,
                iqr_multiplier=self.config.iqr_multiplier,
                z_threshold=self.config.z_threshold,
            )
            self.analysis_results[name] = result

        schema = result.schema
        self._populate_table(self.schema_table, schema)
        classification = result.classification
        other = ", ".join(classification["other_signals"]) or "None"
        self.dataset_type_view.setPlainText(
            f"Suggested dataset type: {classification['primary_type']}\n\n"
            f"Reason: {classification['reason']}\n"
            f"Additional signals: {other}\n\n"
            f"Confidence: {classification['confidence']}\n\n"
            "This is a heuristic suggestion. Confirm the dataset's business meaning before using it."
        )
        self._populate_analytics(result)
        self.dashboard_panel.set_dataset(df, name, result)
        self.insights_panel.set_dataset(df, name, result)
        self.report_panel.set_dataset(df, name, result)
        self.status.setText(f"{name}  ·  {len(df):,} rows  ·  {len(df.columns):,} columns")

    def _populate_analytics(self, result):
        self.highlights_view.setPlainText(result.summary_text())
        self._populate_table(self.stats_table, result.statistics)

        self._agg_tables = {}
        overall = result.aggregations.get("overall")
        if overall is not None and not overall.empty:
            self._agg_tables["Overall numeric summary"] = overall
        for title, tbl in result.aggregations.get("grouped", {}).items():
            self._agg_tables[title] = tbl
        for title, tbl in result.aggregations.get("time_trends", {}).items():
            self._agg_tables[title] = tbl
        self._set_selector_items(self.agg_selector, self.agg_table, self._agg_tables, "No aggregation views available.")

        self._dist_tables = {}
        pct_table = result.distributions.get("percentiles_table")
        if pct_table is not None and not pct_table.empty:
            self._dist_tables["Numeric percentiles"] = pct_table
        for col, info in result.distributions.get("numeric", {}).items():
            self._dist_tables[f"Frequency: {col}"] = info["frequency"]
        for col, tbl in result.distributions.get("categorical", {}).items():
            self._dist_tables[f"Categories: {col}"] = tbl
        self._set_selector_items(self.dist_selector, self.dist_table, self._dist_tables, "No distribution views available.")

        self._populate_table(self.outlier_summary_table, result.outliers.get("summary"))
        obs = result.outliers.get("observations")
        if obs is not None and not obs.empty:
            self._populate_table(self.outlier_records_table, obs)
        else:
            self._set_message_table(self.outlier_records_table, "Outlier observations", "No unusual observations detected.")

        self._corr_tables = {}
        pairs = result.correlations.get("pairs")
        if pairs is not None and not pairs.empty:
            self._corr_tables["Pairwise summary"] = pairs
            self._corr_tables["Pearson matrix"] = result.correlations.get("pearson_matrix")
            self._corr_tables["Spearman matrix"] = result.correlations.get("spearman_matrix")
        self._set_selector_items(
            self.corr_selector,
            self.corr_table,
            self._corr_tables,
            "At least two numeric measures are required for correlation analysis.",
        )

        self._cross_tables = {}
        for title, tbl in result.cross_analysis.get("crosstabs", {}).items():
            self._cross_tables[title] = tbl
        for title, tbl in result.cross_analysis.get("pivots", {}).items():
            self._cross_tables[title] = tbl
        self._set_selector_items(
            self.cross_selector,
            self.cross_table,
            self._cross_tables,
            "At least two categorical columns are required for cross analysis.",
        )

    def _set_selector_items(self, selector, table, mapping, empty_message):
        selector.blockSignals(True)
        selector.clear()
        if mapping:
            selector.addItems(list(mapping.keys()))
            selector.blockSignals(False)
            first_key = selector.currentText()
            self._populate_table(table, mapping.get(first_key))
        else:
            selector.blockSignals(False)
            self._set_message_table(table, "Info", empty_message)

    def _set_message_table(self, table, header, message):
        table.clear()
        table.setColumnCount(1)
        table.setRowCount(1)
        table.setHorizontalHeaderLabels([header])
        item = QTableWidgetItem(message)
        item.setFlags(item.flags() ^ Qt.ItemIsEditable)
        table.setItem(0, 0, item)

    def _refresh_relationships(self):
        if len(self.datasets) < 2:
            self._populate_table(self.relationship_table, None)
            self.relationship_table.setRowCount(0)
            self.relationship_table.setColumnCount(1)
            self.relationship_table.setHorizontalHeaderLabels(["Relationship candidates"])
            self.relationship_table.setRowCount(1)
            self.relationship_table.setItem(0, 0, QTableWidgetItem(
                "Import at least two datasets to discover possible relationships."
            ))
            return

        relationships = detect_relationships(self.datasets)
        if relationships.empty:
            self._populate_table(self.relationship_table, None)
            self.relationship_table.setRowCount(1)
            self.relationship_table.setColumnCount(1)
            self.relationship_table.setHorizontalHeaderLabels(["Relationship candidates"])
            self.relationship_table.setItem(0, 0, QTableWidgetItem(
                "No strong matching-column candidates found. This does not prove that no relationship exists."
            ))
        else:
            self._populate_table(self.relationship_table, relationships)

    def _populate_table(self, table, dataframe, show_index=False):
        table.clear()
        if dataframe is None or len(dataframe.columns) == 0:
            table.setRowCount(0)
            table.setColumnCount(0)
            return
        if show_index:
            dataframe = dataframe.reset_index().rename(columns={"index": "variable"})
        table.setRowCount(len(dataframe))
        table.setColumnCount(len(dataframe.columns))
        table.setHorizontalHeaderLabels([str(c) for c in dataframe.columns])
        for row_idx, (_, row) in enumerate(dataframe.iterrows()):
            for col_idx, value in enumerate(row):
                if isinstance(value, bool):
                    text = "Yes" if value else "No"
                elif value is None or (not isinstance(value, (list, dict, tuple)) and pd.isna(value)):
                    text = ""
                elif isinstance(value, float):
                    if value == 0:
                        text = "0"
                    elif abs(value) >= 0.001:
                        text = f"{value:,.4f}".rstrip("0").rstrip(".")
                    else:
                        text = f"{value:.6g}"
                else:
                    text = str(value)
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() ^ Qt.ItemIsEditable)
                table.setItem(row_idx, col_idx, item)
        table.resizeColumnsToContents()
