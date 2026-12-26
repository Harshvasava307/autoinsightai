"""PySide6 interactive dashboard and chart studio panel powered by Plotly."""

from __future__ import annotations

from pathlib import Path
import tempfile
import webbrowser

import pandas as pd
from PySide6.QtCore import QUrl
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from visualization.chart_generator import (
    CHART_LABELS,
    COLOR_PALETTES,
    PLOT_TEMPLATES,
    SUPPORTED_CHART_TYPES,
    ChartOptions,
    create_chart,
    export_chart,
    figure_to_html,
)
from visualization.dashboard_generator import (
    DashboardResult,
    apply_filters,
    build_dashboard,
    export_dashboard,
)

try:
    from PySide6.QtWebEngineWidgets import QWebEngineView
    _HAS_WEBENGINE = True
except Exception:
    QWebEngineView = None
    _HAS_WEBENGINE = False


class _HtmlViewport(QWidget):
    """Lightweight wrapper around QWebEngineView with a safe fallback when unavailable."""

    def __init__(self, temp_stem: str, parent=None):
        super().__init__(parent)
        self._temp_path = Path(tempfile.gettempdir()) / f"autoinsight_{temp_stem}.html"
        self._last_html = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if _HAS_WEBENGINE:
            self._view = QWebEngineView(self)
            layout.addWidget(self._view)
        else:
            self._view = None
            label = QLabel(
                "Embedded web preview is unavailable in this environment. "
                "Use Export HTML or Open in Browser to view interactive Plotly charts."
            )
            label.setWordWrap(True)
            label.setStyleSheet("padding: 24px; color: #64748B;")
            layout.addWidget(label)

    def render_html(self, html_content: str):
        self._last_html = html_content
        self._temp_path.write_text(html_content, encoding="utf-8")
        if self._view is not None:
            self._view.load(QUrl.fromLocalFile(str(self._temp_path)))

    def open_external(self):
        if self._temp_path.exists():
            webbrowser.open(self._temp_path.as_uri())

    @property
    def last_html(self) -> str:
        return self._last_html


class DashboardPanel(QWidget):
    """Combined Executive Dashboard + customizable Chart Studio widget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._df: pd.DataFrame | None = None
        self._dataset_name = "Dataset"
        self._analysis_result = None
        self._current_dashboard: DashboardResult | None = None
        self._current_figure = None
        self._build_ui()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)

        self.inner_tabs = QTabWidget()
        self.inner_tabs.addTab(self._build_dashboard_tab(), "Executive dashboard")
        self.inner_tabs.addTab(self._build_chart_studio_tab(), "Chart studio")
        outer.addWidget(self.inner_tabs)

    def _build_dashboard_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("Filter by"))
        self.dash_filter_col = QComboBox()
        self.dash_filter_col.currentTextChanged.connect(self._on_dash_filter_col_changed)
        bar.addWidget(self.dash_filter_col)

        self.dash_filter_val = QComboBox()
        self.dash_filter_val.currentTextChanged.connect(self.refresh_dashboard)
        bar.addWidget(self.dash_filter_val)

        bar.addWidget(QLabel("Palette"))
        self.dash_palette = QComboBox()
        self.dash_palette.addItems(list(COLOR_PALETTES.keys()))
        self.dash_palette.currentTextChanged.connect(self.refresh_dashboard)
        bar.addWidget(self.dash_palette)

        bar.addWidget(QLabel("Theme"))
        self.dash_template = QComboBox()
        self.dash_template.addItems(list(PLOT_TEMPLATES))
        self.dash_template.currentTextChanged.connect(self.refresh_dashboard)
        bar.addWidget(self.dash_template)

        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._reset_dashboard_filters)
        bar.addWidget(reset_btn)

        open_btn = QPushButton("Open in browser")
        open_btn.clicked.connect(lambda: self.dashboard_view.open_external())
        bar.addWidget(open_btn)

        export_btn = QPushButton("Export HTML")
        export_btn.setObjectName("primaryButton")
        export_btn.clicked.connect(self._export_dashboard)
        bar.addWidget(export_btn)

        layout.addLayout(bar)
        self.dashboard_view = _HtmlViewport("dashboard", self)
        layout.addWidget(self.dashboard_view, 1)
        return panel

    def _build_chart_studio_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        self.chart_type_combo = QComboBox()
        for key in SUPPORTED_CHART_TYPES:
            self.chart_type_combo.addItem(CHART_LABELS[key], key)
        self.chart_type_combo.currentIndexChanged.connect(self.refresh_chart)

        self.x_combo = QComboBox()
        self.x_combo.currentTextChanged.connect(self.refresh_chart)
        self.y_combo = QComboBox()
        self.y_combo.currentTextChanged.connect(self.refresh_chart)
        self.color_combo = QComboBox()
        self.color_combo.currentTextChanged.connect(self.refresh_chart)

        self.agg_combo = QComboBox()
        self.agg_combo.addItems(["sum", "mean", "count", "min", "max"])
        self.agg_combo.currentTextChanged.connect(self.refresh_chart)

        self.top_n_spin = QSpinBox()
        self.top_n_spin.setRange(3, 50)
        self.top_n_spin.setValue(12)
        self.top_n_spin.valueChanged.connect(self.refresh_chart)

        self.bins_spin = QSpinBox()
        self.bins_spin.setRange(3, 60)
        self.bins_spin.setValue(15)
        self.bins_spin.valueChanged.connect(self.refresh_chart)

        self.palette_combo = QComboBox()
        self.palette_combo.addItems(list(COLOR_PALETTES.keys()))
        self.palette_combo.currentTextChanged.connect(self.refresh_chart)

        self.template_combo = QComboBox()
        self.template_combo.addItems(list(PLOT_TEMPLATES))
        self.template_combo.currentTextChanged.connect(self.refresh_chart)

        self.corr_method_combo = QComboBox()
        self.corr_method_combo.addItems(["pearson", "spearman"])
        self.corr_method_combo.currentTextChanged.connect(self.refresh_chart)

        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("Auto title (optional override)")
        self.title_input.editingFinished.connect(self.refresh_chart)

        self.show_legend_cb = QCheckBox("Legend")
        self.show_legend_cb.setChecked(True)
        self.show_legend_cb.toggled.connect(self.refresh_chart)

        self.show_values_cb = QCheckBox("Labels")
        self.show_values_cb.setChecked(False)
        self.show_values_cb.toggled.connect(self.refresh_chart)

        self.studio_filter_col = QComboBox()
        self.studio_filter_col.currentTextChanged.connect(self._on_studio_filter_col_changed)
        self.studio_filter_val = QComboBox()
        self.studio_filter_val.currentTextChanged.connect(self.refresh_chart)

        grid.addWidget(QLabel("Chart type"), 0, 0)
        grid.addWidget(self.chart_type_combo, 0, 1)
        grid.addWidget(QLabel("X / Category"), 0, 2)
        grid.addWidget(self.x_combo, 0, 3)
        grid.addWidget(QLabel("Y / Value"), 0, 4)
        grid.addWidget(self.y_combo, 0, 5)
        grid.addWidget(QLabel("Color"), 0, 6)
        grid.addWidget(self.color_combo, 0, 7)

        grid.addWidget(QLabel("Aggregation"), 1, 0)
        grid.addWidget(self.agg_combo, 1, 1)
        grid.addWidget(QLabel("Top N"), 1, 2)
        grid.addWidget(self.top_n_spin, 1, 3)
        grid.addWidget(QLabel("Bins"), 1, 4)
        grid.addWidget(self.bins_spin, 1, 5)
        grid.addWidget(QLabel("Correlation"), 1, 6)
        grid.addWidget(self.corr_method_combo, 1, 7)

        grid.addWidget(QLabel("Palette"), 2, 0)
        grid.addWidget(self.palette_combo, 2, 1)
        grid.addWidget(QLabel("Theme"), 2, 2)
        grid.addWidget(self.template_combo, 2, 3)
        grid.addWidget(QLabel("Filter"), 2, 4)
        grid.addWidget(self.studio_filter_col, 2, 5)
        grid.addWidget(self.studio_filter_val, 2, 6, 1, 2)

        action_row = QHBoxLayout()
        action_row.addWidget(QLabel("Title"))
        action_row.addWidget(self.title_input, 1)
        action_row.addWidget(self.show_legend_cb)
        action_row.addWidget(self.show_values_cb)

        open_chart_btn = QPushButton("Open in browser")
        open_chart_btn.clicked.connect(lambda: self.chart_view.open_external())
        action_row.addWidget(open_chart_btn)

        export_chart_btn = QPushButton("Export chart")
        export_chart_btn.setObjectName("primaryButton")
        export_chart_btn.clicked.connect(self._export_chart)
        action_row.addWidget(export_chart_btn)

        layout.addLayout(grid)
        layout.addLayout(action_row)

        self.chart_view = _HtmlViewport("chart", self)
        layout.addWidget(self.chart_view, 1)
        return panel

    def set_dataset(self, df: pd.DataFrame, dataset_name: str, analysis_result=None):
        """Load a dataset and populate filter/column selectors cleanly."""
        self._df = df
        self._dataset_name = dataset_name
        self._analysis_result = analysis_result

        cols = [str(c) for c in df.columns]
        col_info = analysis_result.column_groups if analysis_result is not None else {}
        groupable = [str(c) for c in col_info.get("groupable_cols", [])] or cols
        measures = [str(c) for c in col_info.get("measure_cols", [])]
        dates = [str(c) for c in col_info.get("datetime_cols", [])]

        self._set_combo(self.dash_filter_col, ["None"] + groupable)
        self._set_combo(self.dash_filter_val, ["All"])
        self._set_combo(self.studio_filter_col, ["None"] + groupable)
        self._set_combo(self.studio_filter_val, ["All"])

        default_x = dates[0] if dates else (groupable[0] if groupable else (cols[0] if cols else "(None)"))
        default_y = measures[0] if measures else "(None)"

        self._set_combo(self.x_combo, ["(None)"] + cols, select=default_x)
        self._set_combo(self.y_combo, ["(None)"] + cols, select=default_y)
        self._set_combo(self.color_combo, ["(None)"] + groupable, select="(None)")

        self.refresh_dashboard()
        self.refresh_chart()

    def _set_combo(self, combo: QComboBox, items: list[str], select: str | None = None):
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(items)
        if select and select in items:
            combo.setCurrentText(select)
        combo.blockSignals(False)

    def _populate_filter_values(self, col_combo: QComboBox, val_combo: QComboBox):
        col = col_combo.currentText()
        if self._df is None or col in ("", "None") or col not in self._df.columns:
            self._set_combo(val_combo, ["All"])
            return
        unique_vals = sorted(self._df[col].dropna().astype(str).unique().tolist())[:200]
        self._set_combo(val_combo, ["All"] + unique_vals)

    def _on_dash_filter_col_changed(self):
        self._populate_filter_values(self.dash_filter_col, self.dash_filter_val)
        self.refresh_dashboard()

    def _on_studio_filter_col_changed(self):
        self._populate_filter_values(self.studio_filter_col, self.studio_filter_val)
        self.refresh_chart()

    def _reset_dashboard_filters(self):
        self._set_combo(self.dash_filter_col, [self.dash_filter_col.itemText(i) for i in range(self.dash_filter_col.count())], select="None")
        self._set_combo(self.dash_filter_val, ["All"])
        self.refresh_dashboard()

    def _active_filter(self, col_combo: QComboBox, val_combo: QComboBox) -> dict[str, str]:
        col = col_combo.currentText()
        val = val_combo.currentText()
        if col not in ("", "None") and val not in ("", "All"):
            return {col: val}
        return {}

    def refresh_dashboard(self):
        if self._df is None:
            return
        filters = self._active_filter(self.dash_filter_col, self.dash_filter_val)
        self._current_dashboard = build_dashboard(
            self._df,
            dataset_name=self._dataset_name,
            analysis_result=self._analysis_result,
            filters=filters,
            palette=self.dash_palette.currentText(),
            template=self.dash_template.currentText(),
        )
        self.dashboard_view.render_html(self._current_dashboard.html_content)

    def refresh_chart(self):
        if self._df is None:
            return
        filters = self._active_filter(self.studio_filter_col, self.studio_filter_val)
        filtered = apply_filters(self._df, filters)

        x_col = None if self.x_combo.currentText() in ("", "(None)") else self.x_combo.currentText()
        y_col = None if self.y_combo.currentText() in ("", "(None)") else self.y_combo.currentText()
        color_col = None if self.color_combo.currentText() in ("", "(None)") else self.color_combo.currentText()
        chart_type = self.chart_type_combo.currentData() or "auto"
        custom_title = self.title_input.text().strip() or None

        options = ChartOptions(
            title=custom_title,
            palette=self.palette_combo.currentText(),
            template=self.template_combo.currentText(),
            agg=self.agg_combo.currentText(),
            top_n=self.top_n_spin.value(),
            bins=self.bins_spin.value(),
            show_legend=self.show_legend_cb.isChecked(),
            show_values=self.show_values_cb.isChecked(),
            corr_method=self.corr_method_combo.currentText(),
            height=500,
        )
        schema = self._analysis_result.schema if (self._analysis_result is not None and not filters) else None
        self._current_figure = create_chart(
            filtered,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col,
            color_col=color_col,
            schema=schema,
            options=options,
        )
        self.chart_view.render_html(figure_to_html(self._current_figure, include_plotlyjs=True, full_html=True))

    def _export_dashboard(self):
        if self._current_dashboard is None:
            return
        default_name = f"{self._dataset_name.replace(' ', '_')}_dashboard.html"
        default_dir = Path("exports") / default_name
        path, _ = QFileDialog.getSaveFileName(
            self, "Export dashboard", str(default_dir), "HTML dashboard (*.html)"
        )
        if not path:
            return
        try:
            saved = export_dashboard(self._current_dashboard, path)
            QMessageBox.information(self, "Dashboard exported", f"Saved interactive dashboard to:\n{saved}")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))

    def _export_chart(self):
        if self._current_figure is None:
            return
        default_name = f"{self._dataset_name.replace(' ', '_')}_chart.html"
        default_dir = Path("exports") / default_name
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export chart",
            str(default_dir),
            "Interactive HTML (*.html);;PNG image (*.png);;SVG vector (*.svg);;PDF document (*.pdf)",
        )
        if not path:
            return
        try:
            saved = export_chart(self._current_figure, path)
            QMessageBox.information(self, "Chart exported", f"Saved chart to:\n{saved}")
        except Exception as exc:
            QMessageBox.warning(self, "Export notice", str(exc))
