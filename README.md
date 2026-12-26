# AutoInsight AI

A Python desktop application for automated data understanding and analytics.

## Phase 1 — Ingestion and profiling
- Import CSV files and every worksheet in Excel workbooks.
- Preview datasets.
- Profile dimensions, physical types, missing values, duplicate rows, unique values and numeric summaries.

## Phase 2 — Intelligent schema and relationship detection
- Infer logical types: numeric, numeric-text, categorical, datetime, boolean, text and empty.
- Suggest semantic roles such as identifier, date, revenue, price, quantity, location and category.
- Flag possible primary-key candidates using uniqueness and missingness.
- Heuristically classify datasets (transaction, customer, product, inventory, reference or analytical).
- Compare columns across imported datasets and suggest possible relationships with sampled value overlap and candidate cardinality.
- Relationship suggestions are not automatic joins; validate business meaning and key quality before combining data.

## Phase 3 — Statistical and analytical engine
- **Statistics Engine** (`engines/statistics_engine.py`): mean, median, mode, variance, standard deviation, quartiles, IQR, range, skewness, kurtosis, and coefficient of variation.
- **Aggregation Engine** (`engines/aggregation_engine.py`): overall numeric summaries, schema-aware grouped business aggregations, monthly trends with period-over-period change, and top-performer insights.
- **Distribution Engine** (`engines/distribution_engine.py`): numeric percentiles (P1–P99), histogram frequency distributions with cumulative percentages, and categorical value distributions.
- **Outlier Engine** (`engines/outlier_engine.py`): IQR (Tukey fence) and Z-score anomaly detection with contextual sample observations.
- **Correlation Engine** (`engines/correlation_engine.py`): Pearson and Spearman correlation matrices, p-values, strength/direction labels, and pairwise summaries.
- **Cross Analysis Engine** (`engines/cross_analysis_engine.py`): automated cross-tabulations and pivot summaries with totals.
- **Unified Orchestrator** (`engines/analysis_engine.py`): `run_full_analysis()` returns an `AnalysisResult` dataclass (and `.to_dict()` / `.summary_text()`) consumed by the UI **Analytics** tab and future visualization/reporting phases.

## Phase 4 — Data visualization and interactive dashboard
- **Chart Generator** (`visualization/chart_generator.py`): automatic chart selection plus customizable Plotly column, bar, line, area, pie, donut, histogram, box, scatter, and correlation heatmap charts with themes, palettes, aggregation/top-N/bin controls, and HTML (plus optional Kaleido static image) export.
- **Dashboard Generator** (`visualization/dashboard_generator.py`): responsive offline-ready HTML dashboard combining KPI cards, up to 6 auto-selected interactive Plotly charts, key automated insights, and live equality filters (single shared `plotly.js` bundle).
- **Dashboard UI** (`app/components/dashboard_panel.py`): embedded PySide6 `QWebEngineView` workspace with **Executive dashboard** and **Chart studio** tabs, interactive filtering, theme/palette customization, browser preview, and export.

## Phase 5 — Machine learning and predictive analytics
- **ML Opportunity Detector** (`engines/ml_opportunity_detector.py`): detects regression, classification, and clustering tasks while excluding identifiers and flagging small/imbalanced datasets.
- **Data Preprocessor** (`engines/ml_preprocessor.py`): leakage-free `ColumnTransformer` with median/mode imputation, numeric scaling, one-hot encoding, and datetime calendar feature expansion.
- **Regression Engine** (`engines/regression_engine.py`): Linear, Ridge, Decision Tree, Random Forest, and Gradient Boosting regressors with hold-out and CV validation.
- **Classification Engine** (`engines/classification_engine.py`): Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting classifiers with stratified validation and confusion matrices.
- **Clustering Engine** (`engines/clustering_engine.py`): K-Means (auto-selecting `k` by silhouette score) and Hierarchical (Ward) clustering with cluster profiles.
- **Model Evaluator & Feature Importance** (`engines/model_evaluator.py`, `engines/feature_importance.py`): R², RMSE, MAE, MAPE, Accuracy, Precision, Recall, F1, Silhouette, overfitting warnings, correlation-vs-causation caveats, and aggregated feature importances.
- **Prediction Engine & Orchestrator** (`engines/prediction_engine.py`, `engines/ml_pipeline.py`): `ExperimentResult.predict()` and `run_ml_experiment()` / `run_auto_ml()` APIs for programmatic ML experimentation.

## Phase 6 — Business intelligence and automated reporting
- **Report Builder & Templates** (`reporting/report_builder.py`): 4 built-in templates (**Full BI**, **Executive Summary**, **Sales & Revenue Performance**, **Technical & ML Analytics**) assembling KPIs, executive narrative, highlights, statistical/ML tables, and caveats.
- **Automated PDF Generator** (`reporting/pdf_generator.py`): ReportLab executive PDF with branded banner, KPI cards, styled tables, native vector charts (bar, horizontal bar, line, pie), ML leaderboard/importance chart, running footers, and validation callout box.
- **Automated Excel Generator** (`reporting/excel_generator.py`): multi-sheet OpenPyXL workbook (`Executive Summary`, `Business Performance`, `Monthly Trends`, `Statistics & Schema`, `Outliers`, `Correlations`, `Cross Analysis`, `ML Results`, optional `Raw Data`) with native charts, conditional formatting on correlation matrices, and auto-fitted widths.
- **Reports UI** (`app/components/report_panel.py`): one-click **Export PDF**, **Export Excel**, and **Export Both** inside the **Reports** tab.

## Phase 7 — AI-powered insights and recommendations
- **Anomaly Engine** (`engines/anomaly_engine.py`): detects unusual business patterns across univariate outliers, month-over-month spikes/drops, concentration risk, duplicate records, and high missingness.
- **Insights Engine** (`engines/insights_engine.py`): converts Phase 3/5 findings into prioritized (`Critical`/`High`/`Medium`/`Low`, 0–100 score) plain-English explanations, evidence strings, actionable recommendations, and automated executive briefings—strictly grounded in computed metrics with correlation-vs-causation caveats.
- **Natural-Language Q&A Engine** (`engines/qa_engine.py`): answers plain-English questions about the active dataset (top/bottom performers, averages, monthly trends, correlations, outliers, missing values, ML drivers, summaries) with supporting tables and honest fallback when a question cannot be answered from the data.
- **AI Insights UI** (`app/components/insights_panel.py`): dedicated **AI Insights** tab with priority/category filters, insight detail drill-down, and **Ask your data** interactive Q&A.

## Phase 8 — Automation, optimization, and production release
- **Automated Workflow & Background Workers** (`core/workflow_engine.py`, `app/workers.py`): end-to-end async `QThread` pipeline with live progress bar and cancellation.
- **Memory Optimization** (`core/memory_optimizer.py`): safe integer downcasting and optional categorical compression with before/after memory reports.
- **Configuration, Logging & Error Handling** (`core/config.py`, `core/logging_config.py`): persistent JSON preferences, rotating log files, and global crash logging under `%APPDATA%\AutoInsightAI`.
- **SQLite Project & Session History** (`database/history.py`): backend SQLite module for optional local project/session tracking.
- **Testing & Benchmarking** (`pytest` suite in `tests/`, `benchmarks/benchmark.py`).
- **Windows Packaging & Installer** (`packaging/AutoInsightAI.spec`, `packaging/build_windows.ps1`, `packaging/installer.iss`).
- **User Documentation** (`docs/USER_GUIDE.md`).

## Testing, Benchmarking & Packaging (Windows)
```powershell
# Run full automated test suite
.\.venv\Scripts\python.exe -m pytest

# Run performance benchmarks (1k / 10k / 50k rows)
.\.venv\Scripts\python.exe benchmarks\benchmark.py

# Package standalone Windows executable (requires requirements-dev.txt)
pip install -r requirements-dev.txt
.\packaging\build_windows.ps1
```

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```

4. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

5. Launch:

   ```powershell
   python main.py
   ```

## Phase 2 notes
- Relationship detection currently compares same-named columns across datasets and samples up to 20,000 non-null values per column.
- Different column names for the same business key may not be detected yet.
- Sampling and heuristic labels can produce false positives or miss relationships.
- Excel sheets are loaded independently; joining and query planning are future work.
