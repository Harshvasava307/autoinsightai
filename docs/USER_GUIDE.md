# AutoInsight AI — User Guide (v1.0.0)

AutoInsight AI is an offline-first Windows desktop application for automated data understanding, statistical analysis, interactive visualization, machine learning, AI-grounded business insights, and one-click PDF/Excel reporting.

## Getting Started
1. Run **AutoInsight AI** (`python main.py` from source, or launch `AutoInsightAI.exe` from the packaged build/installer).
2. Click **Import CSV / Excel** to load one or more `.csv`, `.xlsx`, or `.xls` files. Each Excel worksheet is imported as its own dataset.
3. Use the **Active dataset** dropdown to switch between loaded datasets or worksheets.
4. Click **Run Full Workflow** to execute memory optimization, schema detection, statistical analysis, optional Auto-ML, and insight generation in the background (with live progress bar and **Cancel** button).

## Workspace Tabs

| Tab | What You Can Do |
| --- | --- |
| **Data preview** | Browse the first *N* rows (configurable in Preferences). |
| **Data profile** | Inspect dimensions, duplicates, memory usage, missing values, quartiles, IQR, and top values. |
| **Schema & roles** | View inferred logical types, semantic roles, uniqueness, and primary-key candidates. |
| **Dataset classification** | Review the heuristic dataset type (Transaction, Customer, Product, Inventory, Analytical, Reference) and reasoning. |
| **Relationships** | Discover candidate join columns across imported datasets with sampled overlap and cardinality hints. |
| **Analytics** | Explore **Highlights**, **Statistics**, **Aggregations & trends**, **Distributions**, **Outliers**, **Correlations**, and **Cross analysis**. |
| **Dashboard** | Browse an interactive offline Plotly **Executive dashboard** (KPI cards + up to 6 charts + live filters) or customize individual charts in **Chart studio** and export HTML/PNG/SVG/PDF. |
| **AI Insights** | Read prioritized, evidence-grounded business explanations and recommendations, filter by priority/category, or ask plain-English questions in **Ask your data**. |
| **Reports** | Choose a report template and export branded one-click **PDF** and **Excel** business intelligence reports (with native charts). |

## Important Interpretation Notes
- **Correlation ≠ Causation**: High correlation or ML feature importance indicates statistical association, not causal proof.
- **Validation First**: Always check hold-out test metrics, cross-validation scores, and small-sample warnings before relying on ML predictions.
- **Candidate Relationships**: Suggested joins should be verified for business meaning and key uniqueness before combining tables.

## Local Data & Troubleshooting
- **User configuration**: `%APPDATA%\AutoInsightAI\config.json`
- **Session history database**: `%APPDATA%\AutoInsightAI\autoinsight.db`
- **Application logs**: `%APPDATA%\AutoInsightAI\logs\autoinsight.log`
- **Static image export (PNG/SVG/PDF) from Chart Studio**: Install optional `kaleido` (`pip install kaleido`), or use **Export HTML** / the camera button in the Plotly toolbar.

## Building & Packaging on Windows
```powershell
# Run automated tests
.\.venv\Scripts\python.exe -m pytest

# Run performance benchmark
.\.venv\Scripts\python.exe benchmarks\benchmark.py

# Build Windows executable (dist\AutoInsightAI\AutoInsightAI.exe)
.\packaging\build_windows.ps1
```
To produce a standalone Windows setup wizard (`AutoInsightAI_Setup_1.0.0.exe`), open `packaging/installer.iss` in Inno Setup 6 and compile.
