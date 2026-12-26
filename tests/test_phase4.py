from pathlib import Path
import tempfile
import pandas as pd

from tests.test_phase3 import _sample_sales_df
from visualization import (
    ChartOptions,
    apply_filters,
    build_dashboard,
    create_chart,
    export_chart,
    export_dashboard,
    recommend_chart_type,
)


def test_auto_chart_selection():
    df = _sample_sales_df()
    assert recommend_chart_type(df, "Order Date", "Sales") == "line"
    assert recommend_chart_type(df, "Price", "Sales") == "scatter"
    assert recommend_chart_type(df, "State", "Sales") == "column"
    assert recommend_chart_type(df, "Price", None) == "histogram"
    assert recommend_chart_type(df, "State", None) == "donut"


def test_all_chart_types_render_figures():
    df = _sample_sales_df()
    specs = [
        ("auto", None, None, None),
        ("column", "State", "Sales", None),
        ("bar", "Product", "Quantity", None),
        ("line", "Order Date", "Sales", None),
        ("area", "Order Date", "Sales", None),
        ("pie", "Category", "Sales", None),
        ("donut", "Category", "Sales", None),
        ("histogram", None, "Price", None),
        ("box", "Category", "Price", None),
        ("scatter", "Price", "Sales", "Category"),
        ("heatmap", None, None, None),
    ]
    opts = ChartOptions(palette="Emerald Business", template="plotly_dark", show_values=True)
    for chart_type, x_col, y_col, color_col in specs:
        fig = create_chart(df, chart_type=chart_type, x_col=x_col, y_col=y_col, color_col=color_col, options=opts)
        assert len(fig.data) >= 1, f"Chart '{chart_type}' produced no traces"


def test_dashboard_generation_filtering_and_export():
    df = _sample_sales_df()
    dash = build_dashboard(df, dataset_name="BMW Sales")
    assert len(dash.kpis) == 4
    assert len(dash.charts) >= 4
    assert "Interactive Dashboard" in dash.html_content
    assert "plotly" in dash.html_content.lower()

    # Interactive filtering shrinks record count and reflects active filter chip.
    filtered_df = apply_filters(df, {"State": "CA"})
    assert len(filtered_df) == 5
    filtered_dash = build_dashboard(df, dataset_name="BMW Sales", filters={"State": "CA"})
    assert filtered_dash.row_count == 5
    assert "State = CA" in filtered_dash.html_content

    # Offline HTML exports succeed for both single chart and full dashboard.
    with tempfile.TemporaryDirectory() as tmpdir:
        chart_path = export_chart(dash.charts[0][1], Path(tmpdir) / "chart.html")
        dash_path = export_dashboard(dash, Path(tmpdir) / "dashboard.html")
        assert chart_path.exists() and chart_path.stat().st_size > 10_000
        assert dash_path.exists() and dash_path.stat().st_size > 10_000


def test_empty_dataframe_does_not_crash_charts_or_dashboard():
    empty = pd.DataFrame()
    fig = create_chart(empty, "bar")
    assert fig is not None
    dash = build_dashboard(empty, dataset_name="Empty")
    assert dash.row_count == 0
    assert "Empty" in dash.html_content
