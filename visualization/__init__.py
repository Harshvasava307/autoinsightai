"""Phase 4 Plotly visualization and interactive dashboard package."""

from visualization.chart_generator import (
    CHART_LABELS,
    COLOR_PALETTES,
    PLOT_TEMPLATES,
    SUPPORTED_CHART_TYPES,
    ChartOptions,
    create_chart,
    export_chart,
    figure_to_html,
    recommend_chart_type,
)
from visualization.dashboard_generator import (
    DashboardResult,
    apply_filters,
    build_dashboard,
    export_dashboard,
)

__all__ = [
    "CHART_LABELS",
    "COLOR_PALETTES",
    "PLOT_TEMPLATES",
    "SUPPORTED_CHART_TYPES",
    "ChartOptions",
    "DashboardResult",
    "apply_filters",
    "build_dashboard",
    "create_chart",
    "export_chart",
    "export_dashboard",
    "figure_to_html",
    "recommend_chart_type",
]
