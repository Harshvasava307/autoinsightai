"""Plotly chart generation, automatic chart selection, customization, and export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from engines._utils import datetime_series, identify_columns, numeric_series
from engines.aggregation_engine import group_aggregate, monthly_trend
from engines.correlation_engine import compute_correlations

SUPPORTED_CHART_TYPES = (
    "auto",
    "column",
    "bar",
    "line",
    "area",
    "pie",
    "donut",
    "histogram",
    "box",
    "scatter",
    "heatmap",
)

CHART_LABELS = {
    "auto": "Auto (Recommended)",
    "column": "Column chart",
    "bar": "Bar chart (horizontal)",
    "line": "Line chart",
    "area": "Area chart",
    "pie": "Pie chart",
    "donut": "Donut chart",
    "histogram": "Histogram",
    "box": "Box plot",
    "scatter": "Scatter plot",
    "heatmap": "Correlation heatmap",
}

COLOR_PALETTES = {
    "AutoInsight Blue": ["#2457D6", "#3B82F6", "#0EA5E9", "#14B8A6", "#6366F1", "#8B5CF6", "#F59E0B", "#EF4444"],
    "Emerald Business": ["#059669", "#10B981", "#0D9488", "#0EA5E9", "#6366F1", "#F59E0B", "#EC4899", "#64748B"],
    "Sunset Warm": ["#EA580C", "#F97316", "#F59E0B", "#EAB308", "#DC2626", "#DB2777", "#7C3AED", "#2563EB"],
    "Classic Slate": ["#1E293B", "#334155", "#2563EB", "#0284C7", "#0F766E", "#475569", "#64748B", "#94A3B8"],
    "Vibrant": ["#2563EB", "#EC4899", "#10B981", "#F59E0B", "#8B5CF6", "#06B6D4", "#EF4444", "#84CC16"],
}

PLOT_TEMPLATES = ("plotly_white", "simple_white", "plotly_dark", "ggplot2")


@dataclass
class ChartOptions:
    """Customization options for generated Plotly figures."""

    title: str | None = None
    palette: str = "AutoInsight Blue"
    template: str = "plotly_white"
    agg: str = "sum"
    top_n: int = 12
    bins: int = 15
    show_legend: bool = True
    show_values: bool = False
    corr_method: str = "pearson"
    height: int = 440


def recommend_chart_type(
    df: pd.DataFrame,
    x_col: str | None = None,
    y_col: str | None = None,
    schema: pd.DataFrame | None = None,
) -> str:
    """Automatically select the most appropriate chart type from column types and roles."""
    col_info = identify_columns(df, schema)
    type_map = col_info["type_map"]
    unique_map = col_info["unique_map"]

    if x_col is None and y_col is None:
        if col_info["datetime_cols"] and col_info["measure_cols"]:
            return "line"
        if col_info["entity_cols"] and col_info["measure_cols"]:
            return "column"
        if len(col_info["measure_cols"]) >= 2:
            return "scatter"
        if col_info["measure_cols"]:
            return "histogram"
        if col_info["categorical_cols"]:
            return "bar"
        return "histogram"

    if x_col and not y_col:
        x_type = type_map.get(str(x_col), "text")
        if x_type in {"numeric", "numeric_text"}:
            return "histogram"
        return "donut" if unique_map.get(str(x_col), 99) <= 6 else "bar"

    if y_col and not x_col:
        return "box" if type_map.get(str(y_col), "") in {"numeric", "numeric_text"} else "bar"

    x_type = type_map.get(str(x_col), "text")
    y_type = type_map.get(str(y_col), "text")
    if x_type == "datetime" and y_type in {"numeric", "numeric_text"}:
        return "line"
    if x_type in {"numeric", "numeric_text"} and y_type in {"numeric", "numeric_text"}:
        return "scatter"
    if y_type in {"numeric", "numeric_text"}:
        n_unique = unique_map.get(str(x_col), 99)
        if n_unique <= 5:
            return "column"
        if n_unique > 8:
            return "bar"
        return "column"
    return "bar"


def _apply_common_layout(
    fig: go.Figure,
    title: str,
    options: ChartOptions,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
) -> go.Figure:
    is_dark = options.template == "plotly_dark"
    paper_bg = "#111827" if is_dark else "#FFFFFF"
    plot_bg = "#111827" if is_dark else "#FFFFFF"
    font_color = "#F3F4F6" if is_dark else "#172033"

    layout_kwargs = dict(
        title=dict(text=options.title or title, font=dict(size=15, color=font_color), x=0.02, xanchor="left"),
        template=options.template,
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font=dict(family="Segoe UI, Arial, sans-serif", size=12, color=font_color),
        showlegend=options.show_legend,
        height=options.height,
        margin=dict(l=52, r=28, t=54, b=52),
        hoverlabel=dict(namelength=-1),
    )
    if xaxis_title:
        layout_kwargs["xaxis_title"] = xaxis_title
    if yaxis_title:
        layout_kwargs["yaxis_title"] = yaxis_title
    fig.update_layout(**layout_kwargs)
    return fig


def _empty_figure(message: str, options: ChartOptions | None = None) -> go.Figure:
    opts = options or ChartOptions()
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#69758A"),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_common_layout(fig, "No chart data", opts)


def create_chart(
    df: pd.DataFrame,
    chart_type: str = "auto",
    x_col: str | None = None,
    y_col: str | None = None,
    color_col: str | None = None,
    schema: pd.DataFrame | None = None,
    options: ChartOptions | None = None,
) -> go.Figure:
    """Create a customized Plotly Figure for any supported chart type."""
    opts = options or ChartOptions()
    if df.empty or len(df.columns) == 0:
        return _empty_figure("Dataset is empty — import data to visualize.", opts)

    col_info = identify_columns(df, schema)
    colors = COLOR_PALETTES.get(opts.palette, COLOR_PALETTES["AutoInsight Blue"])
    chosen = chart_type if chart_type in SUPPORTED_CHART_TYPES else "auto"

    if chosen == "heatmap":
        return _build_heatmap(df, schema, opts, colors)

    # Auto-pick sensible columns when omitted.
    if chosen == "auto":
        chosen = recommend_chart_type(df, x_col, y_col, schema=schema)

    if chosen in {"histogram", "box"} and not y_col and not x_col:
        target = col_info["measure_cols"][0] if col_info["measure_cols"] else (
            col_info["numeric_cols"][0] if col_info["numeric_cols"] else None
        )
        y_col = target
    elif chosen in {"line", "area"} and not x_col:
        x_col = col_info["datetime_cols"][0] if col_info["datetime_cols"] else (
            col_info["entity_cols"][0] if col_info["entity_cols"] else df.columns[0]
        )
    elif chosen == "scatter":
        if not x_col and len(col_info["measure_cols"]) >= 2:
            x_col, y_col = col_info["measure_cols"][1], col_info["measure_cols"][0]
    else:
        if not x_col:
            x_col = col_info["entity_cols"][0] if col_info["entity_cols"] else df.columns[0]

    if not y_col and chosen not in {"histogram", "pie", "donut", "bar", "column"}:
        y_col = col_info["measure_cols"][0] if col_info["measure_cols"] else None
    elif not y_col and chosen in {"bar", "column"} and col_info["measure_cols"]:
        y_col = col_info["measure_cols"][0]

    if chosen in {"column", "bar"}:
        return _build_bar_chart(df, x_col, y_col, chosen == "bar", opts, colors)
    if chosen in {"line", "area"}:
        return _build_line_area_chart(df, x_col, y_col, chosen == "area", opts, colors)
    if chosen in {"pie", "donut"}:
        return _build_pie_donut_chart(df, x_col, y_col, chosen == "donut", opts, colors)
    if chosen == "histogram":
        return _build_histogram(df, y_col or x_col, opts, colors)
    if chosen == "box":
        return _build_box_plot(df, x_col if (x_col and y_col and x_col != y_col) else None, y_col or x_col, opts, colors)
    if chosen == "scatter":
        return _build_scatter(df, x_col, y_col, color_col, opts, colors)

    return _empty_figure(f"Unsupported chart type: {chosen}", opts)


def _build_bar_chart(df, x_col, y_col, horizontal: bool, opts: ChartOptions, colors: list[str]) -> go.Figure:
    if not x_col or x_col not in df.columns:
        return _empty_figure("Select a valid category column.", opts)

    if y_col and y_col in df.columns and y_col != x_col:
        agg_df = group_aggregate(df, x_col, y_col, agg=opts.agg, top_n=opts.top_n, ascending=horizontal)
        if agg_df.empty:
            return _empty_figure("No valid data to plot for the selected columns.", opts)
        labels = agg_df[str(x_col)].astype(str)
        values = agg_df[opts.agg]
        metric_label = f"{opts.agg.title()} of {y_col}"
        title = f"{metric_label} by {x_col}"
    else:
        counts = df[x_col].dropna().astype(str).value_counts().head(opts.top_n)
        if counts.empty:
            return _empty_figure("No valid categories to count.", opts)
        if horizontal:
            counts = counts.iloc[::-1]
        labels = counts.index
        values = counts.values
        metric_label = "Count"
        title = f"Record count by {x_col}"

    text_vals = [f"{v:,.2f}" if isinstance(v, (float, np.floating)) and v % 1 else f"{int(v):,}" for v in values] if opts.show_values else None
    trace_kwargs = dict(
        marker=dict(color=colors[0], line=dict(width=0)),
        text=text_vals,
        textposition="outside" if opts.show_values else None,
        name=metric_label,
    )
    if horizontal:
        fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", **trace_kwargs))
        return _apply_common_layout(fig, title, opts, xaxis_title=metric_label, yaxis_title=str(x_col))
    fig = go.Figure(go.Bar(x=labels, y=values, **trace_kwargs))
    return _apply_common_layout(fig, title, opts, xaxis_title=str(x_col), yaxis_title=metric_label)


def _build_line_area_chart(df, x_col, y_col, is_area: bool, opts: ChartOptions, colors: list[str]) -> go.Figure:
    if not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure("Select valid X and numeric Y columns.", opts)

    parsed_dates = datetime_series(df[x_col])
    if parsed_dates.notna().mean() >= 0.7:
        trend = monthly_trend(df, x_col, y_col, agg=opts.agg)
        if trend.empty:
            return _empty_figure("No valid time-series rows available.", opts)
        x_vals = trend["period"]
        y_vals = trend[opts.agg]
        x_label = f"{x_col} (Month)"
        y_label = f"{opts.agg.title()} of {y_col}"
        title = f"Monthly {y_label}"
    else:
        grouped = group_aggregate(df, x_col, y_col, agg=opts.agg, top_n=max(opts.top_n, 20), ascending=False)
        if grouped.empty:
            return _empty_figure("No valid rows available.", opts)
        grouped = grouped.sort_values(str(x_col))
        x_vals = grouped[str(x_col)].astype(str)
        y_vals = grouped[opts.agg]
        x_label = str(x_col)
        y_label = f"{opts.agg.title()} of {y_col}"
        title = f"{y_label} across {x_col}"

    fill_mode = "tozeroy" if is_area else None
    fig = go.Figure(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines+markers+text" if opts.show_values else "lines+markers",
            text=[f"{v:,.1f}" for v in y_vals] if opts.show_values else None,
            textposition="top center" if opts.show_values else None,
            line=dict(color=colors[0], width=3),
            marker=dict(size=7, color=colors[0]),
            fill=fill_mode,
            name=y_label,
        )
    )
    return _apply_common_layout(fig, title, opts, xaxis_title=x_label, yaxis_title=y_label)


def _build_pie_donut_chart(df, label_col, value_col, is_donut: bool, opts: ChartOptions, colors: list[str]) -> go.Figure:
    if not label_col or label_col not in df.columns:
        return _empty_figure("Select a valid category column.", opts)

    max_slices = min(opts.top_n, 10)
    if value_col and value_col in df.columns and value_col != label_col:
        agg = opts.agg if opts.agg in {"sum", "count", "mean"} else "sum"
        agg_df = group_aggregate(df, label_col, value_col, agg=agg, top_n=max_slices)
        if agg_df.empty:
            return _empty_figure("No valid numeric values to chart.", opts)
        labels = agg_df[str(label_col)].astype(str)
        values = agg_df[agg].clip(lower=0)
        if float(values.sum()) == 0:
            return _empty_figure("All slice values are zero or negative.", opts)
        title = f"{agg.title()} of {value_col} share by {label_col}"
    else:
        counts = df[label_col].dropna().astype(str).value_counts()
        if counts.empty:
            return _empty_figure("No valid categories to chart.", opts)
        if len(counts) > max_slices:
            top = counts.head(max_slices - 1)
            other = pd.Series({"Other": int(counts.iloc[max_slices - 1 :].sum())})
            counts = pd.concat([top, other])
        labels = counts.index
        values = counts.values
        title = f"Share by {label_col}"

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.52 if is_donut else 0.0,
            marker=dict(colors=colors),
            textinfo="label+percent" if opts.show_values else "percent",
            hovertemplate="%{label}<br>Value: %{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
    )
    return _apply_common_layout(fig, title, opts)


def _build_histogram(df, col, opts: ChartOptions, colors: list[str]) -> go.Figure:
    if not col or col not in df.columns:
        return _empty_figure("Select a numeric column for histogram.", opts)
    vals = numeric_series(df[col]).dropna()
    if vals.empty:
        return _empty_figure(f"No numeric values available in '{col}'.", opts)

    fig = go.Figure(
        go.Histogram(
            x=vals,
            nbinsx=max(2, opts.bins),
            marker=dict(color=colors[0], line=dict(color="#FFFFFF", width=1)),
            name=str(col),
        )
    )
    return _apply_common_layout(fig, f"Distribution of {col}", opts, xaxis_title=str(col), yaxis_title="Frequency")


def _build_box_plot(df, group_col, value_col, opts: ChartOptions, colors: list[str]) -> go.Figure:
    if not value_col or value_col not in df.columns:
        return _empty_figure("Select a numeric column for box plot.", opts)
    vals = numeric_series(df[value_col])
    if vals.dropna().empty:
        return _empty_figure(f"No numeric values available in '{value_col}'.", opts)

    fig = go.Figure()
    if group_col and group_col in df.columns:
        top_groups = df[group_col].dropna().astype(str).value_counts().head(opts.top_n).index
        for idx, grp in enumerate(top_groups):
            mask = df[group_col].astype(str) == grp
            sub = vals[mask].dropna()
            if sub.empty:
                continue
            fig.add_trace(
                go.Box(
                    y=sub,
                    name=str(grp),
                    marker_color=colors[idx % len(colors)],
                    boxmean=True,
                )
            )
        title = f"{value_col} spread by {group_col}"
        x_title = str(group_col)
    else:
        fig.add_trace(
            go.Box(
                y=vals.dropna(),
                name=str(value_col),
                marker_color=colors[0],
                boxmean=True,
            )
        )
        title = f"{value_col} box plot (spread & outliers)"
        x_title = None

    return _apply_common_layout(fig, title, opts, xaxis_title=x_title, yaxis_title=str(value_col))


def _build_scatter(df, x_col, y_col, color_col, opts: ChartOptions, colors: list[str]) -> go.Figure:
    if not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure("Select two numeric columns for scatter plot.", opts)

    x_vals = numeric_series(df[x_col])
    y_vals = numeric_series(df[y_col])
    work = pd.DataFrame({"__x__": x_vals, "__y__": y_vals})
    if color_col and color_col in df.columns:
        work["__c__"] = df[color_col].astype(str)
    work = work.dropna(subset=["__x__", "__y__"])
    if work.empty:
        return _empty_figure("No valid numeric pairs available for scatter plot.", opts)

    fig = go.Figure()
    if "__c__" in work.columns:
        groups = work["__c__"].value_counts().head(8).index
        for idx, grp in enumerate(groups):
            sub = work[work["__c__"] == grp]
            fig.add_trace(
                go.Scatter(
                    x=sub["__x__"],
                    y=sub["__y__"],
                    mode="markers",
                    name=str(grp),
                    marker=dict(size=9, opacity=0.82, color=colors[idx % len(colors)]),
                )
            )
        title = f"{y_col} vs {x_col} (by {color_col})"
    else:
        fig.add_trace(
            go.Scatter(
                x=work["__x__"],
                y=work["__y__"],
                mode="markers",
                name=f"{y_col} vs {x_col}",
                marker=dict(size=9, opacity=0.82, color=colors[0]),
            )
        )
        title = f"{y_col} vs {x_col}"

    return _apply_common_layout(fig, title, opts, xaxis_title=str(x_col), yaxis_title=str(y_col))


def _build_heatmap(df: pd.DataFrame, schema: pd.DataFrame | None, opts: ChartOptions, colors: list[str]) -> go.Figure:
    corr_res = compute_correlations(df, schema=schema)
    matrix_key = "spearman_matrix" if opts.corr_method == "spearman" else "pearson_matrix"
    matrix = corr_res.get(matrix_key)
    if matrix is None or matrix.empty:
        return _empty_figure("At least two numeric measures are required for a correlation heatmap.", opts)

    z = matrix.to_numpy(dtype=float)
    text_labels = [[f"{val:.2f}" if np.isfinite(val) else "" for val in row] for row in z]
    method_label = "Spearman" if opts.corr_method == "spearman" else "Pearson"
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(matrix.columns),
            y=list(matrix.index),
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            reversescale=True,
            text=text_labels,
            texttemplate="%{text}",
            hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        )
    )
    return _apply_common_layout(fig, f"{method_label} correlation heatmap", opts)


def figure_to_html(fig: go.Figure, include_plotlyjs: bool = True, full_html: bool = True) -> str:
    """Render a Plotly figure to HTML (offline-ready when include_plotlyjs=True)."""
    return fig.to_html(
        include_plotlyjs=include_plotlyjs,
        full_html=full_html,
        config={"responsive": True, "displaylogo": False},
    )


def export_chart(fig: go.Figure, output_path: str | Path) -> Path:
    """Export a Plotly figure to HTML (always supported) or PNG/SVG/PDF (requires kaleido)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix in {".html", ".htm"}:
        path.write_text(figure_to_html(fig, include_plotlyjs=True, full_html=True), encoding="utf-8")
        return path

    if suffix in {".png", ".svg", ".pdf", ".jpeg", ".jpg", ".webp"}:
        try:
            fig.write_image(str(path), scale=2)
            return path
        except Exception as exc:
            raise RuntimeError(
                f"Static image export ({suffix}) requires the 'kaleido' package. "
                "Export as HTML instead, or install kaleido (`pip install kaleido`)."
            ) from exc

    raise ValueError(f"Unsupported export format: '{suffix}'. Use .html, .png, .svg, or .pdf.")
