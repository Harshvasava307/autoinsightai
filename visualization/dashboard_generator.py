"""Interactive multi-chart business analytics dashboard generator (Plotly HTML)."""

from __future__ import annotations

from dataclasses import dataclass, field
import html
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from engines._utils import identify_columns, numeric_series
from engines.analysis_engine import AnalysisResult, run_full_analysis
from visualization.chart_generator import ChartOptions, create_chart


@dataclass
class DashboardResult:
    """Container for a generated multi-chart dashboard and its HTML output."""

    dataset_name: str
    row_count: int
    active_filters: dict[str, str]
    kpis: list[dict[str, str]]
    charts: list[tuple[str, go.Figure]]
    html_content: str
    highlights: list[str] = field(default_factory=list)


def _format_kpi_value(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:,.2f}M"
    if abs(val) >= 1_000:
        return f"{val:,.0f}"
    return f"{val:,.2f}"


def apply_filters(df: pd.DataFrame, filters: dict[str, str] | None = None) -> pd.DataFrame:
    """Apply equality filters ({column: value}) without mutating the source DataFrame."""
    if not filters:
        return df
    filtered = df
    for col, val in filters.items():
        if col in filtered.columns and val not in ("", "All", None):
            filtered = filtered[filtered[col].astype(str) == str(val)]
    return filtered


def _compute_kpis(df: pd.DataFrame, col_info: dict) -> list[dict[str, str]]:
    kpis = [{"label": "Records", "value": f"{len(df):,}", "sub": f"{len(df.columns)} columns"}]
    if df.empty:
        return kpis

    if col_info["revenue_cols"]:
        rev_col = col_info["revenue_cols"][0]
        total_rev = float(numeric_series(df[rev_col]).dropna().sum())
        kpis.append({"label": f"Total {rev_col}", "value": _format_kpi_value(total_rev), "sub": "Sum"})
    if col_info["price_cols"]:
        p_col = col_info["price_cols"][0]
        avg_p = float(numeric_series(df[p_col]).dropna().mean())
        if pd.notna(avg_p):
            kpis.append({"label": f"Avg {p_col}", "value": _format_kpi_value(avg_p), "sub": "Mean"})
    if col_info["quantity_cols"]:
        q_col = col_info["quantity_cols"][0]
        total_q = float(numeric_series(df[q_col]).dropna().sum())
        kpis.append({"label": f"Total {q_col}", "value": _format_kpi_value(total_q), "sub": "Units"})

    # Fill up to 4 KPI cards using remaining measures if needed.
    used_labels = {k["label"] for k in kpis}
    for col in col_info["measure_cols"]:
        if len(kpis) >= 4:
            break
        label = f"Total {col}"
        if label in used_labels or f"Avg {col}" in used_labels:
            continue
        vals = numeric_series(df[col]).dropna()
        if not vals.empty:
            kpis.append({"label": label, "value": _format_kpi_value(float(vals.sum())), "sub": "Sum"})
            used_labels.add(label)

    return kpis[:4]


def _select_dashboard_charts(
    df: pd.DataFrame,
    schema: pd.DataFrame,
    col_info: dict,
    palette: str,
    template: str,
) -> list[tuple[str, go.Figure]]:
    """Automatically choose a balanced set of up to 6 business charts."""
    charts: list[tuple[str, go.Figure]] = []
    measures = col_info["measure_cols"]
    entities = col_info["entity_cols"]
    dates = col_info["datetime_cols"]
    rev = col_info["revenue_cols"]
    price = col_info["price_cols"]
    qty = col_info["quantity_cols"]
    locs = col_info["location_cols"]
    cats = col_info["category_cols"]
    role_entities = col_info["entity_role_cols"]

    primary_measure = (rev + measures)[0] if (rev or measures) else None
    price_measure = price[0] if price else (measures[1] if len(measures) >= 2 else primary_measure)
    qty_measure = qty[0] if qty else primary_measure

    def _opts(title: str, agg: str = "sum", height: int = 380, show_legend: bool = True, **extra) -> ChartOptions:
        return ChartOptions(
            title=title,
            palette=palette,
            template=template,
            agg=agg,
            show_legend=show_legend,
            height=height,
            **extra,
        )

    # 1. Sales / Measure by Location (or primary entity) — Column chart
    if primary_measure and (locs or entities):
        grp = locs[0] if locs else entities[0]
        fig = create_chart(df, "column", x_col=grp, y_col=primary_measure, schema=schema,
                           options=_opts(f"Total {primary_measure} by {grp}", agg="sum", show_legend=False))
        charts.append((f"Total {primary_measure} by {grp}", fig))

    # 2. Trend over time — Area/Line chart
    if dates and primary_measure:
        fig = create_chart(df, "area", x_col=dates[0], y_col=primary_measure, schema=schema,
                           options=_opts(f"Monthly {primary_measure} Trend", agg="sum", show_legend=False))
        charts.append((f"Monthly {primary_measure} Trend", fig))

    # 3. Category share — Donut chart
    if primary_measure and (cats or len(entities) >= 2):
        grp = cats[0] if cats else entities[1]
        agg = "mean" if grp in cats and primary_measure == price_measure and not rev else "sum"
        fig = create_chart(df, "donut", x_col=grp, y_col=primary_measure, schema=schema,
                           options=_opts(f"{primary_measure} Share by {grp}", agg=agg, show_values=True))
        charts.append((f"{primary_measure} Share by {grp}", fig))

    # 4. Top products / entities — Horizontal bar chart
    if qty_measure and (role_entities or entities):
        grp = role_entities[0] if role_entities else entities[0]
        fig = create_chart(df, "bar", x_col=grp, y_col=qty_measure, schema=schema,
                           options=_opts(f"Top {grp} by {qty_measure}", agg="sum", show_legend=False))
        charts.append((f"Top {grp} by {qty_measure}", fig))

    # 5. Distribution / Outlier spread — Box plot or Histogram
    if price_measure:
        box_group = cats[0] if cats else None
        if box_group:
            fig = create_chart(df, "box", x_col=box_group, y_col=price_measure, schema=schema,
                               options=_opts(f"{price_measure} Spread & Outliers by {box_group}", show_legend=False))
            charts.append((f"{price_measure} Spread by {box_group}", fig))
        else:
            fig = create_chart(df, "histogram", y_col=price_measure, schema=schema,
                               options=_opts(f"Distribution of {price_measure}", show_legend=False))
            charts.append((f"Distribution of {price_measure}", fig))

    # 6. Correlation heatmap (or scatter if exactly 2 measures)
    if len(measures) >= 2:
        if len(measures) == 2:
            fig = create_chart(df, "scatter", x_col=measures[1], y_col=measures[0],
                               color_col=cats[0] if cats else None, schema=schema,
                               options=_opts(f"{measures[0]} vs {measures[1]}"))
            charts.append((f"{measures[0]} vs {measures[1]}", fig))
        else:
            fig = create_chart(df, "heatmap", schema=schema,
                               options=_opts("Correlation Heatmap", show_legend=False))
            charts.append(("Correlation Heatmap", fig))

    # Fallback for purely categorical datasets
    if not charts and col_info["categorical_cols"]:
        cat = col_info["categorical_cols"][0]
        charts.append((f"Records by {cat}", create_chart(df, "bar", x_col=cat, schema=schema, options=_opts(f"Records by {cat}", show_legend=False))))
        charts.append((f"Share by {cat}", create_chart(df, "donut", x_col=cat, schema=schema, options=_opts(f"Share by {cat}", show_values=True))))

    return charts[:6]


def build_dashboard(
    df: pd.DataFrame,
    dataset_name: str = "Dataset",
    analysis_result: AnalysisResult | None = None,
    filters: dict[str, str] | None = None,
    palette: str = "AutoInsight Blue",
    template: str = "plotly_white",
) -> DashboardResult:
    """Build a responsive, offline-ready interactive HTML dashboard from a dataset."""
    active_filters = {k: v for k, v in (filters or {}).items() if v not in ("", "All", None)}
    filtered_df = apply_filters(df, active_filters)

    if analysis_result is not None and not active_filters:
        result = analysis_result
    else:
        result = run_full_analysis(filtered_df, dataset_name=dataset_name)

    col_info = result.column_groups
    kpis = _compute_kpis(filtered_df, col_info)
    charts = _select_dashboard_charts(filtered_df, result.schema, col_info, palette, template)
    html_content = _render_dashboard_html(
        dataset_name=dataset_name,
        row_count=len(filtered_df),
        total_rows=len(df),
        active_filters=active_filters,
        kpis=kpis,
        charts=charts,
        highlights=result.highlights[:5],
        is_dark=(template == "plotly_dark"),
    )
    return DashboardResult(
        dataset_name=dataset_name,
        row_count=int(len(filtered_df)),
        active_filters=active_filters,
        kpis=kpis,
        charts=charts,
        html_content=html_content,
        highlights=result.highlights[:5],
    )


def _render_dashboard_html(
    dataset_name: str,
    row_count: int,
    total_rows: int,
    active_filters: dict[str, str],
    kpis: list[dict[str, str]],
    charts: list[tuple[str, go.Figure]],
    highlights: list[str],
    is_dark: bool,
) -> str:
    bg = "#0B1120" if is_dark else "#F4F6FA"
    card_bg = "#111827" if is_dark else "#FFFFFF"
    text = "#F3F4F6" if is_dark else "#172033"
    muted = "#9CA3AF" if is_dark else "#64748B"
    border = "#1F2937" if is_dark else "#DCE2EC"
    accent = "#3B82F6" if is_dark else "#2457D6"
    chip_bg = "#1E293B" if is_dark else "#E9EFFB"

    filter_note = ""
    if active_filters:
        chips = " ".join(
            f'<span class="chip">{html.escape(k)} = {html.escape(v)}</span>'
            for k, v in active_filters.items()
        )
        filter_note = f'<div class="filters">Active filters ({row_count:,} of {total_rows:,} rows): {chips}</div>'

    kpi_html = "".join(
        f'<div class="kpi">'
        f'<div class="kpi-label">{html.escape(k["label"])}</div>'
        f'<div class="kpi-value">{html.escape(k["value"])}</div>'
        f'<div class="kpi-sub">{html.escape(k["sub"])}</div>'
        f'</div>'
        for k in kpis
    )

    chart_blocks = []
    for _, fig in charts:
        div_html = fig.to_html(
            include_plotlyjs=False,
            full_html=False,
            config={"responsive": True, "displaylogo": False},
        )
        chart_blocks.append(f'<div class="card">{div_html}</div>')

    if not chart_blocks:
        chart_blocks.append('<div class="card empty">No charts could be generated for the current filter selection.</div>')

    highlights_html = ""
    if highlights:
        items = "".join(f"<li>{html.escape(h)}</li>" for h in highlights)
        highlights_html = f'<section class="insights"><h3>Key Automated Insights</h3><ul>{items}</ul></section>'

    plotly_js = get_plotlyjs()
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(dataset_name)} — AutoInsight AI Dashboard</title>
<script type="text/javascript">{plotly_js}</script>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 18px 20px 28px;
    background: {bg}; color: {text};
    font-family: 'Segoe UI', Arial, sans-serif;
  }}
  header {{
    display: flex; justify-content: space-between; align-items: baseline;
    flex-wrap: wrap; gap: 8px; margin-bottom: 12px;
  }}
  h1 {{ margin: 0; font-size: 20px; font-weight: 700; }}
  .meta {{ color: {muted}; font-size: 12px; }}
  .filters {{
    margin-bottom: 14px; font-size: 12px; color: {muted};
    display: flex; align-items: center; flex-wrap: wrap; gap: 6px;
  }}
  .chip {{
    background: {chip_bg}; color: {accent};
    border: 1px solid {border}; border-radius: 999px;
    padding: 2px 10px; font-weight: 600;
  }}
  .kpis {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 12px; margin-bottom: 16px;
  }}
  .kpi {{
    background: {card_bg}; border: 1px solid {border};
    border-radius: 10px; padding: 14px 16px;
  }}
  .kpi-label {{ font-size: 11px; color: {muted}; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-value {{ font-size: 24px; font-weight: 700; margin: 4px 0 2px; color: {accent}; }}
  .kpi-sub {{ font-size: 11px; color: {muted}; }}
  .grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 14px;
  }}
  .card {{
    background: {card_bg}; border: 1px solid {border};
    border-radius: 10px; padding: 8px 10px; overflow: hidden;
  }}
  .empty {{ padding: 36px; text-align: center; color: {muted}; }}
  .insights {{
    margin-top: 16px; background: {card_bg}; border: 1px solid {border};
    border-radius: 10px; padding: 12px 18px;
  }}
  .insights h3 {{ margin: 0 0 8px; font-size: 13px; color: {accent}; }}
  .insights ul {{ margin: 0; padding-left: 18px; font-size: 13px; line-height: 1.55; }}
</style>
</head>
<body>
  <header>
    <h1>{html.escape(dataset_name)} — Interactive Dashboard</h1>
    <div class="meta">{row_count:,} rows · {len(charts)} visualization(s) · AutoInsight AI Phase 4</div>
  </header>
  {filter_note}
  <section class="kpis">{kpi_html}</section>
  <section class="grid">{''.join(chart_blocks)}</section>
  {highlights_html}
</body>
</html>"""


def export_dashboard(dashboard: DashboardResult, output_path: str | Path) -> Path:
    """Save the interactive multi-chart dashboard as a standalone offline HTML file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dashboard.html_content, encoding="utf-8")
    return path
