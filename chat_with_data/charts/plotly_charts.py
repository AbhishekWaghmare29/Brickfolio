"""
Interactive Plotly chart generators for analytics dashboard.
All charts use dark theme for enterprise look.
"""
from __future__ import annotations
from typing import Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from config.settings import ui_config

TEMPLATE = ui_config.chart_template
ACCENT = ui_config.accent_color
SECONDARY = ui_config.secondary_color

_PALETTE = [
    "#6C63FF", "#00D4FF", "#FF6B6B", "#FFD740", "#00E676",
    "#FF8A65", "#B39DDB", "#4FC3F7", "#A5D6A7", "#FFAB91",
]


def chart_distribution(df: pd.DataFrame, col: str, title: str = "") -> Optional[go.Figure]:
    """Bar chart for value distributions."""
    if df is None or df.empty or col not in df.columns:
        return None
    try:
        fig = px.bar(
            df, x=df.columns[0], y=df.columns[1],
            title=title or f"Distribution: {col}",
            template=TEMPLATE,
            color_discrete_sequence=[ACCENT],
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Mono, monospace", color="#E0E0E0"),
            title_font_size=14,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        fig.update_traces(marker_line_width=0)
        return fig
    except Exception:
        return None


def chart_top_n(df: pd.DataFrame, x_col: str, y_col: str, title: str = "") -> Optional[go.Figure]:
    """Horizontal bar for top-N rankings."""
    if df is None or df.empty:
        return None
    try:
        df_plot = df.sort_values(y_col, ascending=True).tail(15)
        fig = go.Figure(go.Bar(
            x=df_plot[y_col],
            y=df_plot[x_col].astype(str),
            orientation="h",
            marker=dict(
                color=df_plot[y_col],
                colorscale=[[0, "#1E1E2E"], [1, ACCENT]],
                line=dict(width=0),
            ),
            text=df_plot[y_col].round(2),
            textposition="outside",
        ))
        fig.update_layout(
            title=title or f"Top {len(df_plot)} Rankings",
            template=TEMPLATE,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Mono, monospace", color="#E0E0E0"),
            height=max(300, len(df_plot) * 30),
            margin=dict(l=20, r=60, t=40, b=20),
        )
        return fig
    except Exception:
        return None


def chart_comparison(df: pd.DataFrame, group_col: str, metric_col: str, title: str = "") -> Optional[go.Figure]:
    """Grouped bar chart for comparisons."""
    if df is None or df.empty:
        return None
    try:
        fig = px.bar(
            df, x=group_col, y=metric_col,
            color=group_col,
            title=title or "Comparison",
            template=TEMPLATE,
            color_discrete_sequence=_PALETTE,
            text=metric_col,
        )
        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Mono, monospace", color="#E0E0E0"),
            showlegend=False,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        return fig
    except Exception:
        return None


def chart_pie(df: pd.DataFrame, names_col: str, values_col: str, title: str = "") -> Optional[go.Figure]:
    """Donut chart for categorical breakdown."""
    if df is None or df.empty:
        return None
    try:
        fig = go.Figure(go.Pie(
            labels=df[names_col].astype(str),
            values=df[values_col],
            hole=0.55,
            marker=dict(colors=_PALETTE, line=dict(color="#0A0A0F", width=2)),
            textfont=dict(size=12),
        ))
        fig.update_layout(
            title=title,
            template=TEMPLATE,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Mono, monospace", color="#E0E0E0"),
            margin=dict(l=20, r=20, t=40, b=20),
            legend=dict(orientation="v", x=1.0, y=0.5),
        )
        return fig
    except Exception:
        return None


def chart_trend(df: pd.DataFrame, x_col: str, y_col: str, title: str = "") -> Optional[go.Figure]:
    """Line chart for trend analysis."""
    if df is None or df.empty:
        return None
    try:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df[x_col].astype(str),
            y=df[y_col],
            mode="lines+markers",
            line=dict(color=ACCENT, width=2.5),
            marker=dict(size=6, color=SECONDARY),
            fill="tozeroy",
            fillcolor=f"rgba(108,99,255,0.15)",
            name=y_col,
        ))
        fig.update_layout(
            title=title or "Trend Over Time",
            template=TEMPLATE,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Mono, monospace", color="#E0E0E0"),
            margin=dict(l=20, r=20, t=40, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        )
        return fig
    except Exception:
        return None


def chart_scatter(df: pd.DataFrame, x_col: str, y_col: str,
                  color_col: Optional[str] = None, title: str = "") -> Optional[go.Figure]:
    """Scatter plot with optional color grouping."""
    if df is None or df.empty:
        return None
    try:
        fig = px.scatter(
            df, x=x_col, y=y_col, color=color_col,
            title=title or f"{x_col} vs {y_col}",
            template=TEMPLATE,
            color_discrete_sequence=_PALETTE,
            opacity=0.75,
        )
        fig.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="IBM Plex Mono, monospace", color="#E0E0E0"),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        return fig
    except Exception:
        return None


def auto_chart(df: pd.DataFrame, schema, result_label: str = "") -> Optional[go.Figure]:
    """Automatically pick the best chart type based on data shape."""
    if df is None or df.empty:
        return None

    cols = list(df.columns)
    n_cols = len(cols)
    n_rows = len(df)

    try:
        # 2-col: categorical + numeric → bar
        if n_cols == 2:
            c0_type = "num" if pd.api.types.is_numeric_dtype(df[cols[0]]) else "cat"
            c1_type = "num" if pd.api.types.is_numeric_dtype(df[cols[1]]) else "cat"

            if c0_type == "cat" and c1_type == "num":
                if n_rows <= 6:
                    return chart_pie(df, cols[0], cols[1], result_label)
                return chart_comparison(df, cols[0], cols[1], result_label)
            elif c0_type == "num" and c1_type == "num":
                return chart_scatter(df, cols[0], cols[1], title=result_label)
            elif c0_type == "cat" and c1_type == "cat":
                vc = df[cols[0]].value_counts().reset_index()
                vc.columns = [cols[0], "Count"]
                return chart_distribution(vc, cols[0], result_label)

        # 1-col numeric → histogram-like
        if n_cols == 1 and pd.api.types.is_numeric_dtype(df[cols[0]]):
            vc = df[cols[0]].value_counts().sort_index().reset_index()
            vc.columns = [cols[0], "Count"]
            return chart_distribution(vc, cols[0], result_label)

        # Multi-col: show first numeric column distribution
        num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        cat_cols = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
        if num_cols and cat_cols:
            return chart_comparison(df[[cat_cols[0], num_cols[0]]].dropna(),
                                    cat_cols[0], num_cols[0], result_label)

    except Exception:
        pass

    return None
