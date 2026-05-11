"""
Response formatting, confidence scoring, and structured output generation.
"""
from __future__ import annotations
import math
from typing import Any, Optional
import pandas as pd
from query_engine.executor import QueryResult


def format_number(val: Any, prefix: str = "₹", suffix: str = "L") -> str:
    """Format numeric values for display."""
    try:
        n = float(val)
        if n >= 100:
            return f"{prefix}{n/100:.2f} Cr"
        return f"{prefix}{n:.2f} {suffix}"
    except Exception:
        return str(val)


def compute_confidence(results: list[QueryResult], used_llm: bool, used_context: bool) -> float:
    """Compute overall confidence score based on result quality."""
    if not results:
        return 0.0

    base = sum(r.confidence for r in results) / len(results)

    # Penalty for empty results
    empty_penalty = sum(1 for r in results if r.df is not None and len(r.df) == 0) * 0.1
    # Bonus for data-grounded results
    data_bonus = 0.05 if all(r.success for r in results) else 0
    # Context usage adds slight uncertainty
    context_penalty = 0.03 if used_context else 0

    score = base + data_bonus - empty_penalty - context_penalty
    return round(min(max(score, 0.0), 1.0), 2)


def results_to_text(results: list[tuple[str, QueryResult]]) -> str:
    """Convert QueryResult objects to compact text for LLM summarization."""
    parts = []
    for question, result in results:
        parts.append(f"Q: {question}")
        if not result.success:
            parts.append(f"A: Error — {result.error}")
        elif result.scalar is not None and not isinstance(result.scalar, dict):
            parts.append(f"A: {result.scalar}")
        elif result.label and result.df is not None and not result.df.empty:
            # Include the label which may contain "most preferred X: Y"
            parts.append(f"A: {result.label}")
            # Show top 5 rows for context
            df = result.df.head(5)
            parts.append(df.to_string(index=False, max_rows=5, max_colwidth=25))
        elif result.df is not None and not result.df.empty:
            df = result.df.head(5)
            parts.append(df.to_string(index=False, max_rows=5, max_colwidth=25))
        else:
            parts.append("A: No data found")
        parts.append("")
    return "\n".join(parts)


def build_response(
    query: str,
    results: list[tuple[str, QueryResult]],
    summary: str,
    confidence: float,
    execution_ms: int,
    debug_info: Optional[dict] = None,
) -> dict:
    """Build the final structured response dict."""

    # Collect tables and scalars
    tables = []
    scalars = []

    for question, result in results:
        if result.df is not None and not result.df.empty:
            tables.append({"label": result.label or question, "df": result.df})
        if result.scalar is not None and not isinstance(result.scalar, dict):
            scalars.append({"label": result.label or question, "value": result.scalar})

    # Confidence badge
    if confidence >= 0.9:
        conf_badge = f"🟢 {int(confidence * 100)}% (Data-grounded)"
    elif confidence >= 0.7:
        conf_badge = f"🟡 {int(confidence * 100)}% (High confidence)"
    else:
        conf_badge = f"🟠 {int(confidence * 100)}% (Moderate confidence)"

    return {
        "query": query,
        "summary": summary,
        "tables": tables,
        "scalars": scalars,
        "confidence": confidence,
        "confidence_badge": conf_badge,
        "execution_ms": execution_ms,
        "debug": debug_info or {},
    }


def generate_local_summary(query: str, results: list[tuple[str, QueryResult]]) -> str:
    """Generate a local summary without LLM (fallback)."""
    lines = [f"**Results for:** {query}\n"]
    for question, result in results:
        if result.label:
            lines.append(f"• **{result.label}**")
        if result.scalar is not None and not isinstance(result.scalar, dict):
            lines.append(f"  → {result.scalar}")
        elif result.df is not None and not result.df.empty:
            lines.append(f"  → {len(result.df)} records found")
            if len(result.df.columns) <= 3:
                preview = result.df.head(5).to_string(index=False)
                lines.append(f"```\n{preview}\n```")
    return "\n".join(lines)