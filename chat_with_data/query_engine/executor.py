"""
DataFrame Query Executor.
Converts structured query plans into Pandas operations.
All facts are computed here - NO hallucination possible.
"""
from __future__ import annotations
import re
from typing import Any, Optional
import numpy as np
import pandas as pd
from analytics.schema import SchemaIntelligence


class QueryResult:
    def __init__(self):
        self.success: bool = False
        self.df: Optional[pd.DataFrame] = None
        self.scalar: Any = None
        self.label: str = ""
        self.query_type: str = ""
        self.error: str = ""
        self.confidence: float = 1.0

    def __repr__(self):
        return f"QueryResult(success={self.success}, label={self.label!r}, rows={len(self.df) if self.df is not None else 'N/A'})"


class DataFrameQueryExecutor:
    """
    Executes structured query plans against a DataFrame.
    The single source of truth for all analytics.
    """

    def __init__(self, df: pd.DataFrame, schema: SchemaIntelligence):
        self.df = df
        self.schema = schema

    def execute(self, plan: dict, base_df: Optional[pd.DataFrame] = None) -> QueryResult:
        """Execute a query plan dict and return QueryResult."""
        result = QueryResult()
        df = base_df if base_df is not None else self.df

        try:
            intent = plan.get("intent", "unknown")
            result.query_type = intent

            if intent == "count":
                result = self._execute_count(df, plan)
            elif intent == "grouped_count":
                result = self._execute_grouped_count(df, plan)
            elif intent == "filter":
                result = self._execute_filter(df, plan)
            elif intent == "aggregate":
                result = self._execute_aggregate(df, plan)
            elif intent == "top_n":
                result = self._execute_top_n(df, plan)
            elif intent == "compare":
                result = self._execute_compare(df, plan)
            elif intent == "distribution":
                result = self._execute_distribution(df, plan)
            elif intent == "summary":
                result = self._execute_summary(df, plan)
            elif intent == "trend":
                result = self._execute_trend(df, plan)
            elif intent == "correlation":
                result = self._execute_correlation(df, plan)
            else:
                result = self._execute_generic(df, plan)

        except Exception as e:
            result.success = False
            result.error = str(e)
            result.confidence = 0.0

        return result

    def _apply_filters(self, df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
        """Apply a list of filter conditions."""
        for f in filters:
            col = self.schema.resolve(f.get("column", "")) or f.get("column", "")
            if col not in df.columns:
                continue
            op = f.get("operator", "eq")
            val = f.get("value")

            # Fuzzy value resolution for categoricals
            if df[col].dtype == object and isinstance(val, str):
                resolved = self.schema.resolve_value(col, val)
                if resolved:
                    val = resolved

            try:
                if op in ("eq", "=", "=="):
                    df = df[df[col].astype(str).str.lower() == str(val).lower()]
                elif op in ("ne", "!="):
                    df = df[df[col].astype(str).str.lower() != str(val).lower()]
                elif op in ("gt", ">"):
                    df = df[pd.to_numeric(df[col], errors="coerce") > float(val)]
                elif op in ("gte", ">="):
                    df = df[pd.to_numeric(df[col], errors="coerce") >= float(val)]
                elif op in ("lt", "<"):
                    df = df[pd.to_numeric(df[col], errors="coerce") < float(val)]
                elif op in ("lte", "<="):
                    df = df[pd.to_numeric(df[col], errors="coerce") <= float(val)]
                elif op == "contains":
                    df = df[df[col].astype(str).str.contains(str(val), case=False, na=False)]
                elif op == "in":
                    vals = [str(v).lower() for v in (val if isinstance(val, list) else [val])]
                    df = df[df[col].astype(str).str.lower().isin(vals)]
                elif op == "between":
                    lo, hi = float(val[0]), float(val[1])
                    df = df[(pd.to_numeric(df[col], errors="coerce") >= lo) &
                            (pd.to_numeric(df[col], errors="coerce") <= hi)]
            except Exception:
                pass
        return df

    def _execute_count(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        r.success = True
        r.scalar = len(filtered)
        r.df = filtered
        r.label = f"Count: {len(filtered)} records"
        r.confidence = 1.0
        return r

    def _execute_grouped_count(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        """Count records grouped by a categorical column, sorted descending — returns clear winner."""
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        grp_col = self.schema.resolve(plan.get("group_col", "")) or plan.get("group_col", "")

        if grp_col not in filtered.columns:
            return self._execute_count(filtered, plan)

        counts = (
            filtered.groupby(grp_col)
            .size()
            .reset_index(name="Customer Count")
            .sort_values("Customer Count", ascending=False)
            .reset_index(drop=True)
        )
        counts["Rank"] = counts.index + 1

        winner = counts.iloc[0][grp_col] if len(counts) > 0 else "N/A"
        winner_count = int(counts.iloc[0]["Customer Count"]) if len(counts) > 0 else 0

        r.success = True
        r.df = counts
        r.scalar = f"{winner} — {winner_count} customers"
        r.label = f"Location with most customers: {winner} ({winner_count} customers)"
        r.confidence = 1.0
        return r

    def _execute_filter(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        cols = plan.get("columns")
        if cols:
            actual_cols = [self.schema.resolve(c) or c for c in cols if (self.schema.resolve(c) or c) in df.columns]
            if actual_cols:
                filtered = filtered[actual_cols]
        r.success = True
        r.df = filtered.reset_index(drop=True)
        r.label = f"Filtered: {len(filtered)} records"
        r.confidence = 1.0
        return r

    def _execute_aggregate(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        col = self.schema.resolve(plan.get("column", "")) or plan.get("column", "")
        agg = plan.get("aggregation", "mean")
        group_by = plan.get("group_by")

        if col not in filtered.columns:
            r.error = f"Column '{col}' not found"
            return r

        numeric_col = pd.to_numeric(filtered[col], errors="coerce")

        if group_by:
            grp_col = self.schema.resolve(group_by) or group_by
            if grp_col in filtered.columns:
                if agg == "mean":
                    result_df = filtered.groupby(grp_col)[col].apply(
                        lambda x: pd.to_numeric(x, errors="coerce").mean()
                    ).reset_index()
                elif agg == "sum":
                    result_df = filtered.groupby(grp_col)[col].apply(
                        lambda x: pd.to_numeric(x, errors="coerce").sum()
                    ).reset_index()
                elif agg == "count":
                    result_df = filtered.groupby(grp_col)[col].count().reset_index()
                elif agg == "max":
                    result_df = filtered.groupby(grp_col)[col].apply(
                        lambda x: pd.to_numeric(x, errors="coerce").max()
                    ).reset_index()
                elif agg == "min":
                    result_df = filtered.groupby(grp_col)[col].apply(
                        lambda x: pd.to_numeric(x, errors="coerce").min()
                    ).reset_index()
                else:
                    result_df = filtered.groupby(grp_col)[col].apply(
                        lambda x: pd.to_numeric(x, errors="coerce").mean()
                    ).reset_index()
                result_df.columns = [grp_col, f"{agg}_{col}"]
                result_df = result_df.sort_values(f"{agg}_{col}", ascending=False)
                r.df = result_df
                r.label = f"{agg.title()} of {col} by {grp_col}"
            else:
                r.error = f"Group by column '{grp_col}' not found"
                return r
        else:
            if agg == "mean":
                val = numeric_col.mean()
            elif agg == "sum":
                val = numeric_col.sum()
            elif agg == "count":
                val = numeric_col.count()
            elif agg == "max":
                val = numeric_col.max()
            elif agg == "min":
                val = numeric_col.min()
            elif agg == "median":
                val = numeric_col.median()
            elif agg == "std":
                val = numeric_col.std()
            else:
                val = numeric_col.mean()

            r.scalar = round(float(val), 2) if not np.isnan(val) else 0
            r.label = f"{agg.title()} {col}: {r.scalar}"

        r.success = True
        r.confidence = 1.0
        return r

    def _execute_top_n(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        col = self.schema.resolve(plan.get("column", "")) or plan.get("column", "")
        n = plan.get("n", 10)
        ascending = plan.get("ascending", False)

        if col not in filtered.columns:
            r.error = f"Column '{col}' not found"
            return r

        filtered[col] = pd.to_numeric(filtered[col], errors="coerce")
        result = filtered.nlargest(n, col) if not ascending else filtered.nsmallest(n, col)
        r.success = True
        r.df = result.reset_index(drop=True)
        r.label = f"Top {n} by {col}"
        r.confidence = 1.0
        return r

    def _execute_compare(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        col = self.schema.resolve(plan.get("group_col", "")) or plan.get("group_col", "")
        metric_col = self.schema.resolve(plan.get("metric_col", "")) or plan.get("metric_col", "")
        groups = plan.get("groups", [])

        if col not in df.columns:
            r.error = f"Column '{col}' not found"
            return r

        frames = []
        for grp in groups:
            resolved_grp = self.schema.resolve_value(col, grp) or grp
            subset = df[df[col].astype(str).str.lower() == str(resolved_grp).lower()]
            if metric_col and metric_col in df.columns:
                num = pd.to_numeric(subset[metric_col], errors="coerce")
                frames.append({
                    "Group": resolved_grp,
                    "Count": len(subset),
                    f"Avg_{metric_col}": round(float(num.mean()), 2) if len(subset) > 0 else 0,
                    f"Max_{metric_col}": round(float(num.max()), 2) if len(subset) > 0 else 0,
                    f"Min_{metric_col}": round(float(num.min()), 2) if len(subset) > 0 else 0,
                })
            else:
                frames.append({"Group": resolved_grp, "Count": len(subset)})

        if not frames:
            r.error = "No matching groups found"
            return r

        r.success = True
        r.df = pd.DataFrame(frames)
        r.label = f"Comparison: {' vs '.join(groups)}"
        r.confidence = 0.95
        return r

    def _execute_distribution(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        col = self.schema.resolve(plan.get("column", "")) or plan.get("column", "")

        if col not in filtered.columns:
            # Try to find a reasonable column
            if self.schema.categorical_cols:
                col = self.schema.categorical_cols[0]
            else:
                r.error = f"Column '{col}' not found"
                return r

        if self.schema.type_map.get(col) == "numeric":
            num = pd.to_numeric(filtered[col], errors="coerce").dropna()
            bins = plan.get("bins", 10)
            counts, edges = np.histogram(num, bins=bins)
            labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}" for i in range(len(edges)-1)]
            r.df = pd.DataFrame({"Range": labels, "Count": counts})
            r.label = f"Distribution of {col}"
        else:
            vc = filtered[col].value_counts().reset_index()
            vc.columns = [col, "Count"]
            vc["Percentage"] = (vc["Count"] / len(filtered) * 100).round(1).astype(str) + "%"
            top = vc.head(20)
            r.df = top
            r.label = f"Most preferred {col}: {vc.iloc[0][col]} ({vc.iloc[0]['Count']} buyers)"
            if len(vc) > 0:
                r.scalar = f"{vc.iloc[0][col]} ({vc.iloc[0]['Count']} records, {vc.iloc[0]['Percentage']})"

        r.success = True
        r.confidence = 1.0
        return r

    def _execute_summary(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        stats = {}

        for col in self.schema.numeric_cols:
            num = pd.to_numeric(filtered[col], errors="coerce")
            stats[col] = {
                "mean": round(float(num.mean()), 2),
                "median": round(float(num.median()), 2),
                "min": round(float(num.min()), 2),
                "max": round(float(num.max()), 2),
                "count": int(num.count()),
            }

        for col in self.schema.categorical_cols[:5]:
            top = filtered[col].value_counts().head(3)
            stats[col] = {"top_values": top.to_dict()}

        stats["total_records"] = len(filtered)

        # Build summary df
        rows = [{"Metric": k, "Value": str(v)} for k, v in stats.items() if not isinstance(v, dict)]
        r.success = True
        r.df = filtered.reset_index(drop=True)
        r.scalar = stats
        r.label = f"Summary of {len(filtered)} records"
        r.confidence = 1.0
        return r

    def _execute_trend(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        date_col = self.schema.resolve("date") or (self.schema.date_cols[0] if self.schema.date_cols else None)
        metric_col = self.schema.resolve(plan.get("column", "")) or plan.get("column", "")

        if not date_col or date_col not in df.columns:
            r.error = "No date column found for trend analysis"
            return r

        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col])

        if metric_col and metric_col in df.columns:
            df[metric_col] = pd.to_numeric(df[metric_col], errors="coerce")
            trend = df.groupby(df[date_col].dt.to_period("M"))[metric_col].mean().reset_index()
            trend.columns = ["Period", f"Avg_{metric_col}"]
        else:
            trend = df.groupby(df[date_col].dt.to_period("M")).size().reset_index(name="Count")

        trend["Period"] = trend["Period"].astype(str)
        r.success = True
        r.df = trend
        r.label = f"Trend over time"
        r.confidence = 0.9
        return r

    def _execute_correlation(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        r = QueryResult()
        if len(self.schema.numeric_cols) < 2:
            r.error = "Not enough numeric columns for correlation"
            return r

        num_df = df[self.schema.numeric_cols].apply(pd.to_numeric, errors="coerce")
        corr = num_df.corr().round(3)
        r.success = True
        r.df = corr.reset_index()
        r.label = "Correlation matrix"
        r.confidence = 1.0
        return r

    def _execute_generic(self, df: pd.DataFrame, plan: dict) -> QueryResult:
        """Fallback: apply filters and return top records."""
        r = QueryResult()
        filtered = self._apply_filters(df, plan.get("filters", []))
        r.success = True
        r.df = filtered.head(50).reset_index(drop=True)
        r.label = f"Results: {len(filtered)} matching records (showing top 50)"
        r.confidence = 0.7
        return r