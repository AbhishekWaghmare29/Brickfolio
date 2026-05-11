"""
DataFrame Intelligence Engine.
Auto-detects schema, normalizes columns, maps synonyms.
"""
from __future__ import annotations
import re
from difflib import SequenceMatcher
from typing import Optional
import pandas as pd
import numpy as np
from config.settings import COLUMN_SYNONYMS


class SchemaIntelligence:
    """
    Automatically detects schema, normalizes column names,
    and maps synonyms for fuzzy column resolution.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.original_columns = list(df.columns)
        self.column_map: dict[str, str] = {}   # canonical -> actual
        self.type_map: dict[str, str] = {}      # actual -> type
        self.numeric_cols: list[str] = []
        self.categorical_cols: list[str] = []
        self.date_cols: list[str] = []
        self._schema_summary: str = ""
        self._analyze()

    def _normalize(self, col: str) -> str:
        return re.sub(r"[^a-z0-9]", "", col.lower().strip())

    def _similarity(self, a: str, b: str) -> float:
        return SequenceMatcher(None, a, b).ratio()

    def _analyze(self):
        """Classify all columns by type."""
        for col in self.df.columns:
            col_norm = self._normalize(col)

            # Detect type
            if pd.api.types.is_numeric_dtype(self.df[col]):
                self.type_map[col] = "numeric"
                self.numeric_cols.append(col)
            elif pd.api.types.is_datetime64_any_dtype(self.df[col]):
                self.type_map[col] = "date"
                self.date_cols.append(col)
            else:
                # Try parse as date
                try:
                    pd.to_datetime(self.df[col].dropna().head(5))
                    self.type_map[col] = "date"
                    self.date_cols.append(col)
                except Exception:
                    self.type_map[col] = "categorical"
                    self.categorical_cols.append(col)

            # Map synonyms
            for canonical, synonyms in COLUMN_SYNONYMS.items():
                for syn in synonyms:
                    if self._similarity(col_norm, self._normalize(syn)) > 0.75:
                        self.column_map[canonical] = col
                        break

        self._build_summary()

    def _build_summary(self):
        """Build compact schema string for LLM context."""
        lines = [f"Dataset: {len(self.df)} rows × {len(self.df.columns)} columns"]
        lines.append(f"Numeric: {self.numeric_cols}")
        lines.append(f"Categorical: {self.categorical_cols[:10]}")
        if self.date_cols:
            lines.append(f"Date: {self.date_cols}")
        self._schema_summary = " | ".join(lines)

    def resolve(self, canonical: str) -> Optional[str]:
        """Resolve a canonical name (e.g., 'budget') to actual column name."""
        if canonical in self.column_map:
            return self.column_map[canonical]
        # Direct fuzzy match against actual columns
        best_score = 0
        best_col = None
        for col in self.df.columns:
            score = self._similarity(self._normalize(canonical), self._normalize(col))
            if score > best_score:
                best_score = score
                best_col = col
        return best_col if best_score > 0.6 else None

    def resolve_value(self, col: str, raw_value: str) -> Optional[str]:
        """Fuzzy match a value in a categorical column."""
        if col not in self.df.columns:
            return None
        unique_vals = self.df[col].dropna().unique()
        raw_norm = self._normalize(raw_value)
        best_score = 0
        best_val = None
        for val in unique_vals:
            score = self._similarity(raw_norm, self._normalize(str(val)))
            if score > best_score:
                best_score = score
                best_val = val
        return str(best_val) if best_score > 0.65 else None

    @property
    def schema_summary(self) -> str:
        return self._schema_summary

    def get_column_stats(self, col: str) -> dict:
        """Get quick stats for a column."""
        if col not in self.df.columns:
            return {}
        s = self.df[col]
        if self.type_map.get(col) == "numeric":
            return {
                "mean": round(float(s.mean()), 2),
                "median": round(float(s.median()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
                "std": round(float(s.std()), 2),
            }
        else:
            top = s.value_counts().head(5).to_dict()
            return {"top_values": {str(k): int(v) for k, v in top.items()}}

    def get_full_stats(self) -> dict:
        """Return dataset-wide stats for quick answers."""
        stats = {"row_count": len(self.df), "col_count": len(self.df.columns)}
        for col in self.numeric_cols[:5]:
            stats[col] = self.get_column_stats(col)
        for col in self.categorical_cols[:5]:
            stats[col] = self.get_column_stats(col)
        return stats
