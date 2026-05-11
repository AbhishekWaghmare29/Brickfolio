"""
Main analytics pipeline: connects all components.
Query → Context → Intent → Execute → Summarize → Format
Improved: multi-question orchestration, always-summarize, timeout protection.
"""
from __future__ import annotations
import hashlib
import signal
import time
from typing import Optional
import pandas as pd

from analytics.schema import SchemaIntelligence
from cache.query_cache import QueryCache
from llm.orchestrator import LLMOrchestrator
from memory.context import SemanticMemory, DataFrameSubsetCache, ContextSlot
from query_engine.executor import DataFrameQueryExecutor, QueryResult
from summarizer.formatter import (
    results_to_text, build_response, compute_confidence, generate_local_summary
)


class AnalyticsPipeline:
    """
    Central orchestrator for the full query pipeline.
    Connects all modules and ensures graceful degradation.
    """

    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.schema: Optional[SchemaIntelligence] = None
        self.executor: Optional[DataFrameQueryExecutor] = None
        self.memory = SemanticMemory()
        self.subset_cache = DataFrameSubsetCache()
        self.query_cache = QueryCache()
        self.llm = LLMOrchestrator()
        self._dataset_hash: str = ""

    def load_dataset(self, df: pd.DataFrame):
        """Load a new dataset and initialize all components."""
        self.df = df.copy()
        self.schema = SchemaIntelligence(self.df)
        self.executor = DataFrameQueryExecutor(self.df, self.schema)
        self._dataset_hash = hashlib.md5(pd.util.hash_pandas_object(df).values.tobytes()).hexdigest()[:16]
        self.memory.reset()
        self.subset_cache.clear()
        self.query_cache.clear()

    def is_ready(self) -> bool:
        return self.df is not None and self.schema is not None

    def process_query(self, query: str) -> dict:
        """
        Full query processing pipeline.
        Returns structured response dict.
        Never freezes — all LLM calls have timeouts and fallbacks.
        """
        start_ms = int(time.time() * 1000)

        if not self.is_ready():
            return self._error_response("No dataset loaded. Please upload a file first.", query)

        # 1. Check query cache
        cached = self.query_cache.get(query, self._dataset_hash)
        if cached:
            self.memory.increment_stat("cache_hits")
            cached["from_cache"] = True
            return cached

        debug_info = {"steps": [], "llm_calls": 0}

        try:
            # 2. Resolve context references
            context_meta = self.memory.resolve_reference(query)
            context_str = self.memory.get_compressed_context()
            debug_info["steps"].append("context_resolved")

            # 3. Parse query into plan(s) — LLM with rule-based fallback
            try:
                parse_result = self.llm.parse_query(
                    query, self.schema.schema_summary, context_str
                )
                debug_info["llm_calls"] += 1
                self.memory.increment_stat("llm_calls")
            except Exception as parse_err:
                # Rule-based fallback
                parse_result = self.llm._rule_based_parse(query)
                debug_info["parse_error"] = str(parse_err)

            debug_info["steps"].append("query_parsed")
            debug_info["sub_query_count"] = len(parse_result.get("sub_queries", []))

            # 4. Determine base dataframe (full or context subset)
            base_df = self._get_base_df(context_meta, parse_result)

            # 5. Execute each sub-query independently
            sub_results: list[tuple[str, QueryResult]] = []
            for sq in parse_result.get("sub_queries", []):
                try:
                    result = self._execute_with_fallback(sq, base_df)
                except Exception as exec_err:
                    result = QueryResult()
                    result.success = False
                    result.error = str(exec_err)
                    result.label = sq.get("question", "Query")

                sub_results.append((sq.get("question", query), result))

                # Update context memory after each filter
                if result.success and result.df is not None and sq.get("filters"):
                    subset_key = self.subset_cache.make_key(
                        {f["column"]: f["value"] for f in sq.get("filters", [])}
                    )
                    self.subset_cache.set(subset_key, result.df)
                    slot = ContextSlot(
                        slot_type="filter",
                        description=result.label,
                        filters={f["column"]: f["value"] for f in sq.get("filters", [])},
                        entities=parse_result.get("entities", {}),
                        row_count=len(result.df),
                        subset_key=subset_key,
                    )
                    self.memory.push(slot)

            debug_info["steps"].append("queries_executed")

            # 6. Generate summary — always produce one (LLM or local fallback)
            results_text = results_to_text(sub_results)
            try:
                summary = self.llm.summarize(query, results_text, context_str)
                debug_info["llm_calls"] += 1
            except Exception:
                summary = None

            if not summary:
                summary = generate_local_summary(query, sub_results)
            debug_info["steps"].append("summary_generated")

            # 7. Compute confidence
            used_ctx = context_meta.get("uses_reference", False)
            confidence = compute_confidence(
                [r for _, r in sub_results], used_llm=True, used_context=used_ctx
            )

            # 8. Build response
            elapsed = int(time.time() * 1000) - start_ms
            response = build_response(query, sub_results, summary, confidence, elapsed, debug_info)
            response["from_cache"] = False

            # 9. Cache successful responses
            if confidence > 0.5:
                self.query_cache.set(query, self._dataset_hash, response)
            self.memory.increment_stat("total_queries")

            return response

        except Exception as e:
            elapsed = int(time.time() * 1000) - start_ms
            return self._error_response(f"Pipeline error: {str(e)}", query, elapsed)

    def _get_base_df(self, context_meta: dict, parse_result: dict) -> pd.DataFrame:
        """Determine which DataFrame to start from."""
        if context_meta.get("uses_reference") and context_meta.get("subset_key"):
            cached_subset = self.subset_cache.get(context_meta["subset_key"])
            if cached_subset is not None and len(cached_subset) > 0:
                return cached_subset
        return self.df

    def _execute_with_fallback(self, plan: dict, base_df: pd.DataFrame) -> QueryResult:
        """Execute with retry and fallback."""
        result = self.executor.execute(plan, base_df)
        if not result.success:
            # Try generic filter as fallback
            fallback_plan = {"intent": "filter", "filters": plan.get("filters", [])}
            result = self.executor.execute(fallback_plan, base_df)
        return result

    def get_quick_stats(self) -> dict:
        """Return pre-computed quick stats for dashboard KPIs."""
        if not self.is_ready():
            return {}
        return self.schema.get_full_stats()

    def get_dataset_insights(self) -> str:
        """Return LLM-generated insights for the overview panel."""
        if not self.is_ready():
            return ""
        stats = self.schema.get_full_stats()
        return self.llm.get_insights(stats, self.schema.schema_summary)

    def _error_response(self, message: str, query: str, elapsed: int = 0) -> dict:
        return {
            "query": query,
            "summary": f"⚠️ {message}",
            "tables": [],
            "scalars": [],
            "confidence": 0.0,
            "confidence_badge": "🔴 Error",
            "execution_ms": elapsed,
            "debug": {"error": message},
            "from_cache": False,
        }

    @property
    def session_stats(self) -> dict:
        return {
            **self.memory.session_stats,
            "cache_hit_rate": f"{self.query_cache.hit_rate}%",
            "llm_status": self.llm.status,
            "dataset_rows": len(self.df) if self.df is not None else 0,
            "dataset_cols": len(self.df.columns) if self.df is not None else 0,
        }