"""
Test suite for DataMind AI platform.
Tests: query parsing, execution, context memory, confidence scoring.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import unittest

from analytics.schema import SchemaIntelligence
from query_engine.executor import DataFrameQueryExecutor
from memory.context import SemanticMemory, DataFrameSubsetCache, ContextSlot
from llm.orchestrator import LLMOrchestrator
from summarizer.formatter import compute_confidence
from cache.query_cache import QueryCache


def make_test_df(n=100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    locations = ["Pune", "Mumbai", "Bangalore", "Hyderabad", "Delhi"]
    prop_types = ["2BHK", "3BHK", "4BHK", "Studio", "Villa"]
    return pd.DataFrame({
        "Customer Name": [f"Customer_{i}" for i in range(n)],
        "Location": rng.choice(locations, n),
        "Property Type": rng.choice(prop_types, n),
        "Budget": rng.integers(40, 200, n).astype(float),
        "Intent": rng.choice(["High", "Medium", "Low"], n),
        "Possession": rng.choice(["Ready", "Under Construction"], n),
    })


class TestSchemaIntelligence(unittest.TestCase):

    def setUp(self):
        self.df = make_test_df()
        self.schema = SchemaIntelligence(self.df)

    def test_numeric_detection(self):
        self.assertIn("Budget", self.schema.numeric_cols)

    def test_categorical_detection(self):
        self.assertIn("Location", self.schema.categorical_cols)

    def test_synonym_resolution(self):
        col = self.schema.resolve("budget")
        self.assertEqual(col, "Budget")

    def test_fuzzy_value_resolution(self):
        val = self.schema.resolve_value("Location", "pune")
        self.assertEqual(val.lower(), "pune")

    def test_schema_summary_not_empty(self):
        self.assertTrue(len(self.schema.schema_summary) > 10)

    def test_column_stats_numeric(self):
        stats = self.schema.get_column_stats("Budget")
        self.assertIn("mean", stats)
        self.assertIn("max", stats)


class TestQueryExecutor(unittest.TestCase):

    def setUp(self):
        self.df = make_test_df(200)
        self.schema = SchemaIntelligence(self.df)
        self.executor = DataFrameQueryExecutor(self.df, self.schema)

    def test_count_all(self):
        plan = {"intent": "count", "filters": []}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        self.assertEqual(result.scalar, 200)

    def test_filter_location(self):
        plan = {"intent": "filter", "filters": [{"column": "location", "operator": "eq", "value": "Pune"}]}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        self.assertGreater(len(result.df), 0)
        self.assertTrue(all(result.df["Location"].str.lower() == "pune"))

    def test_aggregate_mean(self):
        plan = {"intent": "aggregate", "column": "budget", "aggregation": "mean", "filters": []}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.scalar)
        self.assertGreater(result.scalar, 0)

    def test_top_n(self):
        plan = {"intent": "top_n", "column": "budget", "n": 5, "filters": []}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        self.assertEqual(len(result.df), 5)
        # Verify sorted descending
        budgets = result.df["Budget"].tolist()
        self.assertEqual(budgets, sorted(budgets, reverse=True))

    def test_budget_above_filter(self):
        plan = {"intent": "count", "filters": [{"column": "budget", "operator": "gt", "value": 150}]}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        manual = len(self.df[self.df["Budget"] > 150])
        self.assertEqual(result.scalar, manual)

    def test_compare(self):
        plan = {
            "intent": "compare",
            "group_col": "location",
            "metric_col": "budget",
            "groups": ["Pune", "Mumbai"],
            "filters": [],
        }
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.df)
        self.assertLessEqual(len(result.df), 2)

    def test_distribution(self):
        plan = {"intent": "distribution", "column": "budget", "filters": []}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.df)

    def test_summary(self):
        plan = {"intent": "summary", "filters": []}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)

    def test_filter_bhk(self):
        plan = {"intent": "filter", "filters": [{"column": "property_type", "operator": "contains", "value": "3BHK"}]}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)

    def test_empty_filter_returns_empty(self):
        plan = {"intent": "filter", "filters": [{"column": "location", "operator": "eq", "value": "Nonexistent City"}]}
        result = self.executor.execute(plan)
        self.assertTrue(result.success)
        self.assertEqual(len(result.df), 0)

    def test_invalid_column_graceful(self):
        plan = {"intent": "aggregate", "column": "nonexistent_col", "aggregation": "mean", "filters": []}
        result = self.executor.execute(plan)
        # Should not raise, should fail gracefully
        self.assertFalse(result.success)


class TestSemanticMemory(unittest.TestCase):

    def test_push_and_retrieve(self):
        mem = SemanticMemory()
        slot = ContextSlot(
            slot_type="filter",
            description="Buyers from Pune",
            filters={"location": "Pune"},
            row_count=45,
            subset_key="location:Pune",
        )
        mem.push(slot)
        self.assertEqual(mem.get_active_subset_key(), "location:Pune")
        self.assertIn("Pune", mem.get_compressed_context())

    def test_reference_detection(self):
        mem = SemanticMemory()
        slot = ContextSlot("filter", "Pune buyers", filters={"location": "Pune"}, subset_key="loc:Pune")
        mem.push(slot)
        meta = mem.resolve_reference("Among them, who has highest budget?")
        self.assertTrue(meta["uses_reference"])

    def test_no_reference_detection(self):
        mem = SemanticMemory()
        meta = mem.resolve_reference("How many customers are in Bangalore?")
        self.assertFalse(meta["uses_reference"])

    def test_max_slots_eviction(self):
        mem = SemanticMemory(max_slots=3)
        for i in range(5):
            mem.push(ContextSlot("filter", f"Filter {i}", row_count=i))
        self.assertLessEqual(len(mem._slots), 3)

    def test_reset(self):
        mem = SemanticMemory()
        mem.push(ContextSlot("filter", "test", filters={"x": "y"}))
        mem.reset()
        self.assertEqual(len(mem._slots), 0)
        self.assertEqual(mem.active_filters, {})


class TestSubsetCache(unittest.TestCase):

    def test_set_get(self):
        cache = DataFrameSubsetCache()
        df = pd.DataFrame({"a": [1, 2, 3]})
        cache.set("test_key", df)
        result = cache.get("test_key")
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 3)

    def test_missing_key(self):
        cache = DataFrameSubsetCache()
        result = cache.get("nonexistent")
        self.assertIsNone(result)


class TestQueryCache(unittest.TestCase):

    def test_set_get(self):
        cache = QueryCache()
        cache.set("what is average budget", "dataset123", {"answer": 92.5})
        result = cache.get("what is average budget", "dataset123")
        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], 92.5)

    def test_case_insensitive(self):
        cache = QueryCache()
        cache.set("Average Budget", "ds1", {"v": 1})
        result = cache.get("average budget", "ds1")
        self.assertIsNotNone(result)

    def test_different_dataset_miss(self):
        cache = QueryCache()
        cache.set("query", "ds1", {"v": 1})
        result = cache.get("query", "ds2")
        self.assertIsNone(result)

    def test_hit_rate(self):
        cache = QueryCache()
        cache.set("q1", "ds1", {"v": 1})
        cache.get("q1", "ds1")  # hit
        cache.get("q2", "ds1")  # miss
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 1)


class TestRuleBasedParser(unittest.TestCase):

    def setUp(self):
        self.llm = LLMOrchestrator()

    def test_count_intent(self):
        plan = self.llm._rule_based_parse("How many customers have budget above 90 lakhs?")
        sqs = plan["sub_queries"]
        self.assertTrue(any(sq["intent"] == "count" for sq in sqs))

    def test_filter_intent(self):
        plan = self.llm._rule_based_parse("Show buyers from Pune looking for 3BHK")
        sqs = plan["sub_queries"]
        self.assertTrue(len(sqs) > 0)

    def test_aggregate_intent(self):
        plan = self.llm._rule_based_parse("What is the average budget?")
        sqs = plan["sub_queries"]
        self.assertTrue(any(sq["intent"] == "aggregate" for sq in sqs))

    def test_top_n_intent(self):
        plan = self.llm._rule_based_parse("Show top 5 premium buyers")
        sqs = plan["sub_queries"]
        self.assertTrue(any(sq["intent"] == "top_n" for sq in sqs))

    def test_multi_question_split(self):
        plan = self.llm._rule_based_parse(
            "Give me:\n1. Most preferred location\n2. Average budget\n3. Top 10 buyers"
        )
        self.assertGreater(len(plan["sub_queries"]), 1)

    def test_context_reference_detected(self):
        plan = self.llm._rule_based_parse("Among them, who has the highest budget?")
        self.assertTrue(plan["uses_context_reference"])


class TestConfidenceScoring(unittest.TestCase):

    def test_full_confidence(self):
        from query_engine.executor import QueryResult
        results = []
        for _ in range(3):
            r = QueryResult()
            r.success = True
            r.confidence = 1.0
            r.df = pd.DataFrame({"a": [1, 2]})
            results.append(r)
        score = compute_confidence(results, used_llm=True, used_context=False)
        self.assertGreaterEqual(score, 0.9)

    def test_empty_results_penalty(self):
        from query_engine.executor import QueryResult
        r = QueryResult()
        r.success = True
        r.confidence = 1.0
        r.df = pd.DataFrame()
        score = compute_confidence([r], used_llm=False, used_context=False)
        self.assertLess(score, 1.0)

    def test_zero_results(self):
        score = compute_confidence([], used_llm=False, used_context=False)
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
