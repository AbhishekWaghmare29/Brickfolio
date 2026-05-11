"""
Dual LLM Architecture: Gemini for intent/entity parsing, OpenAI for summaries.
Both are optional - system degrades gracefully if either is unavailable.
Improved: multi-intent detection, better query decomposition, timeout protection,
retry logic, and always-available local fallback summaries.
"""
from __future__ import annotations
import json
import re
import time
from typing import Optional
import requests
from config.settings import llm_config


def _clean_json(text: str) -> str:
    """Strip markdown fences and extract JSON."""
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def _safe_json_parse(text: str) -> Optional[dict]:
    try:
        return json.loads(_clean_json(text))
    except Exception:
        return None


class GeminiClient:
    """Handles intent classification, entity extraction, query decomposition."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self):
        self.api_key = llm_config.gemini_api_key
        self.model = llm_config.gemini_model
        self.available = bool(self.api_key)

    def _call(self, prompt: str, max_retries: int = 2) -> Optional[str]:
        if not self.available:
            return None
        url = f"{self.BASE_URL}/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.05,
                "maxOutputTokens": 800,
            }
        }
        for attempt in range(max_retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=llm_config.timeout_seconds)
                resp.raise_for_status()
                data = resp.json()
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except requests.exceptions.Timeout:
                if attempt == max_retries:
                    return None
                time.sleep(1)
            except Exception:
                return None
        return None

    def parse_query(self, query: str, schema_summary: str, context: str) -> Optional[dict]:
        """
        Parse user query into structured plan(s).
        Strongly focused on splitting multi-intent queries.
        """
        prompt = f"""You are a data query parser for a real-estate customer dataset.
Parse the user query into structured JSON sub-queries.

Schema: {schema_summary}
Context: {context}
Query: {query}

CRITICAL RULES:
1. If the query contains MULTIPLE questions (bullet points, numbered lists, "and", commas joining distinct questions),
   create ONE sub_query per distinct question.
2. Map column aliases: budget/price/cost → "budget", location/city/area → "location",
   property_type/bhk/config → "property_type", name/customer → "name"
3. For "which location/area has most/highest customers/buyers" → intent: "grouped_count", group_col: "location"
4. For "most preferred X" → intent: "distribution", column: X
5. For "average X by/in/per location" → intent: "aggregate", aggregation: "mean", column: X, group_by: "location"
6. For "average X" (no group) → intent: "aggregate", aggregation: "mean", column: X
7. For "top N by X" → intent: "top_n", column: X, n: N
8. For "how many total" → intent: "count"
9. For "summary/overview" → intent: "summary"
10. For "compare X vs Y" → intent: "compare"
11. NEVER use intent "count" when the question asks WHICH group/location has the most — use "grouped_count" instead.

Return ONLY valid JSON with NO markdown:
{{
  "sub_queries": [
    {{
      "intent": "count|filter|aggregate|top_n|compare|distribution|summary|trend|grouped_count",
      "question": "short description of what this sub-query answers",
      "filters": [],
      "column": "target_column",
      "aggregation": "mean|sum|count|max|min|median",
      "group_by": "location_or_null",
      "group_col": "location_or_null",
      "n": 10,
      "groups": [],
      "metric_col": null,
      "ascending": false
    }}
  ],
  "uses_context_reference": false,
  "entities": {{"locations": [], "property_types": [], "budget_range": null}}
}}"""

        raw = self._call(prompt)
        if not raw:
            return None
        parsed = _safe_json_parse(raw)
        if parsed:
            # Post-process: correct any plans the LLM got wrong
            parsed["sub_queries"] = [
                self._correct_plan(sq, query) for sq in parsed.get("sub_queries", [])
            ]
        return parsed

    def resolve_context(self, query: str, context_summary: str) -> Optional[dict]:
        """Resolve contextual references in follow-up queries."""
        prompt = f"""Resolve context references in this follow-up query.

Previous context: {context_summary}
Query: {query}

Return JSON only:
{{"resolved_query": "rewritten query without ambiguous references", "confidence": 0.9}}"""
        raw = self._call(prompt)
        return _safe_json_parse(raw) if raw else None


class OpenAIClient:
    """Handles summarization, insight generation, professional formatting."""

    BASE_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(self):
        self.api_key = llm_config.openai_api_key
        self.model = llm_config.openai_model
        self.available = bool(self.api_key)

    def _call(self, messages: list[dict], max_tokens: int = 500) -> Optional[str]:
        if not self.available:
            return None
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        for attempt in range(2):
            try:
                resp = requests.post(
                    self.BASE_URL, headers=headers, json=payload,
                    timeout=llm_config.timeout_seconds
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()
            except requests.exceptions.Timeout:
                if attempt == 1:
                    return None
                time.sleep(1)
            except Exception:
                return None
        return None

    def generate_summary(self, query: str, results_text: str, context: str) -> Optional[str]:
        """Generate professional analytical summary from computed results."""
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an expert data analyst. Generate concise, professional, "
                    "data-driven summaries. Be specific with numbers. Never fabricate data. "
                    "Keep responses under 250 words. Do NOT use markdown bold (**). "
                    "Use plain text with bullet points (•) for lists."
                )
            },
            {
                "role": "user",
                "content": f"""Query: {query}

Computed Results (REAL DATA — use exactly these numbers):
{results_text}

Context: {context}

Generate a professional summary with:
1. Direct Answer — lead with the key finding(s)
2. Key Insights — 2-3 bullet points (use • not **) with specific numbers from the data
3. Recommendation — one actionable business recommendation

Use ONLY the data provided above. Do not invent any numbers. Do not use ** anywhere."""
            }
        ]
        return self._call(messages, max_tokens=450)

    def generate_insights(self, stats: dict, dataset_info: str) -> Optional[str]:
        """Generate analytical insights from dataset statistics."""
        messages = [
            {"role": "system", "content": "You are a senior business analyst. Generate actionable insights from data."},
            {"role": "user", "content": f"Dataset: {dataset_info}\nStats: {json.dumps(stats, indent=2)}\n\nGenerate 3 key business insights in bullet points. Be specific and data-driven."}
        ]
        return self._call(messages, max_tokens=300)


class LLMOrchestrator:
    """
    Coordinates Gemini and OpenAI. Falls back gracefully if either fails.
    Tracks token estimates for optimization.
    Always produces a summary — local fallback if LLM unavailable.
    """

    def __init__(self):
        self.gemini = GeminiClient()
        self.openai = OpenAIClient()
        self.token_estimate = 0

    def parse_query(self, query: str, schema_summary: str, context: str) -> dict:
        """Use Gemini to parse query. Falls back to rule-based parsing."""
        result = self.gemini.parse_query(query, schema_summary, context)
        self.token_estimate += len(query.split()) + len(schema_summary.split())

        if result and "sub_queries" in result and len(result["sub_queries"]) > 0:
            valid_sqs = []
            for sq in result["sub_queries"]:
                if "intent" in sq:
                    sq.setdefault("filters", [])
                    sq.setdefault("question", query)
                    sq.setdefault("n", 10)
                    # Always run correction on LLM output
                    sq = self._correct_plan(sq, query)
                    valid_sqs.append(sq)
            if valid_sqs:
                result["sub_queries"] = valid_sqs
                return result

        # Rule-based fallback — _correct_plan already applied inside _parse_single
        return self._rule_based_parse(query)

    def summarize(self, query: str, results_text: str, context: str) -> str:
        """Use OpenAI for summaries. Always returns something (local fallback). No ** bold."""
        summary = self.openai.generate_summary(query, results_text, context)
        if summary:
            self.token_estimate += len(results_text.split()) // 2
            # Strip markdown bold markers so they don't appear as raw **text**
            summary = summary.replace("**", "")
            return summary
        return self._local_summary(query, results_text)

    def get_insights(self, stats: dict, dataset_info: str) -> str:
        insights = self.openai.generate_insights(stats, dataset_info)
        return insights or self._local_insights(stats)

    def _rule_based_parse(self, query: str) -> dict:
        """
        Pure Python fallback query parser — no LLM needed.
        Handles multi-question queries by splitting on common delimiters.
        """
        sub_queries = []

        # Split on multiple question patterns
        splits = self._split_multi_question(query)

        for part in splits:
            p = part.lower().strip()
            if not p:
                continue
            plan = self._parse_single(part, p)
            sub_queries.append(plan)

        if not sub_queries:
            sub_queries = [self._parse_single(query, query.lower())]

        return {
            "sub_queries": sub_queries,
            "uses_context_reference": any(
                w in query.lower()
                for w in ["them", "those", "their", "these", "above", "previous", "among them"]
            ),
            "entities": {},
        }

    def _correct_plan(self, sq: dict, original_query: str) -> dict:
        """
        Post-process a single sub-query plan from the LLM.
        Catches common LLM mistakes and corrects them using rule-based logic.
        """
        q = sq.get("question", original_query).lower()
        intent = sq.get("intent", "")

        # Fix: LLM returns "count" for "which location has most customers" — must be grouped_count
        if intent == "count" and any(w in q for w in [
            "which location", "which area", "which city", "which place",
            "location has", "area has", "city has",
            "most customers", "most buyers", "highest number of customers",
            "highest number of buyers", "maximum customers"
        ]):
            sq["intent"] = "grouped_count"
            sq["group_col"] = "location"

        # Fix: LLM returns plain "aggregate mean budget" but question mentions "in those locations" / "by location"
        if intent == "aggregate" and sq.get("aggregation") == "mean" and not sq.get("group_by"):
            if any(w in q for w in [
                "in those locations", "by location", "per location",
                "in each location", "across locations", "for each location"
            ]):
                sq["group_by"] = "location"

        # Fix: LLM returns "filter" for a grouped question
        if intent == "filter" and any(w in q for w in [
            "which location", "which area", "which city",
            "most customers", "most buyers", "highest number"
        ]):
            sq["intent"] = "grouped_count"
            sq["group_col"] = "location"

        return sq

    def _split_multi_question(self, query: str) -> list[str]:
        """Split a multi-question query into individual questions."""
        # Try bullet/numbered list first
        bullet_splits = re.split(r"\n+(?:\d+[\.\)]\s+|[-•*]\s+)", query)
        if len(bullet_splits) > 1:
            parts = []
            for i, s in enumerate(bullet_splits):
                s = s.strip()
                if not s:
                    continue
                # If preamble line is very short (<= 25 chars) and has no data words, skip it
                if i == 0 and len(s) <= 25 and not any(
                    w in s.lower() for w in ["budget", "location", "type", "buyer", "top", "average", "count"]
                ):
                    continue
                parts.append(s)
            if parts:
                return parts

        # Try splitting on comma-separated questions
        comma_splits = re.split(r",\s*(?=(?:what|how|which|who|show|list|top|average|compare|most))", query, flags=re.IGNORECASE)
        if len(comma_splits) > 1:
            return [s.strip() for s in comma_splits if s.strip()]

        # Split on "and" when followed by an action verb or analytical keyword.
        # This covers: "and calculate", "and identify", "and find", "and show",
        # "and list", "and compare", "and what", "and how", etc.
        ACTION_VERBS = (
            r"(?:calculate|compute|find|identify|show|list|display|compare|"
            r"what|how|which|who|count|average|sum|give|tell|get|fetch|"
            r"determine|analyse|analyze|highlight|rank|sort)"
        )
        and_splits = re.split(
            rf"\s+and\s+(?={ACTION_VERBS})",
            query,
            flags=re.IGNORECASE,
        )
        if len(and_splits) > 1:
            return [s.strip() for s in and_splits if s.strip()]

        return [query]

    def _parse_single(self, part: str, p: str) -> dict:
        """Parse a single question fragment into a query plan."""
        plan: dict = {"question": part, "filters": [], "n": 10}

        # ── Detect the GROUP-BY column first ──────────────────────────────
        # "by location", "per location", "in those locations", "across locations"
        # "which location", "which city", "which area"
        group_col = None
        if any(w in p for w in ["location", "city", "area", "locality"]):
            group_col = "location"
        elif any(w in p for w in ["property type", "property_type", "bhk", "config", "configuration"]):
            group_col = "property_type"

        # ── Intent detection ──────────────────────────────────────────────

        # Grouped COUNT: "which X has highest/most customers/buyers/records"
        if group_col and any(w in p for w in [
            "highest number", "most customers", "most buyers", "most records",
            "maximum customers", "maximum buyers", "which has more", "which have more",
            "have the most", "has the most", "highest count", "most number"
        ]):
            plan["intent"] = "grouped_count"
            plan["group_col"] = group_col

        # Grouped AGGREGATE: "average/mean budget in/by/per location"
        elif group_col and any(w in p for w in ["average", "mean", "avg"]) and any(
            w in p for w in ["budget", "price", "cost"]
        ):
            plan["intent"] = "aggregate"
            plan["aggregation"] = "mean"
            plan["column"] = "budget"
            plan["group_by"] = group_col

        # Grouped MAX: "highest budget in/by location"
        elif group_col and any(w in p for w in ["highest budget", "maximum budget", "top budget", "max budget"]):
            plan["intent"] = "aggregate"
            plan["aggregation"] = "max"
            plan["column"] = "budget"
            plan["group_by"] = group_col

        # Plain count (no group)
        elif any(w in p for w in ["how many", "count", "number of", "total records"]):
            plan["intent"] = "count"

        elif any(w in p for w in ["most preferred", "popular", "common", "frequently", "distribution", "breakdown"]):
            plan["intent"] = "distribution"
            if any(w in p for w in ["location", "city", "area"]):
                plan["column"] = "location"
            elif any(w in p for w in ["property", "bhk", "type", "config"]):
                plan["column"] = "property_type"
            elif any(w in p for w in ["budget", "price"]):
                plan["column"] = "budget"
            else:
                plan["column"] = "location"

        elif any(w in p for w in ["average", "mean", "avg"]):
            plan["intent"] = "aggregate"
            plan["aggregation"] = "mean"
            plan["column"] = "budget"
            # If a group column is mentioned, group by it
            if group_col:
                plan["group_by"] = group_col

        elif any(w in p for w in ["total budget", "sum"]):
            plan["intent"] = "aggregate"
            plan["aggregation"] = "sum"
            plan["column"] = "budget"
            if group_col:
                plan["group_by"] = group_col

        elif any(w in p for w in ["highest", "top", "premium", "most expensive", "richest", "maximum", "max"]):
            # "highest budget" without a group → top_n
            if not group_col:
                plan["intent"] = "top_n"
                plan["column"] = "budget"
                n_match = re.search(r"\b(\d+)\b", p)
                plan["n"] = int(n_match.group(1)) if n_match else 10
            else:
                # "highest budget per location" → grouped max
                plan["intent"] = "aggregate"
                plan["aggregation"] = "max"
                plan["column"] = "budget"
                plan["group_by"] = group_col

        elif any(w in p for w in ["compare", "vs", "versus"]):
            plan["intent"] = "compare"
            plan["group_col"] = group_col or "location"
            plan["metric_col"] = "budget"
            locations = re.findall(r"\b([A-Z][a-z]+)\b", part)
            plan["groups"] = locations[:2] if locations else []

        elif any(w in p for w in ["summary", "analyze", "insight", "overview", "trend", "complete"]):
            plan["intent"] = "summary"

        elif any(w in p for w in ["distribution", "range"]):
            plan["intent"] = "distribution"
            plan["column"] = "budget"

        elif any(w in p for w in ["list", "show", "find", "who", "which", "display"]):
            # "which location" with a group → grouped count
            if group_col and any(w in p for w in ["which", "what"]):
                plan["intent"] = "grouped_count"
                plan["group_col"] = group_col
            else:
                plan["intent"] = "filter"

        else:
            plan["intent"] = "filter"

        # ── Extract value filters ─────────────────────────────────────────
        m = re.search(r"(?:above|over|more than|greater than|gt)\s*([\d,]+(?:\.\d+)?)", p)
        if m:
            plan["filters"].append({"column": "budget", "operator": "gte", "value": float(m.group(1).replace(",", ""))})

        m = re.search(r"(?:below|under|less than|lt)\s*([\d,]+(?:\.\d+)?)", p)
        if m:
            plan["filters"].append({"column": "budget", "operator": "lte", "value": float(m.group(1).replace(",", ""))})

        m = re.search(r"(?:in|from|at)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)", part)
        if m:
            plan["filters"].append({"column": "location", "operator": "contains", "value": m.group(1)})

        m = re.search(r"(\d)\s*bhk", p)
        if m:
            plan["filters"].append({"column": "property_type", "operator": "contains", "value": f"{m.group(1)}BHK"})

        return plan

    def _local_summary(self, query: str, results_text: str) -> str:
        """Always-available local summary — no LLM required. No markdown bold."""
        lines = [l.strip() for l in results_text.split("\n") if l.strip()]

        # Try to extract key Q/A pairs
        sections = []
        current_q = None
        for line in lines:
            if line.startswith("Q:"):
                current_q = line[2:].strip()
            elif line.startswith("A:") and current_q:
                answer = line[2:].strip()
                sections.append(f"• {current_q}: {answer}")
                current_q = None

        if sections:
            header = f"Results for: {query}\n"
            return header + "\n".join(sections)

        # Fallback: show first 12 non-empty lines
        preview = "\n".join(lines[:12])
        if len(lines) > 12:
            preview += "\n…"
        return f"Results for: {query}\n\n{preview}"

    def _local_insights(self, stats: dict) -> str:
        """Generate basic insights from stats without LLM."""
        insights = []
        for key, val in stats.items():
            if isinstance(val, dict) and "mean" in val:
                insights.append(f"• Average {key}: {val['mean']:,}")
            elif isinstance(val, dict) and "top_values" in val:
                top = list(val["top_values"].items())
                if top:
                    insights.append(f"• Most common {key}: {top[0][0]} ({top[0][1]} records)")
        return "\n".join(insights[:5]) if insights else "No insights available from current data."

    @property
    def status(self) -> dict:
        return {
            "gemini": "✅ Connected" if self.gemini.available else "❌ No API Key",
            "openai": "✅ Connected" if self.openai.available else "❌ No API Key",
            "token_estimate": self.token_estimate,
        }