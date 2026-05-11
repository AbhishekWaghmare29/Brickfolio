"""
Compressed conversational memory system.
Stores only lightweight metadata, NOT full conversation history.
"""
import time
from dataclasses import dataclass, field
from typing import Any, Optional
import pandas as pd


@dataclass
class ContextSlot:
    """A single context item - lightweight, not full data."""
    slot_type: str          # 'filter', 'subset', 'entity', 'result', 'stat'
    description: str        # Human-readable summary of what this represents
    filters: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)
    row_count: int = 0
    key_stats: dict = field(default_factory=dict)
    subset_key: Optional[str] = None  # Key into DataFrameSubsetCache
    timestamp: float = field(default_factory=time.time)


class SemanticMemory:
    """
    Maintains compressed conversational context without storing full history.
    Uses slot-based memory for efficient token usage.
    """

    def __init__(self, max_slots: int = 10):
        self.max_slots = max_slots
        self._slots: list[ContextSlot] = []
        self.active_filters: dict = {}
        self.active_entities: dict = {}
        self.last_result_description: str = ""
        self.session_stats = {
            "total_queries": 0,
            "cache_hits": 0,
            "llm_calls": 0,
            "tokens_used": 0,
        }

    def push(self, slot: ContextSlot):
        """Add context slot, evict oldest if over limit."""
        self._slots.append(slot)
        if len(self._slots) > self.max_slots:
            self._slots.pop(0)

        # Update active state
        if slot.filters:
            self.active_filters.update(slot.filters)
        if slot.entities:
            self.active_entities.update(slot.entities)
        if slot.description:
            self.last_result_description = slot.description

    def get_compressed_context(self) -> str:
        """Return minimal string representation for LLM prompts."""
        if not self._slots:
            return "No prior context."

        recent = self._slots[-3:]  # Only last 3 slots
        parts = []
        for slot in recent:
            if slot.slot_type == "filter":
                parts.append(f"Previous filter: {slot.description} ({slot.row_count} rows)")
            elif slot.slot_type == "entity":
                parts.append(f"Active entities: {slot.entities}")
            elif slot.slot_type == "result":
                parts.append(f"Last result: {slot.description}")
            elif slot.slot_type == "stat":
                parts.append(f"Last stat: {slot.description}")

        return " | ".join(parts) if parts else "No relevant prior context."

    def get_active_subset_key(self) -> Optional[str]:
        """Get the key for the most recent filtered subset."""
        for slot in reversed(self._slots):
            if slot.subset_key:
                return slot.subset_key
        return None

    def resolve_reference(self, query: str) -> dict:
        """
        Detect if query references previous context.
        Returns resolution metadata.
        """
        reference_words = ["them", "those", "their", "these", "above", "previous",
                           "that group", "those customers", "among them", "of them"]
        query_lower = query.lower()
        uses_reference = any(word in query_lower for word in reference_words)

        return {
            "uses_reference": uses_reference,
            "active_filters": self.active_filters,
            "active_entities": self.active_entities,
            "last_description": self.last_result_description,
            "subset_key": self.get_active_subset_key(),
        }

    def increment_stat(self, stat: str, amount: int = 1):
        if stat in self.session_stats:
            self.session_stats[stat] += amount

    def reset(self):
        self._slots.clear()
        self.active_filters.clear()
        self.active_entities.clear()
        self.last_result_description = ""


class DataFrameSubsetCache:
    """Cache for filtered DataFrame subsets to avoid recomputation."""

    def __init__(self):
        self._cache: dict[str, pd.DataFrame] = {}

    def set(self, key: str, df: pd.DataFrame):
        self._cache[key] = df

    def get(self, key: str) -> Optional[pd.DataFrame]:
        return self._cache.get(key)

    def make_key(self, filters: dict) -> str:
        return "_".join(f"{k}:{v}" for k, v in sorted(filters.items()))

    def clear(self):
        self._cache.clear()
