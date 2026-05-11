"""Query result cache for token and compute optimization."""
import hashlib
import time
from typing import Any, Optional
from config.settings import app_config


class QueryCache:
    """Simple in-process cache with TTL."""

    def __init__(self):
        self._store: dict[str, tuple[Any, float]] = {}
        self.hits = 0
        self.misses = 0

    def _key(self, query: str, dataset_hash: str) -> str:
        raw = f"{query.strip().lower()}::{dataset_hash}"
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, query: str, dataset_hash: str) -> Optional[Any]:
        key = self._key(query, dataset_hash)
        if key in self._store:
            value, ts = self._store[key]
            if time.time() - ts < app_config.cache_ttl_seconds:
                self.hits += 1
                return value
            del self._store[key]
        self.misses += 1
        return None

    def set(self, query: str, dataset_hash: str, value: Any):
        key = self._key(query, dataset_hash)
        self._store[key] = (value, time.time())

    def clear(self):
        self._store.clear()
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total * 100, 1) if total > 0 else 0.0
