"""RedisMemory - Long-term memory using Redis."""
import json
from typing import Any
from dataclasses import dataclass
import time


@dataclass
class MemoryEntry:
    """A stored memory entry."""
    key: str
    value: str
    timestamp: float
    access_count: int = 0


class RedisMemory:
    """Long-term memory using Redis for persistence."""

    def __init__(self, host: str = "localhost", port: int = 6379, db: int = 0, ttl: int = 86400):
        self.ttl = ttl
        self._client = None
        self._connected = False
        self._host = host
        self._port = port
        self._db = db
        self._local_store: dict[str, dict[str, Any]] = {}

    def _get_client(self):
        """Get or create Redis client."""
        if self._client is None:
            try:
                import redis
                self._client = redis.Redis(
                    host=self._host,
                    port=self._port,
                    db=self._db,
                    decode_responses=True,
                    socket_connect_timeout=1,
                )
                self._client.ping()
                self._connected = True
            except Exception:
                self._connected = False
                self._client = None
        return self._client

    def add(self, key: str, value: str) -> None:
        """Store a memory entry."""
        entry = {
            "value": value,
            "timestamp": time.time(),
            "access_count": 0,
        }
        client = self._get_client()
        if client and self._connected:
            client.setex(f"memory:{key}", self.ttl, json.dumps(entry))
        self._local_store[key] = entry

    def get(self, key: str) -> str | None:
        """Retrieve a memory entry."""
        client = self._get_client()
        if client and self._connected:
            data = client.get(f"memory:{key}")
            if data:
                entry = json.loads(data)
                entry["access_count"] = entry.get("access_count", 0) + 1
                client.setex(f"memory:{key}", self.ttl, json.dumps(entry))
                return entry["value"]
        entry = self._local_store.get(key)
        if entry:
            entry["access_count"] += 1
            return entry["value"]
        return None

    def search(self, query: str, limit: int = 5) -> list[tuple[str, str]]:
        """Search memories by key and value relevance."""
        results: list[tuple[float, str, str]] = []
        query_words = set(query.lower().split())

        def score_text(key: str, value: str) -> float:
            key_text = key.lower()
            value_text = value.lower()
            value_words = set(value_text.split())
            overlap = len(query_words & value_words)
            key_match = 1 if query.lower() in key_text else 0
            value_match = 1 if query.lower() in value_text else 0
            return overlap + key_match + value_match

        client = self._get_client()
        if client and self._connected:
            keys = client.keys("memory:*")
            for k in keys:
                key = k.replace("memory:", "")
                val = self.get(key)
                if val:
                    score = score_text(key, val)
                    if score > 0:
                        results.append((score, key, val))
        for key, entry in self._local_store.items():
            score = score_text(key, entry["value"])
            if score > 0:
                results.append((score, key, entry["value"]))

        results.sort(key=lambda item: item[0], reverse=True)
        return [(key, value) for _, key, value in results[:limit]]

    def get_all(self) -> list[tuple[str, str]]:
        """Get all stored memories."""
        results = []
        client = self._get_client()
        if client and self._connected:
            keys = client.keys("memory:*")
            for k in keys:
                key = k.replace("memory:", "")
                val = self.get(key)
                if val:
                    results.append((key, val))
        for key, entry in self._local_store.items():
            results.append((key, entry["value"]))
        return results

    def delete(self, key: str) -> None:
        """Delete a memory entry."""
        client = self._get_client()
        if client and self._connected:
            client.delete(f"memory:{key}")
        self._local_store.pop(key, None)

    def delete_matching(self, query: str) -> int:
        """Delete all entries matching query in key or value and return deleted count."""
        if not query:
            deleted = len(self.get_all())
            self.clear()
            return deleted

        q = query.lower()
        to_delete = set()

        client = self._get_client()
        if client and self._connected:
            keys = client.keys("memory:*")
            for k in keys:
                key = k.replace("memory:", "")
                value = self.get(key) or ""
                if q in key.lower() or q in value.lower():
                    to_delete.add(key)

        for key, entry in self._local_store.items():
            if q in key.lower() or q in entry.get("value", "").lower():
                to_delete.add(key)

        for key in to_delete:
            self.delete(key)

        return len(to_delete)

    def clear(self) -> None:
        """Clear all memories."""
        client = self._get_client()
        if client and self._connected:
            client.delete(*client.keys("memory:*"))
        self._local_store.clear()

    def get_memory_data(self) -> dict[str, Any]:
        """Return serialized memory data."""
        return {
            "type": "redis",
            "connected": self._connected,
            "host": self._host,
            "port": self._port,
            "entry_count": len(self._local_store),
        }
