"""ContextWindowManager - Handles auto-trim and priority-based eviction."""
from typing import Any
from dataclasses import dataclass
import tiktoken
import time


@dataclass
class MemoryItem:
    """A memory item with priority and size."""
    id: str
    memory_type: str
    content: str
    priority: int
    last_accessed: float
    size_tokens: int


class PriorityLevel:
    """Priority levels for memory eviction (1=highest, 4=lowest)."""
    CRITICAL = 1
    IMPORTANT = 2
    NORMAL = 3
    LOW = 4


class ContextWindowManager:
    """Manages context window with auto-trim and 4-level priority eviction."""

    def __init__(self, max_tokens: int = 8000):
        self.max_tokens = max_tokens
        self._encoding = tiktoken.get_encoding("cl100k_base")
        self._items: list[MemoryItem] = []
        self._token_count = 0

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        try:
            return len(self._encoding.encode(text))
        except Exception:
            return len(text) // 4

    def add_item(
        self,
        memory_id: str,
        memory_type: str,
        content: str,
        priority: int = PriorityLevel.NORMAL,
    ) -> None:
        """Add an item to context, triggering eviction if needed."""
        tokens = self._count_tokens(content)
        item = MemoryItem(
            id=memory_id,
            memory_type=memory_type,
            content=content,
            priority=priority,
            last_accessed=time.time(),
            size_tokens=tokens,
        )
        self._items.append(item)
        self._token_count += tokens
        self._auto_trim()

    def _auto_trim(self) -> None:
        """Auto-trim context if over token limit."""
        while self._token_count > self.max_tokens and self._items:
            self._evict_lowest_priority()

    def _evict_lowest_priority(self) -> MemoryItem | None:
        """Evict the lowest priority item."""
        if not self._items:
            return None
        # Priority 4 is lowest importance and should be evicted first.
        self._items.sort(key=lambda x: (-x.priority, x.last_accessed))
        item = self._items.pop(0)
        self._token_count -= item.size_tokens
        return item

    def get_context(self) -> str:
        """Get formatted context within token limit."""
        self._auto_trim()
        sorted_items = sorted(self._items, key=lambda x: (x.priority, -x.last_accessed))
        parts = []
        total = 0
        for item in sorted_items:
            if total + item.size_tokens <= self.max_tokens * 0.9:
                parts.append(f"[{item.memory_type.upper()}] {item.content}")
                total += item.size_tokens
        return "\n".join(parts)

    def get_items_summary(self) -> dict[str, Any]:
        """Get summary of items in context."""
        by_type = {}
        for item in self._items:
            if item.memory_type not in by_type:
                by_type[item.memory_type] = {"count": 0, "tokens": 0}
            by_type[item.memory_type]["count"] += 1
            by_type[item.memory_type]["tokens"] += item.size_tokens
        return {
            "total_tokens": self._token_count,
            "max_tokens": self.max_tokens,
            "item_count": len(self._items),
            "by_type": by_type,
        }

    def clear(self) -> None:
        """Clear all items."""
        self._items.clear()
        self._token_count = 0

    def update_priority(self, memory_id: str, new_priority: int) -> None:
        """Update priority of an item."""
        for item in self._items:
            if item.id == memory_id:
                item.priority = new_priority
                break

    def touch(self, memory_id: str) -> None:
        """Update last accessed time."""
        for item in self._items:
            if item.id == memory_id:
                item.last_accessed = time.time()
                break
