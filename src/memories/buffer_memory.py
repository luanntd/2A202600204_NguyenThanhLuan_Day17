"""ConversationBufferMemory - Short-term memory for current conversation."""
from typing import Any
from dataclasses import dataclass, field


@dataclass
class Message:
    """A single message in the conversation."""
    role: str
    content: str
    timestamp: float = 0.0


class ConversationBufferMemory:
    """Short-term memory storing recent messages in current conversation."""

    def __init__(self, max_messages: int = 50):
        self.max_messages = max_messages
        self.messages: list[Message] = []

    def add_message(self, role: str, content: str) -> None:
        """Add a message to the buffer."""
        import time
        msg = Message(role=role, content=content, timestamp=time.time())
        self.messages.append(msg)
        self._trim()

    def _trim(self) -> None:
        """Remove oldest messages if over capacity."""
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def get_messages(self) -> list[Message]:
        """Get all messages in buffer."""
        return self.messages.copy()

    def get_context(self, max_tokens: int = 2000) -> str:
        """Get formatted context string within token limit."""
        context_parts = []
        total_chars = 0
        for msg in reversed(self.messages):
            part = f"{msg.role}: {msg.content}"
            if total_chars + len(part) > max_tokens * 4:
                break
            context_parts.insert(0, part)
            total_chars += len(part)
        return "\n".join(context_parts)

    def clear(self) -> None:
        """Clear all messages."""
        self.messages.clear()

    def delete_matching(self, query: str) -> int:
        """Delete messages that contain the query string and return deleted count."""
        if not query:
            deleted = len(self.messages)
            self.messages.clear()
            return deleted

        before = len(self.messages)
        q = query.lower()
        self.messages = [m for m in self.messages if q not in m.content.lower()]
        return before - len(self.messages)

    def get_memory_data(self) -> dict[str, Any]:
        """Return serialized memory data for inspection."""
        return {
            "type": "buffer",
            "message_count": len(self.messages),
            "messages": [
                {"role": m.role, "content": m.content, "timestamp": m.timestamp}
                for m in self.messages
            ],
        }
