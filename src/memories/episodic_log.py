"""EpisodicLog - JSON-based episodic memory for logging specific events/episodes."""
import json
import os
from typing import Any
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class Episode:
    """A single episode/event in memory."""
    episode_id: str
    event_type: str
    content: str
    timestamp: str
    metadata: dict[str, Any]


class EpisodicLog:
    """Episodic memory logging specific events to JSON file."""

    def __init__(self, log_dir: str = "./episodes"):
        self.log_dir = log_dir
        self._ensure_dir()
        self._current_episode_id = 0
        self._session_id = self._generate_session_id()
        self._session_marker_written = False

    def _generate_session_id(self) -> str:
        """Generate unique session ID to track episode ownership."""
        import uuid
        return str(uuid.uuid4())[:8]

    def _ensure_dir(self) -> None:
        """Create log directory if not exists."""
        os.makedirs(self.log_dir, exist_ok=True)

    def _get_log_path(self) -> str:
        """Get path to main episode log file."""
        return os.path.join(self.log_dir, "episodes.jsonl")

    def _write_session_marker(self) -> None:
        """Write session marker to separate episodes from different sessions."""
        if self._session_marker_written:
            return
        marker = {
            "episode_id": f"session_start_{self._session_id}",
            "event_type": "__session_start__",
            "content": f"New benchmark session: {self._session_id}",
            "timestamp": datetime.now().isoformat(),
            "metadata": {"session_id": self._session_id},
        }
        with open(self._get_log_path(), "a") as f:
            f.write(json.dumps(marker) + "\n")
        self._session_marker_written = True

    def add_episode(self, event_type: str, content: str, metadata: dict[str, Any] | None = None) -> str:
        """Log a new episode."""
        self._write_session_marker()
        self._current_episode_id += 1
        episode = Episode(
            episode_id=f"ep_{self._session_id}_{self._current_episode_id:06d}",
            event_type=event_type,
            content=content,
            timestamp=datetime.now().isoformat(),
            metadata=(metadata or {}).copy(),
        )
        episode.metadata["session_id"] = self._session_id
        with open(self._get_log_path(), "a") as f:
            f.write(json.dumps(asdict(episode)) + "\n")
        return episode.episode_id

    def get_recent_episodes(self, limit: int = 10, session_only: bool = True) -> list[Episode]:
        """Get most recent episodes, optionally filtered by current session."""
        episodes = []
        path = self._get_log_path()
        if not os.path.exists(path):
            return episodes
        with open(path, "r") as f:
            lines = f.readlines()
        for line in lines[-limit:]:
            if line.strip():
                data = json.loads(line)
                if session_only and data.get("metadata", {}).get("session_id") != self._session_id:
                    continue
                if data["event_type"] == "__session_start__":
                    continue
                episodes.append(Episode(**data))
        return episodes

    def get_episodes_by_type(self, event_type: str) -> list[Episode]:
        """Get all episodes of a specific type."""
        episodes = []
        path = self._get_log_path()
        if not os.path.exists(path):
            return episodes
        with open(path, "r") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    if data["event_type"] == event_type:
                        episodes.append(Episode(**data))
        return episodes

    def search_episodes(self, query: str, session_only: bool = True) -> list[Episode]:
        """Search episodes by content, optionally filtered by current session."""
        episodes = []
        path = self._get_log_path()
        if not os.path.exists(path):
            return episodes
        with open(path, "r") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    if session_only and data.get("metadata", {}).get("session_id") != self._session_id:
                        continue
                    if data["event_type"] == "__session_start__":
                        continue
                    if query.lower() in data["content"].lower():
                        episodes.append(Episode(**data))
        return episodes

    def get_episode_count(self, session_only: bool = True) -> int:
        """Get number of episodes logged, optionally filtered by session."""
        path = self._get_log_path()
        if not os.path.exists(path):
            return 0
        count = 0
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                if data["event_type"] == "__session_start__":
                    continue
                if session_only and data.get("metadata", {}).get("session_id") != self._session_id:
                    continue
                count += 1
        return count

    def clear(self, session_only: bool = True) -> None:
        """Clear episodes, optionally only for current session."""
        path = self._get_log_path()
        if not os.path.exists(path):
            self._current_episode_id = 0
            return

        if not session_only:
            os.remove(path)
            self._current_episode_id = 0
            self._session_id = self._generate_session_id()
            self._session_marker_written = False
            return

        kept: list[str] = []
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                if data.get("metadata", {}).get("session_id") == self._session_id:
                    continue
                if data["event_type"] == "__session_start__" and data.get("metadata", {}).get("session_id") == self._session_id:
                    continue
                kept.append(line)

        with open(path, "w") as f:
            for row in kept:
                f.write(row)

        self._current_episode_id = 0
        self._session_id = self._generate_session_id()
        self._session_marker_written = False

    def delete_matching(self, query: str, session_only: bool = True) -> int:
        """Delete episodes matching query, optionally only from current session."""
        path = self._get_log_path()
        if not os.path.exists(path):
            return 0

        if not query:
            deleted = self.get_episode_count(session_only)
            self.clear(session_only)
            return deleted

        q = query.lower()
        kept: list[str] = []
        deleted = 0
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                if session_only and data.get("metadata", {}).get("session_id") != self._session_id:
                    kept.append(line)
                    continue
                if q in data.get("content", "").lower():
                    deleted += 1
                else:
                    kept.append(line)

        with open(path, "w") as f:
            for row in kept:
                f.write(row if row.endswith("\n") else row + "\n")

        return deleted

    def get_memory_data(self) -> dict[str, Any]:
        """Return serialized memory data."""
        return {
            "type": "episodic",
            "log_dir": self.log_dir,
            "session_id": self._session_id,
            "episode_count": self.get_episode_count(session_only=True),
            "total_episodes_in_file": self.get_episode_count(session_only=False),
        }
