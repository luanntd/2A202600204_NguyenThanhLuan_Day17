"""MemoryRouter - Routes queries to appropriate memory backend based on intent."""
from typing import Literal
from dataclasses import dataclass


@dataclass
class RoutingDecision:
    """Result of a routing decision."""
    memory_type: Literal["buffer", "redis", "episodic", "semantic"]
    confidence: float
    reasoning: str


class MemoryRouter:
    """Routes queries to appropriate memory based on intent analysis."""

    # Keywords for different memory types
    INTENT_KEYWORDS = {
        "buffer": [
            "current", "recent", "just", "刚才", "最近", "this conversation",
            "what did I say", "what were we", "right now", "vừa", "mới",
        ],
        "redis": [
            "remember", "stored", "before", "earlier", "past", "previously",
            "stored", "saved", "knowledge", "fact", "biết", "đã lưu", "trước đó",
        ],
        "episodic": [
            "happened", "event", "episode", "when did", "what happened",
            " история ", "event", "xảy ra", "sự kiện", "lần trước",
        ],
        "semantic": [
            "concept", "meaning", "explain", "what is", "how does",
            "understand", "learned", "khái niệm", "giải thích", "hiểu",
        ],
    }

    def __init__(self):
        self._user_preference_weights = {
            "buffer": 1.0,
            "redis": 1.0,
            "episodic": 1.0,
            "semantic": 1.0,
        }

    def _detect_intent(self, query_lower: str) -> str:
        """Detect high-level recall intent from the query."""
        preference_cues = ["prefer", "favorite", "like", "preference", "thich", "so thich"]
        factual_cues = ["what is", "who is", "when", "where", "fact", "remember"]
        experience_cues = ["happened", "experience", "visited", "worked", "watched", "event"]

        if any(cue in query_lower for cue in preference_cues):
            return "user_preference"
        if any(cue in query_lower for cue in experience_cues):
            return "experience_recall"
        if any(cue in query_lower for cue in factual_cues):
            return "factual_recall"
        return "general"

    def route(self, query: str, context: dict | None = None) -> RoutingDecision:
        """Route a query to the appropriate memory type."""
        query_lower = query.lower()
        context = context or {}
        intent = self._detect_intent(query_lower)

        scores = {"buffer": 0.0, "redis": 0.0, "episodic": 0.0, "semantic": 0.0}

        for memory_type, keywords in self.INTENT_KEYWORDS.items():
            for keyword in keywords:
                if keyword.lower() in query_lower:
                    scores[memory_type] += 1.0

        if intent == "user_preference":
            scores["redis"] += 2.0
            scores["semantic"] += 1.0
        elif intent == "factual_recall":
            scores["redis"] += 2.5
        elif intent == "experience_recall":
            scores["episodic"] += 2.5

        pref = context.get("user_preference")
        if pref in scores:
            scores[pref] *= self._user_preference_weights[pref]
            self._user_preference_weights[pref] += 0.05

        if context.get("has_profile_facts"):
            scores["redis"] += 0.5

        if context.get("has_episode_history"):
            scores["episodic"] += 0.5

        if context.get("has_semantic_docs"):
            scores["semantic"] += 0.5

        total_score = sum(scores.values())
        if total_score == 0:
            return RoutingDecision(
                memory_type="buffer",
                confidence=0.5,
                reasoning="No clear intent detected, defaulting to buffer memory",
            )

        best_type = max(scores, key=scores.get)
        confidence = scores[best_type] / total_score

        reasoning = f"Scores: {scores}, best={best_type} with {confidence:.2f} confidence"

        return RoutingDecision(
            memory_type=best_type,
            confidence=confidence,
            reasoning=reasoning,
        )

    def set_user_preference(self, memory_type: str, weight: float = 1.5) -> None:
        """Set user preference weight for a memory type."""
        if memory_type in self._user_preference_weights:
            self._user_preference_weights[memory_type] = weight

    def get_context_for_routing(
        self,
        conversation_history: list[dict],
        recent_memories: dict,
    ) -> dict:
        """Build context for routing decisions."""
        context = {}

        if recent_memories.get("profile", {}).get("entry_count", 0) > 0:
            context["has_profile_facts"] = True

        if recent_memories.get("episodic", {}).get("episode_count", 0) > 0:
            context["has_episode_history"] = True

        if recent_memories.get("semantic", {}).get("embedding_count", 0) > 0:
            context["has_semantic_docs"] = True

        if len(conversation_history) >= 3:
            context["factual_recall"] = True

        return context
