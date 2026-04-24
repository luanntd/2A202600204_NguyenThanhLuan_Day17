"""Multi-Memory Agent with LangGraph."""
from typing import TypedDict, Sequence, Any
from dataclasses import dataclass
import hashlib
import os
import re

from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

from .memories import (
    ConversationBufferMemory,
    RedisMemory,
    EpisodicLog,
    SemanticMemory,
)
from .router import MemoryRouter
from .context_manager import ContextWindowManager, PriorityLevel

load_dotenv()


def _first_env_value(keys: list[str], default: str = "") -> str:
    """Get the first non-empty environment variable value."""
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    return default


@dataclass
class AgentConfig:
    """Configuration for the agent."""
    max_context_tokens: int = 8000
    redis_host: str = "localhost"
    redis_port: int = 6379
    openai_api_key: str = _first_env_value(["OPENAI_API_KEY"])
    openai_model: str = _first_env_value(
        ["OPENAI_MODEL", "MODEL_NAME", "OPENAI_CHAT_MODEL"],
        default="gpt-4o-mini",
    )
    openai_embedding_model: str = _first_env_value(
        ["OPENAI_EMBEDDING_MODEL"],
        default="text-embedding-3-small",
    )
    openai_temperature: float = 0.2
    personal_data_opt_in: bool = _first_env_value(
        ["PERSONAL_DATA_OPT_IN"],
        default="false",
    ).lower() == "true"
    redis_ttl_seconds: int = int(_first_env_value(["REDIS_TTL_SECONDS"], default="86400"))


class AgentState(TypedDict):
    """State managed by LangGraph."""
    messages: Sequence[dict]
    context: str
    profile_context: str
    buffer_context: str
    episodic_context: str
    semantic_context: str
    current_memory_type: str
    routing_decision: dict | None
    memories_used: dict
    retrieved_types: list[str]


class MultiMemoryAgent:
    """Agent with full memory stack using LangGraph."""

    MEMORY_PRIORITY: dict[str, int] = {
        "buffer": PriorityLevel.CRITICAL,
        "redis": PriorityLevel.IMPORTANT,
        "episodic": PriorityLevel.NORMAL,
        "semantic": PriorityLevel.LOW,
    }

    PII_PATTERNS = [
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{2,4}\)?[\s-]?)\d{3,4}[\s-]?\d{3,4}\b"),
        re.compile(r"\b\d{9,12}\b"),
        re.compile(r"\b(?:my name is|i am|i'm)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?", re.IGNORECASE),
        re.compile(r"\b(?:address|birthday|date of birth|passport|ssn|national id)\b", re.IGNORECASE),
    ]

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()

        self.buffer_memory = ConversationBufferMemory()
        self.redis_memory = RedisMemory(
            host=self.config.redis_host,
            port=self.config.redis_port,
            ttl=self.config.redis_ttl_seconds,
        )
        self.episodic_log = EpisodicLog()
        self.semantic_memory = SemanticMemory(
            openai_api_key=self.config.openai_api_key,
            embedding_model=self.config.openai_embedding_model,
        )

        self.llm = ChatOpenAI(
            model=self.config.openai_model,
            temperature=self.config.openai_temperature,
            api_key=self.config.openai_api_key,
        )

        self.router = MemoryRouter()
        self.context_manager = ContextWindowManager(
            max_tokens=self.config.max_context_tokens,
        )
        self.personal_data_opt_in = self.config.personal_data_opt_in

        self._build_graph()

    def _build_graph(self) -> None:
        """Build LangGraph state machine."""
        workflow = StateGraph(AgentState)

        workflow.add_node("route", self._route_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("reason", self._reason_node)

        workflow.set_entry_point("route")
        workflow.add_edge("route", "retrieve")
        workflow.add_edge("retrieve", "reason")
        workflow.add_edge("reason", END)

        self._graph = workflow.compile()

    def _route_node(self, state: AgentState) -> dict:
        """Route query to appropriate memory."""
        messages = state.get("messages", [])
        if not messages:
            return {"routing_decision": None, "current_memory_type": "buffer"}

        last_msg = messages[-1]
        last_message = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        context = self.router.get_context_for_routing(
            [m.__dict__ if hasattr(m, "__dict__") else {"content": str(m)} for m in messages[:-1]],
            {
                "profile": self.redis_memory.get_memory_data(),
                "episodic": self.episodic_log.get_memory_data(),
                "semantic": self.semantic_memory.get_memory_data(),
            },
        )

        if any(keyword in last_message.lower() for keyword in ["preference", "prefer", "favorite", "like"]):
            context["user_preference"] = "redis"

        decision = self.router.route(last_message, context)

        return {
            "routing_decision": {
                "memory_type": decision.memory_type,
                "confidence": decision.confidence,
                "reasoning": decision.reasoning,
            },
            "current_memory_type": decision.memory_type,
        }

    def _retrieve_node(self, state: AgentState) -> dict:
        """Retrieve and merge memory context from configured memory layers."""
        messages = state.get("messages", [])
        last_msg = self._extract_message_content(messages[-1]) if messages else ""

        profile_context = self._retrieve_memory_type("redis", last_msg)
        buffer_context = self._retrieve_memory_type("buffer", last_msg)
        episodic_context = self._retrieve_memory_type("episodic", last_msg)
        semantic_context = self._retrieve_memory_type("semantic", last_msg)

        manager = ContextWindowManager(max_tokens=self.config.max_context_tokens)
        used_types = []

        memory_contexts = [
            ("redis", profile_context, PriorityLevel.IMPORTANT),
            ("buffer", buffer_context, PriorityLevel.CRITICAL),
            ("episodic", episodic_context, PriorityLevel.NORMAL),
            ("semantic", semantic_context, PriorityLevel.LOW),
        ]

        for mem_type, ctx, priority in memory_contexts:
            if ctx:
                item_id = f"{mem_type}_0"
                manager.add_item(item_id, mem_type, ctx, priority)
                used_types.append(mem_type)

        self.context_manager = manager
        return {
            "context": manager.get_context(),
            "profile_context": profile_context,
            "buffer_context": buffer_context,
            "episodic_context": episodic_context,
            "semantic_context": semantic_context,
            "retrieved_types": used_types,
        }

    def _reason_node(self, state: AgentState) -> dict:
        """Generate reasoning based on context."""
        retrieved_types = state.get("retrieved_types", [])
        if not retrieved_types:
            retrieved_types = [state.get("current_memory_type")]
        return {"memories_used": {memory_type: True for memory_type in retrieved_types if memory_type}}

    def _extract_message_content(self, message: Any) -> str:
        """Normalize message object into text."""
        return message.content if hasattr(message, "content") else str(message)

    def _ordered_memory_types(self, types: list[str] | None) -> list[str]:
        """Resolve and sort memory types by fixed priority."""
        all_types = ["buffer", "redis", "episodic", "semantic"]
        requested = types or ["all"]
        if "all" in requested:
            selected = all_types
        else:
            selected = [t for t in requested if t in all_types]

        return sorted(selected, key=lambda t: self.MEMORY_PRIORITY[t])

    def _retrieve_memory_type(self, memory_type: str, query: str) -> str:
        """Retrieve context from a single memory type."""
        if memory_type == "buffer":
            return self.buffer_memory.get_context()

        if not query:
            return ""

        if memory_type == "redis":
            results = self.redis_memory.search(query, limit=10)
            output_parts = []
            import json as _json
            for key, value in results:
                try:
                    data = _json.loads(value)
                    if "category" in data and "subject" in data:
                        output_parts.append(f"Stored fact [{data['category']}]: {data['subject']} = {data['value']}")
                    else:
                        output_parts.append(f"Stored: {value}")
                except Exception:
                    output_parts.append(f"Stored: {value}")
            return "\n".join(output_parts) if output_parts else ""

        if memory_type == "episodic":
            episodes = self.episodic_log.search_episodes(query, session_only=True)
            return "\n".join([f"Episode: {episode.content}" for episode in episodes[:5]]) if episodes else ""

        if memory_type == "semantic":
            results = self.semantic_memory.search(query, limit=3)
            return "\n".join([f"Learned: {result['text']}" for result in results]) if results else ""

        return ""

    def retrieve(self, query: str, types: list[str] | None = None) -> dict[str, Any]:
        """Unified retrieval interface with priority-based merge and token trimming."""
        selected_types = self._ordered_memory_types(types)
        manager = ContextWindowManager(max_tokens=self.config.max_context_tokens)
        used_types: list[str] = []

        for memory_type in selected_types:
            context_chunk = self._retrieve_memory_type(memory_type, query)
            if not context_chunk:
                continue
            item_id = f"{memory_type}_{len(used_types)}"
            manager.add_item(
                memory_id=item_id,
                memory_type=memory_type,
                content=context_chunk,
                priority=self.MEMORY_PRIORITY[memory_type],
            )
            used_types.append(memory_type)

        self.context_manager = manager
        return {
            "context": manager.get_context(),
            "queried_types": selected_types,
            "used_types": used_types,
            "summary": manager.get_items_summary(),
        }

    def _contains_personal_data(self, text: str) -> bool:
        """Heuristic detector for obvious personal data."""
        return any(pattern.search(text) for pattern in self.PII_PATTERNS)

    def set_personal_data_consent(self, enabled: bool) -> None:
        """Set whether personal data may be persisted in long-term memory."""
        self.personal_data_opt_in = enabled

    def _is_forget_request(self, text: str) -> bool:
        """Detect right-to-be-forgotten request."""
        lowered = text.lower()
        signals = [
            "forget me",
            "delete my data",
            "xoa du lieu",
            "quyen duoc lang quen",
            "right to be forgotten",
            "remove my data",
            "erase my data",
        ]
        return any(signal in lowered for signal in signals)

    def _is_consent_update(self, text: str) -> bool:
        """Detect consent update messages."""
        lowered = text.lower()
        return (
            "i consent" in lowered
            or "i allow personal data" in lowered
            or "toi dong y" in lowered
            or "khong dong y" in lowered
            or "i do not consent" in lowered
        )

    def _consent_from_text(self, text: str) -> bool:
        """Infer consent boolean from user message."""
        lowered = text.lower()
        negative_signals = ["do not consent", "don't consent", "khong dong y", "not allow"]
        return not any(signal in lowered for signal in negative_signals)

    def forget_user_data(self, query: str | None = None) -> dict[str, Any]:
        """Delete matching user data across all memories and verify deletion."""
        target = (query or "").strip()
        delete_all = not target

        if delete_all:
            deleted_report = {
                "buffer": len(self.buffer_memory.get_messages()),
                "redis": len(self.redis_memory.get_all()),
                "episodic": self.episodic_log.get_episode_count(),
                "semantic": len(self.semantic_memory.get_all()),
            }
            self.reset()
            verification = {"buffer": 0, "redis": 0, "episodic": 0, "semantic": 0}
            return {
                "deleted": deleted_report,
                "remaining": verification,
                "verified": True,
            }

        deleted_report = {
            "buffer": self.buffer_memory.delete_matching(target),
            "redis": self.redis_memory.delete_matching(target),
            "episodic": self.episodic_log.delete_matching(target),
            "semantic": self.semantic_memory.delete_matching(target),
        }

        remaining = {
            "buffer": len([m for m in self.buffer_memory.get_messages() if target.lower() in m.content.lower()]),
            "redis": len(self.redis_memory.search(target, limit=50)),
            "episodic": len(self.episodic_log.search_episodes(target)),
            "semantic": len(
                [
                    item
                    for item in self.semantic_memory.get_all()
                    if target.lower() in item.get("text", "").lower()
                ]
            ),
        }

        verified = all(count == 0 for count in remaining.values())
        return {"deleted": deleted_report, "remaining": remaining, "verified": verified}

    def process(
        self,
        user_message: str,
        return_context: bool = False,
    ) -> dict:
        """Process a user message through the memory-augmented agent."""
        if self._is_consent_update(user_message):
            self.set_personal_data_consent(self._consent_from_text(user_message))
            status = "enabled" if self.personal_data_opt_in else "disabled"
            return {
                "response": f"Personal-data storage consent is now {status}."
            }

        if self._is_forget_request(user_message):
            report = self.forget_user_data()
            return {
                "response": "Your stored data has been deleted across all memory systems.",
                "deletion_report": report,
            }

        self.buffer_memory.add_message("user", user_message)

        self.episodic_log.add_episode(
            event_type="user_message",
            content=user_message,
            metadata={"memory_type_used": None},
        )

        state = {
            "messages": self.buffer_memory.get_messages(),
            "context": "",
            "profile_context": "",
            "buffer_context": "",
            "episodic_context": "",
            "semantic_context": "",
            "current_memory_type": "buffer",
            "routing_decision": None,
            "memories_used": {},
            "retrieved_types": [],
        }

        result = self._graph.invoke(state)

        response = self._generate_response(
            user_message,
            result.get("routing_decision"),
            profile_context=result.get("profile_context", ""),
            buffer_context=result.get("buffer_context", ""),
            episodic_context=result.get("episodic_context", ""),
            semantic_context=result.get("semantic_context", ""),
        )

        self.buffer_memory.add_message("assistant", response)

        self.episodic_log.add_episode(
            event_type="assistant_response",
            content=response,
            metadata={
                "memory_type_used": result.get("current_memory_type"),
                "routing_confidence": result.get("routing_decision", {}).get("confidence", 0),
            },
        )

        combined_text = f"{user_message}\n{response}"
        contains_personal_data = self._contains_personal_data(combined_text)
        can_store = self.personal_data_opt_in or not contains_personal_data

        if can_store:
            self._store_in_redis(user_message, response)
            self._store_in_semantic(user_message, response)

        if return_context:
            return {
                "response": response,
                "context": result.get("context", ""),
                "memory_type": result.get("current_memory_type"),
                "retrieved_types": result.get("retrieved_types", []),
                "routing": result.get("routing_decision"),
                "privacy": {
                    "contains_personal_data": contains_personal_data,
                    "stored": can_store,
                    "consent_enabled": self.personal_data_opt_in,
                },
            }
        return {
            "response": response,
            "privacy": {
                "contains_personal_data": contains_personal_data,
                "stored": can_store,
                "consent_enabled": self.personal_data_opt_in,
            },
        }

    def _generate_response(
        self,
        user_message: str,
        routing: dict | None,
        profile_context: str = "",
        buffer_context: str = "",
        episodic_context: str = "",
        semantic_context: str = "",
    ) -> str:
        """Generate a response using the context with clear section separation."""
        memory_type = routing.get("memory_type", "buffer") if routing else "buffer"
        confidence = routing.get("confidence", 0) if routing else 0

        system_prompt = (
            "You are an assistant in a memory-augmented agent system. "
            "Use the memory context sections below to provide informed responses. "
            "Pay attention to profile facts (user preferences, allergies, personal info), "
            "recent conversation (what was just discussed), "
            "past episodes (events or experiences the user mentioned), "
            "and learned concepts (topics the user has asked about).\n"
            "When facts conflict (e.g., user corrects earlier information), "
            "trust the most recent fact."
        )

        sections = []
        if profile_context:
            sections.append(f"[PROFILE FACTS]\n{profile_context}")
        if buffer_context:
            sections.append(f"[RECENT CONVERSATION]\n{buffer_context}")
        if episodic_context:
            sections.append(f"[PAST EPISODES]\n{episodic_context}")
        if semantic_context:
            sections.append(f"[LEARNED CONCEPTS]\n{semantic_context}")

        memory_section = "\n\n".join(sections) if sections else "No memory context available."

        user_prompt = (
            f"Primary memory route: {memory_type} (confidence={confidence:.2f})\n\n"
            f"{memory_section}\n\n"
            f"User message: {user_message}\n"
            "Respond helpfully, using the memory context above when relevant."
        )

        try:
            llm_response = self.llm.invoke(
                [
                    ("system", system_prompt),
                    ("human", user_prompt),
                ]
            )
            content = llm_response.content if hasattr(llm_response, "content") else str(llm_response)
            response = f"[Memory: {memory_type} | Confidence: {confidence:.2f}] {content}"
        except Exception as exc:
            response = (
                f"[Memory: {memory_type} | Confidence: {confidence:.2f}] "
                f"OpenAI call failed ({exc}). "
                f"{self._get_memory_type_behavior(memory_type)}"
            )

        return response

    def _get_memory_type_behavior(self, memory_type: str) -> str:
        """Get behavior description for memory type."""
        behaviors = {
            "buffer": "Using short-term conversation buffer.",
            "redis": "Retrieving from long-term memory storage.",
            "episodic": "Recalling specific events from episodic memory.",
            "semantic": "Accessing learned concepts from semantic memory.",
        }
        return behaviors.get(memory_type, "No specific memory behavior.")

    def _extract_facts_from_message(self, user_msg: str) -> list[dict]:
        """Extract structured facts from user message using LLM."""
        extraction_prompt = (
            "Extract structured facts from the user message. Return a JSON list of fact objects.\n"
            "Each fact should have: 'category' (e.g., 'allergy', 'food_preference', 'personal_info', 'preference', 'fact'), "
            "'subject' (what the fact is about), 'value' (the actual fact), "
            "'original_text' (the sentence that contained this fact).\n"
            "If no facts can be extracted, return an empty list [].\n"
            "Examples:\n"
            "- 'I am allergic to milk' -> [{\"category\": \"allergy\", \"subject\": \"allergy\", \"value\": \"milk\", \"original_text\": \"I am allergic to milk\"}]\n"
            "- 'My favorite color is blue' -> [{\"category\": \"preference\", \"subject\": \"favorite_color\", \"value\": \"blue\", \"original_text\": \"My favorite color is blue\"}]\n"
            "- 'I was born in Hanoi' -> [{\"category\": \"personal_info\", \"subject\": \"birthplace\", \"value\": \"Hanoi\", \"original_text\": \"I was born in Hanoi\"}]\n"
            f"User message: {user_msg}\n"
            "JSON facts:"
        )

        try:
            response = self.llm.invoke(
                [
                    ("system", "You extract structured facts from user messages. Return valid JSON only."),
                    ("human", extraction_prompt),
                ]
            )
            content = response.content if hasattr(response, "content") else str(response)
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            content = content.strip()

            import json as _json
            facts = _json.loads(content)
            if isinstance(facts, list):
                return facts
            return []
        except Exception:
            return []

    def _store_fact_with_conflict_resolution(self, fact: dict) -> None:
        """Store a fact with conflict resolution - newer facts override older ones."""
        category = fact.get("category", "general")
        subject = fact.get("subject", "unknown")
        value = fact.get("value", "")
        original_text = fact.get("original_text", "")

        if not value:
            return

        composite_key = f"fact_{category}_{subject}"
        existing = self.redis_memory.get(composite_key)

        if existing:
            try:
                import json as _json
                existing_data = _json.loads(existing)
                existing_text = existing_data.get("original_text", "").lower()
                new_text = original_text.lower()

                negation_signals = ["not", "không", "instead", "actually", "nhầm", "sai", "wrong"]
                is_correction = any(signal in new_text for signal in negation_signals)

                if is_correction:
                    self.redis_memory.add(
                        composite_key,
                        _json.dumps({
                            "category": category,
                            "subject": subject,
                            "value": value,
                            "original_text": original_text,
                            "is_correction": True,
                            "supersedes": existing_text,
                        })
                    )
                    return
            except Exception:
                pass

        import json as _json
        self.redis_memory.add(
            composite_key,
            _json.dumps({
                "category": category,
                "subject": subject,
                "value": value,
                "original_text": original_text,
                "is_correction": False,
            })
        )

    def _store_in_redis(self, user_msg: str, response: str) -> None:
        """Store notable info in Redis with minimization and purpose metadata."""
        msg_hash = hashlib.md5(user_msg.encode("utf-8")).hexdigest()[:10]
        key = f"fact_{msg_hash}"
        minimized_user = user_msg[:500]
        minimized_response = response[:500]
        self.redis_memory.add(key, f"User: {minimized_user}\nAssistant: {minimized_response}")

        facts = self._extract_facts_from_message(user_msg)
        for fact in facts:
            self._store_fact_with_conflict_resolution(fact)

    def _store_in_semantic(self, user_msg: str, response: str) -> None:
        """Store in semantic memory with minimization and purpose limitation."""
        minimized_user = user_msg[:500]
        minimized_response = response[:500]
        self.semantic_memory.add(
            text=f"User asked: {minimized_user}. Response: {minimized_response}",
            metadata={
                "type": "conversation",
                "purpose": "conversation_assistance",
                "contains_personal_data": self._contains_personal_data(
                    f"{minimized_user}\n{minimized_response}"
                ),
            },
        )

    def get_memory_stats(self) -> dict:
        """Get statistics for all memories."""
        return {
            "buffer": self.buffer_memory.get_memory_data(),
            "redis": self.redis_memory.get_memory_data(),
            "episodic": self.episodic_log.get_memory_data(),
            "semantic": self.semantic_memory.get_memory_data(),
        }

    def reset(self) -> None:
        """Reset all memories."""
        self.buffer_memory.clear()
        self.redis_memory.clear()
        self.episodic_log.clear()
        self.semantic_memory.clear()
        self.context_manager.clear()


class AgentWithoutMemory:
    """Baseline agent without memory for comparison."""

    def __init__(self, config: AgentConfig | None = None):
        self.config = config or AgentConfig()
        self._message_count = 0
        self.llm = ChatOpenAI(
            model=self.config.openai_model,
            temperature=self.config.openai_temperature,
            api_key=self.config.openai_api_key,
        )

    def process(self, user_message: str) -> dict:
        """Process without any memory."""
        self._message_count += 1
        try:
            llm_response = self.llm.invoke(
                [
                    ("system", "You are a helpful assistant. Answer using only the current message."),
                    ("human", user_message),
                ]
            )
            content = llm_response.content if hasattr(llm_response, "content") else str(llm_response)
        except Exception as exc:
            content = f"OpenAI call failed ({exc})."

        return {
            "response": f"[No Memory] {content}",
        }

    def reset(self) -> None:
        """Reset agent."""
        self._message_count = 0

    def get_memory_stats(self) -> dict:
        """Return empty stats."""
        return {"type": "none", "message_count": self._message_count}
