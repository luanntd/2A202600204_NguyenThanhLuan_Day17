"""Benchmark system for comparing agents with/without memory."""
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any

from .agent import MultiMemoryAgent, AgentWithoutMemory, AgentConfig
from conversations.conversations import get_all_conversations, Conversation


@dataclass
class BenchmarkResult:
    """Result for a single conversation test."""
    conversation_id: int
    conversation_name: str
    agent_type: str
    turns_tested: int
    response_relevance: float
    context_utilization: float
    token_efficiency: float
    routing_accuracy: float | None
    memory_hit_rate: float | None
    token_total: int
    prompt_tokens: int
    context_tokens: int
    response_tokens: int
    memory_hits_by_type: dict[str, float]
    turn_details: list[dict]


@dataclass
class BenchmarkReport:
    """Complete benchmark report."""
    timestamp: str
    total_conversations: int
    with_memory: dict[str, Any]
    without_memory: dict[str, Any]
    comparison: dict[str, Any]
    compliance_checks: dict[str, Any]
    details: list[BenchmarkResult]


class Benchmark:
    """Benchmark system for memory comparison."""

    def __init__(self, output_dir: str = "./reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _calculate_relevance(
        self,
        response: str,
        query: str,
        expected_type: str,
    ) -> float:
        """Calculate response relevance score (0-1)."""
        score = 0.5
        query_lower = query.lower()
        response_lower = response.lower()

        keywords = {
            "buffer": ["cart", "table", "reservation", "apple", "task", "project", "deadline", "team", "member"],
            "redis": ["birthday", "favorite", "preference", "italian", "dark mode", "like", "food"],
            "episodic": ["visited", "travel", "city", "watched", "worked", "event", "happened"],
            "semantic": ["learned", "concept", "topic", "explain", "machine learning", "neural", "design"],
        }

        type_keywords = keywords.get(expected_type, [])
        matched = sum(1 for kw in type_keywords if kw in response_lower)
        if matched > 0:
            score += min(0.3, matched * 0.1)

        if query_lower[:10] in response_lower:
            score += 0.1

        return min(1.0, score)

    def _calculate_context_utilization(
        self,
        response: str,
        memory_context: str,
    ) -> float:
        """Calculate how well context was utilized (0-1)."""
        if not memory_context:
            return 0.0
        context_words = set(memory_context.lower().split())
        response_words = set(response.lower().split())
        overlap = len(context_words & response_words)
        return min(1.0, overlap / max(len(context_words), 1))

    def _calculate_token_efficiency(
        self,
        response_tokens: int,
        context_tokens: int,
    ) -> float:
        """Calculate token efficiency (0-1, higher is better)."""
        if context_tokens == 0:
            return 1.0 if response_tokens < 100 else 0.5
        ratio = response_tokens / context_tokens
        if ratio < 0.1:
            return 1.0
        elif ratio < 0.5:
            return 0.8
        elif ratio < 1.0:
            return 0.6
        return 0.4

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        try:
            import tiktoken
            enc = tiktoken.get_encoding("cl100k_base")
            return len(enc.encode(text))
        except Exception:
            return len(text) // 4

    def run_compliance_smoke_checks(self) -> dict[str, Any]:
        """Run quick checks for unified retrieval and privacy/forget flows."""
        config = AgentConfig(max_context_tokens=1200)
        agent = MultiMemoryAgent(config)
        agent.reset()

        # Fill all memory layers with a small interaction set.
        agent.process("I consent to personal data storage")
        agent.process("My email is bob@example.com", return_context=True)
        agent.process("I like Italian food", return_context=True)
        agent.process("Last week I visited Da Nang", return_context=True)

        retrieval = agent.retrieve("what do I like", types=["all"])
        queried_types = retrieval.get("queried_types", [])
        unified_retrieve_ok = (
            queried_types == ["buffer", "redis", "episodic", "semantic"]
            and bool(retrieval.get("context", ""))
        )

        forget_report = agent.forget_user_data("bob@example.com")
        forget_verified = bool(forget_report.get("verified", False))

        return {
            "unified_retrieve": {
                "ok": unified_retrieve_ok,
                "queried_types": queried_types,
                "used_types": retrieval.get("used_types", []),
            },
            "privacy_forget": {
                "ok": forget_verified,
                "report": forget_report,
            },
        }

    def run_conversation(
        self,
        agent: MultiMemoryAgent | AgentWithoutMemory,
        conversation: Conversation,
        track_routing: bool = True,
    ) -> BenchmarkResult:
        """Run a single conversation through an agent."""
        agent.reset()
        turn_details = []
        total_tokens = 0
        prompt_tokens_total = 0
        context_tokens_total = 0
        response_tokens_total = 0
        relevance_scores = []
        context_utils = []
        routing_accuracies = []
        memory_hits = []
        memory_hit_map: dict[str, list[float]] = {
            "buffer": [],
            "redis": [],
            "episodic": [],
            "semantic": [],
        }

        for i, turn in enumerate(conversation.turns):
            if isinstance(agent, AgentWithoutMemory):
                result = agent.process(turn)
                routing_accuracy = None
                memory_hit = None
                context_str = ""
                memory_type = "none"
            else:
                result = agent.process(turn, return_context=True)
                routing_accuracy = result.get("routing", {}).get("confidence", 0)
                context_str = result.get("context", "")
                expected_type = conversation.expected_memory_types[i]
                actual_type = result.get("memory_type", "buffer")
                memory_type = actual_type
                routing_accuracies.append(1.0 if actual_type == expected_type else 0.0)
                memory_hits.append(1.0 if context_str else 0.0)
                if actual_type in memory_hit_map:
                    memory_hit_map[actual_type].append(1.0 if context_str else 0.0)

            response = result.get("response", "")
            prompt_tokens = self._count_tokens(turn)
            context_tokens = self._count_tokens(context_str)
            response_tokens = self._count_tokens(response)

            total_tokens += prompt_tokens + context_tokens + response_tokens
            prompt_tokens_total += prompt_tokens
            context_tokens_total += context_tokens
            response_tokens_total += response_tokens

            relevance = self._calculate_relevance(
                response, turn, conversation.expected_memory_types[i]
            )
            relevance_scores.append(relevance)

            context_util = self._calculate_context_utilization(response, context_str)
            context_utils.append(context_util)

            turn_details.append({
                "turn": i + 1,
                "query": turn,
                "response": response[:100],
                "relevance": relevance,
                "memory_type": memory_type,
                "prompt_tokens": prompt_tokens,
                "context_tokens": context_tokens,
                "response_tokens": response_tokens,
            })

        avg_relevance = sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0
        avg_context_util = sum(context_utils) / len(context_utils) if context_utils else 0
        token_eff = self._calculate_token_efficiency(response_tokens_total, max(context_tokens_total, 1))
        avg_routing = sum(routing_accuracies) / len(routing_accuracies) if routing_accuracies else None
        avg_memory_hit = sum(memory_hits) / len(memory_hits) if memory_hits else None
        memory_hits_by_type = {
            key: (sum(values) / len(values) if values else 0.0)
            for key, values in memory_hit_map.items()
        }

        agent_type = "with_memory" if isinstance(agent, MultiMemoryAgent) else "without_memory"

        return BenchmarkResult(
            conversation_id=conversation.id,
            conversation_name=conversation.name,
            agent_type=agent_type,
            turns_tested=len(conversation.turns),
            response_relevance=avg_relevance,
            context_utilization=avg_context_util,
            token_efficiency=token_eff,
            routing_accuracy=avg_routing,
            memory_hit_rate=avg_memory_hit,
            token_total=total_tokens,
            prompt_tokens=prompt_tokens_total,
            context_tokens=context_tokens_total,
            response_tokens=response_tokens_total,
            memory_hits_by_type=memory_hits_by_type,
            turn_details=turn_details,
        )

    def run_full_benchmark(self) -> BenchmarkReport:
        """Run benchmark on all 10 conversations."""
        conversations = get_all_conversations()
        config = AgentConfig(max_context_tokens=8000)

        with_memory_agent = MultiMemoryAgent(config)
        without_memory_agent = AgentWithoutMemory(config=config)

        with_memory_results: list[BenchmarkResult] = []
        without_memory_results: list[BenchmarkResult] = []

        for conv in conversations:
            print(f"Testing conversation {conv.id}: {conv.name}")

            result_with = self.run_conversation(with_memory_agent, conv, track_routing=True)
            with_memory_results.append(result_with)

            result_without = self.run_conversation(without_memory_agent, conv, track_routing=False)
            without_memory_results.append(result_without)

        def avg_results(results: list[BenchmarkResult]) -> dict[str, float]:
            if not results:
                return {}
            routing_results = [r for r in results if r.routing_accuracy is not None]
            memory_hit_results = [r for r in results if r.memory_hit_rate is not None]

            memory_types = ["buffer", "redis", "episodic", "semantic"]
            hit_rates = {
                f"memory_hit_{m}": sum(r.memory_hits_by_type.get(m, 0.0) for r in results) / len(results)
                for m in memory_types
            }

            return {
                "avg_relevance": sum(r.response_relevance for r in results) / len(results),
                "avg_context_utilization": sum(r.context_utilization for r in results) / len(results),
                "avg_token_efficiency": sum(r.token_efficiency for r in results) / len(results),
                "avg_routing_accuracy": sum(r.routing_accuracy for r in routing_results) / len(routing_results) if routing_results else None,
                "avg_memory_hit_rate": sum(r.memory_hit_rate for r in memory_hit_results) / len(memory_hit_results) if memory_hit_results else None,
                "total_tokens": sum(r.token_total for r in results),
                "total_prompt_tokens": sum(r.prompt_tokens for r in results),
                "total_context_tokens": sum(r.context_tokens for r in results),
                "total_response_tokens": sum(r.response_tokens for r in results),
                **hit_rates,
            }

        comparison = {
            "relevance_improvement": (
                avg_results(with_memory_results)["avg_relevance"] -
                avg_results(without_memory_results)["avg_relevance"]
            ),
            "context_util_improvement": (
                avg_results(with_memory_results)["avg_context_utilization"] -
                avg_results(without_memory_results)["avg_context_utilization"]
            ),
            "token_efficiency_change": (
                avg_results(with_memory_results)["avg_token_efficiency"] -
                avg_results(without_memory_results)["avg_token_efficiency"]
            ),
            "token_budget_breakdown": {
                "with_memory": {
                    "prompt": avg_results(with_memory_results)["total_prompt_tokens"],
                    "context": avg_results(with_memory_results)["total_context_tokens"],
                    "response": avg_results(with_memory_results)["total_response_tokens"],
                },
                "without_memory": {
                    "prompt": avg_results(without_memory_results)["total_prompt_tokens"],
                    "context": avg_results(without_memory_results)["total_context_tokens"],
                    "response": avg_results(without_memory_results)["total_response_tokens"],
                },
            },
        }

        report = BenchmarkReport(
            timestamp=datetime.now().isoformat(),
            total_conversations=len(conversations),
            with_memory=avg_results(with_memory_results),
            without_memory=avg_results(without_memory_results),
            comparison=comparison,
            compliance_checks=self.run_compliance_smoke_checks(),
            details=with_memory_results + without_memory_results,
        )

        return report

    def save_report(self, report: BenchmarkReport, filename: str | None = None) -> str:
        """Save report to JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"benchmark_report_{timestamp}.json"

        filepath = os.path.join(self.output_dir, filename)

        report_dict = {
            "timestamp": report.timestamp,
            "total_conversations": report.total_conversations,
            "with_memory": report.with_memory,
            "without_memory": report.without_memory,
            "comparison": report.comparison,
            "compliance_checks": report.compliance_checks,
            "details": [asdict(r) for r in report.details],
        }

        with open(filepath, "w") as f:
            json.dump(report_dict, f, indent=2)

        return filepath

    def print_summary(self, report: BenchmarkReport) -> None:
        """Print a human-readable summary."""
        print("\n" + "=" * 60)
        print("BENCHMARK REPORT SUMMARY")
        print("=" * 60)
        print(f"Timestamp: {report.timestamp}")
        print(f"Total Conversations: {report.total_conversations}")
        print("\n--- WITH MEMORY ---")
        for k, v in report.with_memory.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        print("\n--- WITHOUT MEMORY ---")
        for k, v in report.without_memory.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        print("\n--- COMPARISON (Improvement) ---")
        for k, v in report.comparison.items():
            if isinstance(v, (int, float)):
                sign = "+" if v >= 0 else ""
                print(f"  {k}: {sign}{v:.4f}")
            else:
                print(f"  {k}: {v}")
        print("\n--- COMPLIANCE CHECKS ---")
        for k, v in report.compliance_checks.items():
            print(f"  {k}: {v}")
        print("=" * 60)
