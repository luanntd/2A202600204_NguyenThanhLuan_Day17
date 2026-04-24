"""Main entry point for Lab 17 - Multi-Memory Agent Benchmark."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.benchmark import Benchmark
from src.agent import MultiMemoryAgent, AgentWithoutMemory


def main():
    """Run the complete benchmark."""
    print("=" * 60)
    print("Lab #17: Multi-Memory Agent with LangGraph")
    print("=" * 60)

    benchmark = Benchmark(output_dir="./reports")

    print("\nRunning benchmark on 10 multi-turn conversations...")
    report = benchmark.run_full_benchmark()

    filepath = benchmark.save_report(report)
    print(f"\nReport saved to: {filepath}")

    benchmark.print_summary(report)

    print("\n--- Per-Conversation Results ---")
    for result in report.details:
        if result.agent_type == "with_memory":
            print(f"\n[Conv {result.conversation_id}] {result.conversation_name}")
            print(f"  Relevance: {result.response_relevance:.3f}")
            print(f"  Context Util: {result.context_utilization:.3f}")
            print(f"  Routing Acc: {result.routing_accuracy:.3f}" if result.routing_accuracy else "  Routing Acc: N/A")
            print(f"  Memory Hit: {result.memory_hit_rate:.3f}" if result.memory_hit_rate else "  Memory Hit: N/A")
            print(f"  Total Tokens: {result.token_total}")

    return report


if __name__ == "__main__":
    main()
