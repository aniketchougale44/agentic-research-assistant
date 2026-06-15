"""
Benchmark script — runs a set of sample questions through the agent
and reports timing, critic revision rate, and tool usage.

Usage:
  python scripts/benchmark.py
"""

import time
import statistics
from agent.graph import run_agent

SAMPLE_QUESTIONS = [
    "What is the capital of France and what is its population?",
    "What are the latest developments in AI agents in 2026?",
    "Explain the concept of reciprocal rank fusion in information retrieval.",
    "Who won the most recent Nobel Prize in Physics?",
    "What is the difference between LangGraph and CrewAI?",
]


def run_benchmark():
    times = []
    retries = []
    message_counts = []

    print(f"Running benchmark on {len(SAMPLE_QUESTIONS)} questions...\n")

    for i, question in enumerate(SAMPLE_QUESTIONS, 1):
        print(f"[{i}/{len(SAMPLE_QUESTIONS)}] {question}")
        start = time.time()
        result = run_agent(question, session_id=f"benchmark_{i}")
        elapsed = time.time() - start

        times.append(elapsed)
        retries.append(result["critic_retries"])
        message_counts.append(result["message_count"])

        print(f"  -> {elapsed:.1f}s | critic retries: {result['critic_retries']} | messages: {result['message_count']}")
        print(f"  Answer preview: {result['answer'][:150]}...\n")

    print("─" * 50)
    print("BENCHMARK RESULTS")
    print("─" * 50)
    print(f"Avg response time:     {statistics.mean(times):.1f}s")
    print(f"Min / Max time:        {min(times):.1f}s / {max(times):.1f}s")
    print(f"Critic revision rate:  {sum(1 for r in retries if r > 0)}/{len(retries)} questions needed revision")
    print(f"Avg messages per run:  {statistics.mean(message_counts):.1f}")
    print("─" * 50)


if __name__ == "__main__":
    run_benchmark()
