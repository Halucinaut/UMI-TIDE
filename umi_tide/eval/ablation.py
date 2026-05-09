"""Ablation study: systematically adjust weights to observe impact."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List

from umi_tide.agent import AgentConfig, ToolAgent
from umi_tide.eval.metrics import summarize
from umi_tide.eval.tasks import build_all_tasks
from umi_tide.memory import ForgettingPolicy, JsonMemoryStore, RetrievalConfig, Retriever, ScoringConfig, UtilityScorer


def run_ablation(episodes: int = 10) -> Dict[str, Dict]:
    """Run ablation study with different weight configurations."""
    tasks = build_all_tasks(episodes=episodes)
    results = {}

    # Base configurations to test
    configs = {
        # Semantic-only variants
        "semantic_weight_0.3": RetrievalConfig(semantic_weight=0.3, utility_weight=0.0),
        "semantic_weight_0.5": RetrievalConfig(semantic_weight=0.5, utility_weight=0.0),
        "semantic_weight_0.7": RetrievalConfig(semantic_weight=0.7, utility_weight=0.0),
        "semantic_weight_0.9": RetrievalConfig(semantic_weight=0.9, utility_weight=0.0),

        # Utility-only variants
        "utility_weight_0.2": RetrievalConfig(semantic_weight=0.5, utility_weight=0.2),
        "utility_weight_0.4": RetrievalConfig(semantic_weight=0.5, utility_weight=0.4),
        "utility_weight_0.6": RetrievalConfig(semantic_weight=0.5, utility_weight=0.6),

        # Combined variants
        "semantic_0.3_utility_0.5": RetrievalConfig(semantic_weight=0.3, utility_weight=0.5),
        "semantic_0.5_utility_0.3": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3),
        "semantic_0.7_utility_0.2": RetrievalConfig(semantic_weight=0.7, utility_weight=0.2),

        # Confidence variants
        "confidence_0.05": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, confidence_weight=0.05),
        "confidence_0.15": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, confidence_weight=0.15),
        "confidence_0.25": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, confidence_weight=0.25),

        # Task match variants
        "task_match_0.0": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, task_match_weight=0.0),
        "task_match_0.1": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, task_match_weight=0.1),
        "task_match_0.2": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, task_match_weight=0.2),

        # Conflict penalty variants
        "conflict_0.0": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, conflict_weight=0.0),
        "conflict_0.3": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, conflict_weight=0.3),
        "conflict_0.5": RetrievalConfig(semantic_weight=0.5, utility_weight=0.3, conflict_weight=0.5),

        # Default value configuration
        "default_value": RetrievalConfig(),
    }

    for name, retrieval_config in configs.items():
        root = Path(tempfile.mkdtemp(prefix="umi-ablation-"))
        store = JsonMemoryStore(root / "memory.json")
        retriever = Retriever(store, config=retrieval_config)
        scorer = UtilityScorer(ScoringConfig())
        agent = ToolAgent(
            store=store,
            retriever=retriever,
            scorer=scorer,
            forgetting_policy=None,
            config=AgentConfig(use_memory=True, score_memory=True),
        )
        run_results = [agent.run(task) for task in tasks]
        summary = summarize(name, run_results, store)
        results[name] = summary.to_dict()
        print(f"{name:<25} success={summary.success_rate:.2f} steps={summary.average_steps:.2f}")

    return results


def run_scoring_ablation(episodes: int = 10) -> Dict[str, Dict]:
    """Run ablation study for scoring weights."""
    tasks = build_all_tasks(episodes=episodes)
    results = {}

    configs = {
        "score_task_success_1.0": ScoringConfig(task_success_weight=1.0),
        "score_task_success_2.0": ScoringConfig(task_success_weight=2.0),
        "score_task_success_3.0": ScoringConfig(task_success_weight=3.0),
        "score_local_success_0.5": ScoringConfig(local_success_weight=0.5),
        "score_local_success_1.0": ScoringConfig(local_success_weight=1.0),
        "score_local_success_1.5": ScoringConfig(local_success_weight=1.5),
        "score_conflict_0.5": ScoringConfig(conflict_weight=0.5),
        "score_conflict_1.0": ScoringConfig(conflict_weight=1.0),
        "score_conflict_1.5": ScoringConfig(conflict_weight=1.5),
        "score_default": ScoringConfig(),
    }

    for name, scoring_config in configs.items():
        root = Path(tempfile.mkdtemp(prefix="umi-ablation-"))
        store = JsonMemoryStore(root / "memory.json")
        retriever = Retriever(store, config=RetrievalConfig())
        scorer = UtilityScorer(scoring_config)
        agent = ToolAgent(
            store=store,
            retriever=retriever,
            scorer=scorer,
            forgetting_policy=None,
            config=AgentConfig(use_memory=True, score_memory=True),
        )
        run_results = [agent.run(task) for task in tasks]
        summary = summarize(name, run_results, store)
        results[name] = summary.to_dict()
        print(f"{name:<25} success={summary.success_rate:.2f} steps={summary.average_steps:.2f}")

    return results


if __name__ == "__main__":
    print("=== Retrieval Weight Ablation ===")
    retrieval_results = run_ablation(episodes=10)
    print("\n=== Scoring Weight Ablation ===")
    scoring_results = run_scoring_ablation(episodes=10)

    # Save results
    all_results = {"retrieval": retrieval_results, "scoring": scoring_results}
    with open("ablation_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nResults saved to ablation_results.json")