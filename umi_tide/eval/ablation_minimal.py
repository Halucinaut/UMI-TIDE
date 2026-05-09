"""Minimal ablation study: compare semantic, value, value_forgetting with weights disabled."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from umi_tide.agent import AgentConfig, ToolAgent
from umi_tide.eval.metrics import summarize
from umi_tide.eval.tasks import build_all_tasks
from umi_tide.memory import ForgettingPolicy, JsonMemoryStore, RetrievalConfig, Retriever, ScoringConfig, UtilityScorer


def run_minimal_ablation(episodes: int = 10):
    """Run minimal ablation comparing semantic vs value with different weights."""
    tasks = build_all_tasks(episodes=episodes)
    results = {}

    configs = {
        # Semantic baseline
        "semantic": {
            "retrieval": RetrievalConfig(semantic_weight=0.95, utility_weight=0.0, confidence_weight=0.05),
            "scoring": None,
            "forgetting": None,
            "agent": AgentConfig(use_memory=True, score_memory=False),
        },
        # Value baseline
        "value": {
            "retrieval": RetrievalConfig(),  # Default with utility_weight
            "scoring": ScoringConfig(),
            "forgetting": None,
            "agent": AgentConfig(use_memory=True, score_memory=True),
        },
        # Value with forgetting
        "value_forgetting": {
            "retrieval": RetrievalConfig(),
            "scoring": ScoringConfig(),
            "forgetting": ForgettingPolicy(),
            "agent": AgentConfig(use_memory=True, score_memory=True, forget_after_task=True),
        },
        # Ablation: disable utility_weight
        "value_no_utility": {
            "retrieval": RetrievalConfig(semantic_weight=0.55, utility_weight=0.0, confidence_weight=0.1),
            "scoring": ScoringConfig(),
            "forgetting": None,
            "agent": AgentConfig(use_memory=True, score_memory=True),
        },
        # Ablation: disable conflict_weight
        "value_no_conflict": {
            "retrieval": RetrievalConfig(semantic_weight=0.55, utility_weight=0.25, confidence_weight=0.1, conflict_weight=0.0),
            "scoring": ScoringConfig(),
            "forgetting": None,
            "agent": AgentConfig(use_memory=True, score_memory=True),
        },
        # Ablation: disable task_match_weight
        "value_no_task_match": {
            "retrieval": RetrievalConfig(semantic_weight=0.55, utility_weight=0.25, confidence_weight=0.1, task_match_weight=0.0),
            "scoring": ScoringConfig(),
            "forgetting": None,
            "agent": AgentConfig(use_memory=True, score_memory=True),
        },
        # Ablation: utility_weight only (no semantic)
        "value_only_utility": {
            "retrieval": RetrievalConfig(semantic_weight=0.0, utility_weight=0.8, confidence_weight=0.1),
            "scoring": ScoringConfig(),
            "forgetting": None,
            "agent": AgentConfig(use_memory=True, score_memory=True),
        },
    }

    for name, config in configs.items():
        root = Path(tempfile.mkdtemp(prefix="umi-ablation-"))
        store = JsonMemoryStore(root / "memory.json")
        retriever = Retriever(store, config=config["retrieval"])
        scorer = UtilityScorer(config["scoring"]) if config["scoring"] else None
        agent = ToolAgent(
            store=store,
            retriever=retriever,
            scorer=scorer,
            forgetting_policy=config["forgetting"],
            config=config["agent"],
        )
        run_results = [agent.run(task) for task in tasks]
        summary = summarize(name, run_results, store)
        results[name] = summary.to_dict()
        print(f"{name:<20} success={summary.success_rate:.3f} steps={summary.average_steps:.2f} "
              f"pollution={summary.pollution_rate:.3f} deletion_fp={summary.deletion_false_positive_rate:.3f}")

    return results


if __name__ == "__main__":
    print("=== Minimal Ablation Study ===")
    results = run_minimal_ablation(episodes=10)
    with open("ablation_minimal_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to ablation_minimal_results.json")