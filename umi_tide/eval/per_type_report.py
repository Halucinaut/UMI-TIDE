"""Per-task-type breakdown report."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from collections import defaultdict
from typing import Dict, List

from umi_tide.agent import AgentConfig, ToolAgent
from umi_tide.eval.metrics import summarize
from umi_tide.eval.tasks import (
    build_all_tasks,
    CostDifferentialTask,
    RecoveryValueTask,
    StrongInterferenceTask,
    MultiStepTask,
    TrapTask,
    ToolTask,
)
from umi_tide.memory import ForgettingPolicy, JsonMemoryStore, RetrievalConfig, Retriever, ScoringConfig, UtilityScorer


def classify_task_type(task) -> str:
    """Classify task into category."""
    if isinstance(task, CostDifferentialTask):
        return "cost_differential"
    if isinstance(task, RecoveryValueTask):
        return "recovery_value"
    if isinstance(task, StrongInterferenceTask):
        return "strong_interference"
    if isinstance(task, MultiStepTask):
        return "multi_step"
    if isinstance(task, TrapTask):
        return "trap"
    if isinstance(task, ToolTask):
        # Check if it's a basic task type
        basic_types = [
            "config_lookup", "csv_filter", "api_retry", "log_triage",
            "git_branch", "db_backup", "docker_deploy", "ssl_renew",
            "env_rotate", "cache_invalidate", "config_lookup_db", "csv_filter_pro",
            "ssl_renew_v2", "env_rotate_v2", "deploy_pipeline", "migrate_backup",
        ]
        if task.task_type in basic_types:
            return "basic"
        return "other"
    return "unknown"


def run_per_type_benchmark(episodes: int = 10) -> Dict[str, Dict]:
    """Run benchmark and break down results by task type."""
    all_tasks = build_all_tasks(episodes=episodes)

    # Group tasks by type
    tasks_by_type: Dict[str, List] = defaultdict(list)
    for task in all_tasks:
        tasks_by_type[classify_task_type(task)].append(task)

    configs = {
        "semantic_summary": {
            "agent": AgentConfig(use_memory=True, score_memory=False, summary_only=True),
            "retrieval": RetrievalConfig(semantic_weight=0.9, utility_weight=0.0, confidence_weight=0.05, recency_weight=0.05),
            "scoring": None,
            "forgetting": None,
        },
        "value_no_forgetting": {
            "agent": AgentConfig(use_memory=True, score_memory=True),
            "retrieval": RetrievalConfig(),
            "scoring": ScoringConfig(min_active_score=-10.0),
            "forgetting": None,
        },
        "value_soft_suppression": {
            "agent": AgentConfig(use_memory=True, score_memory=True, forget_after_task=True),
            "retrieval": RetrievalConfig(include_suppressed=True),
            "scoring": ScoringConfig(min_active_score=-10.0),
            "forgetting": ForgettingPolicy(),
        },
    }

    results_by_type: Dict[str, Dict] = defaultdict(dict)

    for name, config in configs.items():
        root = Path(tempfile.mkdtemp(prefix="umi-per-type-"))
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

        # Run all tasks in sequence
        all_results = []
        for task in all_tasks:
            result = agent.run(task)
            all_results.append(result)

        # Break down by task type
        for task_type, tasks in tasks_by_type.items():
            type_results = [r for r in all_results if classify_task_type(
                next(t for t in all_tasks if t.task_id == r.task_id)
            ) == task_type]
            if type_results:
                type_summary = summarize(f"{name}_{task_type}", type_results, store)
                results_by_type[task_type][name] = type_summary.to_dict()

    return dict(results_by_type)


def print_per_type_report(results: Dict[str, Dict]) -> None:
    """Print formatted per-type report."""
    print("\n=== Per-Task-Type Breakdown ===\n")

    for task_type in ["basic", "cost_differential", "recovery_value", "strong_interference", "multi_step", "trap"]:
        if task_type not in results:
            continue

        print(f"--- {task_type} ---")
        print(f"{'mode':<25} {'success':<8} {'steps':<6} {'pollution':<9} {'fp_rate':<8}")
        for mode, data in results[task_type].items():
            print(
                f"{mode:<25} "
                f"{data['success_rate']:<8.3f} "
                f"{data['average_steps']:<6.2f} "
                f"{data['pollution_rate']:<9.3f} "
                f"{data['deletion_false_positive_rate']:<8.3f}"
            )
        print()


if __name__ == "__main__":
    results = run_per_type_benchmark(episodes=10)
    print_per_type_report(results)

    with open("per_type_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to per_type_results.json")