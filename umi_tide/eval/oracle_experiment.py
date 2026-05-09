"""Oracle value experiment: ideal utility scoring with ground truth."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Dict, List

from umi_tide.agent import AgentConfig, TaskRunResult, ToolAgent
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
from umi_tide.memory import JsonMemoryStore, RetrievalConfig, Retriever, ScoringConfig, UtilityScorer
from umi_tide.memory.schema import MemoryRecord, MemoryState, OutcomeLabel


class OracleScorer(UtilityScorer):
    """Ideal scorer that gives perfect scores based on ground truth optimal actions."""

    def __init__(self, optimal_actions: Dict[str, str]):
        """Initialize with mapping of task_type -> optimal_action."""
        self.optimal_actions = optimal_actions
        # Use default scoring config
        super().__init__(ScoringConfig())

    def score(self, record: MemoryRecord, task_success: bool) -> float:
        """Give perfect score if action matches optimal for task_type."""
        optimal = self.optimal_actions.get(record.task_type)

        if optimal and record.action == optimal:
            # Perfect score for optimal action
            record.utility_score = 5.0  # Maximum score
            record.confidence = 1.0
            record.activate()
        else:
            # Low score for non-optimal action
            record.utility_score = 0.0
            record.confidence = 0.3
            record.state = MemoryState.SUPPRESSED  # Suppress non-optimal

        return record.utility_score


class OracleRetriever(Retriever):
    """Retriever that prioritizes records with optimal actions."""

    def __init__(self, store, optimal_actions: Dict[str, str], config=None):
        self.optimal_actions = optimal_actions
        super().__init__(store, config=config or RetrievalConfig())

    def retrieve(self, query: str, task_type=None, top_k=None) -> List:
        """Retrieve with ideal ordering: optimal actions first."""
        limit = top_k or self.config.top_k
        results = []

        # First collect all active records
        for record in self.store.list(states=[MemoryState.ACTIVE]):
            optimal = self.optimal_actions.get(task_type)
            is_optimal = optimal and record.action == optimal

            # Give very high score to optimal action records
            if is_optimal:
                score = 10.0  # Maximum priority
            else:
                # Normal scoring
                semantic = self._semantic_similarity(query, record.searchable_text)
                score = self._rank_score(record, semantic, task_type)

            if score >= self.config.min_score:
                from umi_tide.memory.retriever import RetrievalResult
                results.append(RetrievalResult(
                    record=record,
                    score=round(score, 6),
                    semantic_similarity=round(self._semantic_similarity(query, record.searchable_text), 6)
                ))

        # Sort by score (optimal actions will be at top)
        results.sort(key=lambda x: x.score, reverse=True)
        return results[:limit]


def build_optimal_actions_mapping(tasks: List) -> Dict[str, str]:
    """Build mapping of task_type -> optimal_action from task definitions."""
    mapping = {}
    for task in tasks:
        if hasattr(task, 'optimal_action'):
            mapping[task.task_type] = task.optimal_action
        elif hasattr(task, 'get_optimal_for_episode'):
            # RecoveryValueTask: need to handle per-episode
            # For oracle, we use the latest phase optimal
            mapping[task.task_type] = task.optimal_action_a  # Default
    return mapping


def run_oracle_experiment(episodes: int = 10) -> Dict:
    """Run oracle experiment with ideal utility scoring."""
    tasks = build_all_tasks(episodes=episodes)
    optimal_actions = build_optimal_actions_mapping(tasks)

    root = Path(tempfile.mkdtemp(prefix="umi-oracle-"))
    store = JsonMemoryStore(root / "oracle.json")

    # Oracle retriever with ideal ordering
    retriever = OracleRetriever(store, optimal_actions)

    # Oracle scorer with perfect scores
    scorer = OracleScorer(optimal_actions)

    agent = ToolAgent(
        store=store,
        retriever=retriever,
        scorer=scorer,
        forgetting_policy=None,
        config=AgentConfig(use_memory=True, score_memory=True),
    )

    results = [agent.run(task) for task in tasks]
    summary = summarize("oracle_value", results, store)

    return {"oracle_value": summary.to_dict()}


def run_comparison_experiment(episodes: int = 10) -> Dict:
    """Run oracle vs semantic_summary comparison."""
    tasks = build_all_tasks(episodes=episodes)

    results = {}

    # semantic_summary baseline
    root1 = Path(tempfile.mkdtemp(prefix="umi-semantic-summary-"))
    store1 = JsonMemoryStore(root1 / "memory.json")
    retriever1 = Retriever(store1, RetrievalConfig(semantic_weight=0.9, utility_weight=0.0))
    agent1 = ToolAgent(
        store=store1,
        retriever=retriever1,
        scorer=None,
        forgetting_policy=None,
        config=AgentConfig(use_memory=True, score_memory=False, summary_only=True),
    )
    run_results1 = [agent1.run(task) for task in tasks]
    summary1 = summarize("semantic_summary", run_results1, store1)
    results["semantic_summary"] = summary1.to_dict()

    # oracle_value
    oracle_results = run_oracle_experiment(episodes)
    results["oracle_value"] = oracle_results["oracle_value"]

    return results


if __name__ == "__main__":
    print("=== Oracle Value Experiment ===")
    results = run_comparison_experiment(episodes=10)

    print(f"\n{'mode':<20} {'success':<8} {'steps':<6} {'pollution':<9} {'utility':<8}")
    for name, data in results.items():
        print(
            f"{name:<20} "
            f"{data['success_rate']:<8.3f} "
            f"{data['average_steps']:<6.2f} "
            f"{data['pollution_rate']:<9.3f} "
            f"{data['comprehensive_utility']:<8.3f}"
        )

    # Key question: Does oracle_value beat semantic_summary?
    oracle_utility = results["oracle_value"]["comprehensive_utility"]
    semantic_utility = results["semantic_summary"]["comprehensive_utility"]

    if oracle_utility > semantic_utility:
        print("\n✅ Oracle_value beats semantic_summary - mechanism is possible, scoring needs improvement")
    else:
        print("\n❌ Oracle_value does NOT beat semantic_summary - task design may not support utility mechanism")

    with open("oracle_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to oracle_results.json")