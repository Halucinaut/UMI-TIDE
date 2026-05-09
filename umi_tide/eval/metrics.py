from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List
from collections import defaultdict

from umi_tide.agent.tool_agent import TaskRunResult
from umi_tide.memory.schema import MemoryRecord, MemoryState
from umi_tide.memory.store import MemoryStore
from umi_tide.memory.text import cosine_similarity


@dataclass(frozen=True)
class UtilityWeights:
    """Weights for computing comprehensive utility score."""
    success_reward: float = 1.0
    step_cost: float = 0.1
    pollution_penalty: float = 0.5
    memory_cost_per_record: float = 0.01  # Normalized: cost per memory record
    false_positive_penalty: float = 0.3


# Predefined weight configurations for comparison
WEIGHTS_LOW_MEMORY = UtilityWeights(memory_cost_per_record=0.005)
WEIGHTS_MEDIUM_MEMORY = UtilityWeights(memory_cost_per_record=0.01)
WEIGHTS_HIGH_MEMORY = UtilityWeights(memory_cost_per_record=0.02)


@dataclass(frozen=True)
class EvaluationSummary:
    name: str
    tasks: int
    success_rate: float
    average_steps: float
    tool_calls: int
    memory_records: int
    active_records: int
    deprecated_records: int
    suppressed_records: int  # New field for suppressed state
    evidence_utilization_rate: float
    pollution_rate: float
    redundancy_rate: float
    deletion_false_positive_rate: float
    comprehensive_utility: float  # New field

    def to_dict(self) -> Dict[str, float]:
        return {
            "tasks": self.tasks,
            "success_rate": self.success_rate,
            "average_steps": self.average_steps,
            "tool_calls": self.tool_calls,
            "memory_records": self.memory_records,
            "active_records": self.active_records,
            "deprecated_records": self.deprecated_records,
            "suppressed_records": self.suppressed_records,
            "evidence_utilization_rate": self.evidence_utilization_rate,
            "pollution_rate": self.pollution_rate,
            "redundancy_rate": self.redundancy_rate,
            "deletion_false_positive_rate": self.deletion_false_positive_rate,
            "comprehensive_utility": self.comprehensive_utility,
        }


def compute_comprehensive_utility(
    success_rate: float,
    average_steps: float,
    pollution_rate: float,
    memory_records: int,
    tasks: int,  # Added for normalization
    deletion_false_positive_rate: float,
    weights: UtilityWeights = UtilityWeights(),
) -> float:
    """Compute comprehensive utility score with normalized memory cost.

    utility = success_reward * success_rate
              - step_cost * average_steps
              - pollution_penalty * pollution_rate
              - memory_cost * (memory_records / tasks)  # Normalized
              - false_positive_penalty * deletion_false_positive_rate
    """
    normalized_memory_cost = memory_records / tasks if tasks > 0 else 0.0
    utility = (
        weights.success_reward * success_rate
        - weights.step_cost * average_steps
        - weights.pollution_penalty * pollution_rate
        - weights.memory_cost_per_record * normalized_memory_cost
        - weights.false_positive_penalty * deletion_false_positive_rate
    )
    return round(utility, 6)


def _compute_pollution_rate(results: List[TaskRunResult]) -> float:
    """Compute pollution rate based on execution traces.

    Pollution rate = number of tasks where memory-recommended action caused failure / total tasks with retrieved memory

    A task is "polluted" if:
    1. Memory was retrieved (retrieved_memory_ids not empty)
    2. Memory-recommended action was executed and caused failure or wasted steps
    3. Or memory blocked success by exhausting max_steps before reaching optimal action
    """
    total_with_memory = 0
    polluted_tasks = 0

    for result in results:
        if result.retrieved_memory_ids:
            total_with_memory += 1
            if result.failed_due_to_memory or result.memory_pollution_count > 0:
                polluted_tasks += 1

    return round(polluted_tasks / total_with_memory if total_with_memory else 0.0, 6)


def _compute_redundancy_rate(store: MemoryStore, threshold: float = 0.85) -> float:
    active_records = store.list(states=[MemoryState.ACTIVE])
    if len(active_records) < 2:
        return 0.0

    redundant = 0
    checked: set[str] = set()
    for i, rec_a in enumerate(active_records):
        if rec_a.id in checked:
            continue
        for rec_b in active_records[i + 1 :]:
            if rec_b.id in checked:
                continue
            sim = cosine_similarity(rec_a.searchable_text, rec_b.searchable_text)
            if (
                sim >= threshold
                and rec_a.outcome_label == rec_b.outcome_label
                and rec_a.task_type == rec_b.task_type
                and rec_a.action == rec_b.action
            ):
                redundant += 1
                checked.add(rec_b.id)
                break
    return round(redundant / len(active_records) if active_records else 0.0, 6)


def _compute_deletion_false_positive_rate(
    store: MemoryStore, results: List[TaskRunResult]
) -> float:
    """Compute deletion false positive rate based on execution traces.

    A deprecated record is a false positive if its task_type + action appears in a later successful task's execution trace.

    This measures whether the forgetting policy deleted records that would have been useful later.
    """
    deprecated_records = store.list(states=[MemoryState.DEPRECATED])
    if not deprecated_records:
        return 0.0

    # Build a map of successful execution traces: task_type -> set of actions that led to success
    success_traces_by_type: Dict[str, set] = defaultdict(set)
    for result in results:
        if result.success and result.executed_actions:
            success_traces_by_type[result.task_type].update(result.executed_actions)

    false_positive = 0
    for dep in deprecated_records:
        # Check if deprecated record's task_type + action appears in later successful traces
        if dep.task_type in success_traces_by_type:
            if dep.action in success_traces_by_type[dep.task_type]:
                false_positive += 1

    return round(false_positive / len(deprecated_records) if deprecated_records else 0.0, 6)


def summarize(
    name: str,
    results: Iterable[TaskRunResult],
    store: MemoryStore,
    weights: UtilityWeights = UtilityWeights(),
) -> EvaluationSummary:
    result_list: List[TaskRunResult] = list(results)
    total = len(result_list)
    successes = sum(1 for result in result_list if result.success)
    steps = sum(result.steps for result in result_list)
    tool_calls = sum(result.tool_calls for result in result_list)
    used = sum(1 for result in result_list if result.used_memory_ids)
    active = len(store.list(states=[MemoryState.ACTIVE]))
    suppressed = len(store.list(states=[MemoryState.SUPPRESSED]))
    deprecated = len(store.list(states=[MemoryState.DEPRECATED]))

    success_rate = round(successes / total if total else 0.0, 6)
    average_steps = round(steps / total if total else 0.0, 6)
    pollution_rate = _compute_pollution_rate(result_list)
    deletion_false_positive_rate = _compute_deletion_false_positive_rate(store, result_list)

    comprehensive_utility = compute_comprehensive_utility(
        success_rate=success_rate,
        average_steps=average_steps,
        pollution_rate=pollution_rate,
        memory_records=store.count(),
        tasks=total,
        deletion_false_positive_rate=deletion_false_positive_rate,
        weights=weights,
    )

    return EvaluationSummary(
        name=name,
        tasks=total,
        success_rate=success_rate,
        average_steps=average_steps,
        tool_calls=tool_calls,
        memory_records=store.count(),
        active_records=active,
        deprecated_records=deprecated,
        suppressed_records=suppressed,
        evidence_utilization_rate=round(used / total if total else 0.0, 6),
        pollution_rate=pollution_rate,
        redundancy_rate=_compute_redundancy_rate(store),
        deletion_false_positive_rate=deletion_false_positive_rate,
        comprehensive_utility=comprehensive_utility,
    )
