from __future__ import annotations

from dataclasses import dataclass

from umi_tide.memory.schema import MemoryRecord, MemoryState, OutcomeLabel


@dataclass(frozen=True)
class ScoringConfig:
    task_success_weight: float = 2.0
    local_success_weight: float = 1.4
    error_avoided_weight: float = 1.0
    reuse_weight: float = 0.25
    cost_weight: float = 0.35
    conflict_weight: float = 1.2
    stale_weight: float = 0.0
    local_failure_weight: float = 1.5
    min_active_score: float = 0.25


class UtilityScorer:
    def __init__(self, config: ScoringConfig = ScoringConfig()):
        self.config = config

    def score(self, record: MemoryRecord, task_success: bool) -> float:
        local_success = 1.0 if record.outcome_label == OutcomeLabel.SUCCESS else 0.0
        local_failure = 1.0 if record.outcome_label == OutcomeLabel.FAILURE else 0.0
        error_avoided = 1.0 if record.metadata.get("error_avoided") else 0.0
        stale_penalty = float(record.metadata.get("stale_penalty", 0.0))
        normalized_cost = max(record.cost, 0.0)

        score = (
            self.config.task_success_weight * float(task_success)
            + self.config.local_success_weight * local_success
            + self.config.error_avoided_weight * error_avoided
            + self.config.reuse_weight * record.reuse_count
            - self.config.cost_weight * normalized_cost
            - self.config.conflict_weight * record.conflict_score
            - self.config.stale_weight * stale_penalty
            - self.config.local_failure_weight * local_failure
        )
        record.utility_score = round(score, 6)
        record.confidence = self._confidence(record)
        if record.utility_score >= self.config.min_active_score:
            record.activate()
        else:
            record.state = MemoryState.DEPRECATED
        return record.utility_score

    def _confidence(self, record: MemoryRecord) -> float:
        base = 0.45
        if record.outcome_label == OutcomeLabel.SUCCESS:
            base += 0.25
        if record.reuse_count:
            base += min(record.reuse_count * 0.05, 0.2)
        base -= min(record.conflict_score * 0.2, 0.3)
        return round(max(0.0, min(1.0, base)), 6)
