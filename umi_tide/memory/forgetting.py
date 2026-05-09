from __future__ import annotations

from dataclasses import dataclass
from typing import List

from umi_tide.memory.schema import MemoryRecord, MemoryState
from umi_tide.memory.store import MemoryStore


@dataclass(frozen=True)
class ForgettingPolicy:
    """Three-stage forgetting policy: active -> suppressed -> deprecated.

    Logic:
    - High reuse AND low conflict: keep active
    - Below suppress threshold: enter suppressed
    - Below deprecate threshold OR multiple suppress cycles: enter deprecated
    - Confidence alone does NOT prevent suppression (key fix)
    """
    min_utility_for_suppress: float = 0.25  # Below this, suppress (raised threshold)
    min_utility_for_deprecate: float = 0.05  # Below this, deprecate directly
    min_utility_for_revive: float = 0.3  # Above this, revive from suppressed
    high_conflict: float = 0.5  # Lower threshold, more sensitive to conflict
    keep_if_reused: int = 2  # High reuse keeps active
    suppress_cycles_before_deprecate: int = 2  # Faster deprecation after suppress cycles

    def apply(self, store: MemoryStore) -> List[MemoryRecord]:
        """Apply forgetting policy with three-state transitions."""
        changed: List[MemoryRecord] = []

        # First, check suppressed records for revival or deprecation
        for record in store.list(states=[MemoryState.SUPPRESSED]):
            if self._should_revive(record):
                record.revive()
                store.update(record)
                changed.append(record)
            elif record.suppression_count >= self.suppress_cycles_before_deprecate:
                record.deprecate(reason="exceeded_suppress_cycles")
                store.update(record)
                changed.append(record)

        # Then, check active/candidate records for suppression or deprecation
        for record in store.list(states=[MemoryState.ACTIVE, MemoryState.CANDIDATE]):
            if self._should_keep(record):
                continue
            # Check deprecation first (most severe)
            if self._should_deprecate_directly(record):
                record.deprecate(reason=self._reason(record))
                store.update(record)
                changed.append(record)
            else:
                # Default to suppression for moderate cases
                record.suppress(reason=self._reason(record))
                store.update(record)
                changed.append(record)

        return changed

    def _should_keep(self, record: MemoryRecord) -> bool:
        """Record should stay active - only high reuse + low conflict keeps it."""
        # High reuse AND low conflict is the ONLY strong keep signal
        if record.reuse_count >= self.keep_if_reused and record.conflict_score < self.high_conflict:
            return True
        # High utility keeps active
        if record.utility_score >= self.min_utility_for_suppress:
            return True
        # Note: confidence alone does NOT keep record active (key fix)
        return False

    def _should_deprecate_directly(self, record: MemoryRecord) -> bool:
        """Record should be deprecated directly (very low utility)."""
        if record.utility_score < self.min_utility_for_deprecate:
            return True
        # High conflict also triggers direct deprecation
        if record.conflict_score >= self.high_conflict:
            return True
        return False

    def _should_revive(self, record: MemoryRecord) -> bool:
        """Suppressed record should be revived."""
        # Revive if utility improved significantly
        if record.utility_score >= self.min_utility_for_revive:
            return True
        # Revive if it was recently successful (recovery value task)
        if record.last_success_episode > 0 and record.last_success_episode > record.last_failure_episode:
            return True
        # Revive if recent success count is high
        if record.success_count > record.failure_count:
            return True
        return False

    def _reason(self, record: MemoryRecord) -> str:
        if record.conflict_score >= self.high_conflict:
            return "high_conflict"
        if record.utility_score < self.min_utility_for_deprecate:
            return "very_low_utility"
        if record.utility_score < self.min_utility_for_suppress:
            return "low_utility"
        return "policy"