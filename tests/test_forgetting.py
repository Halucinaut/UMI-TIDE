"""Unit tests for three-state forgetting policy."""
import unittest
import tempfile
from pathlib import Path

from umi_tide.memory import ForgettingPolicy, JsonMemoryStore, MemoryRecord, OutcomeLabel, MemoryState


class ThreeStateForgettingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="umi-forgetting-test-"))
        self.store = JsonMemoryStore(self.root / "test.json")
        self.policy = ForgettingPolicy()

    def test_active_to_suppressed(self):
        """Low utility record should enter suppressed state."""
        record = MemoryRecord(
            task_id="test-1",
            task_type="test",
            subgoal="test",
            observation="test",
            action="action_a",
            tool_name="test",
            tool_args_hash="a",
            tool_result_summary="success",
            outcome_label=OutcomeLabel.SUCCESS,
            utility_score=0.15,  # Below suppress threshold (0.25)
            confidence=0.5,
            reuse_count=0,
        )
        record.activate()
        self.store.add(record)

        changed = self.policy.apply(self.store)

        # Should be suppressed, not deprecated
        self.assertEqual(len(changed), 1)
        self.assertEqual(self.store.get(record.id).state, MemoryState.SUPPRESSED)

    def test_suppressed_to_active_revive(self):
        """Suppressed record with improved utility should revive."""
        record = MemoryRecord(
            task_id="test-2",
            task_type="test",
            subgoal="test",
            observation="test",
            action="action_b",
            tool_name="test",
            tool_args_hash="b",
            tool_result_summary="success",
            outcome_label=OutcomeLabel.SUCCESS,
            utility_score=0.15,  # Initially low
            confidence=0.5,
            reuse_count=0,
        )
        record.activate()
        self.store.add(record)

        # First apply: suppress
        self.policy.apply(self.store)
        self.assertEqual(self.store.get(record.id).state, MemoryState.SUPPRESSED)

        # Simulate utility improvement (recovery value task)
        suppressed = self.store.get(record.id)
        suppressed.utility_score = 0.35  # Above revive threshold (0.3)
        suppressed.record_success(episode=5)  # Recent success
        self.store.update(suppressed)

        # Second apply: should revive
        changed = self.policy.apply(self.store)
        revived = self.store.get(record.id)
        self.assertEqual(revived.state, MemoryState.ACTIVE)

    def test_suppressed_to_deprecated(self):
        """Suppressed record after multiple cycles should deprecate."""
        record = MemoryRecord(
            task_id="test-3",
            task_type="test",
            subgoal="test",
            observation="test",
            action="action_c",
            tool_name="test",
            tool_args_hash="c",
            tool_result_summary="failure",
            outcome_label=OutcomeLabel.FAILURE,
            utility_score=0.1,
            confidence=0.3,
            reuse_count=0,
        )
        record.activate()
        self.store.add(record)

        # First apply: suppress
        self.policy.apply(self.store)
        self.assertEqual(self.store.get(record.id).state, MemoryState.SUPPRESSED)

        # Simulate staying suppressed without improvement
        suppressed = self.store.get(record.id)
        # Manually set suppression_count to trigger deprecation (bypass normal increment)
        object.__setattr__(suppressed, 'suppression_count', 2)  # At threshold
        self.store.update(suppressed)

        # Second apply: should deprecate
        changed = self.policy.apply(self.store)
        deprecated = self.store.get(record.id)
        self.assertEqual(deprecated.state, MemoryState.DEPRECATED)

    def test_high_reuse_keeps_active(self):
        """High reuse + low conflict should keep record active despite low utility."""
        record = MemoryRecord(
            task_id="test-4",
            task_type="test",
            subgoal="test",
            observation="test",
            action="action_d",
            tool_name="test",
            tool_args_hash="d",
            tool_result_summary="success",
            outcome_label=OutcomeLabel.SUCCESS,
            utility_score=0.1,  # Low utility
            confidence=0.3,  # Low confidence
            reuse_count=3,  # High reuse
            conflict_score=0.1,  # Low conflict
        )
        record.activate()
        self.store.add(record)

        changed = self.policy.apply(self.store)

        # Should NOT change due to high reuse + low conflict
        self.assertEqual(len(changed), 0)
        self.assertEqual(self.store.get(record.id).state, MemoryState.ACTIVE)

    def test_high_conflict_direct_deprecation(self):
        """High conflict should trigger direct deprecation."""
        record = MemoryRecord(
            task_id="test-5",
            task_type="test",
            subgoal="test",
            observation="test",
            action="action_e",
            tool_name="test",
            tool_args_hash="e",
            tool_result_summary="failure",
            outcome_label=OutcomeLabel.FAILURE,
            utility_score=0.2,
            confidence=0.5,
            conflict_score=0.7,  # High conflict
        )
        record.activate()
        self.store.add(record)

        changed = self.policy.apply(self.store)

        # Should deprecate directly due to high conflict
        self.assertEqual(len(changed), 1)
        self.assertEqual(self.store.get(record.id).state, MemoryState.DEPRECATED)

    def test_confidence_does_not_prevent_suppression(self):
        """High confidence alone should NOT prevent suppression (key fix)."""
        record = MemoryRecord(
            task_id="test-6",
            task_type="test",
            subgoal="test",
            observation="test",
            action="action_f",
            tool_name="test",
            tool_args_hash="f",
            tool_result_summary="success",
            outcome_label=OutcomeLabel.SUCCESS,
            utility_score=0.15,  # Low utility
            confidence=0.9,  # High confidence (should not prevent suppression)
            reuse_count=0,  # No reuse
            conflict_score=0.1,
        )
        record.activate()
        self.store.add(record)

        changed = self.policy.apply(self.store)

        # Should suppress despite high confidence
        self.assertEqual(len(changed), 1)
        self.assertEqual(self.store.get(record.id).state, MemoryState.SUPPRESSED)


if __name__ == "__main__":
    unittest.main()