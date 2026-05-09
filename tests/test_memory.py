import tempfile
import unittest
from pathlib import Path

from umi_tide.memory import ForgettingPolicy, JsonMemoryStore, MemoryRecord, OutcomeLabel, Retriever, UtilityScorer


class MemoryCoreTests(unittest.TestCase):
    def test_scorer_activates_successful_record(self):
        record = MemoryRecord(
            task_id="t1",
            task_type="config_lookup",
            subgoal="find port",
            observation="Find service port",
            action="search:config/*.toml service_port",
            tool_name="file_search",
            tool_args_hash="a1",
            tool_result_summary="found service_port",
            outcome_label=OutcomeLabel.SUCCESS,
        )

        score = UtilityScorer().score(record, task_success=True)

        self.assertGreater(score, 0.25)
        self.assertEqual(record.state.value, "active")
        self.assertGreater(record.confidence, 0.5)

    def test_retriever_prefers_relevant_active_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonMemoryStore(Path(tmp) / "memory.json")
            good = MemoryRecord(
                task_id="t1",
                task_type="config_lookup",
                subgoal="find active service port",
                observation="Find service port",
                action="search:config/*.toml service_port",
                tool_name="file_search",
                tool_args_hash="good",
                tool_result_summary="found service_port",
                outcome_label=OutcomeLabel.SUCCESS,
                utility_score=2.0,
                confidence=0.8,
                metadata={"recommended_action": "search:config/*.toml service_port"},
            )
            good.activate()
            bad = MemoryRecord(
                task_id="t2",
                task_type="csv_filter",
                subgoal="extract accounts",
                observation="Find accounts",
                action="filter:status=paid",
                tool_name="table_query",
                tool_args_hash="bad",
                tool_result_summary="filtered accounts",
                utility_score=2.0,
            )
            bad.activate()
            store.add(good)
            store.add(bad)

            results = Retriever(store).retrieve("Which service_port should the API use?", task_type="config_lookup")

            self.assertEqual(results[0].record.id, good.id)

    def test_forgetting_deprecates_low_utility_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonMemoryStore(Path(tmp) / "memory.json")
            record = MemoryRecord(
                task_id="t1",
                task_type="api_retry",
                subgoal="call endpoint",
                observation="Call API",
                action="get:/v1/jobs",
                tool_name="api_call",
                tool_args_hash="x",
                tool_result_summary="failed",
                utility_score=-0.5,
                confidence=0.2,
            )
            record.activate()
            store.add(record)

            deprecated = ForgettingPolicy().apply(store)

            self.assertEqual(len(deprecated), 1)
            self.assertEqual(store.get(record.id).state.value, "deprecated")


if __name__ == "__main__":
    unittest.main()
