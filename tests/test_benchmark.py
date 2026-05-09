import unittest

from umi_tide.eval.benchmark import run_benchmark


class BenchmarkTests(unittest.TestCase):
    def test_value_forgetting_reduces_average_steps_against_no_memory(self):
        results = run_benchmark(episodes=3)

        self.assertIn("no_memory", results)
        self.assertIn("value_forgetting", results)
        self.assertLess(results["value_forgetting"]["average_steps"], results["no_memory"]["average_steps"])
        self.assertGreater(results["value_forgetting"]["evidence_utilization_rate"], 0.0)

    def test_benchmark_reports_required_baselines(self):
        results = run_benchmark(episodes=2)

        for name in [
            "no_memory",
            "semantic",
            "semantic_recency",
            "semantic_summary",  # Strong baseline
            "value_no_forgetting",  # New naming
            "value_soft_suppression",  # Three-state policy
            "value_forgetting",
        ]:
            self.assertIn(name, results)
            self.assertIn("success_rate", results[name])
            self.assertIn("average_steps", results[name])
            self.assertIn("memory_records", results[name])
            self.assertIn("comprehensive_utility", results[name])


if __name__ == "__main__":
    unittest.main()
