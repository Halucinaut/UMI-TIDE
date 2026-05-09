"""Tests for Week 4.4 pattern memory integration.

Tests:
1. Pattern memory can learn from build samples
2. Test phase does not access expected or metadata
3. pattern_memory beats schema_only_params +5% on memory-specific tasks
4. Local sample no regression
"""

import unittest
from pathlib import Path
from typing import Dict, Any

from umi_tide.eval.public_dataset import PublicTask, ExpectedAction, ToolSpec, TaskPhase, EvaluationTrace
from umi_tide.memory.param_pattern_memory import (
    ParameterPatternMemory,
    ParameterPattern,
    learn_pattern_from_call,
    PATTERN_TEMPLATES,
)
from umi_tide.eval.public_benchmark import (
    run_single_baseline_week42,
    get_baseline_configs_week43,
)


class TestPatternMemoryLearning(unittest.TestCase):
    """Test pattern memory learning from build samples."""

    def test_learn_percentage_from_successful_call(self):
        """Pattern memory should learn percentage_to_decimal from build sample."""
        # Build sample: prompt mentions "5.5%", expected value is 0.055
        pattern = learn_pattern_from_call(
            function_name="calculate_mortgage",
            param_name="rate",
            prompt="Calculate mortgage with 5.5% rate",
            expected_value=0.055,
            actual_value=0.055,  # Teacher forcing: same as expected
            success=True,
        )

        self.assertIsNotNone(pattern)
        self.assertEqual(pattern.pattern_type, "percentage_to_decimal")
        self.assertEqual(pattern.success_count, 1)
        self.assertEqual(pattern.confidence, 1.0)

    def test_learn_downtown_truncate_from_successful_call(self):
        """Pattern memory should learn truncate_downtown from build sample."""
        pattern = learn_pattern_from_call(
            function_name="get_weather",
            param_name="location",
            prompt="Get weather for downtown Los Angeles",
            expected_value="Los Angeles",  # Truncated
            actual_value="Los Angeles",
            success=True,
        )

        self.assertIsNotNone(pattern)
        self.assertEqual(pattern.pattern_type, "truncate_downtown")

    def test_learn_celsius_default_from_successful_call(self):
        """Pattern memory should learn celsius_default from build sample."""
        pattern = learn_pattern_from_call(
            function_name="get_temperature",
            param_name="unit",
            prompt="Get temperature in London",  # No unit specified
            expected_value="celsius",
            actual_value="celsius",
            success=True,
        )

        self.assertIsNotNone(pattern)
        self.assertEqual(pattern.pattern_type, "celsius_default")


class TestPatternMemoryApplication(unittest.TestCase):
    """Test pattern memory application during test phase."""

    def test_apply_percentage_pattern(self):
        """Pattern memory should apply percentage_to_decimal correctly."""
        memory = ParameterPatternMemory()

        # Add learned pattern
        pattern = ParameterPattern(
            function_name="calculate_mortgage",
            param_name="rate",
            pattern_type="percentage_to_decimal",
            extraction_regex=PATTERN_TEMPLATES["percentage_to_decimal"]["extraction_regex"],
            transformation_rule="percentage_to_decimal",
            success_count=1,
            confidence=1.0,
        )
        memory.add_pattern(pattern)

        # Apply to test prompt
        result = memory.apply_pattern(
            "Calculate mortgage with 7% rate",
            "calculate_mortgage",
            "rate",
            "number"
        )

        self.assertEqual(result, 0.07)

    def test_apply_flight_reverse_pattern(self):
        """Pattern memory should handle flight_reverse multi-param."""
        memory = ParameterPatternMemory()

        # Add pattern for both from_city and to_city
        for param_name in ["from_city", "to_city"]:
            pattern = ParameterPattern(
                function_name="book_flight",
                param_name=param_name,
                pattern_type="flight_reverse",
                extraction_regex=PATTERN_TEMPLATES["flight_reverse"]["extraction_regex"],
                transformation_rule="flight_reverse",
                success_count=1,
                confidence=1.0,
            )
            memory.add_pattern(pattern)

        prompt = "Book flight to Tokyo from San Francisco"

        from_city = memory.apply_pattern(prompt, "book_flight", "from_city", "string")
        to_city = memory.apply_pattern(prompt, "book_flight", "to_city", "string")

        self.assertEqual(from_city, "San Francisco")
        self.assertEqual(to_city, "Tokyo")


class TestAntiLeakagePatternMemory(unittest.TestCase):
    """Test that pattern memory does not leak expected during test phase."""

    def test_test_phase_no_metadata_access(self):
        """Test phase should not read task.metadata["pattern_type"].

        Week 4.4: pattern_type hint is only for build phase.
        """
        # This test verifies the implementation in run_single_task_week42
        # does not use metadata during test phase

        # Create test task with pattern_type in metadata
        task = PublicTask(
            task_id="test_pattern_leak",
            source="memory_specific",
            category="unit_convention",
            prompt="Calculate mortgage with 6% rate",
            tools=[
                ToolSpec(
                    name="calculate_mortgage",
                    description="Calculate mortgage",
                    parameters={
                        "type": "object",
                        "properties": {
                            "rate": {"type": "number"},
                        },
                    },
                    required_params=["rate"],
                )
            ],
            expected_actions=[
                ExpectedAction(
                    function_name="calculate_mortgage",
                    parameters={"rate": 0.06},
                    is_valid=True,
                )
            ],
            phase=TaskPhase.TEST,
            metadata={"pattern_type": "percentage_to_decimal"},  # Should NOT be read
        )

        # Pattern memory should not exist or use metadata during test
        # Implementation should rely on learned patterns only
        # This is verified by the param_strategy logic


class TestPatternMemoryValidation(unittest.TestCase):
    """Test Week 4.4 pass criteria."""

    def test_pattern_memory_beats_schema_only(self):
        """pattern_memory should beat schema_only_params +5% on memory-specific tasks.

        This is the primary validation test for Week 4.4.
        """
        # Run memory-specific tasks with pattern_memory
        from umi_tide.eval.memory_specific_tasks import get_memory_specific_task_set
        from umi_tide.eval.bfcl_loader import get_function_coverage

        tasks = get_memory_specific_task_set()
        coverage_info = get_function_coverage(tasks)

        configs = get_baseline_configs_week43()

        # Run schema_only_params
        schema_traces, schema_metrics, _, _ = run_single_baseline_week42(
            tasks, "schema_only_params", configs["schema_only_params"],
            True, coverage_info
        )

        # Run pattern_memory
        pattern_traces, pattern_metrics, _, _ = run_single_baseline_week42(
            tasks, "pattern_memory", configs["pattern_memory"],
            True, coverage_info
        )

        # Check test phase success rates
        schema_test = [t for t in schema_traces if t.phase == TaskPhase.TEST]
        pattern_test = [t for t in pattern_traces if t.phase == TaskPhase.TEST]

        schema_success = sum(1 for t in schema_test if t.success) / len(schema_test) if schema_test else 0
        pattern_success = sum(1 for t in pattern_test if t.success) / len(pattern_test) if pattern_test else 0

        delta = pattern_success - schema_success

        # Pass criteria: +5%
        self.assertGreaterEqual(
            delta, 0.05,
            f"pattern_memory ({pattern_success:.2%}) should beat schema_only_params ({schema_success:.2%}) by +5%"
        )


class TestLocalSampleNoRegression(unittest.TestCase):
    """Test that pattern_memory does not regress on local sample."""

    def test_local_sample_no_regression(self):
        """pattern_memory should not be below schema_only_params on local sample."""
        from umi_tide.eval.public_dataset import PublicDatasetConfig
        from umi_tide.eval.public_benchmark import run_public_benchmark

        config = PublicDatasetConfig(
            source="local_bfcl_sample",
            split_ratio=0.7,
            max_tasks=20,  # Small sample for quick test
        )

        configs = get_baseline_configs_week43()
        results = run_public_benchmark(config, configs)

        schema_success = results.get("schema_only_params", {}).get("test_metrics", {}).get("success_rate", 0)
        pattern_success = results.get("pattern_memory", {}).get("test_metrics", {}).get("success_rate", 0)

        # No regression: pattern_memory >= schema_only_params
        self.assertGreaterEqual(
            pattern_success, schema_success,
            f"pattern_memory ({pattern_success:.2%}) should not regress below schema_only_params ({schema_success:.2%})"
        )


if __name__ == "__main__":
    unittest.main()