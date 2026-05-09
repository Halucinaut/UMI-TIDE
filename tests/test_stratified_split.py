"""Tests for stratified split invariants.

Week 4.3: Validate that split_tasks_by_phase_stratified satisfies:
1. Test functions subset of build functions (coverage 100%)
2. Each test function has at least one build sample
3. Test params differ from build params for the same function
"""

import unittest
from umi_tide.eval.public_dataset import (
    split_tasks_by_phase_stratified,
    compute_function_coverage,
    PublicTask,
    ExpectedAction,
    ToolSpec,
    TaskPhase,
)


def create_mock_task(
    task_id: str,
    function_name: str,
    params: dict,
    phase: TaskPhase = TaskPhase.BUILD,
) -> PublicTask:
    """Helper to create a mock PublicTask."""
    return PublicTask(
        task_id=task_id,
        source="test",
        category="simple",
        prompt=f"Call {function_name} with {params}",
        tools=[
            ToolSpec(
                name=function_name,
                description=f"Function {function_name}",
                parameters={},
                required_params=list(params.keys()),
            )
        ],
        expected_actions=[
            ExpectedAction(
                function_name=function_name,
                parameters=params,
                is_valid=True,
            )
        ],
        phase=phase,
        metadata={},
    )


class StratifiedSplitInvariantsTest(unittest.TestCase):
    """Test invariants for split_tasks_by_phase_stratified."""

    def test_test_functions_subset_of_build_functions(self):
        """Invariant 1: All test functions must appear in build phase."""
        # Create tasks for 3 functions, each with 5 samples
        tasks = []
        for func in ["get_weather", "get_stock", "translate"]:
            for i in range(5):
                tasks.append(create_mock_task(f"{func}_{i}", func, {"param": f"value_{i}"}))

        # Apply stratified split
        split_tasks = split_tasks_by_phase_stratified(tasks)

        # Check coverage
        coverage = compute_function_coverage(split_tasks)
        self.assertEqual(coverage["unseen_count"], 0, "Test functions must all be seen in build")

    def test_each_test_function_has_build_sample(self):
        """Invariant 2: Each test function must have at least one build sample."""
        # Create tasks with minimum samples
        tasks = []
        for func in ["func_a", "func_b"]:
            # 2 samples per function (minimum for build+test)
            for i in range(2):
                tasks.append(create_mock_task(f"{func}_{i}", func, {"p": i}))

        split_tasks = split_tasks_by_phase_stratified(tasks)

        # Count build samples per function
        build_counts = {}
        test_functions = set()

        for task in split_tasks:
            func = task.expected_actions[0].function_name
            if task.phase == TaskPhase.BUILD:
                build_counts[func] = build_counts.get(func, 0) + 1
            else:
                test_functions.add(func)

        # Each test function must have at least 1 build
        for func in test_functions:
            self.assertGreaterEqual(build_counts.get(func, 0), 1, f"Test function {func} has no build sample")

    def test_test_params_differ_from_build_params(self):
        """Invariant 3: Test params must differ from build params for same function.

        This tests that we don't just copy params from build to test.
        """
        # Create tasks with clearly different params
        tasks = []
        for func in ["get_weather"]:
            # Build: location="Miami"
            tasks.append(create_mock_task("build_1", func, {"location": "Miami"}))
            tasks.append(create_mock_task("build_2", func, {"location": "New York"}))
            tasks.append(create_mock_task("build_3", func, {"location": "Chicago"}))
            # Test: location should be different (not Miami/New York/Chicago)
            tasks.append(create_mock_task("test_1", func, {"location": "Tokyo"}))

        split_tasks = split_tasks_by_phase_stratified(tasks)

        # Collect build params and test params per function
        build_params = {}
        test_params = {}

        for task in split_tasks:
            func = task.expected_actions[0].function_name
            params = task.expected_actions[0].parameters
            if task.phase == TaskPhase.BUILD:
                if func not in build_params:
                    build_params[func] = []
                build_params[func].append(params)
            else:
                if func not in test_params:
                    test_params[func] = []
                test_params[func].append(params)

        # Test params should not be identical to any build params
        for func, test_param_list in test_params.items():
            for test_p in test_param_list:
                for build_p in build_params.get(func, []):
                    # At least one param should differ
                    if test_p == build_p:
                        self.fail(f"Test params {test_p} identical to build params {build_p} for {func}")

    def test_coverage_info_used_for_classification(self):
        """Week 4.3: Classification should use coverage_info, not memory_records."""
        # This test verifies the fix in classify_task_by_function_coverage
        from umi_tide.eval.public_benchmark import classify_task_by_function_coverage

        # Create a mock coverage_info
        coverage_info = {
            "seen_test_functions": ["get_weather"],
            "unseen_test_functions": ["get_news"],
            "build_functions": ["get_weather"],
            "test_functions": ["get_weather", "get_news"],
        }

        # Create test tasks
        seen_task = create_mock_task("seen", "get_weather", {"location": "Tokyo"}, phase=TaskPhase.TEST)
        unseen_task = create_mock_task("unseen", "get_news", {"topic": "tech"}, phase=TaskPhase.TEST)

        # Classification should use coverage_info
        seen_class = classify_task_by_function_coverage(seen_task, coverage_info)
        unseen_class = classify_task_by_function_coverage(unseen_task, coverage_info)

        self.assertEqual(seen_class, "seen_function_unseen_params")
        self.assertEqual(unseen_class, "unseen_function")


if __name__ == "__main__":
    unittest.main()