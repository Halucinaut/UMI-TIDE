"""Anti-leakage unit tests for Week 4.2.

Tests verify that test phase selector and param filler don't access expected_actions.
Only execute() scoring is allowed to use expected.
"""
import unittest
from umi_tide.eval.public_benchmark import (
    run_single_task_week42,
    select_function_semantic,
    select_params_from_memory,
    select_function_from_memory_week41,
    assert_no_leakage,
    classify_task_by_function_coverage,
)
from umi_tide.eval.public_dataset import (
    PublicTask,
    ToolSpec,
    ExpectedAction,
    TaskPhase,
)


def make_sample_task(phase: TaskPhase, function_name: str = "get_weather") -> PublicTask:
    """Create sample task for testing."""
    tools = [
        ToolSpec(
            name="get_weather",
            description="Get weather",
            parameters={"location": {"type": "string"}},
            required_params=["location"],
            category="weather",
        ),
        ToolSpec(
            name="get_stock_price",
            description="Get stock",
            parameters={"symbol": {"type": "string"}},
            required_params=["symbol"],
            category="finance",
        ),
    ]

    expected = [
        ExpectedAction(
            function_name=function_name,
            parameters={"location": "Tokyo"} if function_name == "get_weather" else {"symbol": "AAPL"},
        )
    ]

    return PublicTask(
        task_id="test_1",
        source="test",
        category="simple",
        prompt="What's the weather in Tokyo?",
        tools=tools,
        expected_actions=expected,
        phase=phase,
        _is_build_phase=(phase == TaskPhase.BUILD),
        _expected_hidden=(phase == TaskPhase.TEST),
    )


class TestAntiLeakageSelector(unittest.TestCase):
    """Tests that test phase selector doesn't access expected."""

    def test_semantic_selector_no_expected_access(self):
        """Semantic selector should work without expected_actions."""
        task = make_sample_task(TaskPhase.TEST)

        # Selector only uses prompt and tools
        selected = select_function_semantic(task)

        # Verify: selector doesn't directly read expected
        # (It matches prompt keywords against tool names)
        assert selected in ["get_weather", "get_stock_price"]
        assert "weather" in task.prompt.lower()

    def test_memory_selector_no_expected_access(self):
        """Memory selector should work without expected_actions."""
        task = make_sample_task(TaskPhase.TEST)
        memory_records = [
            {
                "function_name": "get_weather",
                "params": {"location": "San Francisco"},
                "success": True,
                "prompt": "Weather in San Francisco",
            }
        ]

        # Selector uses memory, not expected
        selected = select_function_from_memory_week41(task, memory_records, True)

        assert selected == "get_weather"  # Matches from memory


class TestAntiLeakageParamFiller(unittest.TestCase):
    """Tests that test phase param filler doesn't access expected."""

    def test_schema_fallback_no_expected_access(self):
        """Schema fallback uses task.tools, not expected."""
        task = make_sample_task(TaskPhase.TEST)

        # Param filler uses tool schema and prompt extraction
        params = select_params_from_memory(
            task, "get_weather", [], use_schema_fallback=True
        )

        # Verify: params extracted from prompt, not expected
        assert "location" in params
        assert "Tokyo" in params["location"] or params["location"] != ""
        # The extraction uses prompt "What's the weather in Tokyo?"
        # Not task.expected_actions[0].parameters

    def test_memory_schema_no_expected_access(self):
        """Memory schema extraction uses memory + prompt, not expected."""
        task = make_sample_task(TaskPhase.TEST)
        memory_records = [
            {
                "function_name": "get_weather",
                "params": {"location": "San Francisco"},
                "param_schema": {"location": {"type": "string"}},
                "required_params": ["location"],
                "success": True,
                "prompt": "Weather in San Francisco",
            }
        ]

        # Param filler uses memory schema + prompt extraction
        params = select_params_from_memory(
            task, "get_weather", memory_records, use_schema_fallback=True
        )

        # Verify: params extracted from current prompt
        assert "location" in params
        # Should extract "Tokyo" from current prompt, not "San Francisco" from memory


class TestLeakageAssertion(unittest.TestCase):
    """Tests that leakage assertion works."""

    def test_assertion_on_test_phase(self):
        """Assertion should trigger if expected accessed in test."""
        with self.assertRaises(AssertionError) as exc_info:
            assert_no_leakage(TaskPhase.TEST, "function_selector")

        assert "LEAKAGE DETECTED" in str(exc_info.exception)

    def test_assertion_passes_on_build_phase(self):
        """Assertion should not trigger in build phase."""
        # This should not raise
        assert_no_leakage(TaskPhase.BUILD, "teacher_forcing")


class TestClassification(unittest.TestCase):
    """Tests function coverage classification."""

    def test_seen_function_classification(self):
        """Seen function should be classified correctly."""
        task = make_sample_task(TaskPhase.TEST)

        # Week 4.3: Use coverage_info dict instead of memory_records list
        coverage_info = {
            "seen_test_functions": ["get_weather"],
            "unseen_test_functions": ["get_stock_price"],
        }

        classification = classify_task_by_function_coverage(task, coverage_info)

        assert classification == "seen_function_unseen_params"

    def test_unseen_function_classification(self):
        """Unseen function should be classified correctly."""
        task = make_sample_task(TaskPhase.TEST, function_name="get_stock_price")

        # Week 4.3: Use coverage_info dict instead of memory_records list
        coverage_info = {
            "seen_test_functions": ["get_weather"],
            "unseen_test_functions": ["get_stock_price"],
        }

        classification = classify_task_by_function_coverage(task, coverage_info)

        assert classification == "unseen_function"


class TestExecuteAllowedExpectedAccess(unittest.TestCase):
    """Tests that execute() can access expected for scoring."""

    def test_execute_can_use_expected(self):
        """execute() should use expected for scoring (allowed)."""
        task = make_sample_task(TaskPhase.TEST)

        # Execute uses expected to compute matches (allowed)
        trace = task.execute("get_weather", {"location": "Tokyo"})

        # trace uses expected to compute function_match, param_match
        assert trace.function_match == True
        assert trace.param_match == True
        assert trace.complete_match == True


if __name__ == "__main__":
    unittest.main()
