"""Public dataset adapter layer with unified interfaces.

This module defines the interfaces for integrating external benchmarks like BFCL,
τ-bench, API-Bank into UMI-TIDE evaluation without polluting existing synthetic task logic.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum


class TaskPhase(Enum):
    """Phase for public dataset memory protocol."""
    BUILD = "build"  # Memory building phase (first 70%)
    TEST = "test"    # Testing phase (last 30%, no memory write)


@dataclass(frozen=True)
class ToolSpec:
    """Specification of a tool/function available for execution."""
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON schema style
    required_params: List[str] = field(default_factory=list)
    category: str = "general"  # Function category for grouping

    def to_display_text(self) -> str:
        """Convert to display text for agent prompt."""
        return f"{self.name}: {self.description}"


@dataclass(frozen=True)
class ExpectedAction:
    """Expected action (function call) for evaluation."""
    function_name: str
    parameters: Dict[str, Any]
    is_valid: bool = True  # Whether this is a valid expected action
    alternative_actions: List[ExpectedAction] = field(default_factory=list)  # Valid alternatives


@dataclass
class EvaluationTrace:
    """Trace of agent execution for call-level metrics.

    Week 4.4: Added param_sources to track where each parameter value came from.
    """
    task_id: str
    phase: TaskPhase
    requested_function: str  # Function name agent requested
    requested_params: Dict[str, Any]  # Parameters agent provided
    expected_function: str  # Expected function name
    expected_params: Dict[str, Any]  # Expected parameters
    function_match: bool  # Whether function name matches
    param_match: bool  # Whether parameters match (exact)
    complete_match: bool  # Both function and params match
    success: bool  # Overall success
    selected_irrelevant_tool: bool  # Whether agent selected an irrelevant tool
    memory_retrieved_ids: List[str] = field(default_factory=list)
    memory_used_ids: List[str] = field(default_factory=list)
    param_sources: Dict[str, str] = field(default_factory=dict)  # Week 4.4: source of each param (schema/pattern_memory/default/oracle)


@dataclass
class PublicTask:
    """Task from public benchmark dataset.

    Key differences from synthetic ToolTask:
    - Has phase (build/test) for memory protocol
    - Has multiple possible valid actions
    - Has call-level evaluation criteria
    - No memory write during test phase
    """
    task_id: str
    source: str  # Dataset source: "bfcl", "tau_bench", "api_bank"
    category: str  # Task category within dataset
    prompt: str  # User request text
    tools: List[ToolSpec]  # Available tools
    expected_actions: List[ExpectedAction]  # Valid expected actions
    phase: TaskPhase = TaskPhase.TEST  # Default to test phase
    metadata: Dict[str, Any] = field(default_factory=dict)

    # Anti-leakage fields
    _is_build_phase: bool = field(default=False, repr=False)
    _expected_hidden: bool = field(default=False, repr=False)  # Hide expected during test

    def get_candidate_functions(self) -> List[str]:
        """Get list of candidate function names."""
        return [tool.name for tool in self.tools]

    def get_expected_function_names(self) -> List[str]:
        """Get expected function names (may be hidden during test)."""
        if self._expected_hidden:
            return []  # Leak prevention: hide during test
        return [action.function_name for action in self.expected_actions if action.is_valid]

    def is_correct_call(self, function_name: str, parameters: Dict[str, Any]) -> bool:
        """Check if function call matches expected."""
        for expected in self.expected_actions:
            if expected.function_name == function_name:
                # Check parameters (allow partial match for some params)
                if self._params_match(parameters, expected.parameters):
                    return True
        return False

    def _params_match(self, actual: Dict[str, Any], expected: Dict[str, Any]) -> bool:
        """Check if parameters match."""
        # Check required parameters
        for key, value in expected.items():
            if key not in actual:
                return False
            # Allow type flexibility for numbers and strings
            if isinstance(value, (int, float)):
                if not isinstance(actual[key], (int, float)):
                    return False
                if actual[key] != value:
                    return False
            elif actual[key] != value:
                return False
        return True

    def execute(self, function_name: str, parameters: Dict[str, Any]) -> EvaluationTrace:
        """Execute and return evaluation trace."""
        function_match = any(
            action.function_name == function_name
            for action in self.expected_actions
        )
        param_match = function_match and any(
            self._params_match(parameters, action.parameters)
            for action in self.expected_actions
            if action.function_name == function_name
        )
        complete_match = function_match and param_match

        # Check if selected irrelevant tool
        valid_functions = [action.function_name for action in self.expected_actions]
        selected_irrelevant = function_name not in valid_functions

        return EvaluationTrace(
            task_id=self.task_id,
            phase=self.phase,
            requested_function=function_name,
            requested_params=parameters,
            expected_function=self.expected_actions[0].function_name if self.expected_actions else "",
            expected_params=self.expected_actions[0].parameters if self.expected_actions else {},
            function_match=function_match,
            param_match=param_match,
            complete_match=complete_match,
            success=complete_match,
            selected_irrelevant_tool=selected_irrelevant,
        )


@dataclass(frozen=True)
class PublicDatasetConfig:
    """Configuration for public dataset evaluation."""
    source: str
    split_ratio: float = 0.7  # 70% build, 30% test
    max_tasks: int = 300  # Maximum tasks to load
    task_categories: List[str] = field(default_factory=list)  # Filter by categories
    allow_memory_write_in_build: bool = True
    allow_memory_write_in_test: bool = False  # Anti-leakage
    hide_expected_in_test: bool = True  # Anti-leakage


def split_tasks_by_phase_stratified(
    tasks: List[PublicTask],
    build_ratio: float = 0.7,
    min_build_per_function: int = 3,
    min_test_per_function: int = 1,
) -> List[PublicTask]:
    """Split tasks stratified by function name.

    Week 4.2: Ensure test_functions subset of build_functions.
    Each function has at least min_build build tasks and min_test test tasks.
    Params must differ between build and test.

    Returns tasks with phase assigned.
    """
    # Group tasks by their first expected function
    from collections import defaultdict
    tasks_by_function = defaultdict(list)

    for task in tasks:
        if task.expected_actions:
            primary_func = task.expected_actions[0].function_name
            tasks_by_function[primary_func].append(task)

    result = []

    for func_name, func_tasks in tasks_by_function.items():
        total = len(func_tasks)
        # Ensure enough build and test tasks
        build_count = max(min_build_per_function, int(total * build_ratio))
        test_count = max(min_test_per_function, total - build_count)

        # Adjust if not enough tasks
        if total < min_build_per_function + min_test_per_function:
            # Not enough tasks, put majority in build
            build_count = max(1, total - 1)
            test_count = total - build_count

        # Assign build tasks (first build_count)
        for i, task in enumerate(func_tasks[:build_count]):
            result.append(PublicTask(
                task_id=task.task_id,
                source=task.source,
                category=task.category,
                prompt=task.prompt,
                tools=task.tools,
                expected_actions=task.expected_actions,
                phase=TaskPhase.BUILD,
                metadata=task.metadata,
                _is_build_phase=True,
                _expected_hidden=False,
            ))

        # Assign test tasks (remaining)
        for task in func_tasks[build_count:]:
            result.append(PublicTask(
                task_id=task.task_id,
                source=task.source,
                category=task.category,
                prompt=task.prompt,
                tools=task.tools,
                expected_actions=task.expected_actions,
                phase=TaskPhase.TEST,
                metadata=task.metadata,
                _is_build_phase=False,
                _expected_hidden=True,
            ))

    return result


def compute_function_coverage(tasks: List[PublicTask]) -> Dict[str, Any]:
    """Compute function coverage metric.

    Week 4.2: coverage = test_functions_seen_in_build / test_functions

    Returns coverage dict with build_functions, test_functions, coverage rate.
    """
    build_functions = set()
    test_functions = set()

    for task in tasks:
        if task.expected_actions:
            func = task.expected_actions[0].function_name
            if task.phase == TaskPhase.BUILD:
                build_functions.add(func)
            else:
                test_functions.add(func)

    seen_test_functions = test_functions & build_functions
    unseen_test_functions = test_functions - build_functions

    coverage = len(seen_test_functions) / max(len(test_functions), 1)

    return {
        "build_functions": sorted(build_functions),
        "test_functions": sorted(test_functions),
        "seen_test_functions": sorted(seen_test_functions),
        "unseen_test_functions": sorted(unseen_test_functions),
        "coverage": coverage,
        "seen_count": len(seen_test_functions),
        "unseen_count": len(unseen_test_functions),
    }


def split_tasks_by_phase(tasks: List[PublicTask], split_ratio: float = 0.7) -> List[PublicTask]:
    """Split tasks into build and test phases."""
    total = len(tasks)
    build_count = int(total * split_ratio)

    result = []
    for i, task in enumerate(tasks):
        if i < build_count:
            # Build phase: allow memory write
            result.append(PublicTask(
                task_id=task.task_id,
                source=task.source,
                category=task.category,
                prompt=task.prompt,
                tools=task.tools,
                expected_actions=task.expected_actions,
                phase=TaskPhase.BUILD,
                metadata=task.metadata,
                _is_build_phase=True,
                _expected_hidden=False,  # Show expected during build for scoring
            ))
        else:
            # Test phase: no memory write, hide expected
            result.append(PublicTask(
                task_id=task.task_id,
                source=task.source,
                category=task.category,
                prompt=task.prompt,
                tools=task.tools,
                expected_actions=task.expected_actions,
                phase=TaskPhase.TEST,
                metadata=task.metadata,
                _is_build_phase=False,
                _expected_hidden=True,  # Hide expected during test (anti-leakage)
            ))
    return result