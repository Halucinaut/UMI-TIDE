"""Call-level metrics for public benchmark evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from umi_tide.eval.public_dataset import EvaluationTrace


@dataclass(frozen=True)
class CallLevelMetrics:
    """Call-level metrics for tool/function selection evaluation."""
    function_name_accuracy: float  # % of correct function names
    parameter_accuracy: float  # % of correct parameters (when function correct)
    complete_call_accuracy: float  # % of complete correct calls
    irrelevant_tool_rate: float  # % of irrelevant tool selections
    success_rate: float  # Overall success rate

    def to_dict(self) -> Dict[str, float]:
        return {
            "function_name_accuracy": self.function_name_accuracy,
            "parameter_accuracy": self.parameter_accuracy,
            "complete_call_accuracy": self.complete_call_accuracy,
            "irrelevant_tool_rate": self.irrelevant_tool_rate,
            "success_rate": self.success_rate,
        }


def compute_call_level_metrics(traces: List[EvaluationTrace]) -> CallLevelMetrics:
    """Compute call-level metrics from evaluation traces."""
    if not traces:
        return CallLevelMetrics(
            function_name_accuracy=0.0,
            parameter_accuracy=0.0,
            complete_call_accuracy=0.0,
            irrelevant_tool_rate=0.0,
            success_rate=0.0,
        )

    total = len(traces)

    # Function name accuracy: correct function name selected
    function_correct = sum(1 for t in traces if t.function_match)
    function_name_accuracy = function_correct / total

    # Parameter accuracy: correct params when function correct
    function_correct_traces = [t for t in traces if t.function_match]
    if function_correct_traces:
        param_correct = sum(1 for t in function_correct_traces if t.param_match)
        parameter_accuracy = param_correct / len(function_correct_traces)
    else:
        parameter_accuracy = 0.0

    # Complete call accuracy: both function and params correct
    complete_correct = sum(1 for t in traces if t.complete_match)
    complete_call_accuracy = complete_correct / total

    # Irrelevant tool rate: selected tool not in expected list
    irrelevant = sum(1 for t in traces if t.selected_irrelevant_tool)
    irrelevant_tool_rate = irrelevant / total

    # Success rate
    success_count = sum(1 for t in traces if t.success)
    success_rate = success_count / total

    return CallLevelMetrics(
        function_name_accuracy=round(function_name_accuracy, 6),
        parameter_accuracy=round(parameter_accuracy, 6),
        complete_call_accuracy=round(complete_call_accuracy, 6),
        irrelevant_tool_rate=round(irrelevant_tool_rate, 6),
        success_rate=round(success_rate, 6),
    )


def group_traces_by_phase(traces: List[EvaluationTrace]) -> Dict[str, List[EvaluationTrace]]:
    """Group traces by build/test phase."""
    from umi_tide.eval.public_dataset import TaskPhase

    build_traces = [t for t in traces if t.phase == TaskPhase.BUILD]
    test_traces = [t for t in traces if t.phase == TaskPhase.TEST]

    return {
        "build": build_traces,
        "test": test_traces,
    }


def compute_phase_metrics(traces: List[EvaluationTrace]) -> Dict[str, Dict[str, float]]:
    """Compute metrics for each phase separately."""
    grouped = group_traces_by_phase(traces)

    result = {}
    for phase_name, phase_traces in grouped.items():
        if phase_traces:
            metrics = compute_call_level_metrics(phase_traces)
            result[phase_name] = metrics.to_dict()
        else:
            result[phase_name] = {}

    return result