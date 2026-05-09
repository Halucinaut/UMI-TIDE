"""Parameter-level attribution metrics for Week 4.4.

Metrics that measure memory contribution at parameter level:
1. Per-parameter accuracy: Which parameters are correct?
2. Memory gain per param type: How much does memory help?
3. Memory participation rate: How often memory is used? (based on param_sources)
4. Delta vs strong baseline: New correct params from memory (based on param_sources)

Week 4.4: Uses param_sources field for accurate attribution.
Only counts test phase traces.
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from umi_tide.eval.public_dataset import EvaluationTrace, TaskPhase


@dataclass
class ParameterAttribution:
    """Attribution for a single parameter."""
    function_name: str
    param_name: str
    param_type: str  # From metadata or inferred
    expected_value: Any
    actual_value: Any
    schema_only_value: Any  # What schema extraction would produce
    memory_value: Any  # What memory pattern would produce
    is_correct: bool
    source: str  # "schema", "pattern_memory", "pattern_memory_default", "default", "oracle"


@dataclass
class PerParameterMetrics:
    """Metrics for a specific parameter type."""
    param_name: str
    param_type: str
    total_occurrences: int
    correct_count: int
    schema_correct_count: int  # Correct with schema extraction only
    memory_correct_count: int  # Correct with memory pattern
    memory_participation_count: int  # How often memory was used
    memory_gain: float  # Delta vs schema_only
    accuracy: float
    schema_accuracy: float
    memory_accuracy: float


@dataclass
class ParameterAttributionReport:
    """Full attribution report for a baseline."""
    total_params: int
    correct_params: int
    schema_correct_params: int
    memory_participated_params: int
    memory_gain_params: int  # Params correct due to memory (not schema)
    overall_accuracy: float
    per_param_metrics: Dict[str, PerParameterMetrics] = field(default_factory=dict)


def compute_per_param_accuracy(
    traces: List[EvaluationTrace],
    only_test_phase: bool = True,
) -> Dict[str, float]:
    """Compute accuracy for each parameter name.

    Week 4.4: Only count test phase by default.

    Returns dict of param_name → accuracy rate.
    """
    param_correct = {}
    param_total = {}

    for trace in traces:
        # Week 4.4: Only test phase
        if only_test_phase and trace.phase != TaskPhase.TEST:
            continue

        expected = trace.expected_params
        actual = trace.requested_params

        for param_name, expected_value in expected.items():
            actual_value = actual.get(param_name)

            param_total[param_name] = param_total.get(param_name, 0) + 1

            if actual_value == expected_value:
                param_correct[param_name] = param_correct.get(param_name, 0) + 1

    accuracy = {}
    for param_name, total in param_total.items():
        correct = param_correct.get(param_name, 0)
        accuracy[param_name] = correct / total if total > 0 else 0.0

    return accuracy


def compute_memory_participation_from_sources(
    traces: List[EvaluationTrace],
) -> Dict[str, int]:
    """Compute how often memory patterns were used for each param.

    Week 4.4: Uses param_sources field for accurate counting.
    Only counts test phase traces.
    """
    participation = {}

    for trace in traces:
        # Only test phase
        if trace.phase != TaskPhase.TEST:
            continue

        param_sources = trace.param_sources
        for param_name, source in param_sources.items():
            if source in ["pattern_memory", "pattern_memory_default"]:
                participation[param_name] = participation.get(param_name, 0) + 1

    return participation


def compute_memory_gain_from_sources(
    memory_traces: List[EvaluationTrace],
    schema_only_traces: List[EvaluationTrace],
) -> int:
    """Count params that are correct only due to memory.

    Week 4.4: Uses param_sources to identify memory-attributed correct params.
    Only counts test phase traces.
    """
    new_correct = 0

    # Pair traces by task_id (only test phase)
    schema_by_id = {t.task_id: t for t in schema_only_traces if t.phase == TaskPhase.TEST}
    memory_by_id = {t.task_id: t for t in memory_traces if t.phase == TaskPhase.TEST}

    for task_id, mem_trace in memory_by_id.items():
        schema_trace = schema_by_id.get(task_id)
        if not schema_trace:
            continue

        expected_params = mem_trace.expected_params
        mem_actual = mem_trace.requested_params
        schema_actual = schema_trace.requested_params
        param_sources = mem_trace.param_sources

        for param_name, expected_value in expected_params.items():
            mem_value = mem_actual.get(param_name)
            schema_value = schema_actual.get(param_name)
            source = param_sources.get(param_name, "unknown")

            # Param is correct with memory, not with schema, and attributed to pattern_memory
            if mem_value == expected_value and schema_value != expected_value:
                if source in ["pattern_memory", "pattern_memory_default"]:
                    new_correct += 1

    return new_correct


def generate_attribution_report(
    baseline_name: str,
    traces: List[EvaluationTrace],
    schema_only_traces: List[EvaluationTrace],
) -> ParameterAttributionReport:
    """Generate full attribution report for a baseline.

    Week 4.4: Uses param_sources for accurate attribution.
    Only counts test phase traces.
    """
    # Compute per-param metrics (only test phase)
    memory_accuracy = compute_per_param_accuracy(traces, only_test_phase=True)
    schema_accuracy = compute_per_param_accuracy(schema_only_traces, only_test_phase=True)

    # Compute participation from param_sources
    participation = compute_memory_participation_from_sources(traces)

    # Compute new correct params from param_sources comparison
    new_correct = compute_memory_gain_from_sources(traces, schema_only_traces)

    # Aggregate counts (only test phase)
    test_traces = [t for t in traces if t.phase == TaskPhase.TEST]
    schema_test_traces = [t for t in schema_only_traces if t.phase == TaskPhase.TEST]

    total_params = sum(len(t.expected_params) for t in test_traces)
    correct_params = 0
    memory_participated = 0

    for trace in test_traces:
        expected = trace.expected_params
        actual = trace.requested_params
        param_sources = trace.param_sources

        for param_name, expected_value in expected.items():
            actual_value = actual.get(param_name)
            if actual_value == expected_value:
                correct_params += 1

            # Count memory participation from param_sources
            if param_sources.get(param_name) in ["pattern_memory", "pattern_memory_default"]:
                memory_participated += 1

    # Compute schema correct from schema_only traces
    schema_correct_params = 0
    for trace in schema_test_traces:
        expected = trace.expected_params
        actual = trace.requested_params
        for param_name, expected_value in expected.items():
            if actual.get(param_name) == expected_value:
                schema_correct_params += 1

    # Build per-param metrics
    per_param = {}
    for param_name in memory_accuracy:
        mem_acc = memory_accuracy.get(param_name, 0)
        schema_acc = schema_accuracy.get(param_name, 0)
        per_param[param_name] = PerParameterMetrics(
            param_name=param_name,
            param_type="unknown",
            total_occurrences=0,
            correct_count=0,
            schema_correct_count=0,
            memory_correct_count=0,
            memory_participation_count=participation.get(param_name, 0),
            memory_gain=mem_acc - schema_acc,
            accuracy=mem_acc,
            schema_accuracy=schema_acc,
            memory_accuracy=mem_acc,
        )

    return ParameterAttributionReport(
        total_params=total_params,
        correct_params=correct_params,
        schema_correct_params=schema_correct_params,
        memory_participated_params=memory_participated,
        memory_gain_params=new_correct,
        overall_accuracy=correct_params / total_params if total_params > 0 else 0,
        per_param_metrics=per_param,
    )


def print_attribution_report(report: ParameterAttributionReport, baseline_name: str):
    """Print attribution report in table format."""
    print(f"\n{baseline_name} Parameter Attribution Report")
    print("=" * 70)

    print(f"\nOverall: {report.correct_params}/{report.total_params} correct ({report.overall_accuracy:.2%})")
    print(f"Schema-only: {report.schema_correct_params}/{report.total_params} correct")
    print(f"Memory gain: +{report.memory_gain_params} params correct due to pattern_memory")
    print(f"Memory participation: {report.memory_participated_params} params used pattern_memory")

    print(f"\n{'param_name':<20} {'accuracy':<10} {'schema_acc':<10} {'memory_gain':<12} {'participation':<12}")
    print("-" * 60)

    for param_name, metrics in sorted(report.per_param_metrics.items()):
        gain_str = f"+{metrics.memory_gain:.2%}" if metrics.memory_gain >= 0 else f"{metrics.memory_gain:.2%}"
        print(
            f"{param_name:<20} "
            f"{metrics.accuracy:.2%}     "
            f"{metrics.schema_accuracy:.2%}     "
            f"{gain_str:<12} "
            f"{metrics.memory_participation_count:<12}"
        )