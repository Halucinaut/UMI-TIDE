"""Week 4.3 Validation Experiment.

Run three test sets:
1. Local sample 50/100 tasks (regression test)
2. Official BFCL subset (via --data-path)
3. Memory-specific parameter tasks (primary validation)

Pass criteria:
- Memory strategy beats schema_only_params by +5% on memory-specific tasks
- No regression on local sample (memory >= schema_only)
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any

from umi_tide.eval.public_dataset import PublicDatasetConfig
from umi_tide.eval.public_benchmark import (
    run_public_benchmark,
    get_baseline_configs_week43,
    print_results_week43,
)
from umi_tide.eval.memory_specific_tasks import get_memory_specific_task_set
from umi_tide.eval.param_attribution import generate_attribution_report, print_attribution_report


def run_week43_validation(
    local_tasks: int = 50,
    memory_specific: bool = True,
    output_path: Path = None,
) -> Dict[str, Dict]:
    """Run Week 4.3 validation experiment.

    Returns dict of dataset_name → results.
    """
    results = {}

    # 1. Local sample regression test
    print("\n" + "=" * 80)
    print("DATASET 1: LOCAL BFCL SAMPLE (Regression Test)")
    print("=" * 80)

    local_config = PublicDatasetConfig(
        source="local_bfcl_sample",
        split_ratio=0.7,
        max_tasks=local_tasks,
    )

    local_results = run_public_benchmark(local_config, get_baseline_configs_week43())
    results["local_bfcl_sample"] = local_results

    print_results_week43(local_results)

    # Check regression against the Week 4.4 target strategy.
    schema_only_success = local_results.get("schema_only_params", {}).get("test_metrics", {}).get("success_rate", 0)
    pattern_success = local_results.get("pattern_memory", {}).get("test_metrics", {}).get("success_rate", 0)

    if pattern_success < schema_only_success:
        print("\n⚠️ REGRESSION: pattern_memory < schema_only_params on local sample")
    else:
        print("\n✅ NO REGRESSION: pattern_memory >= schema_only_params on local sample")

    # 2. Memory-specific tasks (primary validation)
    if memory_specific:
        print("\n" + "=" * 80)
        print("DATASET 2: MEMORY-SPECIFIC PARAMETER TASKS (Primary Validation)")
        print("=" * 80)

        memory_tasks = get_memory_specific_task_set()

        # Run with Week 4.3 baselines
        memory_results = run_memory_specific_benchmark(memory_tasks, get_baseline_configs_week43())
        results["memory_specific_tasks"] = memory_results

        print_results_week43(memory_results)

        # Check pass criteria
        schema_only_acc = memory_results.get("schema_only_params", {}).get("test_metrics", {}).get("success_rate", 0)
        pattern_memory_acc = memory_results.get("pattern_memory", {}).get("test_metrics", {}).get("success_rate", 0)
        delta = pattern_memory_acc - schema_only_acc

        print("\n" + "=" * 80)
        print("PASS CRITERIA CHECK")
        print("=" * 80)

        print(f"\nschema_only_params success: {schema_only_acc:.3f}")
        print(f"pattern_memory success: {pattern_memory_acc:.3f}")
        print(f"Delta: {delta:.3f}")

        if delta >= 0.05:
            print(f"\n✅ PASS: pattern_memory beats schema_only by +{delta:.3f} (>= 0.05)")
        elif delta > 0:
            print(f"\n⚠️ MARGINAL: Delta is +{delta:.3f} but < 0.05 threshold")
        else:
            print(f"\n❌ FAIL: pattern_memory does not beat schema_only_params")

        # Print attribution report
        if "pattern_memory" in memory_results and "schema_only_params" in memory_results:
            memory_traces = memory_results["pattern_memory"].get("_traces", [])
            schema_traces = memory_results["schema_only_params"].get("_traces", [])

            if memory_traces and schema_traces:
                report = generate_attribution_report(
                    "pattern_memory",
                    memory_traces,
                    schema_traces,
                )
                print_attribution_report(report, "pattern_memory")

    # Save results
    if output_path:
        # Clean up for JSON export
        export_results = {}
        for dataset, data in results.items():
            export_results[dataset] = {}
            for baseline_name, baseline_data in data.items():
                export_results[dataset][baseline_name] = {
                    k: v for k, v in baseline_data.items()
                    if not k.startswith("_")  # Remove traces and other internal fields.
                }
        with open(output_path, "w") as f:
            json.dump(export_results, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return results


def run_memory_specific_benchmark(
    tasks: List,
    baseline_configs: Dict,
) -> Dict:
    """Run benchmark on memory-specific tasks.

    Week 4.3: Special handling for pattern-based memory.
    """
    from umi_tide.eval.public_benchmark import (
        run_single_baseline_week42,
        compute_phase_metrics,
    )
    from umi_tide.eval.bfcl_loader import get_function_coverage

    coverage_info = get_function_coverage(tasks)

    results = {}

    for baseline_name, config in baseline_configs.items():
        traces, metrics, build_metrics, classified_traces = run_single_baseline_week42(
            tasks, baseline_name, config, True, coverage_info
        )
        results[baseline_name] = {
            "metrics": metrics.to_dict(),
            "test_metrics": compute_phase_metrics(traces).get("test", {}),
            "build_metrics": build_metrics,
            "trace_count": len(traces),
            "data_source": "memory_specific",
            "function_coverage": coverage_info,
            "seen_function_metrics": classified_traces.get("seen_function_unseen_params", {}),
            "unseen_function_metrics": classified_traces.get("unseen_function", {}),
            "_traces": traces,  # Keep for attribution
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Week 4.3 validation experiment")
    parser.add_argument("--local-tasks", type=int, default=50, help="Local sample task count")
    parser.add_argument("--memory-specific", action="store_true", default=True, help="Run memory-specific tasks")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    run_week43_validation(args.local_tasks, args.memory_specific, args.output)


if __name__ == "__main__":
    main()
