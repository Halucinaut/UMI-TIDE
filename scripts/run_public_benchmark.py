"""Run public benchmark experiments for Week 4."""
import sys
import argparse
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from umi_tide.eval.public_benchmark import (
    run_public_benchmark,
    get_baseline_configs_week41,
    get_ablation_configs_week42,
    print_results_week42,
)
from umi_tide.eval.public_dataset import PublicDatasetConfig


def main():
    parser = argparse.ArgumentParser(description="Run public dataset benchmark")
    parser.add_argument("--tasks", type=int, default=100, help="Number of tasks")
    parser.add_argument("--real", action="store_true", help="Use real BFCL data")
    parser.add_argument("--ablation", action="store_true", help="Run param-level ablation")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path")
    args = parser.parse_args()

    source = "real_bfcl" if args.real else "bfcl"

    config = PublicDatasetConfig(
        source=source,
        split_ratio=0.7,
        max_tasks=args.tasks,
    )

    if args.ablation:
        configs = get_ablation_configs_week42()
    else:
        configs = get_baseline_configs_week41()

    results = run_public_benchmark(config, configs, args.output)

    print_results_week42(results)

    return results


if __name__ == "__main__":
    main()