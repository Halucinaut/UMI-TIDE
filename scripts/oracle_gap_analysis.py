"""Oracle gap analysis - comparing first-choice tool selection."""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from umi_tide.eval.public_benchmark import run_single_baseline
from umi_tide.eval.bfcl_loader import load_bfcl_dataset, BFCL_TOOLS
from umi_tide.eval.public_dataset import PublicDatasetConfig, TaskPhase


def main():
    """Analyze first-choice tool selection across baselines."""
    config = PublicDatasetConfig(
        source="bfcl",
        split_ratio=0.7,
        max_tasks=50,
    )
    tasks = load_bfcl_dataset(config)

    # Count selection patterns
    oracle_selections = {}
    semantic_selections = {}
    value_selections = {}

    for task in tasks:
        expected_func = task.expected_actions[0].function_name

        # Track oracle selection (always correct)
        if expected_func not in oracle_selections:
            oracle_selections[expected_func] = {"correct": 0, "incorrect": 0, "test_count": 0}
        oracle_selections[expected_func]["correct"] += 1
        if task.phase == TaskPhase.TEST:
            oracle_selections[expected_func]["test_count"] += 1

        # Track semantic selection
        from umi_tide.eval.public_benchmark import select_function_semantic
        semantic_func = select_function_semantic(task)
        if expected_func not in semantic_selections:
            semantic_selections[expected_func] = {"correct": 0, "incorrect": 0, "test_count": 0}
        if semantic_func == expected_func:
            semantic_selections[expected_func]["correct"] += 1
        else:
            semantic_selections[expected_func]["incorrect"] += 1
            # Track what was selected instead
            if expected_func not in semantic_selections[expected_func]:
                semantic_selections[expected_func]["wrong_selections"] = {}
            if semantic_func not in semantic_selections[expected_func].get("wrong_selections", {}):
                semantic_selections[expected_func]["wrong_selections"] = semantic_selections[expected_func].get("wrong_selections", {})
                semantic_selections[expected_func]["wrong_selections"][semantic_func] = 0
            semantic_selections[expected_func]["wrong_selections"][semantic_func] += 1
        if task.phase == TaskPhase.TEST:
            semantic_selections[expected_func]["test_count"] += 1

    # Value selection uses same semantic fallback (no memory advantage yet)
    value_selections = semantic_selections.copy()

    # Print analysis
    print("=== First-Choice Tool Selection Analysis ===\n")

    print("Oracle_value selection pattern:")
    print("  - Always selects correct function from expected_actions")
    print("  - Uses exact expected parameters")
    print("  - Success rate: 100%\n")

    print("Semantic_summary selection pattern:")
    print("  - Keyword matching on prompt")
    print("  - Category keyword fallback")
    print("  - Default to first tool if no match")
    print("\n")

    # Per-function breakdown
    print("Per-function accuracy breakdown:\n")
    print(f"{'Function':<20} {'Expected':<8} {'Semantic Correct':<15} {'Semantic Wrong':<15}")
    print("-" * 60)

    for func in sorted(oracle_selections.keys()):
        expected_count = oracle_selections[func]["correct"]
        semantic_correct = semantic_selections[func]["correct"]
        semantic_wrong = semantic_selections[func]["incorrect"]
        print(f"{func:<20} {expected_count:<8} {semantic_correct:<15} {semantic_wrong:<15}")

    # Gap summary
    print("\n=== Oracle Gap Summary ===")
    total_tasks = len(tasks)
    oracle_correct = sum(v["correct"] for v in oracle_selections.values())
    semantic_correct = sum(v["correct"] for v in semantic_selections.values())

    print(f"Total tasks: {total_tasks}")
    print(f"Oracle_value correct: {oracle_correct} ({oracle_correct/total_tasks:.1%})")
    print(f"Semantic_summary correct: {semantic_correct} ({semantic_correct/total_tasks:.1%})")
    print(f"Gap: {oracle_correct - semantic_correct} tasks ({(oracle_correct - semantic_correct)/total_tasks:.1%})")

    # Test phase specific
    test_tasks = [t for t in tasks if t.phase == TaskPhase.TEST]
    test_oracle_correct = sum(1 for t in test_tasks if t.expected_actions[0].function_name == t.expected_actions[0].function_name)
    test_semantic_correct = sum(1 for t in test_tasks if select_function_semantic(t) == t.expected_actions[0].function_name)

    print(f"\nTest phase only ({len(test_tasks)} tasks):")
    print(f"  Oracle correct: {len(test_tasks)} (100%)")
    print(f"  Semantic correct: {test_semantic_correct} ({test_semantic_correct/len(test_tasks):.1%})")

    return oracle_selections, semantic_selections

if __name__ == "__main__":
    main()