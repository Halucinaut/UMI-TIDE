# T0 Implementation Spec

T0 implements the smallest falsifiable UMI-TIDE loop: candidate experience recording, post-task scoring, JSON-backed storage, multi-objective retrieval, controlled forgetting, deterministic tasks, and baseline evaluation.

## Modules

`umi_tide.memory` contains the lifecycle primitives: `MemoryRecord`, `JsonMemoryStore`, `UtilityScorer`, `Retriever`, and `ForgettingPolicy`.

`umi_tide.agent` contains a deterministic tool-agent harness. It uses retrieved memories as action hints, records every attempted action, scores records after task completion, and optionally applies forgetting.

`umi_tide.eval` contains deterministic tasks, metric aggregation, and the benchmark entry point.

## Baselines

The current benchmark compares `no_memory`, `semantic`, `semantic_recency`, `semantic_summary`, `value`, and `value_forgetting`.

All modes share the same tasks, action budget, tools, and deterministic executor. This keeps the first T0 comparison focused on memory policy rather than model behavior.

## Run

```bash
python3 -m umi_tide.eval.benchmark --episodes 3
python3 -m umi_tide.eval.benchmark --episodes 3 --json
python3 -m unittest discover -s tests
```
