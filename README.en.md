# UMI-TIDE

Outcome-conditioned long-term memory prototype for tool-using agents.

[中文 README](README.md)

## Project Status

UMI-TIDE is currently in the T0 phase. The goal is to test one minimal question: can long-term memory governed by task outcomes improve tool-agent efficiency and control low-value memory accumulation better than semantic-only memory?

The current code implements the full T0 loop: record candidate experiences, score them after task completion, persist them in a JSON memory store, retrieve with a multi-objective ranker, deprecate low-value records, and compare memory strategies on deterministic tasks.

## Implemented

- Experience schema: `MemoryRecord`
- Local JSON storage: `JsonMemoryStore`
- Utility scoring: `UtilityScorer`
- Lexical retrieval: `Retriever`
- Controlled forgetting: `ForgettingPolicy`
- Deterministic tool-agent harness: `ToolAgent`
- T0 benchmark: `umi_tide.eval`
- Unit tests: `tests`

The current version does not include offline consolidation, strategy induction, model training, browser automation, external vector databases, or real web environments.

## Quick Start

Requirement: Python 3.9 or later.

Run the benchmark:

```bash
python3 -m umi_tide.eval.benchmark --episodes 3
```

Print JSON:

```bash
python3 -m umi_tide.eval.benchmark --episodes 3 --json
```

Run tests:

```bash
python3 -m unittest discover -s tests
```

Avoid cache files:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests
```

## Benchmark Modes

The current benchmark compares six modes:

- `no_memory`: no long-term memory.
- `semantic`: semantic retrieval only.
- `semantic_recency`: semantic retrieval plus recency.
- `semantic_summary`: keep only successful summary records.
- `value`: utility scoring plus multi-objective retrieval.
- `value_forgetting`: utility scoring, multi-objective retrieval, and low-value record deprecation.

All modes share the same tasks, tool interface, action budget, and deterministic executor. This keeps the first T0 comparison focused on memory policy.

## Current Benchmark Result

Command:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m umi_tide.eval.benchmark --episodes 3
```

Result:

```text
mode                 success  avg_steps  calls  memory  active  deprecated  evidence
no_memory            1.00     3.00      36     0       0       0           0.00
semantic             1.00     1.83      22     22      22      0           0.67
semantic_recency     1.00     1.83      22     22      22      0           0.67
semantic_summary     1.00     1.67      20     12      12      0           0.67
value                1.00     1.67      20     20      20      0           0.67
value_forgetting     1.00     1.67      20     20      12      8           0.67
```

This result only shows that the T0 loop runs end to end. The current task set is small, so it is not a research conclusion. The next step is to expand the task set and implement computable pollution, redundancy, and false-deletion metrics.

## Project Layout

```text
umi-tide/
  README.md
  README.en.md
  pyproject.toml
  UMI-TIDE-roadmap.md
  UMI-TIDE-research-notes.md
  docs/
    specs/
      t0_spec.md
    reports/
      week4_3_pattern_memory.md
  umi_tide/
    memory/
      schema.py
      store.py
      scorer.py
      retriever.py
      forgetting.py
      text.py
    agent/
      tool_agent.py
    eval/
      tasks.py
      metrics.py
      benchmark.py
  tests/
    test_memory.py
    test_benchmark.py
```

## Core Loop

```text
task execution -> candidate experience -> post-task scoring -> memory storage -> multi-objective retrieval -> low-value deprecation
```

The ranker combines semantic similarity, utility score, confidence, task-type match, recency, and conflict penalty. T0 uses local lexical similarity; later versions can replace it with a vector index.

## Docs

- [Roadmap](UMI-TIDE-roadmap.md)
- [Research Notes](UMI-TIDE-research-notes.md)
- [T0 Implementation Spec](docs/specs/t0_spec.md)
- [Week 4.3/4.4 Pattern Memory Report](docs/reports/week4_3_pattern_memory.md)

## Next Priorities

1. Expand deterministic tasks to 30-50 cases.
2. Add computable pollution, redundancy, and false-deletion metrics.
3. Add reproducible experiment output files.
4. Add stricter ablations.
5. Move to offline consolidation only after T0 holds up.
