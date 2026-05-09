from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

from umi_tide.agent import AgentConfig, ToolAgent
from umi_tide.eval.metrics import EvaluationSummary, summarize
from umi_tide.eval.tasks import build_all_tasks
from umi_tide.memory import ForgettingPolicy, JsonMemoryStore, RetrievalConfig, Retriever, ScoringConfig, UtilityScorer
from umi_tide.memory.embedder import Embedder


def run_benchmark(
    episodes: int = 3,
    workdir: Path | None = None,
    embedder: Optional[Embedder] = None,
) -> Dict[str, Dict[str, float]]:
    root = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="umi-tide-"))
    tasks = build_all_tasks(episodes=episodes)

    configs = {
        "no_memory": {
            "agent": AgentConfig(use_memory=False, write_memory=False, score_memory=False),
            "retrieval": RetrievalConfig(semantic_weight=0.0, utility_weight=0.0, confidence_weight=0.0),
            "scoring": None,
            "forgetting": None,
        },
        "semantic": {
            "agent": AgentConfig(use_memory=True, score_memory=False),
            "retrieval": RetrievalConfig(semantic_weight=0.95, utility_weight=0.0, confidence_weight=0.05, recency_weight=0.0, use_embedding=embedder is not None),
            "scoring": None,
            "forgetting": None,
        },
        "semantic_recency": {
            "agent": AgentConfig(use_memory=True, score_memory=False),
            "retrieval": RetrievalConfig(semantic_weight=0.85, utility_weight=0.0, confidence_weight=0.05, recency_weight=0.1, use_embedding=embedder is not None),
            "scoring": None,
            "forgetting": None,
        },
        # === Strong baseline: semantic_summary ===
        "semantic_summary": {
            "agent": AgentConfig(use_memory=True, score_memory=False, summary_only=True),
            "retrieval": RetrievalConfig(semantic_weight=0.9, utility_weight=0.0, confidence_weight=0.05, recency_weight=0.05, use_embedding=embedder is not None),
            "scoring": None,
            "forgetting": None,
        },
        # === Utility-driven variants ===
        "value_no_forgetting": {
            "agent": AgentConfig(use_memory=True, score_memory=True),
            "retrieval": RetrievalConfig(use_embedding=embedder is not None),
            "scoring": ScoringConfig(min_active_score=-10.0),
            "forgetting": None,
        },
        "value_soft_suppression": {
            "agent": AgentConfig(use_memory=True, score_memory=True, forget_after_task=True),
            "retrieval": RetrievalConfig(use_embedding=embedder is not None, include_suppressed=True),
            "scoring": ScoringConfig(min_active_score=-10.0),
            "forgetting": ForgettingPolicy(),  # Uses three-state policy
        },
        "value_forgetting": {
            "agent": AgentConfig(use_memory=True, score_memory=True, forget_after_task=True),
            "retrieval": RetrievalConfig(use_embedding=embedder is not None, include_suppressed=False),  # Exclude suppressed
            "scoring": ScoringConfig(),
            "forgetting": ForgettingPolicy(),
        },
    }

    summaries: List[EvaluationSummary] = []
    for name, config in configs.items():
        store = JsonMemoryStore(root / f"{name}.json")
        retriever = Retriever(store, config=config["retrieval"], embedder=embedder)
        scorer = UtilityScorer(config["scoring"]) if config["scoring"] else None
        agent = ToolAgent(
            store=store,
            retriever=retriever,
            scorer=scorer,
            forgetting_policy=config["forgetting"],
            config=config["agent"],
        )
        results = [agent.run(task) for task in tasks]
        summaries.append(summarize(name, results, store))

    return {summary.name: summary.to_dict() for summary in summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the UMI-TIDE T0 benchmark.")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--workdir", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument("--embedding", action="store_true", help="Use embedding API for semantic similarity.")
    args = parser.parse_args()

    embedder = None
    if args.embedding:
        embedder = Embedder(
            base_url=os.getenv("UMI_TIDE_EMBED_BASE_URL"),
            api_key=os.getenv("UMI_TIDE_EMBED_API_KEY"),
            model=os.getenv("UMI_TIDE_EMBED_MODEL", "bge-m3"),
        )

    results = run_benchmark(episodes=args.episodes, workdir=args.workdir, embedder=embedder)
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
        return

    print(
        "mode                 success  steps  calls  memory  active  suppress  deprec  evidence  pollution  fp_rate  utility"
    )
    for name, summary in results.items():
        print(
            f"{name:<20} "
            f"{summary['success_rate']:<8.3f} "
            f"{summary['average_steps']:<6.2f} "
            f"{summary['tool_calls']:<6} "
            f"{summary['memory_records']:<7} "
            f"{summary['active_records']:<7} "
            f"{summary['suppressed_records']:<8} "
            f"{summary['deprecated_records']:<7} "
            f"{summary['evidence_utilization_rate']:<8.2f} "
            f"{summary['pollution_rate']:<9.3f} "
            f"{summary['deletion_false_positive_rate']:<8.3f} "
            f"{summary['comprehensive_utility']:<.3f}"
        )


if __name__ == "__main__":
    main()
