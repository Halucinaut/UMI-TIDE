from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

from umi_tide.memory.schema import MemoryRecord, MemoryState
from umi_tide.memory.store import MemoryStore
from umi_tide.memory.text import cosine_similarity


@dataclass(frozen=True)
class RetrievalConfig:
    semantic_weight: float = 0.55
    utility_weight: float = 0.25
    confidence_weight: float = 0.1
    task_match_weight: float = 0.07
    recency_weight: float = 0.03
    conflict_weight: float = 0.2
    suppression_penalty: float = 0.5  # Penalty for suppressed records
    top_k: int = 3
    min_score: float = 0.05
    use_embedding: bool = False
    include_suppressed: bool = True  # Whether to include suppressed records in retrieval


@dataclass(frozen=True)
class RetrievalResult:
    record: MemoryRecord
    score: float
    semantic_similarity: float


class Retriever:
    def __init__(self, store: MemoryStore, config: RetrievalConfig = RetrievalConfig(), embedder=None):
        self.store = store
        self.config = config
        self._embedder = embedder

    def retrieve(self, query: str, task_type: Optional[str] = None, top_k: Optional[int] = None) -> List[RetrievalResult]:
        limit = top_k or self.config.top_k
        results: List[RetrievalResult] = []

        # Include active records (normal priority)
        states_to_search = [MemoryState.ACTIVE]
        if self.config.include_suppressed:
            states_to_search.append(MemoryState.SUPPRESSED)

        for record in self.store.list(states=states_to_search):
            semantic = self._semantic_similarity(query, record.searchable_text)
            score = self._rank_score(record, semantic, task_type)
            if score >= self.config.min_score:
                results.append(RetrievalResult(record=record, score=round(score, 6), semantic_similarity=round(semantic, 6)))

        results.sort(key=lambda item: item.score, reverse=True)
        return results[:limit]

    def _semantic_similarity(self, query: str, text: str) -> float:
        if self.config.use_embedding and self._embedder is not None:
            from umi_tide.memory.embedder import cosine_similarity_vectors
            q_vec = self._embedder.embed(query)
            t_vec = self._embedder.embed(text)
            return cosine_similarity_vectors(q_vec, t_vec)
        return cosine_similarity(query, text)

    def mark_used(self, results: List[RetrievalResult]) -> None:
        for result in results:
            result.record.touch_reuse()
            self.store.update(result.record)

    def _rank_score(self, record: MemoryRecord, semantic: float, task_type: Optional[str]) -> float:
        task_match = 1.0 if task_type and record.task_type == task_type else 0.0

        # Base score calculation
        base_score = (
            self.config.semantic_weight * semantic
            + self.config.utility_weight * max(record.utility_score, 0.0)
            + self.config.confidence_weight * record.confidence
            + self.config.task_match_weight * task_match
            + self.config.recency_weight * self._recency_score(record)
            - self.config.conflict_weight * record.conflict_score
        )

        # Apply suppression penalty for suppressed records
        if record.state == MemoryState.SUPPRESSED:
            base_score -= self.config.suppression_penalty

        return base_score

    def _recency_score(self, record: MemoryRecord) -> float:
        try:
            created = datetime.fromisoformat(record.created_at)
        except ValueError:
            return 0.0
        age_days = max((datetime.now(timezone.utc) - created).total_seconds() / 86400.0, 0.0)
        return 1.0 / (1.0 + age_days)