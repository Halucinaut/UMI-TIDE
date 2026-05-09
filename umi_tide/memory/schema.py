from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryState(str, Enum):
    CANDIDATE = "candidate"
    ACTIVE = "active"
    SUPPRESSED = "suppressed"  # Soft deprecation: still retrievable with lower priority
    DEPRECATED = "deprecated"


class OutcomeLabel(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    NEUTRAL = "neutral"


@dataclass
class MemoryRecord:
    task_id: str
    task_type: str
    subgoal: str
    observation: str
    action: str
    tool_name: str
    tool_args_hash: str
    tool_result_summary: str
    outcome_label: OutcomeLabel = OutcomeLabel.NEUTRAL
    cost: float = 1.0
    utility_score: float = 0.0
    confidence: float = 0.5
    reuse_count: int = 0
    conflict_score: float = 0.0
    state: MemoryState = MemoryState.CANDIDATE
    # === New tracking fields ===
    success_count: int = 0  # Number of times this action led to success
    failure_count: int = 0  # Number of times this action led to failure
    suppression_count: int = 0  # Number of times suppressed then revived
    last_success_episode: int = 0  # Episode number of last success
    last_failure_episode: int = 0  # Episode number of last failure
    parent_ids: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def searchable_text(self) -> str:
        parts = [
            self.task_type,
            self.subgoal,
            self.observation,
            self.action,
            self.tool_name,
            self.tool_result_summary,
        ]
        return " ".join(part for part in parts if part)

    def activate(self) -> None:
        self.state = MemoryState.ACTIVE
        self.updated_at = utc_now_iso()

    def suppress(self, reason: Optional[str] = None) -> None:
        """Soft deprecation: still retrievable with lower priority."""
        self.state = MemoryState.SUPPRESSED
        self.suppression_count += 1
        if reason:
            self.metadata["suppressed_reason"] = reason
        self.updated_at = utc_now_iso()

    def revive(self) -> None:
        """Revive from suppressed state to active."""
        if self.state == MemoryState.SUPPRESSED:
            self.state = MemoryState.ACTIVE
            self.suppression_count += 1  # Count revival as another suppression cycle
            self.metadata["revived"] = True
            self.updated_at = utc_now_iso()

    def deprecate(self, reason: Optional[str] = None) -> None:
        self.state = MemoryState.DEPRECATED
        if reason:
            self.metadata["deprecated_reason"] = reason
        self.updated_at = utc_now_iso()

    def record_success(self, episode: int) -> None:
        """Record a successful execution."""
        self.success_count += 1
        self.last_success_episode = episode
        self.updated_at = utc_now_iso()

    def record_failure(self, episode: int) -> None:
        """Record a failed execution."""
        self.failure_count += 1
        self.last_failure_episode = episode
        self.updated_at = utc_now_iso()

    def touch_reuse(self) -> None:
        self.reuse_count += 1
        self.updated_at = utc_now_iso()

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["outcome_label"] = self.outcome_label.value
        data["state"] = self.state.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryRecord":
        values = dict(data)
        values["outcome_label"] = OutcomeLabel(values.get("outcome_label", "neutral"))
        values["state"] = MemoryState(values.get("state", "candidate"))
        return cls(**values)
