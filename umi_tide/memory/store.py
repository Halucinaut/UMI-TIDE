from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from umi_tide.memory.schema import MemoryRecord, MemoryState


class MemoryStore:
    def add(self, record: MemoryRecord) -> MemoryRecord:
        raise NotImplementedError

    def update(self, record: MemoryRecord) -> None:
        raise NotImplementedError

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        raise NotImplementedError

    def list(self, states: Optional[Iterable[MemoryState]] = None) -> List[MemoryRecord]:
        raise NotImplementedError

    def count(self) -> int:
        return len(self.list())


class JsonMemoryStore(MemoryStore):
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, MemoryRecord] = {}
        self._load()

    def add(self, record: MemoryRecord) -> MemoryRecord:
        self._records[record.id] = record
        self.flush()
        return record

    def update(self, record: MemoryRecord) -> None:
        if record.id not in self._records:
            raise KeyError(f"unknown memory id: {record.id}")
        self._records[record.id] = record
        self.flush()

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        return self._records.get(record_id)

    def list(self, states: Optional[Iterable[MemoryState]] = None) -> List[MemoryRecord]:
        records = list(self._records.values())
        if states is None:
            return records
        allowed = {state for state in states}
        return [record for record in records if record.state in allowed]

    def flush(self) -> None:
        payload = [record.to_dict() for record in self._records.values()]
        self.path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def _load(self) -> None:
        if not self.path.exists():
            return
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return
        for item in json.loads(raw):
            record = MemoryRecord.from_dict(item)
            self._records[record.id] = record
