from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fsai_agents.core.policy.sensitivity import PHONE_PATTERN, SECRET_CONTENT_PATTERNS


def scrub_feedback_text(text: str) -> str:
    """Redact API keys, tokens, and phone numbers before persisting user feedback."""
    cleaned = text
    for _, pattern in SECRET_CONTENT_PATTERNS:
        cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
    cleaned = PHONE_PATTERN.sub("[REDACTED_PHONE]", cleaned)
    return cleaned.strip()


@dataclass(frozen=True)
class FeedbackRecord:
    """Structured R23 user feedback record attached to a RAG answer."""

    query_hash: str
    helpful: bool
    requester_acl: str
    primary_namespace: str
    refused: bool
    cited_sources: tuple[str, ...]
    comment: str = ""
    timestamp_utc: str = ""
    response_id: str = ""
    category: str = "general"

    @classmethod
    def create(
        cls,
        *,
        query: str,
        helpful: bool,
        requester_acl: str,
        primary_namespace: str,
        refused: bool,
        cited_sources: list[str] | tuple[str, ...],
        comment: str = "",
        response_id: str = "",
        category: str = "general",
    ) -> FeedbackRecord:
        q_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
        ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
        return cls(
            query_hash=q_hash,
            helpful=bool(helpful),
            requester_acl=requester_acl,
            primary_namespace=primary_namespace,
            refused=bool(refused),
            cited_sources=tuple(cited_sources),
            comment=scrub_feedback_text(comment),
            timestamp_utc=ts,
            response_id=response_id,
            category=category or "general",
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["cited_sources"] = list(self.cited_sources)
        return payload


class JsonlFeedbackStore:
    """Thread-safe append-only local JSONL store for R23 RAG answer quality feedback."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def append(self, record: FeedbackRecord) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

    def list_records(self) -> list[FeedbackRecord]:
        if not self.path.exists():
            return []
        records: list[FeedbackRecord] = []
        with self._lock, self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    raw = json.loads(line)
                    record = FeedbackRecord(
                        query_hash=str(raw["query_hash"]),
                        helpful=bool(raw["helpful"]),
                        requester_acl=str(raw["requester_acl"]),
                        primary_namespace=str(raw["primary_namespace"]),
                        refused=bool(raw["refused"]),
                        cited_sources=tuple(raw.get("cited_sources", [])),
                        comment=str(raw.get("comment", "")),
                        timestamp_utc=str(raw.get("timestamp_utc", "")),
                        response_id=str(raw.get("response_id", "")),
                        category=str(raw.get("category", "general")),
                    )
                    records.append(record)
        return records
