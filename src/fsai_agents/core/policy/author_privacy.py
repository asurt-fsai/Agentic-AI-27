from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fsai_agents.core.policy.sensitivity import AccessLevel, scrub_sensitive_text

POSTGRES_AUDIT_AND_PRIVACY_RLS_SQL = """
CREATE TABLE IF NOT EXISTS authors (
    id UUID PRIMARY KEY,
    display_handle VARCHAR(120) NOT NULL,
    subteam VARCHAR(100) NOT NULL,
    team_role VARCHAR(100) NOT NULL,
    github_handle VARCHAR(100) NOT NULL DEFAULT '',
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS author_contacts (
    id UUID PRIMARY KEY,
    author_id UUID NOT NULL UNIQUE REFERENCES authors(id) ON DELETE CASCADE,
    personal_phone VARCHAR(30),
    personal_email VARCHAR(120),
    visibility_level VARCHAR(30) NOT NULL DEFAULT 'maintainer-only'
);

ALTER TABLE author_contacts ENABLE ROW LEVEL SECURITY;

CREATE POLICY author_contacts_maintainer_only ON author_contacts
    USING (current_setting('app.requester_acl', TRUE) = 'maintainer-only');

CREATE TABLE IF NOT EXISTS access_audit_logs (
    id BIGSERIAL PRIMARY KEY,
    event_id VARCHAR(64) NOT NULL UNIQUE,
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    requester_acl VARCHAR(30) NOT NULL,
    action VARCHAR(64) NOT NULL,
    query_hash VARCHAR(32) NOT NULL DEFAULT '',
    namespaces TEXT NOT NULL DEFAULT '',
    chunk_ids TEXT NOT NULL DEFAULT '',
    egress_route VARCHAR(32) NOT NULL DEFAULT '',
    refused BOOLEAN NOT NULL DEFAULT FALSE,
    refusal_reason VARCHAR(64) NOT NULL DEFAULT '',
    injection_flags INT NOT NULL DEFAULT 0,
    details_json TEXT NOT NULL DEFAULT '{}'
);
""".strip()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_acl(role: str | AccessLevel) -> AccessLevel:
    if isinstance(role, AccessLevel):
        return role
    raw = str(role or "").strip().lower()
    for level in AccessLevel:
        if raw == level.value:
            return level
    return AccessLevel.PUBLIC


@dataclass(frozen=True)
class AuthorPublicProfile:
    """Public/role-scoped attribution record with zero personal contact leakage."""

    relay_id: str
    subteam: str
    team_role: str
    display_label: str
    is_active: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContactRelayRequest:
    """Consent-gated relay ticket allowing members to reach owners without PII exposure."""

    request_id: str
    created_at: str
    requester_acl: str
    relay_id: str
    subteam: str
    topic: str
    message: str
    status: str = "queued_for_relay"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AuthorPrivacyDirectory:
    """Manages role-scoped subteam attribution and anonymized contact relay."""

    def __init__(
        self,
        inventory_path: Path | None = None,
        relay_store_path: Path | None = None,
    ) -> None:
        self.inventory_path = inventory_path
        self.relay_store_path = relay_store_path
        self._lock = threading.Lock()
        self._modules: list[dict[str, Any]] = self._load_inventory()

    def _load_inventory(self) -> list[dict[str, Any]]:
        if self.inventory_path is None or not self.inventory_path.exists():
            return []
        data = json.loads(self.inventory_path.read_text(encoding="utf-8"))
        return list(data.get("modules", []))

    def _relay_id_for(self, module_id: str) -> str:
        digest = hashlib.sha256(f"asurt-relay:{module_id}".encode()).hexdigest()[:10]
        return f"relay-{digest}"

    def resolve_profile(
        self,
        *,
        namespace: str,
        requester_acl: str | AccessLevel = AccessLevel.PUBLIC,
    ) -> AuthorPublicProfile:
        """Return role-safe attribution (anonymized for PUBLIC; subteam lead for internal)."""
        role = _normalize_acl(requester_acl)
        ns_key = namespace.removeprefix("ns_").replace("_", " ").strip().lower()

        matched: dict[str, Any] | None = None
        for entry in self._modules:
            mid = str(entry.get("id", "")).lower()
            name = str(entry.get("name", "")).lower()
            if ns_key and (ns_key in mid or ns_key in name):
                matched = entry
                break

        if matched is None:
            subteam = f"FS-AI {namespace}"
            relay_id = self._relay_id_for(namespace)
            return AuthorPublicProfile(
                relay_id=relay_id,
                subteam=subteam,
                team_role="Subteam Lead",
                display_label=f"{subteam} Lead (Contact Relay: {relay_id})",
            )

        mod_id = str(matched.get("id", namespace))
        subteam = str(matched.get("name", namespace))
        raw_owner = str(matched.get("lead_or_owner", "")).strip()
        relay_id = self._relay_id_for(mod_id)

        if role == AccessLevel.PUBLIC or not raw_owner or raw_owner.lower() == "tbd":
            label = f"{subteam} Subteam Lead (Contact Relay: {relay_id})"
        else:
            label = f"{subteam} — {raw_owner} (Relay: {relay_id})"

        return AuthorPublicProfile(
            relay_id=relay_id,
            subteam=subteam,
            team_role="Subteam Owner",
            display_label=label,
        )

    def submit_relay_request(
        self,
        *,
        relay_id: str,
        subteam: str,
        topic: str,
        message: str,
        requester_acl: str | AccessLevel = AccessLevel.PUBLIC,
    ) -> ContactRelayRequest:
        """Record a scrubbed contact-relay request without exposing private contact info."""
        role = _normalize_acl(requester_acl).value
        req = ContactRelayRequest(
            request_id=f"rel_{uuid.uuid4().hex[:12]}",
            created_at=_utc_now_iso(),
            requester_acl=role,
            relay_id=relay_id.strip() or self._relay_id_for(subteam),
            subteam=subteam.strip() or "FS-AI Team",
            topic=scrub_sensitive_text(topic.strip(), scrub_emails=True)[:200],
            message=scrub_sensitive_text(message.strip(), scrub_emails=True)[:1000],
        )
        if self.relay_store_path is not None:
            with self._lock:
                self.relay_store_path.parent.mkdir(parents=True, exist_ok=True)
                with self.relay_store_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(req.to_dict(), ensure_ascii=True) + "\n")
        return req

    def list_relay_requests(self) -> list[ContactRelayRequest]:
        if self.relay_store_path is None or not self.relay_store_path.exists():
            return []
        items: list[ContactRelayRequest] = []
        with self._lock:
            for line in self.relay_store_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.append(ContactRelayRequest(**json.loads(line)))
        return items


@dataclass(frozen=True)
class AuditEvent:
    """Immutable security, ACL, and retrieval audit record."""

    event_id: str
    timestamp: str
    requester_acl: str
    action: str
    query_hash: str = ""
    namespaces: tuple[str, ...] = ()
    chunk_ids: tuple[str, ...] = ()
    egress_route: str = ""
    refused: bool = False
    refusal_reason: str = ""
    injection_flags: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        requester_acl: str,
        action: str,
        query: str = "",
        namespaces: list[str] | tuple[str, ...] = (),
        chunk_ids: list[str] | tuple[str, ...] = (),
        egress_route: str = "",
        refused: bool = False,
        refusal_reason: str = "",
        injection_flags: int = 0,
        details: dict[str, Any] | None = None,
    ) -> AuditEvent:
        q_hash = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16] if query else ""
        return cls(
            event_id=f"aud_{uuid.uuid4().hex[:12]}",
            timestamp=_utc_now_iso(),
            requester_acl=_normalize_acl(requester_acl).value,
            action=action,
            query_hash=q_hash,
            namespaces=tuple(namespaces),
            chunk_ids=tuple(chunk_ids),
            egress_route=egress_route,
            refused=refused,
            refusal_reason=refusal_reason,
            injection_flags=injection_flags,
            details=dict(details or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp,
            "requester_acl": self.requester_acl,
            "action": self.action,
            "query_hash": self.query_hash,
            "namespaces": list(self.namespaces),
            "chunk_ids": list(self.chunk_ids),
            "egress_route": self.egress_route,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "injection_flags": self.injection_flags,
            "details": dict(self.details),
        }


class SqliteAuditLogStore:
    """Zero-dependency SQLite audit log for offline trackside and local GUI auditing."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS access_audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL UNIQUE,
                    timestamp TEXT NOT NULL,
                    requester_acl TEXT NOT NULL,
                    action TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    namespaces TEXT NOT NULL,
                    chunk_ids TEXT NOT NULL,
                    egress_route TEXT NOT NULL,
                    refused INTEGER NOT NULL,
                    refusal_reason TEXT NOT NULL,
                    injection_flags INTEGER NOT NULL,
                    details_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record(self, event: AuditEvent) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO access_audit_logs (
                    event_id, timestamp, requester_acl, action, query_hash,
                    namespaces, chunk_ids, egress_route, refused,
                    refusal_reason, injection_flags, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.timestamp,
                    event.requester_acl,
                    event.action,
                    event.query_hash,
                    json.dumps(list(event.namespaces)),
                    json.dumps(list(event.chunk_ids)),
                    event.egress_route,
                    int(event.refused),
                    event.refusal_reason,
                    event.injection_flags,
                    json.dumps(event.details, ensure_ascii=True),
                ),
            )
            conn.commit()

    def list_recent(self, *, limit: int = 50) -> list[AuditEvent]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM access_audit_logs ORDER BY id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
        events: list[AuditEvent] = []
        for row in rows:
            events.append(
                AuditEvent(
                    event_id=row["event_id"],
                    timestamp=row["timestamp"],
                    requester_acl=row["requester_acl"],
                    action=row["action"],
                    query_hash=row["query_hash"],
                    namespaces=tuple(json.loads(row["namespaces"])),
                    chunk_ids=tuple(json.loads(row["chunk_ids"])),
                    egress_route=row["egress_route"],
                    refused=bool(row["refused"]),
                    refusal_reason=row["refusal_reason"],
                    injection_flags=int(row["injection_flags"]),
                    details=json.loads(row["details_json"]),
                )
            )
        return events
