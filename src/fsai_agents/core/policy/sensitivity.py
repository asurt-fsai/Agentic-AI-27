from __future__ import annotations

import re
from enum import Enum
from pathlib import PurePosixPath


class SensitivityTag(str, Enum):
    """Data egress classification for indexed sources."""

    API_OK = "api-ok"
    LOCAL_ONLY = "local-only"
    EXCLUDED = "excluded"


class AccessLevel(str, Enum):
    """Role-based access tier enforced prior to prompt construction."""

    PUBLIC = "public"
    TEAM_INTERNAL = "team-internal"
    MAINTAINER_ONLY = "maintainer-only"


EXCLUDED_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|/)\.env(\.|$)", re.IGNORECASE),
    re.compile(r"(secret|credential|private[_-]?key|api[_-]?key|token)", re.IGNORECASE),
    re.compile(r"survey", re.IGNORECASE),
    re.compile(r"alumni.*(contact|phone|number)", re.IGNORECASE),
    re.compile(r"slide[_-]?51", re.IGNORECASE),
    re.compile(r"\.(pem|key|p12|pfx|sqlite|db|bag|mcap)$", re.IGNORECASE),
)

SECRET_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9\-_]{16,}")),
    ("openai_or_openrouter_key", re.compile(r"sk-(?:or-v1-|proj-)?[A-Za-z0-9\-_]{20,}")),
    ("github_pat", re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("langfuse_secret", re.compile(r"sk-lf-[A-Za-z0-9\-_]{16,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "private_key_block",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    ),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),
    ),
    (
        "webhook_url",
        re.compile(
            r"https://(?:discord(?:app)?\.com/api/webhooks|hooks\.slack\.com/services)/\S+",
            re.IGNORECASE,
        ),
    ),
)

PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-]{8,14}\d)(?!\d)")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


def is_path_excluded(path: str) -> tuple[bool, str | None]:
    """Return (True, reason) if a file path matches a mandatory exclusion rule."""
    normalized = PurePosixPath(path.replace("\\", "/")).as_posix()
    for pattern in EXCLUDED_PATH_PATTERNS:
        if pattern.search(normalized):
            return True, f"path matches excluded pattern: {pattern.pattern}"
    return False, None


def find_sensitive_content(text: str) -> list[str]:
    """Detect embedded API keys/secrets in text before indexing or egress."""
    findings: list[str] = []
    for label, pattern in SECRET_CONTENT_PATTERNS:
        if pattern.search(text):
            findings.append(label)
    return findings


def find_pii_and_secrets(text: str, *, include_emails: bool = True) -> list[str]:
    """Detect both secrets and personal contact PII (phones, optional emails)."""
    findings = find_sensitive_content(text)
    if PHONE_PATTERN.search(text):
        findings.append("phone_number")
    if include_emails and EMAIL_PATTERN.search(text):
        findings.append("personal_email")
    return findings


def scrub_sensitive_text(text: str, *, scrub_emails: bool = False) -> str:
    """Redact secrets, phone numbers, and optionally emails for output DLP / logs."""
    cleaned = text
    for label, pattern in SECRET_CONTENT_PATTERNS:
        cleaned = pattern.sub(f"[REDACTED:{label}]", cleaned)
    cleaned = PHONE_PATTERN.sub("[REDACTED:phone]", cleaned)
    if scrub_emails:
        cleaned = EMAIL_PATTERN.sub("[REDACTED:email]", cleaned)
    return cleaned


def is_query_sensitive(query: str) -> bool:
    """Return True if a user query embeds secrets or explicit local-only markers."""
    if find_sensitive_content(query):
        return True
    lowered = query.lower()
    return any(marker in lowered for marker in ("local-only", "confidential", "internal-only"))


def can_index(tag: SensitivityTag) -> bool:
    """Return True if a source with this tag is permitted in the retrieval index."""
    return tag != SensitivityTag.EXCLUDED


def can_send_to_cloud_parser(tag: SensitivityTag) -> bool:
    """Return True only when external cloud parsers (e.g. LlamaParse) are allowed."""
    return tag == SensitivityTag.API_OK


def enforce_cloud_parser_policy(tag: SensitivityTag, source_id: str) -> None:
    """Raise PermissionError if a non-api-ok source is routed to a cloud parser."""
    if not can_send_to_cloud_parser(tag):
        raise PermissionError(
            f"Source {source_id!r} has sensitivity {tag.value!r} and cannot be sent "
            "to an external cloud parser (requires 'api-ok')."
        )
