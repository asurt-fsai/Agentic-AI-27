from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from fsai_agents.core.memory.chunkers import chunk_document
from fsai_agents.core.memory.models import IngestionSummary, SourceRecord
from fsai_agents.core.memory.parsers import DocumentParser, select_parser
from fsai_agents.core.memory.store import ChunkStore
from fsai_agents.core.policy.sensitivity import (
    can_index,
    find_sensitive_content,
    is_path_excluded,
)

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        "target",
        ".pytest_cache",
        ".ruff_cache",
    }
)
_CANONICAL_NAMESPACES = frozenset(
    {
        "ns_perception",
        "ns_localization",
        "ns_planning",
        "ns_control",
        "ns_simulation",
        "ns_psi",
        "ns_ci",
        "ns_agentic_ai",
        "ns_rules_ops",
    }
)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def load_manifest(manifest_path: Path) -> list[SourceRecord]:
    """Load T19 source records from a JSON manifest."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return [SourceRecord.from_dict(entry) for entry in data.get("sources", [])]


def _is_ignored_dir(path: Path) -> bool:
    return any(part in _IGNORED_DIRS for part in path.parts)


def _collect_files(source: SourceRecord, base_dir: Path) -> list[Path]:
    target = (base_dir / source.path).resolve()
    if not target.exists():
        return []
    if target.is_file():
        return [target]

    globs = source.include_globs or ("**/*.md", "**/*.py")
    files: list[Path] = []
    seen: set[Path] = set()
    for pattern in globs:
        for candidate in sorted(target.glob(pattern)):
            if candidate.is_file() and candidate not in seen and not _is_ignored_dir(candidate):
                seen.add(candidate)
                files.append(candidate)
    return files


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Extract simple key: value YAML frontmatter from Notion/Markdown exports."""
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        cleaned_key = key.strip().lower()
        cleaned_val = value.strip().strip('"').strip("'")
        if cleaned_key and cleaned_val:
            meta[cleaned_key] = cleaned_val
    return meta, text[match.end() :]


def _file_updated_at(file_path: Path) -> str:
    try:
        mtime = file_path.stat().st_mtime
        return datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(timespec="seconds")
    except OSError:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ingest_source(
    source: SourceRecord,
    store: ChunkStore,
    *,
    base_dir: Path = Path("."),
    parser_override: DocumentParser | None = None,
    summary: IngestionSummary | None = None,
    incremental: bool = True,
) -> tuple[int, str | None]:
    """Ingest one source with sensitivity/content guards and SHA-256 incremental dedup."""
    if not can_index(source.sensitivity):
        return 0, f"sensitivity={source.sensitivity.value}"

    excluded, reason = is_path_excluded(source.path)
    if excluded:
        return 0, reason

    files = _collect_files(source, base_dir)
    if not files:
        return -1, "path_missing"

    existing_hashes: dict[str, str] = {}
    get_hashes = getattr(store, "get_file_hashes", None)
    if incremental and callable(get_hashes):
        existing_hashes = dict(get_hashes(source.source_id))
    delete_by_file = getattr(store, "delete_by_file", None)

    total_chunks = 0
    seen_rel_paths: set[str] = set()
    for file_path in files:
        rel_path = file_path.as_posix()
        try:
            rel_path = file_path.relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            pass
        seen_rel_paths.add(rel_path)

        file_excluded, _ = is_path_excluded(rel_path)
        if file_excluded:
            if callable(delete_by_file) and rel_path in existing_hashes:
                purged = int(delete_by_file(source.source_id, rel_path))
                if summary is not None:
                    summary.purged_stale_chunks += purged
            continue

        file_sha256 = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if incremental and existing_hashes.get(rel_path) == file_sha256:
            if summary is not None:
                summary.unchanged_files += 1
            continue

        parser = parser_override or select_parser(file_path, source)
        raw_text = parser.parse(file_path, source)
        findings = find_sensitive_content(raw_text)
        if findings:
            if summary is not None:
                summary.skipped_sensitive_content.append((rel_path, ",".join(findings)))
            continue

        frontmatter, body_text = _parse_frontmatter(raw_text)
        ns_override: str | None = None
        fm_ns = frontmatter.get("namespace", "")
        if fm_ns in _CANONICAL_NAMESPACES:
            ns_override = fm_ns
        title_override = frontmatter.get("title") or None
        updated_at = frontmatter.get("updated_at") or _file_updated_at(file_path)
        extra_meta: dict[str, object] = {}
        if frontmatter.get("notion_url"):
            extra_meta["notion_url"] = frontmatter["notion_url"]
        if frontmatter.get("subsystem"):
            extra_meta["subsystem"] = frontmatter["subsystem"]

        if callable(delete_by_file) and rel_path in existing_hashes:
            purged = int(delete_by_file(source.source_id, rel_path))
            if summary is not None:
                summary.purged_stale_chunks += purged

        chunks = chunk_document(
            body_text,
            source,
            rel_path,
            updated_at=updated_at,
            doc_sha256=file_sha256,
            namespace_override=ns_override,
            title_override=title_override,
            extra=extra_meta or None,
        )
        if chunks:
            total_chunks += store.upsert(chunks)

    # Purge chunks for files removed from disk since last ingestion.
    if callable(delete_by_file):
        for stale_path in set(existing_hashes) - seen_rel_paths:
            purged = int(delete_by_file(source.source_id, stale_path))
            if summary is not None:
                summary.purged_stale_chunks += purged

    return total_chunks, None


def ingest_manifest(
    manifest_path: Path,
    store: ChunkStore,
    *,
    base_dir: Path = Path("."),
    incremental: bool = True,
) -> IngestionSummary:
    """Ingest all permitted sources from a T19 manifest into the configured store."""
    summary = IngestionSummary()
    for source in load_manifest(manifest_path):
        count, reason = ingest_source(
            source,
            store,
            base_dir=base_dir,
            summary=summary,
            incremental=incremental,
        )
        if count == -1:
            summary.skipped_missing.append(source.source_id)
        elif reason is not None:
            summary.skipped_excluded.append((source.source_id, reason))
        else:
            summary.indexed_sources.append(source.source_id)
            summary.total_chunks += count
    return summary
