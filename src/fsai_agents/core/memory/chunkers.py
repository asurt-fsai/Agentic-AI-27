from __future__ import annotations

import ast
import hashlib
import re

from fsai_agents.core.memory.models import ChunkMetadata, DocumentChunk, SourceRecord

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
CLAUSE_RE = re.compile(r"^(?:#{1,6}\s+)?([A-Z]{1,3}\d+(?:\.\d+){1,3})\b(.*)$")
PAGE_MARKER_RE = re.compile(r"<!--\s*page:\s*(\d+)\s*-->", re.IGNORECASE)
CPP_DECL_RE = re.compile(
    r"^(?:template\s*<[^>]+>\s*)?(?:class|struct|namespace|void|int|double|float|bool|auto|"
    r"[A-Za-z_][A-Za-z0-9_:<>]*)\s+([A-Za-z_][A-Za-z0-9_:~]*)\s*(?:\(|{|\:)"
)

DEFAULT_MAX_CHUNK_CHARS = 2400
DEFAULT_OVERLAP_CHARS = 240
_ROS2_CODE_EXTS = frozenset(
    {".cpp", ".cc", ".cxx", ".hpp", ".h", ".yaml", ".yml", ".xml", ".msg", ".srv", ".action"}
)


def _make_chunk_id(source_id: str, file_path: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_id}:{file_path}:{index}:{text}".encode()).hexdigest()[:16]
    return f"{source_id}::{digest}"


def _extract_page_number(text: str) -> int | None:
    match = PAGE_MARKER_RE.search(text)
    if match:
        return int(match.group(1))
    return None


def _build_metadata(
    source: SourceRecord,
    file_path: str,
    *,
    heading_path: str = "",
    symbol: str = "",
    clause_id: str = "",
    page_number: int | None = None,
    updated_at: str = "",
    doc_sha256: str = "",
    chunk_index: int = 0,
    parent_id: str = "",
    namespace_override: str | None = None,
    title_override: str | None = None,
    extra: dict[str, object] | None = None,
) -> ChunkMetadata:
    merged_extra = dict(extra or {})
    if updated_at and "updated_at" not in merged_extra:
        merged_extra["updated_at"] = updated_at
    return ChunkMetadata(
        source_id=source.source_id,
        source_type=source.source_type,
        sensitivity=source.sensitivity.value,
        acl=source.acl.value,
        namespace=namespace_override or source.namespace,
        file_path=file_path,
        title=title_override or source.title,
        edition=source.edition,
        heading_path=heading_path,
        symbol=symbol,
        clause_id=clause_id,
        page_number=page_number,
        updated_at=updated_at,
        doc_sha256=doc_sha256,
        chunk_index=chunk_index,
        parent_id=parent_id,
        extra=merged_extra,
    )


def _split_long_body(
    body: str,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[str]:
    """Split oversized prose/tables cleanly while keeping fenced code blocks intact."""
    if len(body) <= max_chars:
        return [body]

    lines = body.splitlines()
    # Preserve Markdown table header when splitting large pipe tables.
    is_pipe_table = (
        len(lines) >= 3
        and lines[0].strip().startswith("|")
        and "|" in lines[1]
        and set(lines[1].replace("|", "").replace("-", "").replace(":", "").strip()) == set()
    )
    if is_pipe_table:
        header = lines[:2]
        segments: list[str] = []
        current = list(header)
        for row in lines[2:]:
            candidate = "\n".join(current + [row])
            if len(candidate) > max_chars and len(current) > 2:
                segments.append("\n".join(current))
                current = list(header) + [row]
            else:
                current.append(row)
        if len(current) > 2 or not segments:
            segments.append("\n".join(current))
        return segments

    # Keep fenced code blocks together when splitting mixed markdown sections.
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
            buf.append(line)
            if not in_fence:
                blocks.append("\n".join(buf))
                buf.clear()
            continue
        if not in_fence and not line.strip():
            if buf:
                blocks.append("\n".join(buf))
                buf.clear()
            continue
        buf.append(line)
    if buf:
        blocks.append("\n".join(buf))

    segments = []
    current_seg = ""
    for block in blocks:
        candidate = f"{current_seg}\n\n{block}".strip() if current_seg else block
        if len(candidate) <= max_chars or not current_seg:
            current_seg = candidate
        else:
            segments.append(current_seg)
            tail = current_seg[-overlap_chars:].strip() if overlap_chars > 0 else ""
            if tail and not block.startswith("```"):
                current_seg = f"{tail}\n\n{block}".strip()
            else:
                current_seg = block
    if current_seg:
        segments.append(current_seg)
    return segments


def _split_markdown_blocks(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading_path, section_body) keeping fences & tables intact."""
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            path = " > ".join(h for _, h in heading_stack) or "Document"
            sections.append((path, body))
        buffer.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            buffer.append(line)
            continue

        if not in_fence:
            match = HEADING_RE.match(line)
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                buffer.append(line)
                continue

        buffer.append(line)

    flush()
    return sections


def chunk_markdown(
    text: str,
    source: SourceRecord,
    file_path: str,
    *,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    updated_at: str = "",
    doc_sha256: str = "",
    namespace_override: str | None = None,
    title_override: str | None = None,
    extra: dict[str, object] | None = None,
) -> list[DocumentChunk]:
    """Chunk markdown/Notion docs by heading while preserving tables and code blocks."""
    chunks: list[DocumentChunk] = []
    doc_title = title_override or source.title
    last_page: int | None = None
    for heading_path, body in _split_markdown_blocks(text):
        found_page = _extract_page_number(body)
        if found_page is not None:
            last_page = found_page
        for part in _split_long_body(body, max_chars=max_chars):
            idx = len(chunks)
            part_page = _extract_page_number(part) or last_page
            situated = f"[{doc_title} | {heading_path}]\n{part}"
            chunks.append(
                DocumentChunk(
                    chunk_id=_make_chunk_id(source.source_id, file_path, idx, situated),
                    text=situated,
                    metadata=_build_metadata(
                        source,
                        file_path,
                        heading_path=heading_path,
                        page_number=part_page,
                        updated_at=updated_at,
                        doc_sha256=doc_sha256,
                        chunk_index=idx,
                        namespace_override=namespace_override,
                        title_override=title_override,
                        extra=extra,
                    ),
                )
            )
    return chunks


def chunk_rulebook(
    text: str,
    source: SourceRecord,
    file_path: str,
    *,
    updated_at: str = "",
    doc_sha256: str = "",
) -> list[DocumentChunk]:
    """Chunk FS-AI rulebook text by clause/rule ID while preserving section breadcrumbs."""
    chunks: list[DocumentChunk] = []
    current_clause = ""
    current_section = ""
    current_lines: list[str] = []
    in_fence = False
    last_page: int | None = None

    def flush() -> None:
        nonlocal last_page
        body = "\n".join(current_lines).strip()
        if not body:
            return
        found_page = _extract_page_number(body)
        if found_page is not None:
            last_page = found_page
        label = current_clause or current_section or "Frontmatter"
        if current_clause and current_section:
            heading_path = f"{current_section} > {current_clause}"
        else:
            heading_path = label
        edition = source.edition or "unknown"
        idx = len(chunks)
        situated = f"[{source.title} ({edition}) | {label}]\n{body}"
        chunks.append(
            DocumentChunk(
                chunk_id=_make_chunk_id(source.source_id, file_path, idx, situated),
                text=situated,
                metadata=_build_metadata(
                    source,
                    file_path,
                    heading_path=heading_path,
                    clause_id=current_clause,
                    page_number=last_page,
                    updated_at=updated_at,
                    doc_sha256=doc_sha256,
                    chunk_index=idx,
                ),
            )
        )

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            current_lines.append(line)
            continue

        if not in_fence:
            stripped = line.strip()
            clause_match = CLAUSE_RE.match(stripped)
            if clause_match:
                flush()
                current_clause = clause_match.group(1)
                current_lines = [line]
                continue
            head_match = HEADING_RE.match(line)
            if head_match and not CLAUSE_RE.match(head_match.group(2).strip()):
                current_section = head_match.group(2).strip()

        current_lines.append(line)

    flush()
    return chunks


def _node_start_line(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", None) or []
    if decorators:
        return min(getattr(d, "lineno", getattr(node, "lineno", 1)) for d in decorators) - 1
    return getattr(node, "lineno", 1) - 1


def chunk_python_ast(
    text: str,
    source: SourceRecord,
    file_path: str,
    *,
    max_class_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    updated_at: str = "",
    doc_sha256: str = "",
) -> list[DocumentChunk]:
    """Chunk Python code by top-level function/class AST nodes with decorator capture."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return chunk_plain_text(
            text,
            source,
            file_path,
            updated_at=updated_at,
            doc_sha256=doc_sha256,
        )

    lines = text.splitlines()
    chunks: list[DocumentChunk] = []
    covered_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = _node_start_line(node)
            end = getattr(node, "end_lineno", start + 1)
            covered_lines.update(range(start, end))
            snippet = "\n".join(lines[start:end]).strip()
            if not snippet:
                continue

            if isinstance(node, ast.ClassDef) and len(snippet) > max_class_chars:
                methods = [
                    child
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                if methods:
                    parent_cid = _make_chunk_id(source.source_id, file_path, len(chunks), node.name)
                    first_m = _node_start_line(methods[0])
                    header_snippet = "\n".join(lines[start:first_m]).strip()
                    if header_snippet:
                        prefix = f"[{source.source_id} | {file_path} | {node.name}]"
                        situated = f"{prefix}\n{header_snippet}"
                        chunks.append(
                            DocumentChunk(
                                chunk_id=parent_cid,
                                text=situated,
                                metadata=_build_metadata(
                                    source,
                                    file_path,
                                    symbol=node.name,
                                    updated_at=updated_at,
                                    doc_sha256=doc_sha256,
                                    chunk_index=len(chunks),
                                ),
                            )
                        )
                    for method in methods:
                        m_start = _node_start_line(method)
                        m_end = getattr(method, "end_lineno", m_start + 1)
                        m_snip = "\n".join(lines[m_start:m_end]).strip()
                        if not m_snip:
                            continue
                        sym = f"{node.name}.{method.name}"
                        situated = f"[{source.source_id} | {file_path} | {sym}]\n{m_snip}"
                        chunks.append(
                            DocumentChunk(
                                chunk_id=_make_chunk_id(
                                    source.source_id, file_path, len(chunks), situated
                                ),
                                text=situated,
                                metadata=_build_metadata(
                                    source,
                                    file_path,
                                    symbol=sym,
                                    parent_id=parent_cid,
                                    updated_at=updated_at,
                                    doc_sha256=doc_sha256,
                                    chunk_index=len(chunks),
                                ),
                            )
                        )
                    continue

            situated = f"[{source.source_id} | {file_path} | {node.name}]\n{snippet}"
            chunks.append(
                DocumentChunk(
                    chunk_id=_make_chunk_id(source.source_id, file_path, len(chunks), situated),
                    text=situated,
                    metadata=_build_metadata(
                        source,
                        file_path,
                        symbol=node.name,
                        updated_at=updated_at,
                        doc_sha256=doc_sha256,
                        chunk_index=len(chunks),
                    ),
                )
            )

    if not chunks:
        return chunk_plain_text(
            text,
            source,
            file_path,
            updated_at=updated_at,
            doc_sha256=doc_sha256,
        )

    module_lines = [line for i, line in enumerate(lines) if i not in covered_lines]
    module_preamble = "\n".join(module_lines).strip()
    if module_preamble:
        situated = f"[{source.source_id} | {file_path} | <module>]\n{module_preamble}"
        chunks.insert(
            0,
            DocumentChunk(
                chunk_id=_make_chunk_id(source.source_id, file_path, 9999, situated),
                text=situated,
                metadata=_build_metadata(
                    source,
                    file_path,
                    symbol="<module>",
                    updated_at=updated_at,
                    doc_sha256=doc_sha256,
                    chunk_index=0,
                ),
            ),
        )

    return chunks


def chunk_ros2_code(
    text: str,
    source: SourceRecord,
    file_path: str,
    *,
    max_lines: int = 80,
    overlap_lines: int = 10,
    updated_at: str = "",
    doc_sha256: str = "",
) -> list[DocumentChunk]:
    """Structure-aware chunker for C++/HPP ROS 2 nodes, YAML params, XML, and CMake."""
    lines = text.splitlines()
    chunks: list[DocumentChunk] = []
    current_symbol = ""
    buf: list[str] = []

    def flush() -> None:
        block = "\n".join(buf).strip()
        if not block:
            return
        idx = len(chunks)
        sym = current_symbol or file_path.rsplit("/", 1)[-1]
        situated = f"[{source.source_id} | {file_path} | {sym}]\n{block}"
        chunks.append(
            DocumentChunk(
                chunk_id=_make_chunk_id(source.source_id, file_path, idx, situated),
                text=situated,
                metadata=_build_metadata(
                    source,
                    file_path,
                    symbol=sym,
                    heading_path=file_path,
                    updated_at=updated_at,
                    doc_sha256=doc_sha256,
                    chunk_index=idx,
                ),
            )
        )

    for line in lines:
        match = CPP_DECL_RE.match(line.strip())
        if match and len(buf) >= 12:
            flush()
            buf = buf[-overlap_lines:] if overlap_lines > 0 else []
            current_symbol = match.group(1)
        elif match and not current_symbol:
            current_symbol = match.group(1)
        buf.append(line)
        if len(buf) >= max_lines:
            flush()
            buf = buf[-overlap_lines:] if overlap_lines > 0 else []
    flush()
    return chunks


def chunk_plain_text(
    text: str,
    source: SourceRecord,
    file_path: str,
    max_lines: int = 80,
    *,
    overlap_lines: int = 0,
    updated_at: str = "",
    doc_sha256: str = "",
) -> list[DocumentChunk]:
    """Fallback bounded line chunker for non-markdown, non-Python files."""
    lines = text.splitlines()
    chunks: list[DocumentChunk] = []
    step = max(1, max_lines - max(0, overlap_lines))
    for start in range(0, len(lines), step):
        block = "\n".join(lines[start : start + max_lines]).strip()
        if not block:
            continue
        idx = len(chunks)
        page_num = _extract_page_number(block)
        situated = f"[{source.title} | {file_path}]\n{block}"
        chunks.append(
            DocumentChunk(
                chunk_id=_make_chunk_id(source.source_id, file_path, idx, situated),
                text=situated,
                metadata=_build_metadata(
                    source,
                    file_path,
                    page_number=page_num,
                    updated_at=updated_at,
                    doc_sha256=doc_sha256,
                    chunk_index=idx,
                ),
            )
        )
        if start + max_lines >= len(lines):
            break
    return chunks


def chunk_document(
    text: str,
    source: SourceRecord,
    file_path: str,
    *,
    updated_at: str = "",
    doc_sha256: str = "",
    namespace_override: str | None = None,
    title_override: str | None = None,
    extra: dict[str, object] | None = None,
) -> list[DocumentChunk]:
    """Dispatch to the appropriate structure-aware chunker for the file and source type."""
    if source.source_type == "rulebook":
        return chunk_rulebook(text, source, file_path, updated_at=updated_at, doc_sha256=doc_sha256)
    lowered = file_path.lower()
    if lowered.endswith(".py"):
        return chunk_python_ast(
            text,
            source,
            file_path,
            updated_at=updated_at,
            doc_sha256=doc_sha256,
        )
    if lowered.endswith((".md", ".markdown", ".pdf")):
        return chunk_markdown(
            text,
            source,
            file_path,
            updated_at=updated_at,
            doc_sha256=doc_sha256,
            namespace_override=namespace_override,
            title_override=title_override,
            extra=extra,
        )
    if any(lowered.endswith(ext) for ext in _ROS2_CODE_EXTS) or lowered.endswith("cmakelists.txt"):
        return chunk_ros2_code(
            text,
            source,
            file_path,
            updated_at=updated_at,
            doc_sha256=doc_sha256,
        )
    return chunk_plain_text(
        text,
        source,
        file_path,
        updated_at=updated_at,
        doc_sha256=doc_sha256,
    )
