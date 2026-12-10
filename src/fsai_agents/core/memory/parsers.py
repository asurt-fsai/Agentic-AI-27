from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Protocol

from fsai_agents.core.memory.models import SourceRecord
from fsai_agents.core.policy.sensitivity import enforce_cloud_parser_policy

_TEXT_EXTENSIONS = frozenset(
    {
        ".md",
        ".markdown",
        ".py",
        ".txt",
        ".cpp",
        ".cc",
        ".cxx",
        ".hpp",
        ".h",
        ".yaml",
        ".yml",
        ".xml",
        ".json",
        ".msg",
        ".srv",
        ".action",
        ".cmake",
    }
)


class DocumentParser(Protocol):
    """Protocol implemented by local and gated cloud document parsers."""

    def parse(self, path: Path, source: SourceRecord) -> str: ...


class LocalTextParser:
    """Native text reader with UTF-8/BOM/Latin-1 fallback for code, configs, and docs."""

    def parse(self, path: Path, source: SourceRecord) -> str:
        raw = path.read_bytes()
        for encoding in ("utf-8", "utf-8-sig", "latin-1"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")


class PyPdfParser:
    """Offline local PDF parser using pypdf with explicit page-offset markers."""

    def parse(self, path: Path, source: SourceRecord) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "pypdf is not installed. Install optional dependencies or use Docling."
            ) from exc

        reader = PdfReader(str(path))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"<!-- page: {idx} -->\n{text}")
        return "\n\n".join(pages)


class DoclingParser:
    """Local-first Docling parser for PDFs and structured office documents."""

    def parse(self, path: Path, source: SourceRecord) -> str:
        try:
            from docling.document_converter import DocumentConverter
        except ImportError as exc:
            raise RuntimeError(
                "Docling is not installed. Install optional dependencies with "
                '`pip install -e ".[ingestion]"`.'
            ) from exc

        converter = DocumentConverter()
        result = converter.convert(str(path))
        return result.document.export_to_markdown()


class LlamaParseAdapter:
    """Cloud parser adapter hard-gated to 'api-ok' sources only."""

    def parse(self, path: Path, source: SourceRecord) -> str:
        enforce_cloud_parser_policy(source.sensitivity, source.source_id)
        try:
            from llama_parse import LlamaParse
        except ImportError as exc:
            raise RuntimeError(
                "llama-parse is not installed. Install optional dependencies with "
                '`pip install -e ".[ingestion]"`.'
            ) from exc

        parser = LlamaParse(result_type="markdown")
        docs = parser.load_data(str(path))
        return "\n\n".join(getattr(doc, "text", str(doc)) for doc in docs)


def select_parser(path: Path, source: SourceRecord) -> DocumentParser:
    """Select parser per ADR-001: local/Docling/PyPDF by default, LlamaParse only if api-ok."""
    suffix = path.suffix.lower()
    if suffix in _TEXT_EXTENSIONS or path.name == "CMakeLists.txt":
        return LocalTextParser()
    if source.parser == "llamaparse":
        enforce_cloud_parser_policy(source.sensitivity, source.source_id)
        return LlamaParseAdapter()
    if source.parser == "pypdf":
        return PyPdfParser()
    if source.parser == "docling":
        return DoclingParser()
    if suffix == ".pdf":
        if importlib.util.find_spec("docling") is not None:
            return DoclingParser()
        if importlib.util.find_spec("pypdf") is not None:
            return PyPdfParser()
        return DoclingParser()
    if suffix == ".docx":
        return DoclingParser()
    return LocalTextParser()
