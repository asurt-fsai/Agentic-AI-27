# ASURT FS-AI Agentic AI — Refined RAG System Architecture (v2)

> **Status:** Active Implementation Reference (`feature/rag-v2-architecture-gui`)
> **Supersedes:** Initial draft proposal (`rag_architecture_proposal.pdf`) and v1 linear pipeline + Ratatui TUI (`PR #35`)
> **Related Decisions:** [ADR-001](./decisions/001-ingestion-architecture.md), [ADR-002](./decisions/002-architecture-drift-reconciliation.md), [ADR-003](./decisions/003-rag-v2-architecture-and-gui.md)

---

## 1. Architecture Review Summary

A full engineering audit of the initial `rag_architecture_proposal.pdf` against the project invariants (`R1`–`R24`), hardware separation constraints (off-vehicle RTX 5050 8 GB VRAM trackside laptop), and live `staging` repository identified seven core weaknesses addressed by **RAG v2**:

1. **Storage & Queue Drift:** The initial PDF proposed PostgreSQL 16+ `pgvector` + Redis + Celery + LlamaParse primary. Live infrastructure (`ADR-002`, `deploy/docker-compose.yml`) already runs `postgres:17` and `qdrant:v1.20.2`, while ADR-001 mandates local-first parsing (`Docling`/`PyPDF`) with `LlamaParse` strictly restricted to `api-ok`. Redis + Celery add unnecessary operational complexity that fails in air-gapped trackside mode.
2. **Pre-Retrieval ACL Bypass & O(N) Re-Embedding:** The v1 `HybridRetriever` called `store.list_chunks()` (scrolling all Qdrant chunks as `MAINTAINER_ONLY`) and re-embedded every chunk in Python per query using a 128-d hash stub. `QdrantChunkStore.ensure_collection()` also failed with HTTP `409 Conflict` on re-runs.
3. **Unblocked Indirect Prompt Injection:** The v1 `evaluate_refusal()` flagged poisoned chunks (`injection_flagged_chunks`) but did not exclude or quarantine them before LLM synthesis, lacked system/untrusted-data XML boundaries, and lacked query-side secret checks and output DLP scrubbing.
4. **Tautological Citation Verification:** The v1 pipeline verified chunk prefixes built from retrieved chunks rather than verifying the LLM's actual generated answer claims and inline `[n]` citation indices.
5. **Non-Agentic Single-Node Graph:** `build_rag_graph()` wrapped linear execution inside one node with no query classification, sub-query decomposition, multi-turn coreference resolution, or bounded iterative sufficiency refinement (`<= 2` passes).
6. **Ingestion & Privacy Gaps:** Missing SHA-256 incremental deduplication and stale-chunk purging, missing offline PDF page-number extraction, missing C++/ROS 2 chunking, dropped Python AST decorators, unregistered `ns_ros2_stack` in `configs/sources.json`, and real team member names exposed in `PUBLIC` escalations without a contact-relay privacy boundary.
7. **Terminal-Only TUI:** The Rust Ratatui TUI (`tui/fsai-rag-tui`) blocked on synchronous stdio calls, swallowed stderr, truncated citations, lacked multi-turn UX, and could not satisfy `R23` (shared chat UI with clickable citations and feedback).

---

## 2. Refined End-to-End Architecture

### 2.1 Stage 1 — Policy-Gated Ingestion & Structure-Aware Chunking (`core/memory/`)

- **Sensitivity & Exclusion Gate (`core/policy/sensitivity.py`):**
  - Enforces `SensitivityTag` (`api-ok`, `local-only`, `excluded`) and `AccessLevel` (`public`, `team-internal`, `maintainer-only`).
  - Blocks `.env*`, `*secret*`, `*credential*`, `*api_key*`, `*token*`, `*survey*`, `*alumni*contact*`, `slide_51`, and binary/bag/sqlite extensions.
  - Scans content for Anthropic/OpenRouter/OpenAI/GitHub/Langfuse/AWS keys, PEM private keys, JWTs, webhooks, and PII patterns, recording skipped files explicitly in `IngestionSummary.skipped_sensitive_content`.
- **Incremental SHA-256 Tracking & Stale-Chunk Purge:**
  - Computes per-file SHA-256 (`doc_sha256`), skips unchanged files on re-ingestion, and deletes stale/orphan chunks (`delete_by_file`) when files change.
  - Populates `updated_at` from file mtime (or Notion frontmatter) and `page_number` from PDF page markers.
- **Local-First Parser Router (`core/memory/parsers.py`):**
  - `.md`, `.py`, `.cpp`, `.hpp`, `.yaml`, `.xml`, `.txt` -> `LocalTextParser` (UTF-8 with safe fallback).
  - `.pdf` -> `DoclingParser` if installed, else local offline `PyPdfParser` (`pypdf`, emitting `<!-- page: N -->` markers).
  - `LlamaParseAdapter` -> hard-gated by `enforce_cloud_parser_policy()` (`api-ok` sources only).
- **Structure-Aware Chunkers (`core/memory/chunkers.py`):**
  - **Rulebook (`chunk_rulebook`):** Clause-ID boundaries (`IN2.2.2`, `D1.3.1`, etc.) with hierarchical section breadcrumbs and edition metadata.
  - **Markdown & Notion (`chunk_markdown`):** Heading-stack breadcrumbs, intact fenced code blocks, header-repeating table splitting, bounded chunk size with overlap, and `<!-- page: N -->` page extraction.
  - **Python AST (`chunk_python_ast`):** Captures decorators via `decorator_list`, emits `<module>` + top-level symbols, and splits oversized classes into `Class.method` sub-chunks.
  - **C++ & ROS 2 (`chunk_ros2_code`):** Structure-aware splitting for `.cpp/.hpp/.h`, `.yaml/.yml`, `.xml`, `CMakeLists.txt`, and `.msg/.srv/.action`.
  - **Notion Frontmatter Routing:** Read-only Notion exports under `data/notion_export/` carry frontmatter (`namespace`, `title`, `updated_at`, `notion_url`), automatically routing each subsystem document into its canonical `FSAI_NAMESPACES` bucket.

### 2.2 Stage 2 — Unified Hybrid Storage, Embeddings & Author Privacy

- **Primary Production Vector Store (`QdrantChunkStore`):**
  - Idempotent `ensure_collection()` (checks `GET` before `PUT`), batched upserts (64/batch), stale-file deletion (`delete_by_file`), keyword payload indexes (`acl`, `sensitivity`, `namespace`, `edition`, `source_id`), and true server-side pre-retrieval ACL filtering (`build_qdrant_acl_filter`).
- **Offline Trackside Hybrid Store (`SqliteHybridChunkStore`):**
  - Zero-Docker persistent SQLite database combining **FTS5 BM25** lexical search, stored float32 vectors for cosine search, **pre-retrieval SQL `WHERE acl IN (...) AND sensitivity != 'excluded'`**, and a `file_manifest` SHA-256 table.
- **Relational Privacy & Audit Store (`core/policy/author_privacy.py`):**
  - Separates public subteam attribution (`AuthorPublicProfile` with anonymized `PUBLIC` handles and `relay_id`) from RLS-isolated private contacts (`POSTGRES_AUDIT_AND_PRIVACY_RLS_SQL`).
  - Provides consent-gated `ContactRelayRequest` workflow and immutable `AuditLogStore` (`SqliteAuditLogStore` locally, Postgres in Docker).
- **Pluggable Embeddings & Reranking (`core/memory/embeddings.py`):**
  - Unified `VectorEmbedder` & `CrossEncoderReranker` protocols with `OllamaEmbedder`, `OpenAICompatibleEmbedder`, and `HttpReranker` (supporting `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` hosted on Colab GPU / Ollama / inference servers) with sigmoid score calibration into `[0.0, 1.0]`, plus deterministic offline fallbacks for CI and air-gapped laptops.

### 2.3 Stage 3 — Six-Node Agentic Query Graph (`modules/rag_chatbot/`)

1. **`validate_and_auth`:** Resolves fail-closed `AccessLevel`, screens query for prompt injection (`LLM01`) and pasted secrets (`is_query_sensitive`), and resolves multi-turn coreferences from recent conversation history.
2. **`plan_and_route`:** Classifies query intent (`parameter_lookup`, `design_comparison`, `log_debugging`, `multi_hop`, `general`), decomposes comparative/multi-hop questions into targeted sub-queries, routes across the 9 canonical `FSAI_NAMESPACES`, and plans allowlisted read-only live tool calls.
3. **`retrieve_hybrid`:** Executes pre-retrieval ACL-filtered hybrid search (SQLite FTS5+dense, Qdrant server-side dense+ACL-scoped lexical, or JSONL fallback) across sub-queries and namespaces, fuses via Reciprocal Rank Fusion (`k=60`), reranks with calibrated scores, and applies U-shape context ordering.
4. **`sufficiency_and_security_gate`:** Strips and quarantines any retrieved chunk matching expanded indirect prompt-injection patterns (`sanitize_retrieved_chunks`), checks evidence sufficiency (coverage & calibrated threshold), and triggers up to **2 bounded refinement iterations** (query broadening / cross-namespace expansion) before structured abstention with anonymized contact-relay escalation.
5. **`synthesize_grounded`:** Enforces hard `local-only` egress routing (for both chunk sensitivity AND sensitive queries), resolves `OLLAMA_URL` / `OLLAMA_BASE_URL` consistently, separates `system` instructions from `<untrusted_context>` XML data, and records explicit `generation_mode` (`llm_api`, `llm_local`, `extractive_fallback`).
6. **`verify_claims_and_dlp`:** Parses inline `[1]..[k]` citations from the generated answer, rejects fabricated citation indices, extracts best-matching supporting sentences (`quoted_span`), scopes the FS2026 edition warning to `rulebook` chunks, runs output DLP scrubbing (`scrub_sensitive_text`), and records an immutable audit event + Langfuse span metadata.

### 2.4 Stage 4 — Functional Web GUI Replacing Ratatui TUI (`modules/rag_chatbot/gui/`)

- **Retired:** `tui/fsai-rag-tui/` is completely removed from the branch.
- **Dual-Mode Server (`gui/server.py` + `scripts/gui_rag.py`):**
  - Exposes identical REST endpoints via **FastAPI** (when installed in Docker/CI) or Python stdlib **`ThreadingHTTPServer`** (zero local installs).
  - Enforces fail-closed role auth (`public` default; elevated roles require `FSAI_ROLE_TOKENS` bearer token or explicit `--dev-role-switcher` flag).
- **Zero-Build Offline SPA (`gui/static/`):**
  - Features the official **ASU Racing Team logo (`asurlogo.png`)**, dark motorsport Pit-Wall engineering aesthetic, multi-turn chat with Markdown + fenced code blocks, clickable `[n]` citation pills opening the Citation Inspector drawer, live Agentic Pipeline Trace panel, Corpus & 9-Namespace Explorer, Author Contact Relay drawer, structured Feedback modal, Edition Warning banner, and Offline Trackside mode toggle.

---

## 3. Compliance & Safety Matrix

| Invariant | Enforcement Mechanism in RAG v2 |
| :--- | :--- |
| **`R1` / `R2` Zero Vehicle Write Path** | CI regex guard `tests/test_no_vehicle_write_path.py` scans all `src/**/*.py`; zero ROS publish paths. |
| **`R4` / `R14` Offline Trackside Mode** | `SqliteHybridChunkStore` + `PyPdfParser` + zero-CDN Web GUI + local Ollama / extractive fallback work with network disabled. |
| **`R5` Read-and-Draft-Only / Notion Boundary** | Read-only Notion exporter; zero writes outside Agentic AI's own tracker; zero delete/merge rights. |
| **`R10` / `R11` / `R13` Citations & Refusal** | Claim-level `[n]` verification, rulebook-scoped FS2026 edition banner, bounded sufficiency gate -> explicit refusal + anonymized owner relay. |
| **`R15` / `R16` / `R17` Privacy, ACL & Injection** | Pre-retrieval ACL SQL/Qdrant filters, fail-closed `public` default, expanded secret/PII ingestion & output DLP, chunk-level indirect-injection quarantine, `system` vs `<untrusted_context>` separation, hard `local-only` egress guard. |
| **`R23` Shared UI & Feedback** | Browser Web GUI with clickable citations, session history, structured feedback categories, and audit trail. |
