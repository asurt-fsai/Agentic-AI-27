# ADR-003: RAG v2 Architecture Refinement, Unified Hybrid Storage, and Web GUI Replacement

- **Status:** Accepted (`feature/rag-v2-architecture-gui`)
- **Date:** 2026-12-10
- **Owner:** Agentic AI Submodule (Amir)
- **References:** `docs/rag_architecture_v2.md`, `ADR-001`, `ADR-002`, `rag_architecture_proposal.pdf`

---

## 1. Context

Following review of `rag_architecture_proposal.pdf` and auditing the v1 implementation on
`feature/rag-complete-pipeline` (`PR #35`), several architectural and correctness gaps were
identified:

1. `HybridRetriever` bypassed Qdrant server-side ACL search by calling `list_chunks()` and
   re-embedding all chunks per query with a 128-d hash stub.
2. Indirect prompt injection in retrieved chunks was detected but never quarantined prior to LLM
   synthesis, and citation verification checked chunk prefixes rather than LLM output `[n]` claims.
3. `build_rag_graph()` wrapped linear execution in a single node with no query planning,
   decomposition, multi-turn coreference, or bounded sufficiency refinement.
4. The Rust Ratatui TUI (`tui/fsai-rag-tui`) blocked on stdio I/O, truncated citations, lacked
   multi-turn UX, and was explicitly superseded by a requirement for a proper graphical UI.
5. Local machine rules prohibit `pip install`, `npm install`, `docker pull`, or downloading heavy
   embedding/reranker weights locally.

---

## 2. Decisions

1. **Unified Dual-Backend Hybrid Storage (ADR-002 Aligned):**
   - Retain **Qdrant `v1.20.2`** for Docker/server vector search (fixed idempotent
     `ensure_collection()`, batched upserts, `delete_by_file()`, server-side ACL pre-filtering).
   - Retain **PostgreSQL `17`** (`app-postgres`) for LangGraph checkpoints, flaky registry, and
     RLS-isolated author contacts + audit logs (`POSTGRES_AUDIT_AND_PRIVACY_RLS_SQL`).
   - Add **`SqliteHybridChunkStore`** (stdlib `sqlite3` + FTS5 BM25 + stored vectors + pre-retrieval
     SQL ACL `WHERE` + SHA-256 manifest) for zero-Docker offline trackside operation.
   - **Drop Redis + Celery** from the initial PDF proposal to avoid unnecessary trackside/offline
     operational complexity.
2. **True Six-Node Agentic RAG Graph:**
   - Implement `validate_and_auth -> plan_and_route -> retrieve_hybrid -> sufficiency_and_security_gate
     (<= 2 refinement loops) -> synthesize_grounded -> verify_claims_and_dlp` with real claim-level
     `[n]` citation checks, chunk-level indirect-injection quarantine, query-side secret checks,
     and output DLP scrubbing.
3. **Replace Ratatui TUI with Dual-Mode Web GUI:**
   - Remove `tui/fsai-rag-tui/`.
   - Ship a zero-build, offline-capable browser SPA (`src/fsai_agents/modules/rag_chatbot/gui/`)
     incorporating `ASURLOGO.png`, served by FastAPI (Docker/CI) or Python stdlib
     `ThreadingHTTPServer` (local zero-install).
4. **Heavy Models via Google Colab + Pluggable Adapters:**
   - Provide `OllamaEmbedder`, `OpenAICompatibleEmbedder`, and `HttpReranker` adapters for
     `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3`, and run heavy GPU embedding/reranking benchmarks
     in `notebooks/rag_v2_colab_bge_m3_benchmark.ipynb` on Google Colab rather than downloading
     multi-GB weights locally.

---

## 3. Consequences

- **Positive:** Closes critical ACL, prompt-injection, and citation-grounding bugs; delivers a
  shared, offline-capable graphical UI (`R23`) with zero local installs; keeps all CI tests fast
  and deterministic.
- **Trade-offs:** Dual-mode HTTP server requires maintaining parity between FastAPI routes and the
  stdlib fallback router (enforced via shared handler service and unit tests).
