# ADR-002: Implemented `staging` Stack & Architecture Drift Reconciliation

- **Status:** Accepted (P1/P2 Implementation Alignment)
- **Date:** 2026-12-02
- **Owner:** Agentic AI Submodule

---

## 1. Context

During early Phase 1 implementation on `staging`, several pragmatic infrastructure and SDK choices
diverged from the initial research/context architecture specification (`RESEARCH DOC.md` /
implementation context markdown). Per team alignment, new modules follow the implemented
`staging` abstractions and record any divergences explicitly here rather than rewriting working P1
foundations mid-sprint.

## 2. Implemented `staging` Backbone

| Component | Implemented on `staging` | File(s) |
| :--- | :--- | :--- |
| LLM Gateway | `get_model(route)` with `ChatOpenRouter` + `ChatOllama` | `src/fsai_agents/core/llm/models.py` |
| Observability | `NullTracer` / `LangfuseTracer` (`langfuse` SDK) | `src/fsai_agents/core/observability/tracing.py` |
| Checkpointing | `PostgresSaver` (`langgraph-checkpoint-postgres`) on `app-postgres` | `src/fsai_agents/core/orchestrator/checkpoint.py` |
| Tool Sandboxing | Allowlist-enforced `ToolRegistry` + `run_agent()` step/time bounds | `src/fsai_agents/core/tools/` |
| Policy & Ingestion | `SensitivityTag` / `AccessLevel`, `Docling` / gated `LlamaParse`, `JsonlChunkStore` | `src/fsai_agents/core/policy/`, `src/fsai_agents/core/memory/` |
| Flaky Registry (`T015`) | `PostgresFlakyRegistry` (`psycopg`) + `LocalFlakyRegistry` (`sqlite3`) | `src/fsai_agents/core/memory/flaky_registry.py` |
| Deployment Base | `postgres:17` (`app-postgres`), `qdrant:v1.20.2`, `langfuse` stack | `deploy/docker-compose.yml` |

## 3. Documented Doc-vs-Code Divergences

| Area | Context Spec | Active `staging` / Notion Reality | Resolution |
| :--- | :--- | :--- | :--- |
| **Phase Order** | P2 = Knowledge Assistant, P3 = Run/Bag/Sim | P2 = Simulation Testing, P3 = Log Monitoring, P4 = Chatbot/RAG | Follow Notion phase trackers (`P1`–`P9`). |
| **LLM Gateway** | `LiteLLM` + `ANTHROPIC_API_KEY` | `ChatOpenRouter` (`OPENROUTER_API_KEY`) + `ChatOllama` | Route all new LLM calls via `core.llm.models.get_model()`. |
| **Vector Store** | PostgreSQL + `pgvector` 0.8 (`Qdrant` fallback) | `deploy/` runs `postgres:17` + `qdrant:v1.20.2`; `store.py` has `JsonlChunkStore` + `PGVECTOR_SCHEMA_SQL` | Keep SQL state (checkpoints, flaky registry) in `app-postgres`; align vector store in P4 (`T077`). |
| **Python Target** | Python `3.13` target | `pyproject.toml` `>=3.10`, CI runs `3.11`, local dev `3.12+` | Write Python `3.10+` & `3.13`-compatible code (`from __future__ import annotations`). |
| **Docs Stub** | `docs/architecture.md` | Kept as `stub_only` until P1 `T012`/`T013` closes | `tests/test_module_inventory.py` tracks `docs/architecture.md` gap until architecture doc is finalized. |
