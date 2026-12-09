# ASURT FS-AI RAG Terminal UI (`fsai-rag-tui`)

Motorsport pit-wall inspired terminal interface built with [`ratatui`](https://github.com/ratatui/ratatui) (`0.29`) and `crossterm` (`0.28`). It communicates with `scripts/chat_rag.py --json-stdio` over a zero-port NDJSON stdin/stdout bridge for 100% offline trackside readiness.

## Running
From the repository root (`Agentic-AI-27`):
```powershell
cargo run --manifest-path tui/fsai-rag-tui/Cargo.toml -- --index data/index.jsonl --role public --offline
```

For Qdrant backend:
```powershell
cargo run --manifest-path tui/fsai-rag-tui/Cargo.toml -- --backend qdrant --qdrant-url http://127.0.0.1:6333 --role team-internal
```

## Keybinds
- `Enter`: Submit question
- `F2`: Cycle ACL role (`PUBLIC` -> `TEAM-INTERNAL` -> `MAINTAINER-ONLY`)
- `F3`: Toggle offline trackside mode (`OFFLINE` / `ONLINE`)
- `Ctrl+U` / `Ctrl+D`: Log helpful (`+1`) / unhelpful (`-1`) R23 feedback
- `Up` / `Down`: Scroll conversation history
- `Esc` / `Ctrl+C`: Quit
