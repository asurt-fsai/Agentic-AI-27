"""Strictly read-only Notion exporter for ASURT multi-subsystem RAG testing corpus."""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_MCP_CONFIG = Path.home() / ".gemini" / "config" / "mcp_config.json"
SEASON_DOCS_COLLECTION = "collection://3d419682-1742-807d-97b5-000b2f1c3062"
EXTRA_TEAM_PAGES: tuple[tuple[str, str, str], ...] = (
    ("38619682-1742-834c-9e7a-012976cc130c", "ASURT-CARLA-ROS2-Module-Topics", "ns_simulation"),
    ("3c519682-1742-80af-9459-c22b61603f08", "Guides - Tips & Tricks", "ns_ci"),
    ("3c519682-1742-805a-9f59-c713d53757b5", "System Architecture", "ns_psi"),
)

SUBSYSTEM_TO_NAMESPACE: dict[str, str] = {
    "Perception Camera": "ns_perception",
    "Perception LiDAR": "ns_perception",
    "SLAM": "ns_localization",
    "Path Planning - Classical": "ns_planning",
    "Path Planning - Deep Learning": "ns_planning",
    "Planning - Skidpad": "ns_planning",
    "Control": "ns_control",
    "Simulation": "ns_simulation",
    "PSI": "ns_psi",
    "CI Team": "ns_ci",
    "Agentic AI": "ns_agentic_ai",
}

_CONTENT_RE = re.compile(r"<content>(.*?)</content>", re.DOTALL)
_SLUG_RE = re.compile(r"[^a-z0-9]+")


def slugify(text: str, fallback: str) -> str:
    slug = _SLUG_RE.sub("_", text.lower()).strip("_")[:64]
    return slug or fallback


def extract_markdown_body(raw_fetch_text: str) -> str:
    try:
        parsed = json.loads(raw_fetch_text)
        inner = str(parsed.get("text", raw_fetch_text))
    except json.JSONDecodeError:
        inner = raw_fetch_text
    if "<blank-page>" in inner:
        return ""
    match = _CONTENT_RE.search(inner)
    if not match:
        return ""
    body = match.group(1).strip()
    if "<blank-page>" in body:
        return ""
    return body


class ReadOnlyNotionMcpClient:
    """Minimal read-only stdio JSON-RPC client restricted strictly to query/fetch tools."""

    ALLOWED_TOOLS = frozenset({"notion-fetch", "notion-query-data-sources"})

    def __init__(self, config_path: Path = DEFAULT_MCP_CONFIG, timeout: int = 60) -> None:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))["mcpServers"]["notion"]
        cmd = [cfg["command"], *cfg.get("args", [])]
        env = os.environ.copy()
        env.update(cfg.get("env", {}))
        self.timeout = timeout
        self._next_id = 1
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        threading.Thread(target=self._reader, daemon=True).start()
        self._initialize()

    def _reader(self) -> None:
        assert self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                self._q.put(None)
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                self._q.put(json.loads(stripped))
            except json.JSONDecodeError:
                continue

    def _send(self, msg: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def _wait(self, req_id: int) -> dict[str, Any]:
        end = time.time() + self.timeout
        while time.time() < end:
            try:
                obj = self._q.get(timeout=0.5)
            except queue.Empty:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"Notion MCP exited with {self._proc.returncode}") from None
                continue
            if obj is None:
                raise RuntimeError("EOF from Notion MCP")
            if obj.get("id") == req_id:
                return obj
        raise TimeoutError(f"Timed out waiting for Notion MCP response id={req_id}")

    def _initialize(self) -> None:
        rid = self._next_id
        self._next_id += 1
        self._send(
            {
                "jsonrpc": "2.0",
                "id": rid,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "asurt-rag-readonly-exporter", "version": "2.0"},
                },
            }
        )
        self._wait(rid)
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call_readonly(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name not in self.ALLOWED_TOOLS:
            raise PermissionError(f"Tool {tool_name!r} is forbidden in read-only exporter.")
        rid = self._next_id
        self._next_id += 1
        self._send(
            {
                "jsonrpc": "2.0",
                "id": rid,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            }
        )
        resp = self._wait(rid)
        content = resp.get("result", {}).get("content", [])
        return str(content[0].get("text", "")) if content else ""

    def close(self) -> None:
        try:
            self._proc.terminate()
            self._proc.wait(timeout=3)
        except Exception:
            self._proc.kill()


def export_notion_corpus(
    out_dir: Path,
    *,
    max_docs: int = 35,
    config_path: Path = DEFAULT_MCP_CONFIG,
) -> dict[str, Any]:
    """Export read-only Notion documents across subsystems into data/notion_export/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    client = ReadOnlyNotionMcpClient(config_path=config_path)
    exported: list[dict[str, str]] = []
    skipped_empty = 0

    try:
        sql = f'SELECT * FROM "{SEASON_DOCS_COLLECTION}" LIMIT 100'
        rows_raw = client.call_readonly(
            "notion-query-data-sources",
            {
                "data": {
                    "mode": "sql",
                    "data_source_urls": [SEASON_DOCS_COLLECTION],
                    "query": sql,
                }
            },
        )
        rows = json.loads(rows_raw).get("results", [])

        # Export key team-wide technical pages first.
        for pid, title, ns in EXTRA_TEAM_PAGES:
            raw = client.call_readonly("notion-fetch", {"id": pid})
            body = extract_markdown_body(raw)
            if len(body) < 40:
                skipped_empty += 1
                continue
            target = out_dir / ns / f"{slugify(title, pid[:8])}.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            fm = (
                f"---\n"
                f"title: {title}\n"
                f"namespace: {ns}\n"
                f"subsystem: Team Space\n"
                f"notion_url: https://app.notion.com/p/{pid.replace('-', '')}\n"
                f"updated_at: 2026-12-10\n"
                f"---\n\n"
            )
            target.write_text(fm + body + "\n", encoding="utf-8")
            exported.append({"title": title, "namespace": ns, "path": str(target)})

        # Prioritize Final / In Review / on going rows across subsystems for broad coverage.
        priority = {"Final": 0, "In Review": 1, "on going": 2, "Draft": 3}
        rows_sorted = sorted(
            rows,
            key=lambda r: (
                priority.get(str(r.get("Status") or "Draft"), 4),
                str(r.get("Subsystem") or "zzz"),
            ),
        )

        fetched_count = 0
        for row in rows_sorted:
            if fetched_count >= max_docs:
                break
            pid = str(row.get("id") or "")
            title = str(row.get("Document Name ") or "").strip()
            subsystem = str(row.get("Subsystem") or "General").strip()
            if not pid or not title:
                continue
            ns = SUBSYSTEM_TO_NAMESPACE.get(subsystem, "ns_rules_ops")
            try:
                raw = client.call_readonly("notion-fetch", {"id": pid})
            except (TimeoutError, RuntimeError):
                skipped_empty += 1
                continue
            body = extract_markdown_body(raw)
            if len(body) < 40:
                skipped_empty += 1
                continue
            safe_title = title.splitlines()[0][:120].replace(":", " -")
            target = out_dir / ns / f"{slugify(safe_title, pid[:8])}.md"
            target.parent.mkdir(parents=True, exist_ok=True)
            updated = str(row.get("createdTime") or "2026-12-10")[:10]
            fm = (
                f"---\n"
                f"title: {safe_title}\n"
                f"namespace: {ns}\n"
                f"subsystem: {subsystem}\n"
                f"notion_url: https://app.notion.com/p/{pid.replace('-', '')}\n"
                f"updated_at: {updated}\n"
                f"---\n\n"
            )
            target.write_text(fm + body + "\n", encoding="utf-8")
            exported.append({"title": safe_title, "namespace": ns, "path": str(target)})
            fetched_count += 1
    finally:
        client.close()

    return {
        "exported_count": len(exported),
        "skipped_empty": skipped_empty,
        "files": exported,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only Notion corpus exporter for RAG v2.")
    parser.add_argument("--out-dir", default="data/notion_export", help="Output export directory.")
    parser.add_argument("--max-docs", type=int, default=35, help="Max Season Documents to fetch.")
    args = parser.parse_args()
    summary = export_notion_corpus(Path(args.out_dir), max_docs=args.max_docs)
    exported_n = summary["exported_count"]
    skipped_n = summary["skipped_empty"]
    print(f"Exported {exported_n} Notion docs (skipped empty: {skipped_n})")
    ns_counts: dict[str, int] = {}
    for item in summary["files"]:
        ns = item["namespace"]
        ns_counts[ns] = ns_counts.get(ns, 0) + 1
    print(f"Namespace distribution: {json.dumps(ns_counts, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
