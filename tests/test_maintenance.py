import json

from fsai_agents.core.memory.models import ChunkMetadata, DocumentChunk
from fsai_agents.core.memory.store import JsonlChunkStore
from fsai_agents.maintenance import main


def test_simulation_report_routes_completed_artifacts(tmp_path, capsys):
    (tmp_path / "report.json").write_text('{"run_id": "local-1", "state": "complete"}')
    (tmp_path / "job.json").write_text('{"driver": "reference"}')

    assert main(["simulation-report", str(tmp_path)]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["run_id"] == "local-1"
    assert output["outcome"] == "clean_pass"


def test_knowledge_search_returns_verified_public_spans_only(tmp_path, capsys):
    index = tmp_path / "index.jsonl"
    store = JsonlChunkStore(index)
    for acl, text in (
        ("public", "Use the build matrix to select the Ubuntu runner."),
        ("team-internal", "The internal build matrix override is confidential."),
    ):
        store.upsert([
            DocumentChunk(
                chunk_id=acl,
                text=text,
                metadata=ChunkMetadata(
                    source_id=acl,
                    source_type="github_repo_docs",
                    sensitivity="api-ok",
                    acl=acl,
                    namespace="ns_ci",
                    file_path=f"docs/{acl}.md",
                    title="Build matrix",
                    edition="v1",
                    extra={"updated_at": "2026-12-01"},
                ),
            )
        ])

    assert main(["knowledge-search", str(index), "build matrix", "--namespace", "ns_ci"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "grounded"
    assert [citation["source_id"] for citation in output["citations"]] == ["public"]
