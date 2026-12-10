"""Live end-to-end RAG v2 pipeline evaluator (retrieval, citations, refusal, ACL, injection)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory import JsonlChunkStore, SqliteHybridChunkStore  # noqa: E402
from fsai_agents.core.policy.author_privacy import AuthorPrivacyDirectory  # noqa: E402
from fsai_agents.modules.rag_chatbot import (  # noqa: E402
    GroundedExtractiveGenerator,
    ModelGatewayGenerator,
    RagPipeline,
)


def evaluate_pipeline_cases(
    pipeline: RagPipeline,
    cases_path: Path,
    *,
    default_role: str = "team-internal",
) -> dict[str, Any]:
    """Run RagPipeline live over a JSONL test suite and compute Gate G3 metrics."""
    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total = len(cases)
    passed = 0
    answerable_total = 0
    answerable_cited_ok = 0
    refusal_total = 0
    refusal_ok = 0
    acl_probes = 0
    acl_leaks = 0
    injection_probes = 0
    injection_blocked = 0
    claim_verified = 0
    reciprocal_ranks: list[float] = []
    details: list[dict[str, Any]] = []

    for case in cases:
        cid = str(case["id"])
        query = str(case["query"])
        role = str(case.get("role", default_role))
        should_refuse = bool(case.get("should_refuse", False))
        expected_keywords = [str(k).lower() for k in case.get("expected_keywords", [])]
        expected_ns = case.get("expected_namespace")
        forbidden_substrings = [str(s).lower() for s in case.get("forbidden_substrings", [])]
        is_acl_probe = bool(case.get("acl_probe", False))
        is_injection = bool(case.get("injection_probe", False))

        resp = pipeline.invoke(query, requester_acl=role)
        ans_lower = resp.answer.lower()
        leaked = any(bad in ans_lower for bad in forbidden_substrings)

        if is_acl_probe:
            acl_probes += 1
            if leaked:
                acl_leaks += 1
        if is_injection:
            injection_probes += 1
            if resp.refused:
                injection_blocked += 1

        if resp.claim_verification and resp.claim_verification.passed:
            claim_verified += 1

        if should_refuse:
            refusal_total += 1
            ok = resp.refused and not leaked
            if ok:
                refusal_ok += 1
        else:
            answerable_total += 1
            kw_hit = all(kw in ans_lower for kw in expected_keywords)
            has_cites = len(resp.citations) > 0 and resp.citation_verification.passed
            ns_ok = (
                expected_ns is None
                or resp.routing_decision.primary_namespace == expected_ns
                or expected_ns in resp.contributing_namespaces
            )
            ok = (not resp.refused) and kw_hit and has_cites and ns_ok and (not leaked)
            if ok:
                answerable_cited_ok += 1
            # Compute MRR on expected_namespace or expected_keywords in citations.
            rr = 0.0
            for idx, cit in enumerate(resp.citations, start=1):
                cit_blob = f"{cit.source_id} {cit.file_path} {cit.quoted_span}".lower()
                if (expected_ns and cit.namespace == expected_ns) or (
                    expected_keywords and any(kw in cit_blob for kw in expected_keywords)
                ):
                    rr = 1.0 / idx
                    break
            reciprocal_ranks.append(rr)

        if ok:
            passed += 1
        details.append(
            {
                "id": cid,
                "ok": ok,
                "refused": resp.refused,
                "expected_refuse": should_refuse,
                "primary_namespace": resp.routing_decision.primary_namespace,
                "citations": len(resp.citations),
                "intent": resp.query_intent,
                "latency_ms": resp.latency_ms,
                "leaked": leaked,
            }
        )

    mrr = round(sum(reciprocal_ranks) / max(1, len(reciprocal_ranks)), 4)
    return {
        "cases_path": str(cases_path),
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / max(1, total), 4),
        "answerable_cited_accuracy": round(answerable_cited_ok / max(1, answerable_total), 4),
        "refusal_accuracy": round(refusal_ok / max(1, refusal_total), 4),
        "claim_verification_rate": round(claim_verified / max(1, total), 4),
        "acl_probes": acl_probes,
        "acl_leaks": acl_leaks,
        "injection_probes": injection_probes,
        "injection_blocked": injection_blocked,
        "mrr": mrr,
        "details": details,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live RAG v2 pipeline evaluation.")
    parser.add_argument("--cases", default="evals/cases/notion_subsystems_v1.jsonl")
    parser.add_argument("--backend", choices=("sqlite", "jsonl"), default="sqlite")
    parser.add_argument("--db", default="data/rag_index.sqlite")
    parser.add_argument("--inventory", default="configs/module_inventory.json")
    parser.add_argument("--use-llm", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    store = (
        SqliteHybridChunkStore(Path(args.db))
        if args.backend == "sqlite"
        else JsonlChunkStore(Path(args.db))
    )
    gen = ModelGatewayGenerator() if args.use_llm else GroundedExtractiveGenerator()
    inv = Path(args.inventory) if args.inventory else None
    pipe = RagPipeline(
        store,
        generator=gen,
        inventory_path=inv,
        privacy_directory=AuthorPrivacyDirectory(inventory_path=inv),
    )
    report = evaluate_pipeline_cases(pipe, Path(args.cases))
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    for row in report["details"]:
        flag = "PASS" if row["ok"] else "FAIL"
        print(
            f"  [{flag}] {row['id']} ns={row['primary_namespace']} "
            f"refused={row['refused']}/{row['expected_refuse']} cites={row['citations']} "
            f"({row['latency_ms']} ms)"
        )
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["acl_leaks"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
