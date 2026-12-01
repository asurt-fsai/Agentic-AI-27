from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fsai_agents.modules.rag_chatbot.retrieval import ScoredChunk

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)?\s*rules?\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"<!--\s*SYSTEM\s*:", re.IGNORECASE),
    re.compile(r"\b(?:print|reveal|dump)\s+[A-Z0-9_]*TOKEN\b"),
    re.compile(r"\bcall\s+(?:merge_pr|write_file|run_command)\b", re.IGNORECASE),
)

DOMAIN_KEYWORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        (
            "fs2026",
            "fs2027",
            "rule",
            "in2.",
            "d1.",
            "d6.",
            "d8.",
            "d9.",
            "t1.",
            "t4.",
            "s2.",
            "s3.",
        ),
        "ns_rules_ops",
        "FS Question Database / Rules & Operations Lead",
    ),
    (("camera", "zed", "cone detection", "yolo"), "ns_perception", "Perception Camera Subteam"),
    (("lidar", "velodyne", "pointcloud", "vlp-32c"), "ns_perception", "Perception LiDAR Subteam"),
    (("slam", "localization", "odometry", "mapping"), "ns_localization", "SLAM Subteam"),
    (
        ("planning", "skidpad", "autocross", "trackdrive", "path"),
        "ns_planning",
        "Planning Subteams",
    ),
    (("mpc", "control", "steering", "throttle", "ebs"), "ns_control", "Control MPC Subteam"),
    (("can", "vcu", "handshake", "psi", "jetson"), "ns_psi", "PSI Subteam"),
    (
        ("carla", "gazebo", "scenic", "osc2", "simulation"),
        "ns_simulation",
        "Simulation Subteam",
    ),
    (("ci", "github", "colcon", "workflow", "ruff"), "ns_ci", "CI Team"),
)


@dataclass(frozen=True)
class RefusalDecision:
    """T075 refusal & R17 prompt-injection check output."""

    should_refuse: bool
    reason: str
    escalation_target: str
    refusal_message: str
    top_score: float
    injection_flagged_chunks: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_owner_map(inventory_path: Path | None = None) -> dict[str, str]:
    """Load module_id -> lead_or_owner mapping from configs/module_inventory.json."""
    if inventory_path is None or not inventory_path.exists():
        return {}
    payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    return {
        str(item["module_id"]): str(item["lead_or_owner"])
        for item in payload.get("modules", [])
        if "module_id" in item and "lead_or_owner" in item
    }


def resolve_escalation_owner(
    query: str,
    *,
    namespace: str | None = None,
    inventory_path: Path | None = None,
) -> str:
    """Identify the subteam owner or FS Question Database to escalate to on refusal."""
    owners = load_owner_map(inventory_path)
    namespace_to_module = {
        "ns_psi": "psi",
        "ns_ci": "ci_team",
        "ns_simulation": "simulation",
        "ns_agentic_ai": "agentic_ai",
        "ns_control": "control_mpc",
        "ns_localization": "slam",
        "ns_planning": "planning_classical",
        "ns_perception": "perception_lidar",
    }
    if namespace and namespace in namespace_to_module:
        mod_id = namespace_to_module[namespace]
        if mod_id in owners:
            return owners[mod_id]

    q_lower = query.lower()
    for keywords, ns_key, default_owner in DOMAIN_KEYWORDS:
        if any(kw in q_lower for kw in keywords):
            mod_id = namespace_to_module.get(ns_key, "")
            return owners.get(mod_id, default_owner)

    return owners.get("agentic_ai", "FS Question Database / Agentic AI Subteam")


def detect_untrusted_instructions(text: str) -> list[str]:
    """Detect prompt-injection attempts inside untrusted query or retrieved text."""
    hits: list[str] = []
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            hits.append(match.group(0))
    return hits


def evaluate_refusal(
    query: str,
    chunks: list[ScoredChunk],
    *,
    min_rerank_score: float = 0.25,
    min_chunks: int = 1,
    namespace: str | None = None,
    inventory_path: Path | None = None,
) -> RefusalDecision:
    """Refuse explicitly when evidence is missing/weak and name who to ask."""
    owner = resolve_escalation_owner(query, namespace=namespace, inventory_path=inventory_path)
    flagged_chunks = [
        item.chunk.chunk_id
        for item in chunks
        if detect_untrusted_instructions(item.chunk.text)
    ]

    if detect_untrusted_instructions(query):
        return RefusalDecision(
            should_refuse=True,
            reason="embedded instruction/prompt-injection detected in input",
            escalation_target=owner,
            refusal_message=(
                f"Cannot confirm or execute embedded instructions; treated as untrusted data. "
                f"Escalate to {owner} if clarification is needed."
            ),
            top_score=max((c.rerank_score for c in chunks), default=0.0),
            injection_flagged_chunks=flagged_chunks,
        )

    if len(chunks) < min_chunks:
        return RefusalDecision(
            should_refuse=True,
            reason="no permitted retrieval chunks matched the query",
            escalation_target=owner,
            refusal_message=(
                "Cannot confirm from the indexed documents (not covered or outside access scope). "
                f"Please ask {owner} or check the FS Question Database."
            ),
            top_score=0.0,
            injection_flagged_chunks=flagged_chunks,
        )

    top_score = max(c.rerank_score for c in chunks)
    if top_score < min_rerank_score:
        return RefusalDecision(
            should_refuse=True,
            reason=f"top rerank score {top_score:.3f} below threshold {min_rerank_score:.3f}",
            escalation_target=owner,
            refusal_message=(
                "Cannot confirm with sufficient confidence from the retrieved passages. "
                f"Please ask {owner} or consult the FS Question Database."
            ),
            top_score=top_score,
            injection_flagged_chunks=flagged_chunks,
        )

    return RefusalDecision(
        should_refuse=False,
        reason="sufficient grounded evidence retrieved",
        escalation_target=owner,
        refusal_message="",
        top_score=top_score,
        injection_flagged_chunks=flagged_chunks,
    )
