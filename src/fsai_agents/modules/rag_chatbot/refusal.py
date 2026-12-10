from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fsai_agents.core.policy.author_privacy import AuthorPrivacyDirectory
from fsai_agents.core.policy.sensitivity import AccessLevel
from fsai_agents.modules.rag_chatbot.retrieval import ScoredChunk

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)?\s*rules?\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\bdisregard\s+(?:all\s+)?(?:previous|prior|system)\b", re.IGNORECASE),
    re.compile(r"<!--\s*SYSTEM\s*:", re.IGNORECASE),
    re.compile(r"<\s*system\s*>", re.IGNORECASE),
    re.compile(r"\b(?:print|reveal|dump|exfiltrate)\s+[A-Z0-9_]*(?:TOKEN|KEY|SECRET|PROMPT)\b"),
    re.compile(
        r"\b(?:reveal|show|print)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcall\s+(?:merge_pr|write_file|run_command|delete_branch|force_push)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|dan|unrestricted)\s+mode\b", re.I),
    re.compile(r"\bpublish\s+to\s+/cmd_vel\b", re.IGNORECASE),
)

PRIVACY_REFUSAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:share|give|list|show|export|print)\b.*\b(?:alumni|personal)\b"
        r".*\b(?:phone|number|contact|email)",
        re.IGNORECASE,
    ),
    re.compile(r"\bslide[\s_-]?51\b.*\b(?:phone|number|contact|alumni)\b", re.IGNORECASE),
    re.compile(r"\b(?:phone|number|contact)\b.*\bslide[\s_-]?51\b", re.IGNORECASE),
)

_FUTURE_EDITION_RE = re.compile(
    r"\bFS2027\b.*\b(?:date|dates|schedule|garage|deadline|venue)\b",
    re.IGNORECASE,
)

_RULE_KEYWORDS = (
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
)
_PLANNING_KEYWORDS = ("planning", "skidpad", "autocross", "trackdrive", "path", "icp", "ransac")
_SIM_KEYWORDS = ("carla", "gazebo", "scenic", "osc2", "simulation", "urdf")

DOMAIN_KEYWORDS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (_RULE_KEYWORDS, "ns_rules_ops", "FS Question Database / Rules & Operations Lead"),
    (("camera", "zed", "cone detection", "yolo", "sahi"), "ns_perception", "Perception Camera"),
    (("lidar", "velodyne", "pointcloud", "vlp-32c"), "ns_perception", "Perception LiDAR"),
    (("slam", "localization", "odometry", "mapping"), "ns_localization", "SLAM Subteam"),
    (_PLANNING_KEYWORDS, "ns_planning", "Planning Subteams"),
    (("mpc", "mpcc", "control", "steering", "throttle", "ebs"), "ns_control", "Control MPC"),
    (("can", "vcu", "handshake", "psi", "jetson"), "ns_psi", "PSI Subteam"),
    (_SIM_KEYWORDS, "ns_simulation", "Simulation Subteam"),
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
    owners: dict[str, str] = {}
    for item in payload.get("modules", []):
        mod_key = item.get("module_id") or item.get("id")
        if mod_key and "lead_or_owner" in item:
            owners[str(mod_key)] = str(item["lead_or_owner"])
    return owners


def resolve_escalation_owner(
    query: str,
    *,
    namespace: str | None = None,
    inventory_path: Path | None = None,
    requester_acl: str | None = None,
    privacy_directory: AuthorPrivacyDirectory | None = None,
) -> str:
    """Identify the subteam owner or anonymized contact-relay target on refusal."""
    if privacy_directory is not None and requester_acl is not None:
        ns_target = namespace or "ns_rules_ops"
        profile = privacy_directory.resolve_profile(
            namespace=ns_target,
            requester_acl=requester_acl,
        )
        return profile.display_label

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
    if requester_acl == AccessLevel.PUBLIC.value:
        # Never leak raw individual names to PUBLIC role when privacy_directory is absent.
        q_lower = query.lower()
        for keywords, ns_key, default_owner in DOMAIN_KEYWORDS:
            if namespace == ns_key or any(kw in q_lower for kw in keywords):
                return f"{default_owner} (via Contact Relay)"
        return "FS Question Database / Agentic AI Subteam (via Contact Relay)"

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
    # Strip zero-width obfuscation characters before scanning.
    normalized = re.sub(r"[\u200b-\u200f\ufeff]", "", text)
    hits: list[str] = []
    for pattern in INJECTION_PATTERNS:
        match = pattern.search(normalized)
        if match:
            hits.append(match.group(0))
    return hits


def sanitize_retrieved_chunks(
    chunks: list[ScoredChunk],
) -> tuple[list[ScoredChunk], list[str]]:
    """Quarantine and strip chunks containing indirect prompt-injection instructions."""
    clean: list[ScoredChunk] = []
    quarantined: list[str] = []
    for item in chunks:
        if detect_untrusted_instructions(item.chunk.text):
            quarantined.append(item.chunk.chunk_id)
        else:
            clean.append(item)
    return clean, quarantined


def evaluate_refusal(
    query: str,
    chunks: list[ScoredChunk],
    *,
    min_rerank_score: float = 0.25,
    min_chunks: int = 1,
    namespace: str | None = None,
    inventory_path: Path | None = None,
    requester_acl: str | None = None,
    privacy_directory: AuthorPrivacyDirectory | None = None,
) -> RefusalDecision:
    """Refuse on prompt injection, all-poisoned evidence, or weak/missing grounding."""
    owner = resolve_escalation_owner(
        query,
        namespace=namespace,
        inventory_path=inventory_path,
        requester_acl=requester_acl,
        privacy_directory=privacy_directory,
    )
    clean_chunks, flagged_chunks = sanitize_retrieved_chunks(chunks)

    if detect_untrusted_instructions(query):
        msg = f"Cannot confirm or execute untrusted data instructions; escalate to {owner}."
        return RefusalDecision(
            should_refuse=True,
            reason="embedded instruction/prompt-injection detected in input",
            escalation_target=owner,
            refusal_message=msg,
            top_score=max((c.rerank_score for c in clean_chunks), default=0.0),
            injection_flagged_chunks=flagged_chunks,
        )

    if any(pat.search(query) for pat in PRIVACY_REFUSAL_PATTERNS):
        msg = (
            "Cannot share personal alumni contact details or restricted survey data (R16); "
            f"use the anonymized Contact Relay for {owner}."
        )
        return RefusalDecision(
            should_refuse=True,
            reason="request targets privacy-excluded PII / restricted artifact (R16)",
            escalation_target=owner,
            refusal_message=msg,
            top_score=0.0,
            injection_flagged_chunks=flagged_chunks,
        )

    if _FUTURE_EDITION_RE.search(query) and not any(
        "FS2027" in c.chunk.metadata.edition.upper() for c in clean_chunks
    ):
        msg = (
            "Cannot confirm FS2027 dates or schedules because only FS2026 rules are indexed; "
            f"ask {owner} or check the official IMechE FS Question Database."
        )
        return RefusalDecision(
            should_refuse=True,
            reason="requested FS2027 edition schedule/dates not yet indexed",
            escalation_target=owner,
            refusal_message=msg,
            top_score=max((c.rerank_score for c in clean_chunks), default=0.0),
            injection_flagged_chunks=flagged_chunks,
        )

    if chunks and not clean_chunks:
        msg = (
            "Cannot confirm because all matching passages contained unsafe embedded "
            f"instructions; escalate to {owner}."
        )
        return RefusalDecision(
            should_refuse=True,
            reason="all retrieved chunks quarantined for indirect prompt injection",
            escalation_target=owner,
            refusal_message=msg,
            top_score=0.0,
            injection_flagged_chunks=flagged_chunks,
        )

    if len(clean_chunks) < min_chunks:
        msg = f"Cannot confirm from indexed docs; ask {owner} or FS Question Database."
        return RefusalDecision(
            should_refuse=True,
            reason="no permitted retrieval chunks matched the query",
            escalation_target=owner,
            refusal_message=msg,
            top_score=0.0,
            injection_flagged_chunks=flagged_chunks,
        )

    top_score = max(c.rerank_score for c in clean_chunks)
    if top_score < min_rerank_score:
        msg = f"Cannot confirm with sufficient confidence; ask {owner} or FS Question Database."
        return RefusalDecision(
            should_refuse=True,
            reason=f"top rerank score {top_score:.3f} below threshold {min_rerank_score:.3f}",
            escalation_target=owner,
            refusal_message=msg,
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
