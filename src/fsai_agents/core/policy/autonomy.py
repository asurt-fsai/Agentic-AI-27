from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum, IntEnum


class AutonomyLevel(IntEnum):
    READ_ONLY = 0  # Level 0: reads only
    PROPOSE = 1  # Level 1: drafts for a person; every write needs approval
    LIMITED = 2  # Level 2: a short allowlist of writes may run without approval


class ActionKind(str, Enum):
    READ = "read"  # no side effects
    DRAFT = "draft"  # produces an artifact for a person; no external effect
    WRITE = "write"  # any external effect: comment, pull request, page update, sweep start


class Verdict(str, Enum):
    ALLOW = "allow"
    NEEDS_APPROVAL = "needs_approval"
    DENY = "deny"


# Never allowed at any level (report section 6.2, plus no merges or deletions).
# Re-check against rules R1 and R2 when T016 defines them.
DEFAULT_DENY_PREFIXES: tuple[str, ...] = (
    "vehicle.",
    "hardware.",
    "git.merge",
    "git.delete",
    "notion.delete",
    "index.delete",
)

# Level 2 writes to these targets always need approval.
DEFAULT_PROTECTED_TARGETS: tuple[str, ...] = ("main", "develop")


@dataclass(frozen=True)
class Action:
    name: str  # e.g. "github.comment"
    kind: ActionKind
    target: str = ""  # e.g. the branch name or a pull request URL
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "target": self.target,
            "params": self.params,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Action:
        return cls(
            data["name"], ActionKind(data["kind"]), data.get("target", ""), data.get("params", {})
        )

    def fingerprint(self) -> str:
        """Stable hash of exactly what will run. Approvals are bound to it."""
        blob = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()


@dataclass(frozen=True)
class Policy:
    level: AutonomyLevel
    auto_writes: frozenset[str] = frozenset()  # Level 2 only
    deny_prefixes: tuple[str, ...] = DEFAULT_DENY_PREFIXES
    protected_targets: tuple[str, ...] = DEFAULT_PROTECTED_TARGETS

    def __post_init__(self) -> None:
        if not isinstance(self.level, AutonomyLevel):
            raise ValueError("level must be an AutonomyLevel")
        object.__setattr__(self, "auto_writes", frozenset(self.auto_writes))
        object.__setattr__(
            self,
            "deny_prefixes",
            tuple(dict.fromkeys((*DEFAULT_DENY_PREFIXES, *self.deny_prefixes))),
        )
        object.__setattr__(
            self,
            "protected_targets",
            tuple(dict.fromkeys((*DEFAULT_PROTECTED_TARGETS, *self.protected_targets))),
        )
        if self.auto_writes and self.level is not AutonomyLevel.LIMITED:
            raise ValueError("auto_writes is only allowed at Level 2")
        for name in self.auto_writes:
            if name.startswith(self.deny_prefixes):
                raise ValueError(f"{name} is on the hard-deny list")

    def evaluate(self, action: Action) -> Verdict:
        if action.name.startswith(self.deny_prefixes):
            return Verdict.DENY
        if action.kind is ActionKind.READ:
            return Verdict.ALLOW
        if self.level is AutonomyLevel.READ_ONLY:
            return Verdict.DENY
        if action.kind is ActionKind.DRAFT:
            return Verdict.ALLOW
        if action.kind is not ActionKind.WRITE:
            return Verdict.DENY
        if (
            self.level is AutonomyLevel.LIMITED
            and action.name in self.auto_writes
            and action.target not in self.protected_targets
        ):
            return Verdict.ALLOW
        return Verdict.NEEDS_APPROVAL
