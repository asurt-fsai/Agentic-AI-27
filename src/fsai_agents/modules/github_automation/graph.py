"""T099 GitHub swarm graph under the shared Orchestrator and Policy layer.

Coordinates:
- Deterministic repository controller (Level 0: branch & commit lint, report only)
- Git helper (T095, Level 1: conflict explanation & changelog drafts)
- Merge conflict patch agent (T096, Level 1: draft unified diffs, never commits)
- Comment-only PR reviewer (T097-compatible, Level 1: comment-only review draft)
- PR summary agent (T098, Level 2: `github.comment` only)
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from fsai_agents.core.policy.autonomy import (
    Action,
    ActionKind,
    AutonomyLevel,
    Policy,
    Verdict,
)
from fsai_agents.modules.github_automation.conflict_patch_agent import (
    ConflictPatchDraft,
    MergeConflictPatchAgent,
    build_conflict_patch_policy,
)
from fsai_agents.modules.github_automation.git_helper import (
    GIT_HELPER_PROTECTED_TARGETS,
    ConflictExplanation,
    GitHelper,
    ModelClient,
    build_git_helper_policy,
)
from fsai_agents.modules.github_automation.pr_summary_agent import (
    PR_BOT_DENY_PREFIXES,
    CommentOnlyPRReviewer,
    PRCommentTransport,
    PRReviewResult,
    PRSummaryAgent,
    PRSummaryResult,
    PullRequestContext,
    build_pr_reviewer_policy,
    build_pr_summary_policy,
)

BRANCH_TYPES: tuple[str, ...] = (
    "feature",
    "fix",
    "docs",
    "chore",
    "test",
    "refactor",
    "setup",
)
EXEMPT_BRANCHES: tuple[str, ...] = (
    "main",
    "staging",
    "develop",
    "simulation-testing",
    "github-automation",
    "control-tuning",
    "notion-automation",
    "log_monitoring",
    "rag_chatbot",
    "ros2_ci",
)
BRANCH_PATTERN = re.compile(r"(" + "|".join(BRANCH_TYPES) + r")/[a-z0-9]+(-[a-z0-9]+)*")
COMMIT_TYPES: tuple[str, ...] = (
    "feat",
    "fix",
    "docs",
    "style",
    "refactor",
    "test",
    "chore",
    "ci",
    "perf",
    "build",
)
COMMIT_PATTERN = re.compile(r"(" + "|".join(COMMIT_TYPES) + r")(\([a-zA-Z0-9_./-]+\))?!?: \S.*")
MERGE_PREFIXES: tuple[str, ...] = (
    "Merge pull request",
    "Merge branch",
    "Merge remote-tracking branch",
)
COMMIT_SUBJECT_LIMIT = 72


@dataclass(frozen=True)
class ControllerReport:
    """Zero-LLM repository hygiene report (branch name + commit headers)."""

    branch_name: str
    branch_errors: tuple[str, ...]
    commit_errors: tuple[str, ...]
    action: Action
    verdict: Verdict

    @property
    def passed(self) -> bool:
        return not self.branch_errors and not self.commit_errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_name": self.branch_name,
            "passed": self.passed,
            "branch_errors": list(self.branch_errors),
            "commit_errors": list(self.commit_errors),
            "action": self.action.to_dict(),
            "verdict": self.verdict.value,
        }


@dataclass(frozen=True)
class SwarmAuditEntry:
    """Policy audit record emitted for every swarm step."""

    agent: str
    action_name: str
    action_kind: str
    target: str
    verdict: str
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "action_name": self.action_name,
            "action_kind": self.action_kind,
            "target": self.target,
            "verdict": self.verdict,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class GitHubSwarmResult:
    """Aggregated output of one end-to-end GitHub swarm execution."""

    pr_number: int
    controller: ControllerReport
    review: PRReviewResult
    summary: PRSummaryResult
    conflict_explanation: ConflictExplanation | None
    conflict_patches: tuple[ConflictPatchDraft, ...]
    audit_trail: tuple[SwarmAuditEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        if self.conflict_explanation is not None:
            exp_dict: dict[str, Any] | None = self.conflict_explanation.to_dict()
        else:
            exp_dict = None
        return {
            "pr_number": self.pr_number,
            "controller": self.controller.to_dict(),
            "review": self.review.to_dict(),
            "summary": self.summary.to_dict(),
            "conflict_explanation": exp_dict,
            "conflict_patches": [p.to_dict() for p in self.conflict_patches],
            "audit_trail": [a.to_dict() for a in self.audit_trail],
        }


def build_controller_policy() -> Policy:
    """Level-0 READ_ONLY policy for the deterministic repo controller."""
    return Policy(
        level=AutonomyLevel.READ_ONLY,
        deny_prefixes=PR_BOT_DENY_PREFIXES,
        protected_targets=GIT_HELPER_PROTECTED_TARGETS,
    )


def build_github_swarm_policies() -> dict[str, Policy]:
    """Return the complete per-agent policy table for the GitHub swarm."""
    return {
        "controller": build_controller_policy(),
        "git_helper": build_git_helper_policy(),
        "conflict_patch": build_conflict_patch_policy(),
        "pr_reviewer": build_pr_reviewer_policy(),
        "pr_summary": build_pr_summary_policy(),
    }


def check_branch_name(branch_name: str) -> list[str]:
    """Validate branch naming convention without deleting or modifying branches."""
    if branch_name in EXEMPT_BRANCHES:
        return []
    if BRANCH_PATTERN.fullmatch(branch_name):
        return []
    allowed = ", ".join(BRANCH_TYPES)
    return [f"Branch '{branch_name}' does not match type/short-name ({allowed})."]


def check_commit_message(message: str) -> list[str]:
    """Validate Conventional Commit subject line (report only)."""
    lines = message.strip().splitlines()
    first_line = lines[0] if lines else ""
    if first_line.startswith(MERGE_PREFIXES):
        return []
    if not COMMIT_PATTERN.fullmatch(first_line):
        return [f"Commit '{first_line}' does not match type(scope): subject."]
    if len(first_line) > COMMIT_SUBJECT_LIMIT:
        limit = COMMIT_SUBJECT_LIMIT
        return [f"Commit subject length {len(first_line)} exceeds {limit} chars."]
    return []


class GitHubSwarmGraph:
    """Coordinates controller, PR review/summary, Git helper, and conflict patch agents."""

    def __init__(
        self,
        *,
        model: ModelClient | None = None,
        transport: PRCommentTransport | None = None,
        policies: dict[str, Policy] | None = None,
    ) -> None:
        self._policies = policies or build_github_swarm_policies()
        self._git_helper = GitHelper(policy=self._policies["git_helper"], model=model)
        self._conflict_agent = MergeConflictPatchAgent(
            policy=self._policies["conflict_patch"],
            model=model,
        )
        self._reviewer = CommentOnlyPRReviewer(policy=self._policies["pr_reviewer"])
        self._summary_agent = PRSummaryAgent(
            policy=self._policies["pr_summary"],
            model=model,
            transport=transport,
        )

    @property
    def policies(self) -> dict[str, Policy]:
        return dict(self._policies)

    @property
    def git_helper(self) -> GitHelper:
        return self._git_helper

    @property
    def conflict_agent(self) -> MergeConflictPatchAgent:
        return self._conflict_agent

    @property
    def reviewer(self) -> CommentOnlyPRReviewer:
        return self._reviewer

    @property
    def summary_agent(self) -> PRSummaryAgent:
        return self._summary_agent

    def run_controller(
        self,
        branch_name: str,
        commit_messages: Sequence[str] = (),
    ) -> ControllerReport:
        """Run deterministic Level-0 branch and commit lint checks."""
        action = Action(
            name="git.check_repo_rules",
            kind=ActionKind.READ,
            target=branch_name,
            params={"commit_count": len(commit_messages)},
        )
        verdict = self._policies["controller"].evaluate(action)
        if verdict is not Verdict.ALLOW:
            msg = f"Controller denied action {action.name!r} (verdict={verdict.value})."
            raise PermissionError(msg)
        branch_errors = tuple(check_branch_name(branch_name))
        commit_errors: list[str] = []
        for msg in commit_messages:
            commit_errors.extend(check_commit_message(msg))
        return ControllerReport(
            branch_name=branch_name,
            branch_errors=branch_errors,
            commit_errors=tuple(commit_errors),
            action=action,
            verdict=verdict,
        )

    def run_pr_workflow(
        self,
        pr: PullRequestContext,
        *,
        commit_messages: Sequence[str] = (),
        conflicted_files: dict[str, str] | None = None,
        post_summary: bool = True,
    ) -> GitHubSwarmResult:
        """Execute the full policy-checked GitHub swarm workflow for a PR."""
        audit: list[SwarmAuditEntry] = []

        controller_report = self.run_controller(pr.head_branch, commit_messages)
        ctrl_entry = self._audit_entry(
            "controller",
            controller_report.action,
            controller_report.verdict,
        )
        audit.append(ctrl_entry)

        review_result = self._reviewer.review(pr)
        audit.append(self._audit_entry("pr_reviewer", review_result.action, review_result.verdict))

        summary_result = self._summary_agent.summarize_and_comment(pr, post=post_summary)
        audit.append(self._audit_entry("pr_summary", summary_result.action, summary_result.verdict))

        explanation: ConflictExplanation | None = None
        patches: list[ConflictPatchDraft] = []
        if conflicted_files:
            explanation = self._git_helper.explain_merge_conflicts(
                conflicted_files,
                target_branch=pr.head_branch,
            )
            exp_entry = self._audit_entry("git_helper", explanation.action, explanation.verdict)
            audit.append(exp_entry)
            for file_path in sorted(conflicted_files.keys()):
                draft = self._conflict_agent.propose_resolution(
                    file_path,
                    conflicted_files[file_path],
                    target_branch=pr.head_branch,
                )
                patches.append(draft)
                patch_entry = self._audit_entry("conflict_patch", draft.action, draft.verdict)
                audit.append(patch_entry)

        return GitHubSwarmResult(
            pr_number=pr.pr_number,
            controller=controller_report,
            review=review_result,
            summary=summary_result,
            conflict_explanation=explanation,
            conflict_patches=tuple(patches),
            audit_trail=tuple(audit),
        )

    def build_executors(self) -> dict[str, Callable[..., Any]]:
        """Build action executors compatible with `core.orchestrator.Orchestrator`."""

        def _exec_repo_rules(action: Action, *, idempotency_key: str) -> dict[str, Any]:
            branch = action.target
            msgs = action.params.get("commit_messages", ())
            report = self.run_controller(branch, msgs)
            return {"idempotency_key": idempotency_key, **report.to_dict()}

        def _exec_explain_conflicts(action: Action, *, idempotency_key: str) -> dict[str, Any]:
            files = action.params.get("conflicted_files", {})
            exp = self._git_helper.explain_merge_conflicts(files, target_branch=action.target)
            return {"idempotency_key": idempotency_key, **exp.to_dict()}

        def _exec_draft_conflict_patch(action: Action, *, idempotency_key: str) -> dict[str, Any]:
            draft = self._conflict_agent.propose_resolution(
                action.params["file_path"],
                action.params["content"],
                target_branch=action.target,
            )
            return {"idempotency_key": idempotency_key, **draft.to_dict()}

        def _exec_comment(action: Action, *, idempotency_key: str) -> dict[str, Any]:
            pr_data = action.params["pr"]
            pr = PullRequestContext(
                pr_number=int(pr_data["pr_number"]),
                title=str(pr_data["title"]),
                head_branch=str(pr_data["head_branch"]),
                base_branch=str(pr_data["base_branch"]),
                author=str(pr_data.get("author", "")),
                body=str(pr_data.get("body", "")),
            )
            res = self._summary_agent.summarize_and_comment(pr, post=True)
            return {"idempotency_key": idempotency_key, **res.to_dict()}

        return {
            "git.check_repo_rules": _exec_repo_rules,
            "git.explain_conflicts": _exec_explain_conflicts,
            "github.draft_conflict_patch": _exec_draft_conflict_patch,
            "github.comment": _exec_comment,
        }

    def build_orchestrator(self, *, checkpointer_factory: Callable[[], Any] | None = None) -> Any:
        """Instantiate `core.orchestrator.Orchestrator` with swarm policies and executors."""
        from fsai_agents.core.orchestrator.orchestrator import Orchestrator

        if checkpointer_factory is None:
            return Orchestrator(self._policies, self.build_executors())
        return Orchestrator(
            self._policies,
            self.build_executors(),
            checkpointer_factory=checkpointer_factory,
        )

    @staticmethod
    def _audit_entry(agent: str, action: Action, verdict: Verdict) -> SwarmAuditEntry:
        return SwarmAuditEntry(
            agent=agent,
            action_name=action.name,
            action_kind=action.kind.value,
            target=action.target,
            verdict=verdict.value,
            fingerprint=action.fingerprint(),
        )
