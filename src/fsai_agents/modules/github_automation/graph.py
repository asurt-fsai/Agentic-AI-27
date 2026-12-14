"""T099 GitHub swarm graph under the shared Orchestrator and Policy layer.

Coordinates:
- Deterministic repository controller (Level 0: branch & commit lint, report only)
- Git helper (T095, Level 1: conflict explanation & changelog drafts)
- Merge conflict patch agent (T096, Level 1: draft unified diffs, never commits)
- Comment-only PR reviewer (T097-compatible, Level 1: comment-only review draft)
- PR summary agent (T098, Level 2: `github.comment` only)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from fsai_agents.core.orchestrator import Orchestrator, PolicyViolation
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
    ChangelogDraft,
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
from fsai_agents.modules.github_automation.repo_rules import (
    check_branch_name,
    check_commit_message,
)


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
    changelog: ChangelogDraft | None = None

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
            "changelog": self.changelog.to_dict() if self.changelog is not None else None,
        }


class PullRequestState(TypedDict, total=False):
    pr: PullRequestContext
    commit_messages: tuple[str, ...]
    conflicted_files: dict[str, str]
    post_summary: bool
    controller: ControllerReport
    review: PRReviewResult
    summary: PRSummaryResult
    changelog: ChangelogDraft
    conflict_explanation: ConflictExplanation
    conflict_patches: tuple[ConflictPatchDraft, ...]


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


class GitHubSwarmGraph:
    """Coordinates controller, PR review/summary, Git helper, and conflict patch agents."""

    def __init__(
        self,
        *,
        model: ModelClient | None = None,
        summary_model: ModelClient | None = None,
        transport: PRCommentTransport | None = None,
        policies: dict[str, Policy] | None = None,
    ) -> None:
        self._policies = policies or build_github_swarm_policies()
        self._comment_transport = transport
        self._git_helper = GitHelper(policy=self._policies["git_helper"], model=model)
        self._conflict_agent = MergeConflictPatchAgent(
            policy=self._policies["conflict_patch"],
            model=model,
        )
        self._reviewer = CommentOnlyPRReviewer(policy=self._policies["pr_reviewer"])
        self._summary_agent = PRSummaryAgent(
            policy=self._policies["pr_summary"],
            model=summary_model if summary_model is not None else model,
            transport=transport,
        )
        workflow = StateGraph(PullRequestState)
        workflow.add_node("check_repository", self._check_repository)
        workflow.add_node("analyze_diff", self._analyze_diff)
        workflow.add_node("draft_conflicts", self._draft_conflicts)
        workflow.add_edge(START, "check_repository")
        workflow.add_edge("check_repository", "analyze_diff")
        workflow.add_conditional_edges(
            "analyze_diff", self._after_analysis, ["draft_conflicts", END]
        )
        workflow.add_edge("draft_conflicts", END)
        self._workflow = workflow.compile()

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
        post_summary: bool = False,
    ) -> GitHubSwarmResult:
        """Execute the full policy-checked GitHub swarm workflow for a PR."""
        state = self._workflow.invoke(
            PullRequestState(
                pr=pr,
                commit_messages=tuple(commit_messages),
                conflicted_files=conflicted_files or {},
                post_summary=post_summary,
            )
        )
        controller, review, summary = state["controller"], state["review"], state["summary"]
        changelog = state.get("changelog")
        explanation = state.get("conflict_explanation")
        patches = state.get("conflict_patches", ())
        audit = [
            self._audit_entry("controller", controller.action, controller.verdict),
            self._audit_entry("pr_reviewer", review.action, review.verdict),
            self._audit_entry("pr_summary", summary.action, summary.verdict),
        ]
        if changelog is not None:
            audit.append(self._audit_entry("git_helper", changelog.action, changelog.verdict))
        if explanation is not None:
            audit.append(self._audit_entry("git_helper", explanation.action, explanation.verdict))
        audit.extend(
            self._audit_entry("conflict_patch", patch.action, patch.verdict) for patch in patches
        )
        return GitHubSwarmResult(
            pr_number=pr.pr_number,
            controller=controller,
            review=review,
            summary=summary,
            conflict_explanation=explanation,
            conflict_patches=patches,
            audit_trail=tuple(audit),
            changelog=changelog,
        )

    def _check_repository(self, state: PullRequestState) -> dict[str, ControllerReport]:
        report = self.run_controller(state["pr"].head_branch, state["commit_messages"])
        return {"controller": report}

    def _analyze_diff(self, state: PullRequestState) -> PullRequestState:
        pr = state["pr"]
        review = self._reviewer.review(pr)
        summary = self._summary_agent.summarize_and_comment(
            pr, post=state["post_summary"], review=review
        )
        result = PullRequestState(review=review, summary=summary)
        if state["commit_messages"]:
            commits = []
            for message in state["commit_messages"]:
                subject, _, body = message.partition("\n")
                commits.append({"subject": subject, "body": body})
            result["changelog"] = self._git_helper.draft_changelog(
                commits, title=f"PR #{pr.pr_number}", target_branch=pr.head_branch
            )
        return result

    @staticmethod
    def _after_analysis(state: PullRequestState) -> str:
        return "draft_conflicts" if state["conflicted_files"] else END

    def _draft_conflicts(self, state: PullRequestState) -> PullRequestState:
        files = state["conflicted_files"]
        branch = state["pr"].head_branch
        return {
            "conflict_explanation": self._git_helper.explain_merge_conflicts(
                files, target_branch=branch
            ),
            "conflict_patches": tuple(
                self._conflict_agent.propose_resolution(name, content, target_branch=branch)
                for name, content in sorted(files.items())
            ),
        }

    def build_executors(
        self, *, current_pr: Callable[[int, str], bool] | None = None
    ) -> dict[str, Callable[..., Any]]:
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
            if "markdown" in action.params:
                number = action.params["pr_number"]
                if action.kind is not ActionKind.WRITE or action.target != f"pr#{number}":
                    raise PolicyViolation("The rendered comment must be a write to its own PR")
                if self._comment_transport is None:
                    raise RuntimeError("PR comment transport is not configured")
                if current_pr is not None and not current_pr(number, action.params["head_sha"]):
                    return {"idempotency_key": idempotency_key, "skipped": "stale_pull_request"}
                response = self._comment_transport.post_pr_comment(
                    number, action.params["markdown"]
                )
                return {"idempotency_key": idempotency_key, "comment_id": response.get("id")}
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

    def build_orchestrator(
        self,
        *,
        checkpointer_factory: Callable[[], Any] | None = None,
        current_pr: Callable[[int, str], bool] | None = None,
    ) -> Orchestrator:
        """Instantiate `core.orchestrator.Orchestrator` with swarm policies and executors."""
        executors = self.build_executors(current_pr=current_pr)
        if checkpointer_factory is None:
            return Orchestrator(self._policies, executors)
        return Orchestrator(
            self._policies,
            executors,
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
