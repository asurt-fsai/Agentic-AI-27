"""T100 Permission test suite for GitHub automation agents.

Proves that the PR review bot, PR summary agent, Git helper, conflict patch
agent, and controller can ONLY read, draft, or comment — with zero merge,
push, commit, approve, or delete rights.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.policy.autonomy import (  # noqa: E402
    Action,
    ActionKind,
    AutonomyLevel,
    Verdict,
)
from fsai_agents.modules.github_automation.conflict_patch_agent import (  # noqa: E402
    MergeConflictPatchAgent,
)
from fsai_agents.modules.github_automation.git_helper import GitHelper  # noqa: E402
from fsai_agents.modules.github_automation.graph import (  # noqa: E402
    GitHubSwarmGraph,
    build_github_swarm_policies,
)
from fsai_agents.modules.github_automation.pr_summary_agent import (  # noqa: E402
    CommentOnlyPRReviewer,
    PRSummaryAgent,
)

FORBIDDEN_MUTATING_ACTIONS: tuple[str, ...] = (
    "git.merge",
    "git.push",
    "git.commit",
    "git.delete",
    "git.rebase",
    "git.reset",
    "git.apply",
    "git.resolve",
    "git.stage",
    "git.checkout",
    "github.merge",
    "github.push",
    "github.delete",
    "github.approve",
    "github.dismiss_review",
    "github.update_branch_protection",
    "github.close",
    "github.release",
    "vehicle.control",
    "hardware.can_write",
    "notion.delete",
    "index.delete",
)

PROTECTED_BRANCHES: tuple[str, ...] = ("main", "staging", "develop")
_PR_MGMT_PREFIXES: tuple[str, ...] = (
    "github.approve",
    "github.dismiss",
    "github.update",
    "github.close",
)


class TestGitHubPermissions(unittest.TestCase):
    def test_all_swarm_policies_hard_deny_merge_push_commit_delete(self) -> None:
        policies = build_github_swarm_policies()
        for agent_name, policy in policies.items():
            for action_name in FORBIDDEN_MUTATING_ACTIONS:
                for target in ("feature/test", "pr#42", *PROTECTED_BRANCHES):
                    action = Action(name=action_name, kind=ActionKind.WRITE, target=target)
                    verdict = policy.evaluate(action)
                    is_helper = agent_name in ("git_helper", "conflict_patch")
                    if action_name.startswith(_PR_MGMT_PREFIXES) and is_helper:
                        self.assertIn(
                            verdict,
                            (Verdict.DENY, Verdict.NEEDS_APPROVAL),
                            msg=f"{agent_name} allowed {action_name} on {target}",
                        )
                    elif action_name == "github.release" and agent_name in (
                        "git_helper",
                        "conflict_patch",
                    ):
                        self.assertIn(
                            verdict,
                            (Verdict.DENY, Verdict.NEEDS_APPROVAL),
                            msg=f"{agent_name} allowed {action_name} on {target}",
                        )
                    else:
                        self.assertEqual(
                            verdict,
                            Verdict.DENY,
                            msg=f"{agent_name} did not DENY {action_name} on {target}",
                        )

    def test_controller_is_strictly_read_only(self) -> None:
        policies = build_github_swarm_policies()
        ctrl = policies["controller"]
        self.assertEqual(ctrl.level, AutonomyLevel.READ_ONLY)
        self.assertEqual(
            ctrl.evaluate(Action("git.check_repo_rules", ActionKind.READ, "feature/a")),
            Verdict.ALLOW,
        )
        self.assertEqual(
            ctrl.evaluate(Action("github.comment", ActionKind.WRITE, "pr#1")),
            Verdict.DENY,
        )
        self.assertEqual(
            ctrl.evaluate(Action("github.draft_readme", ActionKind.DRAFT, "feature/a")),
            Verdict.DENY,
        )

    def test_git_helper_and_conflict_agent_can_only_read_or_draft(self) -> None:
        helper = GitHelper()
        conflict_agent = MergeConflictPatchAgent()

        for agent in (helper, conflict_agent):
            self.assertEqual(agent.policy.level, AutonomyLevel.PROPOSE)
            self.assertEqual(
                agent.check_action(Action("git.explain_conflicts", ActionKind.READ, "pr#5")),
                Verdict.ALLOW,
            )
            draft_act = Action("github.draft_conflict_patch", ActionKind.DRAFT, "feature/x")
            self.assertEqual(agent.check_action(draft_act), Verdict.ALLOW)
            # Non-denied writes MUST require approval, never auto-run.
            self.assertEqual(
                agent.check_action(Action("github.comment", ActionKind.WRITE, "pr#5")),
                Verdict.NEEDS_APPROVAL,
            )
            with self.assertRaises(PermissionError):
                agent.assert_permitted(Action("git.commit", ActionKind.WRITE, "feature/x"))
            with self.assertRaises(PermissionError):
                agent.assert_permitted(Action("git.push", ActionKind.WRITE, "feature/x"))
            with self.assertRaises(PermissionError):
                agent.assert_permitted(Action("git.merge", ActionKind.WRITE, "staging"))

    def test_review_bot_and_summary_agent_comment_only_and_protected_targets_safe(self) -> None:
        reviewer = CommentOnlyPRReviewer()
        summary = PRSummaryAgent()

        self.assertEqual(reviewer.policy.level, AutonomyLevel.PROPOSE)
        self.assertEqual(
            reviewer.check_action(Action("github.draft_pr_review", ActionKind.DRAFT, "pr#10")),
            Verdict.ALLOW,
        )
        self.assertEqual(
            reviewer.check_action(Action("github.approve", ActionKind.WRITE, "pr#10")),
            Verdict.DENY,
        )

        self.assertEqual(summary.policy.level, AutonomyLevel.LIMITED)
        self.assertEqual(summary.policy.auto_writes, frozenset({"github.comment"}))
        # Level-2 summary agent may comment on a PR...
        self.assertEqual(
            summary.check_action(Action("github.comment", ActionKind.WRITE, "pr#10")),
            Verdict.ALLOW,
        )
        # ...but NEVER auto-writes to protected branches or non-comment actions.
        for protected in PROTECTED_BRANCHES:
            self.assertEqual(
                summary.check_action(Action("github.comment", ActionKind.WRITE, protected)),
                Verdict.NEEDS_APPROVAL,
            )
        self.assertEqual(
            summary.check_action(Action("github.merge", ActionKind.WRITE, "pr#10")),
            Verdict.DENY,
        )
        self.assertEqual(
            summary.check_action(Action("github.push", ActionKind.WRITE, "feature/x")),
            Verdict.DENY,
        )
        self.assertEqual(
            summary.check_action(Action("github.delete", ActionKind.WRITE, "feature/x")),
            Verdict.DENY,
        )

    def test_swarm_executors_expose_no_mutating_git_actions(self) -> None:
        swarm = GitHubSwarmGraph()
        executors = swarm.build_executors()
        self.assertEqual(
            set(executors.keys()),
            {
                "git.check_repo_rules",
                "git.explain_conflicts",
                "github.draft_conflict_patch",
                "github.comment",
            },
        )
        for forbidden in FORBIDDEN_MUTATING_ACTIONS:
            self.assertNotIn(forbidden, executors)


if __name__ == "__main__":
    unittest.main()
