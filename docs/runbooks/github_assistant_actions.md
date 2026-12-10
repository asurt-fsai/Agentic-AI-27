# Runbook: Repository Assistant as a GitHub Action (`T101`, no server)

This is the alternative to the Docker service in [`github_assistant_v1.md`](github_assistant_v1.md). It gives the same comment (summary, "Review (comment-only)" section, `.env` warning) but nobody has to host anything: GitHub starts a short job for each pull request event and ends it afterwards.

It can only comment. It cannot merge, approve, push, commit or delete.

---

## 1. When to use this version

Use it when no machine can stay on for the whole pilot. Use the Docker version when a machine is available and you want the comment to be posted by the app's own bot, within seconds.

| | Docker service | GitHub Action |
|---|---|---|
| Machine that stays on | Yes | No |
| Fixed https address | Yes | No |
| GitHub App, private key, webhook secret | Yes | No |
| Who posts the comment | the app's bot | `github-actions[bot]` |
| Speed | seconds | 1 to 2 minutes |
| Switch off | `docker compose stop` | disable the workflow |

---

## 2. What is installed

One file: `.github/workflows/repo-assistant.yml`. It runs `python -m fsai_agents.modules.github_automation.action_runner`.

- It starts on `pull_request`: opened, reopened, synchronize (new commits), ready for review.
- `pull_request` runs the workflow file that is in the pull request's own merge commit, so it works for pull requests into any branch that has the file. For pull requests from forks GitHub gives only a read-only token, so the job skips them (`if: head repo == this repo`).
- Why not `pull_request_target`: since November 2025 it always reads the workflow from the default branch, so it does not run for pull requests into other branches, and it would give a write token to fork code.
- Permissions are exactly `contents: read`, `issues: write`, `pull-requests: write`. The only secret is the built-in `GITHUB_TOKEN`, which expires when the job ends.
- One job per pull request at a time (a `concurrency` group), so two quick pushes cannot create two comments.

`tests/test_action_runner.py` fails if any of these safety properties is changed.

---

## 3. Install

There is nothing to deploy. Installing means merging one pull request.

1. Review the pull request that adds `.github/workflows/repo-assistant.yml`, `action_runner.py` and the tests. Check the permissions block.
2. Merge it into the branch that pull requests are opened against.
   **Note:** with `pull_request`, GitHub uses the workflow file from the pull request's merge commit. The assistant comments on pull requests whose base branch contains the file. To cover `staging` and `main` too, the file must be merged into those branches as well.
3. Make sure Actions is allowed to write comments: Settings, Actions, General, Workflow permissions. Normally nothing needs changing, because the workflow declares its own permissions. If the first run fails with a 403 error, a repository admin checks this setting (an organization policy can restrict it).

---

## 4. Verify

1. Open a small test pull request into the branch from step 3.
2. In the Actions tab, the `repo-assistant` run should start and turn green within about two minutes.
3. The pull request gets one comment from `github-actions[bot]` with the summary and the "Review (comment-only)" section.
4. Push another commit. The **same comment** is edited. A second comment means something is wrong; stop and check section 6.
5. A draft pull request, a closed one, or one from another repository gets no comment. The log says `Nothing to do for this event.` That is normal.

---

## 5. Roll back (kill switch)

1. Actions tab, choose `repo-assistant` in the left list, the `...` menu, **Disable workflow**. No new comments are posted from then on.
2. Or revert the pull request that added the workflow file.
3. Comments already posted stay. Delete them by hand if they are noisy. The assistant keeps no other state.

---

## 6. Troubleshooting

| Symptom | Likely cause |
|---|---|
| No run appears | The workflow file is not on the pull request's base branch, the pull request comes from a fork (skipped on purpose), or the workflow is disabled |
| Run is red with `403` in the log | Workflow permissions are restricted by the repository or organization: ask an admin (section 3, step 3) |
| Run is red with `Missing environment variables` | The workflow file was edited and no longer sets `GITHUB_TOKEN` |
| Run is green but no comment | Draft or closed pull request, or the event came from another repository: see the log line |
| Two comments on one pull request | The `concurrency` block was removed; restore it |

---

## 7. Security rules for anyone editing the workflow

- Never add a checkout of the pull request's code (`ref: ${{ github.event.pull_request.head.sha }}` or similar) to this workflow. Never switch the trigger to `pull_request_target`: it would run with a write token and (since November 2025) always from the default branch. Fork pull requests are skipped on purpose.
- Never add more permissions or secrets. The tests enforce the three permissions and the single secret.
- Pin third-party actions to a commit SHA when the team decides on a pinning policy (the same open item as the other workflows).

---

## 8. Status

- Unit tests pass (runner behaviour and workflow safety).
- **Not yet run on real GitHub.** After the first merge, record the result here: the run, the comment, and the in-place update on a second push.
