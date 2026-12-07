# Autonomy policy

The policy evaluates actions against the assigned agent's autonomy level.

| Level | Reads | Drafts | Writes |
| --- | --- | --- | --- |
| 0 `READ_ONLY` | Allowed | Denied | Denied |
| 1 `PROPOSE` | Allowed | Allowed | Named human approval required |
| 2 `LIMITED` | Allowed | Allowed | Exact-name allowlist for automatic writes. Other writes need approval. |

`read` has no side effects. `draft` prepares an artifact for review without an
external effect. `write` includes any external effect, such as posting a comment,
opening a draft pull request, updating Notion, pushing a commit, or starting a sweep.

The hard-deny prefixes apply first at every level and for every kind. They cover
vehicle and hardware actions, Git merges and deletions, and Notion and index
deletions. Writes to `main` and `develop` always require approval where writes
are permitted. For Git, supply the branch name as `Action.target`. Custom deny
prefixes and protected targets extend the defaults.

Call `Policy.evaluate(action)` to obtain `ALLOW`, `NEEDS_APPROVAL`, or `DENY`.
`Action.to_dict()` and `Action.from_dict()` convert checkpoint data. The SHA-256
fingerprint includes name, kind, target, and parameters. Include the repository
and patch identity in the parameters for a Git write. Trusted tool adapters
must use the canonical action name and kind, and execute exactly the supplied
target and parameters. See the [orchestrator API](../orchestrator/README.MD).
