# Orchestrator

Construct `Orchestrator(policies, executors)` with policies keyed by agent and
tool callables keyed by action name. Each call opens a checkpointer, builds the
graph, and uses the run ID as the LangGraph thread ID. The default
`get_checkpointer()` uses local Postgres through `DATABASE_URL`. Tests can pass
a context-manager factory yielding a shared `InMemorySaver`.

| Method | Behavior |
| --- | --- |
| `start(run_id=..., agent=..., task=..., requester=..., action=..., trace_id=...)` | Starts a run and rejects a duplicate ID. |
| `run_workflow(run_id=..., agent=..., task=..., requester=..., prepare=..., trace_id=...)` | Prepares an action and runs it through the same policy graph. Call again with the same ID and preparation callback to resume a redelivered event. |
| `status(run_id)` | Returns the saved status. Raises `KeyError` for an unknown run and tells the caller to use `resume` for unfinished work after an error. |
| `approve(run_id, approver=..., approved=True, comment="")` | Resumes a waiting approval. A rejection or missing name blocks the write. Raises `ValueError` when no approval is pending. |
| `resume(run_id)` | Continues unfinished work from the last saved checkpoint. Returns the saved status for a completed, blocked, or waiting run. |

`RunStatus` contains `run_id`, `state` (`waiting_approval`, `completed`, or
`blocked`), `pending_action` while waiting, `results`, and `audit`.

Keep preparation read-only. Store the bounded action it returns in the checkpoint and
keep raw event data out of the graph state. Deliveries that fail during preparation
need the preparation callback again. Deliveries that reach policy evaluation reuse
the saved action when retried.

Module graphs can import `RunState`, `make_policy_check`, `approval_gate`,
`make_executor`, `route_after_check`, `route_after_gate`, and `blocked` from
`gate`. `build_graph` in `orchestrator` wires these nodes together. The gate
runs without side effects before its interrupt and restarts from the top on
resume. The executor re-evaluates the agent's policy and checks a named approval
under the current action fingerprint even if routing skips the gate. Unknown
agents fail policy lookup. An unregistered action cannot execute.

Level 0 allows reads only. Level 1 also allows drafts and requires approval
for every write. Level 2 can automatically run allowlisted writes outside
protected targets. A comment is a write. The [autonomy policy](../policy/README.md)
defines action kinds and the hard ceiling.

Executors receive `tool(action, idempotency_key=action.fingerprint())` and can
read run, agent, task, requester, and trace identifiers from
`gate.execution_context.get()` during the call. The executor skips saved
fingerprints. Checkpoints are written synchronously, and the default Postgres
path serializes calls per run with a session-scoped advisory lock. If the tool
succeeds and the process dies before LangGraph saves that result, the tool's
own durable idempotency is the only protection against a duplicate write.
The key is stable across runs for the same action, so use parameters that
identify the exact intended effect.

Use JSON data for action parameters and return only safe JSON results, such
as a receipt or artifact reference. Audit records carry identifiers, decision
metadata, and fingerprints. Free-form review comments stay out of the audit.
Keep secrets, credentials, and whole prompts out of checkpoint inputs and
executor results. Supply approval decisions through a trusted caller that
authenticates reviewers and controls checkpoint access. The gate checks the
provided name and decision, and the caller establishes the reviewer's identity.
