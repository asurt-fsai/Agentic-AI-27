# ADR-002: Autonomy Levels and Approval Gate (T012)

- **Status:** Accepted (P1 Foundation)
- **Date:** 2026-12-06
- **Owner:** Orchestration and policy
- **References:** Research report section 6.2 and tool-design guidance, T011, T012

---

## 1. Context

Agents need different write permissions, and a human decision or an interrupted
execution must survive a process restart. T011 supplies the Postgres checkpointer.
T012 defines the policy, approval gate, and execution checks for modules to reuse.

---

## 2. Decisions

1. Use three action kinds. Reads have no side effects. Drafts produce artifacts for
   review. Writes have external effects.
2. Treat comments as writes. Level 0 cannot post. Level 1 requires approval, and
   Level 2 may post automatically through its allowlist.
3. Assign a policy to each agent. Agents at different levels can share a graph.
4. Evaluate the hard deny first. Neither an allowlist nor approval overrides it.
5. Bind each approval to the SHA-256 fingerprint of the action name, kind, target,
   and parameters.
6. Recheck policy and approval inside the executor so incorrect graph routing
   cannot bypass the gate.
7. Fail closed when the action has no registered executor.
8. Use the branch name as the target for Git actions so protected branches always
   require approval where writes are permitted.
9. Use local Postgres for persistent checkpoints. The orchestrator has no outbound
   service calls or tracing configuration.

---

## 3. Consequences

- A saved approval or interrupted run can continue using the same run ID and a
  new checkpointer connection.
- Executors must honor the fingerprint as a durable idempotency key to cover the
  interval between an external effect and its checkpoint.
- The report is inconsistent about Level 0 triage comments. Should a future
  policy allow a narrow exception? Until that decision is made, Level 0 agents
  produce read-only reports.
