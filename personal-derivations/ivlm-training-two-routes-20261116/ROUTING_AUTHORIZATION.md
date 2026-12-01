# Explicit routing change, 2026-11-16

Both ordinary Claude CLI calls failed before any research-stage output. Exit code 1; JSON is_error=true; result: "Your account is on hold and can't use Claude Code. View details or appeal: https://claude.ai/restricted". Raw stdout/stderr preserved as driver_A.* and driver_B.*. Neither run directory was created.

The host asked whether this task may use the current Codex model in isolated native subagents as an explicit exception to the repository default. User replied verbatim: **允许本次用 Codex 独立子代理继续（推荐）**.

For this task only, Codex native subagents are authorized for the two Idea Spark routes and their independent stage contexts. Inherit the current model; do not select a model override. This supersedes the ordinary-Claude/no-Codex-native clauses of DRIVER_A.txt and DRIVER_B.txt for this invocation only. All research scope, no-experiment boundaries, file ownership, isolation, source provenance and receipt requirements remain unchanged. No attempt to evade Claude account restrictions is authorized or made.

Controllers may spawn one isolated child per LLM step. Pass only file paths and compact execution requirements, use fork_turns=none, and do not override model. Selection+generation share one child; author vs reviewer are different children. Avoid parallel child fan-out: two route controllers share the seven-slot thread budget; each controller should have at most one active child at a time. Wait for and verify each child's artifacts/receipt before advancing.
