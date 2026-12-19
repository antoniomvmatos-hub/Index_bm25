---
name: handoff
description: Update HANDOFF.md with the current session state so the next session (or another person) can resume without losing context.
argument-hint: [optional note about the next step]
disable-model-invocation: true
allowed-tools: Bash(git status *) Bash(git diff *) Bash(git log *) Read Edit Write
---

Update `HANDOFF.md` at the repository root with the state of this session.

## Gather facts first
1. Read the current `HANDOFF.md` if it exists. If it does not, create it.
2. Run `git status`, `git diff --stat` and `git log --oneline -10` to see what actually changed.
3. Review this conversation: decisions, commands run, results (with numbers) and errors.
4. If this session has little or no history (e.g. it was just started), say so and only update what the git evidence supports. Do not invent progress.

## Format (always keep these sections, in this order)

```markdown
# HANDOFF — <project name>
_Last updated: <YYYY-MM-DD HH:MM> · Branch: <branch> · Last commit: <short hash>_

## Goal
What we are building and why, in 2-4 lines. Change only if the goal changes.

## Current state
What works, what is half-done, what is broken. Include the latest metrics with numbers.

## How to resume
The exact commands to get back to a working state (activate env, rebuild indexes, run the main script/tests), plus any prerequisite (services running, models pulled, env vars needed — names only, never values).

## Key files
The files that matter for the current work, one line each on their role. Use real file names from the repo; never invent them.

## Changes this session
What changed in THIS session: code, config, data, and the decisions behind them (the "why").

## Failed attempts
What was tried and did not work, and why. Append this session's entries; never delete earlier ones (condense them if the list gets long).

## Open questions / blockers
Unresolved decisions, known bugs, things to verify. Mark uncertain facts with `(verify)`.

## Next steps
1-3 concrete actions, ordered by priority, specific enough to start immediately. If the user passed a note ($ARGUMENTS), it becomes the first next step.
```

## Rules
- Write in English.
- Keep it short: readable in about 2 minutes (aim for under ~120 lines). Detailed history belongs in `PROJECT_LOG.md` or the commit messages, not here.
- Facts and numbers over vague statements. Mark anything uncertain with `(verify)`.
- Never include secrets (API keys, tokens, passwords, connection strings).
- When done, show a short summary of what changed in `HANDOFF.md` and ASK whether to commit it. Do not commit without approval.
