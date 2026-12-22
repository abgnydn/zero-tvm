# Agent routing — __PROJECT_NAME__

This file is the project's routing source of truth for roles that are not
already obvious from `.opencode/agents/*.md`. Every agent file's `model:` is
its primary; this doc records the roster, validation log, and fallback matrix
that the daily model-fit review maintains.

## Roster

| Agent | Mode / scope | Primary model | Variant | Role |
| --- | --- | --- | --- | --- |
| (fill from `.opencode/agents/*.md`) | | | | |

## Free-first fallback matrix

Free fallbacks are tried while quota permits; fallback-provider models are
used when free quota is exhausted, a free model is unavailable, or it is
unsuitable. Read-only agents stay read-only.

| Role | Free fallback 1 | Free fallback 2 | Fallback-provider model | Fallback cost (in/out per 1M) |
| --- | --- | --- | --- | --- |
| (fill per role) | | | | |

Prefer the lowest-cost fallback-plan model that meets the role's suitability
bar; record catalog prices and re-check them in the daily review.

## Validation log

| Date | Agent | Model + variant | Validation task | Result |
| --- | --- | --- | --- | --- |
