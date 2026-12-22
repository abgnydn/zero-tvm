# Daily model-routing review (playbook)

This is ZeroTVM's project-specific instance. A portable copy-in kit for other
projects lives at `tools/model-routing-optimizer/` (`README.md`, `PLAYBOOK.md`,
`scaffold.mjs`); OpenCode automations are project-scoped, so each project gets
its own copy and automation (ADR-0014).

Run once per day by the project automation **"ZeroTVM daily model-fit review"**
(see `SESSION_LOG.md` / `DECISIONS.md` ADR-0013). Its job is to keep the agent
roster and fallback matrix in `AGENT_ROUTING.md` / `.opencode/agents/*.md`
correct and, only when evidence supports it, better suited to each role using:

1. the authoritative OpenCode model catalog for this repo,
2. external public sources (catalog/docs/leaderboards), and
3. our own recorded validation / fallback / experiment evidence.

It is a **proposal-and-apply-when-clear** loop, not a leaderboard chaser.

## Hard guardrails (never violate)

- Zero additional spend: never enter payment details, never start or upgrade a
  subscription, never enable paid balance/usage. Use existing
  `opencode/*-free` models first, then existing `opencode-go/*` plan models.
  Never pin an agent primary to a paid per-token `opencode` provider model.
- Free-first: keep every specialist agent primary pinned to `opencode/*-free`
  while a suitable free model exists. Free fallbacks are tried while quota
  permits; `opencode-go/*` is the fallback, not the default. (The main
  orchestrator is the owner-selected Go pin in ADR-0016/ADR-0017/ADR-0018.)
- Price-aware: read `cost.input`, `cost.output`, and cache prices from the
  catalog for every roster/fallback model and candidate. Among Go models prefer
  the lowest-cost option that meets the role's suitability bar; do not move a
  role to a costlier model without role-relevant evidence, and record price
  changes even when no pin changes.
- Project isolation: edit only this repository and approved temp workspace.
  Never edit `~/.config/opencode`, global environment variables, OS settings,
  other repos, or system tools. Push/PR/deploy/publish are owner-authorized
  (2026-12-22) only under personal account `abgnydn` after verifying gh auth
  and remote; this daily review commits locally and pushes only when safe
  (never force-push).
- Honesty: never fabricate measurements, catalog facts, or source results.
  Record actual model + variant, date, command/URL, and what was UNRUN or
  unreachable. A green task that did not check behavior is not evidence.
- Read-only roles (`architect`, `reviewer`, `researcher`) stay read-only;
  `qa-engineer` stays tests/scripts-only. Do not loosen permissions.
- No unattended GPU-heavy runs, weight downloads, or large subagent fan-out.
  This daily job is a light scan: at most a couple of tiny read-only probes
  when free quota permits, none if quota is exhausted.

## Procedure

1. **Catalog snapshot (authoritative)**
   - Use the project OpenCode CLI from `ENVIRONMENT.md`:
     `GET /api/provider?location[directory]=<repo>` and
     `GET /api/model?location[directory]=<repo>`.
   - Verify every model in the roster table and fallback matrix exists,
     is enabled/active, has the named variant, and that every specialist
     primary and free fallback has `cost.input == 0` and `cost.output == 0`.
   - Record catalog prices (`cost.input`, `cost.output`, cache read/write)
     for the orchestrator pin, Go fallbacks, and any candidate models; compare
     against the pricing snapshot in `AGENT_ROUTING.md`.
   - Record provider availability (`opencode`, `opencode-go`, `openai`).
   - If a free model disappeared, became paid, was disabled, or lost a
     variant, that is automatic-update evidence (see Decision rules).
2. **External signals (weak-to-moderate evidence)**
   - Prefer primary sources: `models.dev` catalog metadata, OpenCode docs /
     release notes / catalog announcements, model/provider changelogs.
   - Public leaderboards (Artificial Analysis, LMArena, SWE-bench and similar)
     are optional context only; cite URL + date and note benchmark/harness
     mismatch and vendor/provenance caveats. If a source is unreachable,
     record it as unreachable; do not guess.
3. **Our own evidence**
   - Read `AGENT_ROUTING.md` (roster, validation log), `EXPERIMENTS.md`,
     `BACKLOG.md` (open/blocked items), `SESSION_LOG.md` (recent phases), and
     `MODEL_ROUTING_LOG.md` (previous daily decisions).
   - Look for quota errors, model-unavailable errors, fallback triggers,
     repeated task failures, or suitability mismatches; cite where recorded.
4. **Optional tiny probes (budgeted)**
   - Only if there is a concrete candidate or doubt, and free quota is
     available: run at most 2 tiny deterministic read-only tasks (e.g. a
     known-answer lookup, a small diff review with a planted issue, or a
     catalog check) with the incumbent and/or challenger; record actual
     model+variant and raw outcome. Skip probes if free quota is exhausted;
     do not burn Go allowance on daily probes without a reason.
5. **Decide** (see thresholds below) and record the decision in
   `MODEL_ROUTING_LOG.md` as a dated row: catalog delta, sources checked,
   own evidence, probes (if any), decision, models used, uncertainty.
6. **Apply / verify / commit**
   - If routing changes: update `AGENT_ROUTING.md` and the matching
     `.opencode/agents/*.md` frontmatter/model references (and fallback matrix).
     Keep free primaries; keep variants valid (verify against `/api/model`).
   - Config/docs-only changes normally need no code gates; if any code or test
     changed, run the cheapest relevant gate (`npm run typecheck` or targeted
     vitest) and report exact exit code.
   - Commit locally with problem/mechanism/solution/verification. If nothing
     changed, still append the daily log row and commit it (or state no-change
     in the log); never leave the tree dirty.
   - Report a short summary: what changed (or "no model changes"), evidence,
     what was unreachable/UNRUN.
7. **Stop cleanly** on quota/auth/network failure: record the blocker honestly
   in the log, make no speculative model changes, and do not retry in a loop.

## Decision rules (avoid daily churn)

- **Must update** (correctness): an incumbent/fallback model is missing,
  disabled, no longer zero-cost, or a referenced variant is gone. Replace it
  with the next suitable model in the same tier (free first, then Go) that
  passes the catalog check; verify and commit.
- **May update** (evidence): at least two independent observations (or one
  clear hard failure) show a role's incumbent is unsuitable, repeatedly
  failing, or meaningfully worse on role-relevant work; or a newly available
  free/Go model has strong authoritative role-relevant evidence **and** a
  micro-probe confirms basic suitability. Update the affected role only; keep
  the displaced model as a fallback where useful.
- **Price tie-breaker**: if two models both clear the role's suitability bar
  for evidence, prefer the lower catalog cost (input, output, cache); if a
  costlier Go model is chosen for a quality/latency reason, record the reason
  and its price multiple in the log. A price change alone does not churn a
  working incumbent, but a free model becoming paid is still a must-update and
  large Go price changes must be recorded and reviewed.
- **Do not update**: a leaderboard rank changed, a model is new/hyped without
  role-relevant evidence, or the only evidence is one noisy run. Record the
  candidate in the log and leave the roster stable.
- Keep fallback ordering sensible: suitable free models before Go models; among
  Go fallbacks prefer the cheapest suitable model; keep at least one working
  fallback per role; never silently switch to an unlisted paid model.
