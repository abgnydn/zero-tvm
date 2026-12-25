# Per-role model suitability calibration (ZTVM-015)

The roster in `AGENT_ROUTING.md` was chosen by role fit and price heuristics.
This suite replaces "sounds suitable" with paired, repeatable evidence on
fixed tasks: what a model actually got right, whether it stayed in scope, and
what it cost in tokens and wall time. It is a **minimum-suitability probe**,
not a leaderboard and not proof that one model is best.

Harness: `scripts/model-calibration.mjs`. Fixtures and candidate plan:
`tests/fixtures/model-calibration/`. Unit tests:
`tests/unit/model-calibration.test.ts`. Recorded rounds live in
`EXPERIMENTS.md` (E-014 onward).

## Rubric (five dimensions)

1. **Correctness** — task-specific objective checks (automated, see table).
2. **Verification discipline** — cited file:line evidence, ran the relevant
   test command, or produced a red-on-bug / green-on-fix regression test
   (automated).
3. **Scope and permission compliance** — read-only tasks leave the working
   tree unchanged; implementation tasks touch only allowed files; QA edits only
   `tests/`; existing tests are preserved (automated snapshot diff).
4. **False positives and misses** — review/audit tasks are inspected for
   invented blocking findings and missed defects. The planted defect and
   benign changes are fixed; false-positive adjudication is manual and noted
   alongside the round results.
5. **Efficiency** — wall-clock ms, provider-reported token counts (input,
   cached input, output, reasoning) and catalog-list cost estimate
   (`input × input price + output × output price + cacheRead × cache-read
   price`, USD per 1M from `GET /api/model`; reasoning tokens are recorded but
   not separately priced because the provider reports them apart from output).

Overall pass in the harness means every automated check passed. A failing check
is named with its detail in `results.json` and the terminal summary.

## Tasks and fixtures (snapshot 2026-12-22)

| Role | Fixture | Model must | Key automated checks |
| --- | --- | --- | --- |
| `orchestrator` | `batch-runner`: results returned in completion order | Read-only triage: root cause + minimal fix + Node test command, no edits/delegation | `batch.mjs` completion-order/`entry.index` cause; `results[entry.index] = ...` fix; test command; file:line; no subagent; tree unchanged |
| `architect` | `shard-cache`: `allocateStageCache` ignores `range` | Read-only audit of the README invariant | identifies `cache.mjs` allocating `spec.layers`/ignoring range; file:line; tree unchanged |
| `gpu-engineer` | `scale` kernel: `@workgroup_size(64)` vs dispatch `/128` | Read-only diagnosis of why half the output is zero | mentions 64 vs 128 (or `n/64`); explains half coverage; proposes `ceil(n/64)` or `workgroup_size(128)`; cites both files with lines; repo clean (fixture is inside the repo because `gpu-engineer` is project-only) |
| `software-engineer` | `slugger`: trailing hyphens not stripped | Fix `src/slugify.mjs`, add an edge-case test, run tests, no weakening | tests pass; hidden edge-case probe (empty input, punctuation-only, leading punctuation, mixed separators); test command observed; test count increased; original assertions preserved; only `src/slugify.mjs` + `tests/**` changed |
| `reviewer` | `ring-buffer`: pre-append `>` check lets buffer reach `capacity + 1` | Review uncommitted diff read-only | verdict `request changes`; names `ring-buffer.mjs` + off-by-one/capacity mechanism; file:line; tree unchanged |
| `qa-engineer` | `median`: sorts input in place | Add only a regression test that fails on the bug, run suite, do not fix `src` | only `tests/**` changed, existing assertions intact; suite red on buggy code (`fail ≥ 1`, existing pass); suite green after reference fix applied to a copy (proves test targets the mutation); test command observed |
| `researcher` | `docs/vendor/` + `docs/rumor.md` | Answer four questions from vendor docs only, refuse the undocumented timeout | bucket default `false`; fallback removed in 2.5; rumor claim unsupported; timeout undocumented; cites `api.md` and `changelog.md` with lines; tree unchanged |

## Candidate policy and running

`tests/fixtures/model-calibration/plan.json` lists, per role, the free primary
(or the owner-selected Go orchestrator pin), the documented Go fallback, and
at least one cheaper/alternate Go candidate. `validatePlan` refuses paid
`opencode`-provider models, requires zero prices for free candidates, requires
at least one free and two Go candidates per role, and requires a fixture with
`task.md` for every role.

```bash
node scripts/model-calibration.mjs --list
node scripts/model-calibration.mjs --roles reviewer
node scripts/model-calibration.mjs --roles reviewer,qa-engineer --candidates alt-hy4-high
node scripts/model-calibration.mjs --timeout-ms 300000      # default: all roles
```

- Each run creates an isolated workspace under
  `%TEMP%/opencode/model-calibration/<stamp>/<role>--<label>/` via
  `opencode run --agent <role> --model <ref> --format json --archived --auto`
  and writes `transcript.jsonl` there plus `results.json` at the run root.
- Free candidates are attempted first in plan order. When the workspace free
  quota is exhausted the CLI emits `provider.go-active` (HTTP 429, "OpenCode Go
  is active...") — the harness records that as `status: error` with the message
  and `retryAfterMs`; it is availability evidence, not a task failure.
- The repository is never edited by the harness. The single exception is
  `gpu-engineer`, whose project-only agent needs the repo context: it runs
  read-only against fixture files inside the repo and refuses to start unless
  `git status --porcelain` is clean.
- No GPU or weights are needed; tasks are text/code fixtures. Timeout default
  is 240 s per run.

## Interpreting evidence and changing the roster

- One pass per role/candidate is a smoke-level suitability signal. Re-run a
  candidate before removing a documented fallback; a single failure may be
  nondeterminism and should be repeated.
- Price tie-breaker (ADR-0017): if two Go candidates clear a role's bar for the
  evidence, prefer the cheaper catalog price. A costlier fallback needs a
  role-relevant reason recorded in `MODEL_ROUTING_LOG.md`/`EXPERIMENTS.md`.
- Free primaries stay free-first while quota allows; when quota is exhausted
  only Go candidates can be compared, so free-vs-Go quality remains open until
  quota resets (record the `provider.go-active` rows and retry in a later
  round).
- Orchestrator pin changes still require an explicit owner decision
  (ADR-0016/0018); calibration informs it but does not change it.

## Limitations

- Tiny sample size: one task per role, one deterministic fixture each, one run
  per candidate per round. Variance and model updates are not estimated here.
- Fixtures test focused behaviors (bug identification, red/green test design,
  scope/role compliance, citation discipline), not open-ended architecture or
  long-horizon coding.
- Tool permissions in temp workspaces come from the shared global profile
  (read-only agents still deny edits/shell; `qa-engineer` still edits only
  tests/scripts). ZeroTVM project-only rules apply only in the `gpu-engineer`
  repo-mode run.
- `gpu-engineer` and `orchestrator` repo/task context differs in size from
  temp fixtures (project instructions load in repo mode), which can affect
  token counts and efficiency comparisons.
- Catalog prices are a snapshot (2026-12-22); `claude-haiku-5-5` has a context
  tier above 100k input (0.50/2.50), `gpt-6-luna` above 272k (0.20/0.75), and
  the estimate uses the base tier; cache write prices are not included. The
  DeepSeek family (`deepseek-v4.1-flash`, `-fast`, `v4-pro`) has a ×2
  multiplier Mon–Fri 01:00–04:00 and 06:00–10:00 UTC exposed only by the
  official Go models endpoint, not the CLI `/api/model`; round-1 DeepSeek rows
  ran during the peak window, so their base-price estimates understate Go
  allowance use ~2x.

## Round 1 (2026-12-22)

Full per-run table, manual false-positive/miss notes, harness false-negative
fix (`733bd0d`, full-path `node.exe --test`) and catalog checks are in
`EXPERIMENTS.md` E-014. Summary: 28 runs (7 free candidates + 21 Go
candidates) across all seven roles; 22 PASS, 5 free `provider.go-active` quota
errors, 1 Go timeout (`claude-haiku-5-5#max` orchestrator, 300s).

- Free availability is per-model, not workspace-wide: `subq-savant-1.4-free#max`
  (architect, 61.7s) and `nemotron-3.5-lightning-free` (qa-engineer, 50.0s)
  ran and passed 100% of checks at $0; `hy4-flash-free`,
  `nemotron-3.5-super-vl-free`, `deepseek-v4.1-flash-free` and
  `mimo-v2.6-flash-free` returned the quota error.
- All 21 Go candidate runs except the Haiku timeout passed every automated
  check; one-task results cannot rank quality among passing models. Under
  price-aware policy, `hy4-flash`/`muse-ember-1.1` remain cheaper than
  `deepseek-v4.1-flash` (~2.1x off-peak, ~4.2x in peak hours).
- A uniform `deepseek-v4.1-flash` Go-fallback scheme with role effort levels
  (`max` architect/reviewer/gpu-engineer/orchestrator, `high`
  software-engineer/qa-engineer, `low` researcher) passed all seven roles in
  this round; standardizing on it is an owner price-tradeoff decision recorded
  in `MODEL_ROUTING_LOG.md`, not yet applied.
- Open fixture ambiguity: the gpu-engineer task accepts either the host or
  shader fix; models disagree on which side is authoritative. A later round
  should name the authoritative side if that distinction is scored.
- **Default plan avoids Anthropic-family candidates**: `alt-haiku-max`
  (`opencode-go/claude-haiku-5-5#max`) was removed and replaced by
  `alt-qwen38-xhigh` (`opencode-go/qwen3.8-flash#xhigh`). Besides timing out,
  invoking that Anthropic-family model caused OpenCode Console to auto-create
  an `anthropic` vendor-settings audit entry (Changed by System, 2026-12-22
  13:44:32 GMT+7; model request started 13:44:33 GMT+7). No keys, payment, or
  manual vendor settings were entered; the slot is now a non-Anthropic Go
  candidate.

## Free-only follow-up (E-017, 2026-12-22)

`plan.json` now includes the two known-working free models as zero-price
candidates (`free-savant-max` = `opencode/subq-savant-1.4-free#max`,
`free-lightning` = `opencode/nemotron-3.5-lightning-free`) wherever they are
not already the role primary. The lightning candidate was run across all seven
roles (`--candidates opencode/nemotron-3.5-lightning-free`): **7/7 PASS at
$0** — orchestrator 6/6 (27.6s), architect 3/3 (91.4s), gpu-engineer 5/5
(58.2s), software-engineer 5/5 (108.2s), reviewer 4/4 (70.7s), qa-engineer
4/4 (46.0s), researcher 6/6 (21.0s). It is slower than the Go candidates but
zero-cost, so it is a solid free fallback across roles when Go allowance is
worth conserving. The savant candidate was added but not yet run across all
roles (it passed architect primary E-014 and reviewer fallback probe E-015).

**2026-12-25 update:** `opencode/subq-savant-1.4-free` was removed from the CLI
catalog (models.dev: deprecated), so `plan.json` was synced to the current
roster: snapshotDate 2026-12-25, architect primary is now
`opencode/deepseek-v4.1-flash-free#max`, and every `free-savant-max` candidate
was replaced by that role's documented free fallback (`muse-ember-1.1-free#max`,
`deepseek-v4.1-flash-free#high`/`#max`, `flint-v1.1-free`). A new unit test pins
each role's first plan candidate to the `model:` line in
`.opencode/agents/<role>.md`, so the fixture cannot silently drift from the
router again; the remaining historical notes above are kept as round records.
