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
node scripts/model-calibration.mjs --roles all --timeout-ms 300000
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
  tier above 100k input (0.50/2.50) and the estimate uses its base tier; cache
  write prices are not included in the estimate.
