# Agent routing and model roster

All specialist primary models below are verified zero-cost in the OpenCode
model catalog at setup time (`cost.input = 0` and `cost.output = 0`) and remain
the pins in every specialist agent config and in the autonomous fallback
matrix. The main orchestrator is the owner-selected Go model noted below; the
`opencode` provider itself also lists paid models and OpenCode V2 has no
model-level policy action, so zero-cost inside the repo rests on agent config
pins plus protocol (audited in `DECISIONS.md` ADR-0002). The project policy
denying `opencode-go` was removed 2026-12-22 at the workspace owner's request
(ADR-0011) because the workspace has OpenCode Go active and the free usage limit
blocked continuation; `/models` now lists `opencode-go` (34 chat entries =
32 active + 2 beta on 2026-12-25; 32 active on 2026-12-22).
Routing is **free-first, then OpenCode Go** for specialist agents: their
primaries stay `opencode/*-free`, free fallbacks are tried while the workspace
free quota allows, and the role's `opencode-go/*` fallback is used when free
quota is exhausted or a free model is unsuitable/unavailable (ADR-0012). The
main orchestrator is owner-pinned to
`opencode-go/deepseek-v4.1-flash#max` (half-price standard tier; ADR-0016,
ADR-0018). The owner also installed a generic shared profile globally at
`~/.config/opencode` on 2026-12-22 (ADR-0016, ADR-0019): orchestrator,
architect, software-engineer, reviewer, qa-engineer, researcher, plus built-ins
`general`/`explore` routed to free models and hidden `title` to cheap Go. The
generic profile has no `gpu-engineer`; that specialist is ZeroTVM-only and
lives in `.opencode/agents/`.

## Roster

| Agent | Mode | Primary model | Variant (reasoning) | Role |
| --- | --- | --- | --- | --- |
| `orchestrator` | primary | `opencode-go/deepseek-v4.1-flash` | `#max` | Plans, routes, verifies, commits, reports |
| `architect` | subagent (read-only) | `opencode/deepseek-v4.1-flash-free` | `#max` | Structure/invariant audits, design notes |
| `gpu-engineer` | subagent | `opencode/deepseek-v4.1-flash-free` | `#max` | WGSL/WebGPU/numerics/performance |
| `software-engineer` | subagent | `opencode/mimo-v2.6-flash-free` | model default (no variants exposed) | TypeScript surfaces, engine support |
| `reviewer` | subagent (strictly read-only) | `opencode/hy4-flash-free` | `#high` | Adversarial review of diffs/claims/tests |
| `qa-engineer` | subagent (tests/scripts only) | `opencode/nemotron-3.5-lightning-free` | model default (no variants exposed) | Reproduce defects, run/design gates |
| `researcher` | subagent (read-only) | `opencode/nemotron-3.5-super-vl-free` | `#low` | External docs/specs/free-tier research |

Model refs live in `.opencode/agents/*.md`; `opencode.jsonc` sets the default
agent (`orchestrator`) and default model (object form:
`opencode-go/deepseek-v4.1-flash` with `#max` variant). The shared generic
roster and routing matrix are installed globally in `~/.config/opencode`
(`opencode.jsonc`, `AGENTS.md`, `MODEL_ROUTING.md`, `agents/*.md`; ADR-0016,
ADR-0019); ZeroTVM overlays its project files, including the project-only
`gpu-engineer`.

## Pricing (catalog snapshot 2026-12-22)

Costs are from `GET /api/model` (`cost`, USD per 1M tokens, input / output) for
`opencode-go`, supplemented by the official Go models endpoint
(`https://opencode.ai/inference/go/v1/models`) for peak multipliers and monthly
usage allowances that `/api/model` omits; free models are 0 / 0. Pricing is a
first-class routing factor: use free models first; among Go models pick the
lowest-cost model that meets the role's suitability bar; do not escalate to a
costlier model without role-relevant evidence (ZTVM-015 calibration). Re-check
`cost` in every daily catalog snapshot and log changes; a free model becoming
paid is automatic-update evidence.

| Role / candidate | Model | In / out | Context / out max | Notes |
| --- | --- | --- | --- | --- |
| orchestrator (current pin) | `opencode-go/deepseek-v4.1-flash#max` | 0.15 / 0.60 (×2 peak) | 1M / 384k | Half-price standard tier; variants low/high/max; ×2 Mon–Fri 01:00–04:00 & 06:00–10:00 UTC; Go monthly usage $100 |
| orchestrator (fast alternate) | `opencode-go/deepseek-v4.1-flash-fast#max` | 0.30 / 1.20 (×2 peak) | 1M / 384k | Fast premium (2x); cache read 0.006; latency gain unmeasured; ×2 peak; Go allowance $20 |
| orchestrator (budget candidate) | `opencode-go/muse-ember-1.1#max` | 0.07 / 0.35 | 1.05M / 270k | Cheapest 1M-ctx candidate; variants minimal..max; Go allowance $60; passed orchestrator triage in E-014 |
| orchestrator (budget candidate) | `opencode-go/claude-haiku-5-5#max` | 0.10 / 0.50 (0.50 / 2.50 >100k) | 432k / 128k | Smaller context window; tiered >100k input; Go allowance $15; timed out on E-014 orchestrator triage (300s) |
| orchestrator (budget candidate) | `opencode-go/qwen3.8-flash#xhigh` | 0.15 / 0.47 | 1M / 131k | Cache write 0.20; Go allowance $30; variants none/low/medium/xhigh |
| orchestrator (premium candidate) | `opencode-go/deepseek-v4-pro#max` | 0.66 / 1.98 | 1M / 384k | 2.2x / 1.65x current price |
| orchestrator (premium candidate) | `opencode-go/qwen4-max#xhigh` | 1.50 / 4.50 | 1M / 262k | 5x / 3.75x current price |
| orchestrator (premium candidate) | `opencode-go/glm-5.4#max` | 1.40 / 4.40 | 1M / 131k | 4.7x / 3.7x current price |
| architect | `opencode/deepseek-v4.1-flash-free#max` (Go fallback `opencode-go/deepseek-v4.1-flash#max`) | 0 / 0 (0.15 / 0.60) | 200k / 32k | Free primary; promoted from free fallback 1 on 2026-12-25 after `opencode/subq-savant-1.4-free` was removed from the catalog (models.dev: deprecated) |
| gpu-engineer | `opencode/deepseek-v4.1-flash-free#max` (Go fallback `opencode-go/deepseek-v4.1-flash#max`) | 0 / 0 (0.15 / 0.60) | 200k / 32k | Free primary |
| software-engineer | `opencode/mimo-v2.6-flash-free` (Go fallback `opencode-go/mimo-v2.6-flash`) | 0 / 0 (0.14 / 0.28) | 200k / 32k (1.05M / 131k) | Cheap Go fallback |
| reviewer | `opencode/hy4-flash-free#high` (Go fallback `opencode-go/hy4-flash#high`) | 0 / 0 (0.07 / 0.281) | 1.05M / 65k | Cheapest Go fallback; read-only; Go allowance $100 |
| qa-engineer | `opencode/nemotron-3.5-lightning-free` (Go fallback `opencode-go/deepseek-v4.1-flash#high`, alt `opencode-go/mimo-v2.6-flash`) | 0 / 0 (0.15 / 0.60) | 262k / 262k | Free primary; free `lightning-free` passed E-014 (50s) |
| researcher | `opencode/nemotron-3.5-super-vl-free#low` (Go fallback `opencode-go/deepseek-v4.1-flash#low`, alt `opencode-go/qwen3.8-flash#low`) | 0 / 0 (0.15 / 0.60) | 1.05M / 131k | Free primary; read-only; Go qwen3.8 allowance $30 |

**Observed 2026-12-22 via the official Go endpoint**
(`https://opencode.ai/inference/go/v1/models`, 06:49 UTC) and public docs —
fields the CLI `/api/model` response does not carry: `deepseek-v4.1-flash`,
`deepseek-v4.1-flash-fast`, and `deepseek-v4-pro` have a **×2 multiplier
Mon–Fri 01:00–04:00 and 06:00–10:00 UTC** (Bangkok 08:00–11:00 and 13:00–17:00).
Go monthly usage allowances: `deepseek-v4.1-flash` $100, `hy4-flash` $100,
`muse-ember-1.1` $60, `mimo-v2.6-flash` $60, `qwen3.8-flash` $30,
`claude-haiku-5-5` and `gpt-6-luna` $15, `deepseek-v4.1-flash-fast` $20.
`claude-haiku-5-5` costs $0.50/$2.50 above 100k input; `gpt-6-luna`
$0.20/$0.75 above 272k. Zero-cost models on both providers:
`subq-savant-1.4-free` (beta), `beam-contributor`, `iceman-contributor-free`
(contributor/stealth models may train on data; check before use). Free
availability in calibration round 1 was model-specific: `subq-savant-1.4-free#max`
and `nemotron-3.5-lightning-free` ran and passed; `hy4-flash-free`,
`nemotron-3.5-super-vl-free`, `deepseek-v4.1-flash-free`, and
`mimo-v2.6-flash-free` returned `provider.go-active` (HTTP 429). No discount
field exists for `deepseek-v4.1-flash` in the Go catalog; its list price
remains above `hy4-flash`/`muse-ember-1.1`. See `EXPERIMENTS.md` E-014.

**Catalog delta observed 2026-12-25 (`GET /api/model` 02:00 UTC + models.dev +
official Go endpoint):** `opencode/subq-savant-1.4-free` and
`opencode-go/subq-savant-1.4-free` are gone from the CLI catalog (models.dev
marks both `deprecated`; the Go endpoint omits them). New beta Go entries
`opencode-go/subq-savant-1.4` and `opencode-go/subq-savant-1.5` cost
**$0.10 / $0.50** (cache read 0.01, 4.19M context, no peak multiplier, Go
allowance $30) — NOT free; recorded as candidates only (no role-relevant
evidence, and above the cheaper `hy4-flash`/`muse-ember-1.1` fallbacks). The
zero-cost Go models are now `beam-contributor` and `iceman-contributor-free`
(both `training: true`); the `opencode` free set is the 9 models below. All
other roster prices, Go allowances and ×2 peak multipliers are unchanged from
the 2026-12-22 snapshot. Architect's free primary moved from the removed
`subq-savant-1.4-free#max` to `deepseek-v4.1-flash-free#max` (previously its
free fallback 1; keeps the `#max` effort; tiny read-only probe PASS
2026-12-25). See `MODEL_ROUTING_LOG.md` 2026-12-25.

**Do not confuse Go prices with the Console API (pay-as-you-go / Zen)
catalog.** The Console API Models page (`/console/<wrk>/api/models`, provider
`opencode`) lists pay-as-you-go per-token models billed to API credits. Live
`/api/model` on 2026-12-22 showed `opencode/deepseek-v4.1-flash` at **$0.12 /
$0.48 / cache $0.0024** (60% off list $0.30/$1.20/$0.006; also visible in the
Console UI) while `opencode-go/deepseek-v4.1-flash` is **$0.15 / $0.60 / cache
$0.003** with the ×2 peak multiplier above (official Go endpoint unchanged at
07:10 UTC). API-only models such as `muse-ember-1.0` and
`qwen3.8-omni-flash` are not in `opencode-go`; Go-only `hy4-flash`
($0.07/$0.281) is not on the API page. Paid per-token `opencode`-provider models
(beyond `opencode/*-free`) remain forbidden by the zero-additional-spend policy
(AGENT_PROTOCOL, ADR-0012); only `opencode/*-free` and the existing
`opencode-go` plan are permitted. The Console also showed **Go 62% used** —
budget remaining Go allowance carefully.

Free fallbacks (orchestrator/architect `opencode/muse-ember-1.1-free#max`,
`opencode/deepseek-v4.1-flash-free#max`, and the rest in the matrix) all cost
0 / 0 while quota permits. The orchestrator pin is owner-selected; switching it
to a cheaper or heavier candidate requires an explicit decision (ADR-0017,
ADR-0018).

## Verified free catalog (observed 2026-12-22; updated 2026-12-25)

From `GET /api/model?location[directory]=<repo>&types=chat` with project
config active at setup time (before ADR-0011; only provider `opencode` was
visible then — after the deny was lifted `opencode-go` adds the paid Go set).
On 2026-12-25 `opencode/subq-savant-1.4-free` was removed from the CLI catalog
(models.dev: `deprecated`); the remaining 9 free models below were re-verified
active with the listed variants (`opencode-go` free: `beam-contributor`,
`iceman-contributor-free`):

| Model | Variants |
| --- | --- |
| `opencode/deepseek-v4.1-flash-free` | `low`, `high`, `max` |
| `opencode/muse-ember-1.1-free` | `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| `opencode/flint-v1.1-free` | none |
| `opencode/hy4-flash-free` | `none`, `high` |
| `opencode/iceman-free` | none |
| `opencode/nemotron-3.5-super-vl-free` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` |
| `opencode/mimo-v2.6-flash-free` | none |
| `opencode/nemotron-3.5-lightning-free` | none |
| `opencode/big-pickle` | none |

Catalog variant names were read per model from the API snapshot (the summary
display of the API's `variants` field is an object; use the exact strings).

## Effort mapping

| Task class | Effort | Mapping |
| --- | --- | --- |
| Routine/docs/lookup | low | `low` if supported, else model default |
| Standard implementation/tests | medium | closest supported (`medium` if present, else `high`) |
| Infra/complex debugging | high | `high` (or `xhigh` if cheaper-equivalent absent) |
| Numerical/GPU/architecture/verification | highest | `max` (or `high` if `max` absent) |

## Fallback matrix (free-first, then OpenCode Go)

Automatic mid-session model fallback was evaluated and NOT installed by default
(see `DECISIONS.md` ADR-0003). Fallback is orchestrated explicitly: if the
primary free model errors, hits the free usage limit, is unavailable, or is
unsuitable for the task, try the free fallback(s) while free quota permits,
then re-dispatch the same task to the role's `opencode-go/*` fallback on the
existing Go plan (ADR-0012). Record the actual model+variant for every attempt.
Free models are preferred whenever the workspace free quota is available and
the model is suitable; Go models are the fallback, not the default. When
choosing among Go fallbacks, compare the pricing snapshot above and prefer the
lowest-cost model that meets the role's suitability bar.

| Role failure | Free fallback 1 (quota permitting) | Free fallback 2 (quota permitting) | OpenCode Go fallback (free quota exhausted/unavailable/unsuitable) |
| --- | --- | --- | --- |
| orchestrator | pinned primary `opencode-go/deepseek-v4.1-flash#max`; alternate `opencode-go/deepseek-v4.1-flash-fast#max` | free fallback while quota permits: `opencode/deepseek-v4.1-flash-free#high` -> `opencode/muse-ember-1.1-free#max` -> `opencode/nemotron-3.5-lightning-free` | (primary is Go standard max) |
| architect | `opencode/muse-ember-1.1-free#max` | `opencode/nemotron-3.5-lightning-free` (no variants exposed; model default) | `opencode-go/deepseek-v4.1-flash#max` (alternate: `opencode-go/deepseek-v4-pro#max`) |
| gpu-engineer | `opencode/muse-ember-1.1-free#max` | `opencode/nemotron-3.5-lightning-free` | `opencode-go/deepseek-v4.1-flash#max` (alternate: `opencode-go/deepseek-v4-pro#max`) |
| software-engineer | `opencode/deepseek-v4.1-flash-free#high` | `opencode/muse-ember-1.1-free#high` | `opencode-go/mimo-v2.6-flash` (alternate: `opencode-go/deepseek-v4.1-flash#high`) |
| reviewer | `opencode/deepseek-v4.1-flash-free#max` (read-only role unchanged) | `opencode/muse-ember-1.1-free#max` -> `opencode/nemotron-3.5-lightning-free` | `opencode-go/hy4-flash#high` (alternate: `opencode-go/deepseek-v4.1-flash#max`) |
| qa-engineer | `opencode/flint-v1.1-free` | `opencode/deepseek-v4.1-flash-free#high` | `opencode-go/deepseek-v4.1-flash#high` (alternate: `opencode-go/mimo-v2.6-flash`) |
| researcher | `opencode/nemotron-3.5-super-vl-free#medium` | `opencode/flint-v1.1-free` | `opencode-go/deepseek-v4.1-flash#low` (alternate: `opencode-go/qwen3.8-flash#low`) |

**Known-working free models (zero cost, model-specific):** on 2026-12-22
`opencode/subq-savant-1.4-free#max` passed the architect calibration task
(E-014) and completed the reviewer read-only git probe as a free fallback after
`hy4-flash-free#high` and `muse-ember-1.1-free#max` returned
`provider.go-active` (E-015). That model was removed from the CLI catalog on
2026-12-25 (models.dev: `deprecated`), so it is no longer selectable;
historical rows naming it are kept as history.
`opencode/nemotron-3.5-lightning-free` passed the qa-engineer calibration task
(E-014) and, in the free-only cross-role run (E-017), passed **all seven
roles'** calibration tasks at $0 (21–108s each; slower than Go but zero-cost);
it fills the freed fallback slots. `opencode/hy4-flash-free#high` completed
read-only reviewer runs on 2026-12-23 (§3.4–§3.7 reviews, E-027–E-030; it hit
the quota error again on 2026-12-24, E-034) and
`opencode/deepseek-v4.1-flash-free#max` completed a tiny read-only architect
lookup probe on 2026-12-25 (promoted to architect primary). Other free
candidates (`hy4-flash-free`, `deepseek-v4.1-flash-free`,
`nemotron-3.5-super-vl-free`, `mimo-v2.6-flash-free`) returned
`provider.go-active` in E-014. When a role's primary free model is
quota-blocked, try these known-working free models (if suitable) before
spending Go fallback; availability can be per-model and time-dependent.

How to apply when the free limit is hit: a subagent whose pinned free model
fails with the free-usage-limit error (observed as "OpenCode Go is active.
Switch to an OpenCode Go model to keep going."; the server log names the longer
"Free usage limit reached..." cause) or is otherwise unusable is re-dispatched
by the orchestrator with the `subagent` tool's `model` override set to the
role's next free fallback (including known-working free models above); if all
permitted free fallbacks also fail or are unsuitable, re-dispatch the same
child with the role's OpenCode Go fallback. The primary session itself can be
switched to `opencode-go/*` by the user or, when authorized by this policy,
falls back on the same chain. Fallbacks never relax read-only constraints for
`architect`, `reviewer`, or `researcher`.

## Validation log

Each agent must be validated with a small representative task before being
trusted. Record: date, agent, actual model+variant, task, result, notes.

| Date | Agent | Model + variant | Validation task | Result |
| --- | --- | --- | --- | --- |
| 2026-12-22 | orchestrator | `opencode/deepseek-v4.1-flash-free#max` | setup, baseline, triage, implement/verify fixes (this session) | PASS — local commits through `c9462ea`; full test 60 files / 1535 tests; mutation gate `think-block` real run 1/1 caught |
| 2026-12-22 | architect | `opencode/subq-savant-1.4-free#max` | read-only audit of engine/compiler invariants (bounded) | PASS — 4 concrete findings with file:line evidence (identity keyed `paramForSpec`, stage state allocation, destroy ownership drift, `?sg=0` chunk GEMM reach) + 3 open questions; all promoted to ZTVM-011..014 and fixed/verified |
| 2026-12-22 | reviewer | `opencode/hy4-flash-free#high` | read-only review of CRLF fix, V2 config, agent permissions, isolation claims | PASS (found real defects) — verdict "request changes": read-only agents could run `git branch` and `git log --output`; zero-cost and tightening claims overstated; bundled-git invocation unmatched. Fixed in `ef4281f` + `5b49da4`; follow-up probe: `git status --short`, bundled `git.exe log`, bundled `git.exe status` ALLOWED; `git.exe log --output=notes.txt`, `git branch -D probe-branch` DENIED; no notes.txt created; edit tool denied; verdict "no blocking findings" |
| 2026-12-22 | researcher | `opencode/nemotron-3.5-super-vl-free#low` | free cloud GPU from CLI + native OpenCode fallback (dated primary sources) | PASS — GHA hosted runners (lavapipe CI) viable/zero-payment; Kaggle token-based but unverified for WebGPU; Colab unreliable unattended; HF ZeroGPU not general GPU; Modal requires card on file. No native fallback chain in OpenCode v2.6.6 (docs + issue #7602 closed not planned); community plugin only |
| 2026-12-22 | gpu-engineer | `opencode/deepseek-v4.1-flash-free#max` | diagnose local Dawn D3D12 f16/subgroup gap | PASS — root cause: Dawn defaults to D3D12 on Windows which reports neither feature; same Dawn with `backend=vulkan` exposes `shader-f16` and `subgroups` (size 16). Fix implemented in `dc0d653` |
| 2026-12-22 | qa-engineer | `opencode/nemotron-3.5-lightning-free` | independent typecheck, targeted mutation-gate test, kernel-adaptor check | PASS — typecheck exit 0; `mutation-gate-config.test.ts` 22/22; kernel suite ran after the ZTVM-004 working-tree fix (adapter f16 true, subgroups 16, 33/33 correct, 23 subgroup>=32 skips). Could not run the one-off old-vs-new CRLF script (shell escaping); red state had been observed by orchestrator pre-fix |
| 2026-12-22 | software-engineer | `opencode/mimo-v2.6-flash-free` | portable mutation-gate lock + Windows spawn fix (ZTVM-005) | PARTIAL / provider failure — wrote `scripts/gate-lock.mjs`, `scripts/mutation-gate.mjs` edits and `tests/unit/gate-lock.test.ts`, then the model run ended with harness error "OpenCode Go is active. Switch to an OpenCode Go model to keep going." (paid model refused; zero-cost preserved). Orchestrator reviewed, verified and committed the work as `e140dfc`: targeted tests 31/31, typecheck 0, real `think-block` gate 1/1 without holes |
| 2026-12-22 | reviewer (Go fallback) | `opencode-go/hy4-flash#high` (free primary `opencode/hy4-flash-free#high` failed: quota error) | read-only review of ZTVM-013 derived ownership (`6cb18bd`) + docs (`5516be1`) | PASS — no blocking defect; confirmed `ownedBuffers` tracking, caller KV/weights never tracked, guarded methods incl. `readMoeTrace`, test invariants (exact-once destroy, KV/weights survive, idempotent destroy, post-destroy throws). Notes: `git show` denied by read-only shell rules (reviewed post-commit working tree), tests not run (read-only role). Free attempt in same child session errored with "OpenCode Go is active. Switch to an OpenCode Go model to keep going." before any work |
| 2026-12-22 | all 7 roles (calibration round 1) | free + Go candidates per `tests/fixtures/model-calibration/plan.json` | fixed per-role tasks in `EXPERIMENTS.md` E-014 | 22/28 runs PASS (2 free: `subq-savant-1.4-free#max` architect, `nemotron-3.5-lightning-free` qa-engineer; 20/21 Go); 5 free `provider.go-active` quota errors; `claude-haiku-5-5#max` timed out on orchestrator at 300s; harness `node.exe --test` regex fixed in `733bd0d` and candidate re-ran PASS |
| 2026-12-22 | reviewer (free fallback chain) | primary `opencode/hy4-flash-free#high` quota error; fallback `opencode/muse-ember-1.1-free#max` quota error; fallback `opencode/subq-savant-1.4-free#max` PASS | live read-only git permission probe under cmd with full unquoted bundled git.exe paths (E-015) | PASS — `git show/log/status/diff` ALLOWED (exit 0), `git log --output=…` and `git branch -D …` DENIED, no probe file created; same child session `ses_d6364a009ffeiuTU1nW5RwUIPu`; $0 spend |
| 2026-12-22 | all 7 roles (free-only cross-role) | `opencode/nemotron-3.5-lightning-free` | fixed per-role calibration tasks (E-017) | PASS 7/7 roles at $0 — orchestrator 6/6 (27.6s), architect 3/3 (91.4s), gpu-engineer 5/5 (58.2s), software-engineer 5/5 (108.2s), reviewer 4/4 (70.7s), qa-engineer 4/4 (46.0s), researcher 6/6 (21.0s); slower than Go models but zero-cost |
| 2026-12-25 | architect (daily-review replacement probe) | `opencode/deepseek-v4.1-flash-free#max` | tiny read-only lookup: orchestrator pin + variant, ZTVM-015 backlog ID, reviewer Go fallback (AGENT_ROUTING.md / BACKLOG.md) | PASS — answered all three exactly (`opencode-go/deepseek-v4.1-flash#max`, `ZTVM-015`, `opencode-go/hy4-flash#high`), $0; confirms free quota available for this model; promoted to architect primary after `opencode/subq-savant-1.4-free#max` was removed from the catalog |
