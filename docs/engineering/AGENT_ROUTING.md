# Agent routing and model roster

All models below are verified zero-cost in the OpenCode model catalog at setup
time (`cost.input = 0` and `cost.output = 0`) and remain the pins in every agent
config and in the autonomous fallback matrix. Note the precise scope: the
`opencode` provider itself also lists paid models and OpenCode V2 has no
model-level policy action, so zero-cost inside the repo rests on agent config
pins plus protocol (audited in `DECISIONS.md` ADR-0002). The project policy
denying `opencode-go` was removed 2026-12-22 at the workspace owner's request
(ADR-0011) because the workspace has OpenCode Go active and the free usage limit
blocked continuation; `/models` now lists `opencode-go` (32 chat models) for
manual session switching. Autonomous agent routing and fallback stay free-only.

## Roster

| Agent | Mode | Primary model | Variant (reasoning) | Role |
| --- | --- | --- | --- | --- |
| `orchestrator` | primary | `opencode/deepseek-v4.1-flash-free` | `#max` | Plans, routes, verifies, commits, reports |
| `architect` | subagent (read-only) | `opencode/subq-savant-1.4-free` | `#max` | Structure/invariant audits, design notes |
| `gpu-engineer` | subagent | `opencode/deepseek-v4.1-flash-free` | `#max` | WGSL/WebGPU/numerics/performance |
| `software-engineer` | subagent | `opencode/mimo-v2.6-flash-free` | model default (no variants exposed) | TypeScript surfaces, engine support |
| `reviewer` | subagent (strictly read-only) | `opencode/hy4-flash-free` | `#high` | Adversarial review of diffs/claims/tests |
| `qa-engineer` | subagent (tests/scripts only) | `opencode/nemotron-3.5-lightning-free` | model default (no variants exposed) | Reproduce defects, run/design gates |
| `researcher` | subagent (read-only) | `opencode/nemotron-3.5-super-vl-free` | `#low` | External docs/specs/free-tier research |

Model refs live in `.opencode/agents/*.md`; `opencode.jsonc` sets the default
agent (`orchestrator`) and default model (variant-less root default:
`opencode/deepseek-v4.1-flash-free`).

## Verified free catalog (observed 2026-12-22)

From `GET /api/model?location[directory]=<repo>&types=chat` with project
config active at setup time (before ADR-0011; only provider `opencode` was
visible then — after the deny was lifted `opencode-go` adds 32 models):

| Model | Variants |
| --- | --- |
| `opencode/deepseek-v4.1-flash-free` | `low`, `high`, `max` |
| `opencode/muse-ember-1.1-free` | `minimal`, `low`, `medium`, `high`, `xhigh`, `max` |
| `opencode/subq-savant-1.4-free` | `low`, `high`, `max` |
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

## Fallback matrix (zero-cost only)

Automatic mid-session model fallback was evaluated and NOT installed by default
(see `DECISIONS.md` ADR-0003). Fallback is orchestrated explicitly: if the
primary model errors, rate-limits, or produces no result, re-dispatch the same
task to the fallback agent/model and record both attempts.

| Role failure | Fallback 1 | Fallback 2 |
| --- | --- | --- |
| orchestrator | `opencode/deepseek-v4.1-flash-free#high` -> `opencode/muse-ember-1.1-free#max` | `opencode/subq-savant-1.4-free#max` |
| architect | `opencode/deepseek-v4.1-flash-free#max` (as architect) | `opencode/muse-ember-1.1-free#max` |
| gpu-engineer | `opencode/muse-ember-1.1-free#max` | `opencode/subq-savant-1.4-free#max` |
| software-engineer | `opencode/deepseek-v4.1-flash-free#high` | `opencode/muse-ember-1.1-free#high` |
| reviewer | `opencode/deepseek-v4.1-flash-free#max` (read-only role unchanged) | `opencode/muse-ember-1.1-free#max` |
| qa-engineer | `opencode/flint-v1.1-free` | `opencode/deepseek-v4.1-flash-free#high` |
| researcher | `opencode/nemotron-3.5-super-vl-free#medium` | `opencode/flint-v1.1-free` |

Fallbacks never relax read-only constraints for `architect`, `reviewer`, or
`researcher`.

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
