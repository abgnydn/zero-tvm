# Agent routing and model roster

All models below are verified zero-cost in the OpenCode model catalog at setup
time (`cost.input = 0` and `cost.output = 0`). The project policy denies the
`opencode-go` provider outright, so only the `opencode` provider's free models
are reachable inside this repository.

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
config active (only provider `opencode` visible):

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
| 2026-12-22 | orchestrator | `opencode/deepseek-v4.1-flash-free#max` | setup + baseline (this session) | IN PROGRESS |
| 2026-12-22 | architect | `opencode/subq-savant-1.4-free#max` | engine-core invariant audit (bounded) | PENDING |
| 2026-12-22 | reviewer | `opencode/hy4-flash-free#high` | review CRLF fix + project config isolation | PENDING |
| 2026-12-22 | researcher | `opencode/nemotron-3.5-super-vl-free#low` | free cloud GPU + fallback research | PENDING |
| 2026-12-22 | gpu-engineer | `opencode/deepseek-v4.1-flash-free#max` | local WebGPU/Dawn f16 gap investigation | PENDING |
| 2026-12-22 | qa-engineer | `opencode/nemotron-3.5-lightning-free` | verify CRLF fix + baseline gates | PENDING |
| 2026-12-22 | software-engineer | `opencode/mimo-v2.6-flash-free` | small verified change (assigned after audit) | PENDING |
