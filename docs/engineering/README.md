# ZeroTVM engineering docs

Persistent memory for the autonomous engineering loop on ZeroTVM
(`https://github.com/abgnydn/zero-tvm`). These files are project-scoped and
tracked in the repository.

| File | Purpose |
| --- | --- |
| `README.md` | Index and operating boundaries |
| `AGENT_PROTOCOL.md` | Shared rules loaded into every OpenCode session in this repo |
| `AGENT_ROUTING.md` | Specialist roster, model/variant map, effort mapping, fallback matrix, validation status |
| `ENVIRONMENT.md` | Machine, tool paths, local WebGPU capability matrix, cloud GPU status |
| `BASELINE.md` | Audited commit, baseline gate results, what cannot run locally |
| `BACKLOG.md` | Prioritized workstream items with evidence and acceptance criteria |
| `DECISIONS.md` | Architecture/process decisions (ADRs) |
| `EXPERIMENTS.md` | Measured experiments with exact commands and raw observations |
| `SESSION_LOG.md` | Chronological log of autonomous sessions |
| `MODEL_ROUTING_OPTIMIZER.md` | Playbook for the daily model-fit review automation |
| `MODEL_ROUTING_LOG.md` | Dated decisions/output of the daily model-routing review |

Portable copy-in kit for other projects: `tools/model-routing-optimizer/`
(playbook, routing/log templates, config example, `scaffold.mjs`). OpenCode
automations are project-scoped; adopt the kit per project (ADR-0014).

## Non-negotiables

- Main orchestrator: `opencode-go/deepseek-v4.1-flash#max` (half-price
  standard tier; ADR-0016/ADR-0018).
  Specialist agents are free-first, OpenCode Go fallback: pinned to zero-cost
  (`opencode/*-free`) primaries and free fallbacks while quota allows; when
  free quota is exhausted or a free model is unsuitable/unavailable, use the
  role's `opencode-go/*` fallback on the active Go plan
  (ADR-0011/ADR-0012). Never enter payment details or start/upgrade a
  subscription, and never use paid per-token `opencode` provider models.
  Pricing is a first-class factor: among Go candidates prefer the lowest-cost
  model that meets the role's suitability bar (ADR-0017).
- Project isolation. All project agent/model/routing/MCP/skill config lives
  under this repository (`opencode.jsonc`, `.opencode/`). The owner installed
  a generic shared profile at `~/.config/opencode` on 2026-12-22 (ADR-0016,
  ADR-0019) with shared agents and `MODEL_ROUTING.md`; project-only pieces
  such as `gpu-engineer` stay here. Autonomous sessions never edit global
  OpenCode config.
- Push, PR create/merge, deploy, and publish are owner-authorized (2026-12-22)
  after checks pass, always under personal GitHub account `abgnydn` (verify gh
  auth and remote first; never force-push or rewrite shared history without
  explicit owner request).
- No fabricated measurements, results, or claims. UNRUN is not PASS. Do not
  weaken verification standards.
- Numerical correctness > research integrity > architectural simplicity >
  reliability > performance > portability > observability > DX.
