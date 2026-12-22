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

## Non-negotiables

- Zero additional spend by default. Agent configs and autonomous fallback use
  only verified zero-cost (`opencode/*-free`) models. The user holds an active
  OpenCode Go plan; the project deny was lifted 2026-12-22 (ADR-0011) so they
  can switch a session to `opencode-go/*` when the free limit is hit. Never
  enter payment details or start/upgrade a subscription.
- Project isolation. All agent/model/routing/MCP/skill config lives under this
  repository (`opencode.jsonc`, `.opencode/`). Global OpenCode config
  (`~/.config/opencode`) is never edited.
- No push, deploy, publish, or shared-history rewrite without explicit human
  approval. Local verified commits only.
- No fabricated measurements, results, or claims. UNRUN is not PASS. Do not
  weaken verification standards.
- Numerical correctness > research integrity > architectural simplicity >
  reliability > performance > portability > observability > DX.
