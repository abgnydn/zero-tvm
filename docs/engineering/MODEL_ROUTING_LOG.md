# Model-routing decision log

Daily rows are appended by the "ZeroTVM daily model-fit review" automation
(playbook: `MODEL_ROUTING_OPTIMIZER.md`). Each row records what was checked,
what was found, and what changed (or why nothing changed). Only real observed
facts; unreachable sources and UNRUN work are named.

| Date (local/UTC) | Catalog delta | External / own evidence | Probe / verification | Decision | Models used |
| --- | --- | --- | --- | --- | --- |
| 2026-12-22 (setup) | `opencode` 65 chat models; `opencode-go` 32 (enabled); `openai` 18; free roster variants present per `AGENT_ROUTING.md` | ADR-0011/0012; E-011 (provider visibility), E-013 (free attempt quota error → Go fallback PASS); ZTVM-015 calibration backlog | Daily job not yet run; setup only; automation `aut_29c354934001t5miCVhpzygIzA` active, cron `0 9 * * *` in `Asia/Bangkok`, next due `2026-12-23T09:00:00+07:00` | Created daily automation + playbook; no model pin changes | Setup: `opencode-go/deepseek-v4.1-flash-fast#max` (this session) |
| 2026-12-22 (owner decision, ADR-0018) | Live catalog: `opencode-go/deepseek-v4.1-flash` 0.15/0.60 vs `deepseek-v4.1-flash-fast` 0.30/1.20; both 1M ctx / 384k out, variants low/high/max | ADR-0017 price-aware policy; owner chose half price | OpenCode API for `C:\Users\azend` and repo reports orchestrator `{providerID: opencode-go, id: deepseek-v4.1-flash, variant: max}` | Switched global + project orchestrator pin to half-price `deepseek-v4.1-flash#max`; fast tier kept as alternate | `opencode-go/deepseek-v4.1-flash#max` |
| 2026-12-22 (owner decision, ADR-0019) | Shared global roster genericized: `gpu-engineer` removed from global agents (ZeroTVM project-only); built-ins routed: `explore` -> `opencode/flint-v1.1-free`, `general` -> `opencode/muse-ember-1.1-free#max`, `title` -> `opencode-go/mimo-v2.6-flash` | ADR-0019; generic delegation + model routing goal | API for MarkView shows no `gpu-engineer`, routed built-ins, 5 generic specialists + orchestrator; ZeroTVM keeps project `gpu-engineer`; global `MODEL_ROUTING.md` loaded as instruction | Installed generic shared profile and routing doc; no orchestrator pin change | Shared: `opencode-go/deepseek-v4.1-flash#max` orchestrator; free specialist primaries |
