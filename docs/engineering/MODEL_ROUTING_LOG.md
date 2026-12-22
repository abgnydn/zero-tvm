# Model-routing decision log

Daily rows are appended by the "ZeroTVM daily model-fit review" automation
(playbook: `MODEL_ROUTING_OPTIMIZER.md`). Each row records what was checked,
what was found, and what changed (or why nothing changed). Only real observed
facts; unreachable sources and UNRUN work are named.

| Date (local/UTC) | Catalog delta | External / own evidence | Probe / verification | Decision | Models used |
| --- | --- | --- | --- | --- | --- |
| 2026-12-22 (setup) | `opencode` 65 chat models; `opencode-go` 32 (enabled); `openai` 18; free roster variants present per `AGENT_ROUTING.md` | ADR-0011/0012; E-011 (provider visibility), E-013 (free attempt quota error → Go fallback PASS); ZTVM-015 calibration backlog | Daily job not yet run; setup only; automation `aut_29c354934001t5miCVhpzygIzA` active, cron `0 9 * * *` in `Asia/Bangkok`, next due `2026-12-23T09:00:00+07:00` | Created daily automation + playbook; no model pin changes | Setup: `opencode-go/deepseek-v4.1-flash-fast#max` (this session) |
| 2026-12-22 (owner decision, ADR-0018) | Live catalog: `opencode-go/deepseek-v4.1-flash` 0.15/0.60 vs `deepseek-v4.1-flash-fast` 0.30/1.20; both 1M ctx / 384k out, variants low/high/max | ADR-0017 price-aware policy; owner chose half price | OpenCode API for `C:\Users\azend` and repo reports orchestrator `{providerID: opencode-go, id: deepseek-v4.1-flash, variant: max}` | Switched global + project orchestrator pin to half-price `deepseek-v4.1-flash#max`; fast tier kept as alternate | `opencode-go/deepseek-v4.1-flash#max` |
