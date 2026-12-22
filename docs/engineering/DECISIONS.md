# Decisions (ADRs)

## ADR-0001 — Use OpenCode V2 project schema and keep all config repo-scoped

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Harness is OpenCode v2.6.6. The tracked `opencode.jsonc` used
  deprecated V1-style MCP enable flags (`mcp.context7: {enabled: true}`) for
  servers that did not exist in global config (`mcp list` showed none). V2
  expects `mcp.servers`, `permissions` (ordered rules), `policies`, and agent
  markdown in `.opencode/agents/`.
- **Decision**: Rewrite `opencode.jsonc` to V2 schema; put specialist roles in
  `.opencode/agents/*.md`; define MCP servers in `mcp.servers`. Keep all changes
  inside the repo. Global `~/.config/opencode` remains untouched.
- **Consequences**: Project config activates only inside the repo (verified:
  outside temp dir sees only built-ins and both providers). Context7 connects
  remotely. `chrome-devtools` stays declared but disabled until Node/npx is on
  the service PATH.

## ADR-0002 — Zero-cost guarantee via provider policy + roster discipline

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: The `opencode` provider hosts both free and paid models, so a
  provider policy alone cannot restrict to free models. The `opencode-go`
  provider hosts only models outside the verified free set used by the roster
  (free OpenCode Go models exist but duplicate roles already covered by
  `opencode/*-free`).
- **Decision**: Add project policy
  `{ action: provider.use, resource: opencode-go, effect: deny }` and use only
  models verified `cost.input = 0 && cost.output = 0` in the `opencode`
  provider. Set `small_model` to `opencode/mimo-v2.6-flash-free` (observed to
  route the hidden `title` agent there). All agents carry explicit free model
  pins.
- **Consequences**: Inside the repo `/api/model` lists only provider `opencode`
  (65 chat models); paid Go models are unreachable. Remaining risk: someone
  explicitly choosing a paid model inside `opencode` provider; mitigated by
  protocol + roster pins and audited by `docs/engineering/AGENT_ROUTING.md`.

## ADR-0003 — Do not auto-install the third-party fallback plugin; use explicit free-model fallback

- **Date**: 2026-12-22
- **Status**: Accepted (with review date)
- **Context**: Requirement asks for free-model fallback so rate limits/errors
  never silently switch to paid models. No native per-agent fallback chain
  exists in OpenCode V2 config schema. Evaluated
  `VastFuture/opencode-model-fallback` (package `opencode-runtime-fallback`
  v1.0.4, MIT): source is ~30 TypeScript files, hooks `session.execution.failed`,
  `session.retry.scheduled`, `session.message.content.updated`, switches models
  and replays requests with process-wide resume claims. Repo release notes say
  V2 support verified with OpenCode 2.2.7; current harness is 2.6.6. Package has
  3 GitHub stars, 0 forks at review time, single release asset tgz. It would
  run inside the shared OpenCode server process with session access.
- **Decision**: Do not install it by default now. Implement deterministic
  fallback as an orchestrator responsibility using the fallback matrix in
  `AGENT_ROUTING.md`; all primary and fallback targets are zero-cost
  `opencode/*-free` models, and the paid provider is policy-denied. Revisit a
  local plugin pilot only after (a) reviewing the exact tgz build against the
  installed plugin API, (b) verifying compatibility with 2.6.6 in a scratch
  project, and (c) recording the decision.
- **Consequences**: Fallback is explicit rather than transparent mid-stream;
  failures are surfaced and re-dispatched by the orchestrator, which also makes
  the actual model+variant auditable in the validation log.

## ADR-0004 — Portable Node in temp workspace rather than system install

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Node/npm not installed; system-wide installs need approval and
  were to be avoided when a project-local/local alternative exists. Running
  `npm.ps1` is blocked by PowerShell execution policy.
- **Decision**: Unpack official Node v26.15.1 win-x64 zip under
  `C:\Users\azend\AppData\Local\Temp\opencode\tools`, invoke `npm.cmd`, and
  prepend its directory to PATH per shell command. No system changes.
- **Consequences**: Works for all local gates; each new shell/subagent must set
  PATH or use absolute paths (documented in `AGENT_PROTOCOL.md` and
  `ENVIRONMENT.md`). Temp tools are not committed; reusable until temp cleanup.

## ADR-0005 — Fix CRLF test portability immediately as a focused verified commit

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Baseline `npm run test` failed on Windows only because the
  mutation-gate config test parsed text with LF-only markers.
- **Decision**: Normalize `\r\n` to `\n` in the test parser and commit focused
  (`4f6ff99`), after observing red (before) and green (22/22 targeted, 1491
  full suite).
- **Consequences**: Windows/CRLF checkouts are green; Linux behavior unchanged.
