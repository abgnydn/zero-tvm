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
- **Status**: Partially superseded by ADR-0011 (the `opencode-go` provider deny
  was lifted at the workspace owner's request); roster pins and the free-only
  autonomous fallback matrix remain in force.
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
  `AGENT_ROUTING.md`; at the time all primary and fallback targets were
  zero-cost `opencode/*-free` models and the paid provider was policy-denied
  (later relaxed to free-first with OpenCode Go fallback in ADR-0011/0012).
  Revisit a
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

## ADR-0006 — Windows Dawn kernel harness prefers Vulkan candidate over D3D12

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: `@kmamal/gpu` Dawn on Windows defaults to D3D12, where this
  machine's Intel adapter exposes neither `shader-f16` nor `subgroups`; the
  same Dawn with `backend=vulkan` exposes both (EXPERIMENTS.md E-005).
- **Decision**: In `tests/kernels/gpu.mjs:getDevice()`, try
  `['enable-dawn-features=allow_unsafe_apis', 'backend=vulkan']` before the
  default flags on `win32`, pick the first adapter with `shader-f16`, fall back
  to the first adapter found (so missing features are reported honestly), and
  destroy rejected instances. Other platforms keep the default candidate.
- **Consequences**: Local f16/scalar kernel suites run on Windows Intel Vulkan;
  32-lane `_sg` variants honestly skip (subgroup size 16). Untested on other
  Windows GPU vendors; fallback order to default preserves prior behaviour if
  Vulkan is unavailable.

## ADR-0007 — E2E harness launches Vite through Node and ignores test state

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: `tests/e2e/harness.ts` spawned extensionless
  `node_modules/.bin/vite`, which is ENOENT on Windows; after fixing that,
  Vite's watcher crashed with EBUSY on Chrome's locked profile DB inside
  `.tests-cache/chrome-profile` (EXPERIMENTS.md E-006).
- **Decision**: Resolve `node_modules/vite/bin/vite.js` walking up from repo
  root and spawn it with `process.execPath`; add
  `server.watch.ignored: ['**/.tests-cache/**']` to `vite.config.ts`.
- **Consequences**: Weightless browser e2e runs green on Windows with system
  Chrome via `PUPPETEER_EXECUTABLE_PATH`; test state in `.tests-cache/` no
  longer destabilizes the dev server on any platform.

## ADR-0008 — No unattended zero-payment cloud GPU; stay on local Vulkan + CI lavapipe

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Researcher survey (EXPERIMENTS.md E-007): GHA runners are CPU
  lavapipe only, Kaggle needs token/possible phone verification and WebGPU is
  undocumented, Colab is interactive, Modal requires a payment method, HF
  ZeroGPU is not a general GPU box.
- **Decision**: Do not pursue cloud GPU accounts or enter payment details.
  Treat local Intel Vulkan (f16, subgroup size 16) and CI lavapipe as the
  verified surfaces; mark hardware-only gates (32-lane subgroups, subgroup
  matrix) as honest UNRUN/SKIP until real 32-lane hardware or a self-hosted
  runner exists. Revisit only if the user supplies an existing Kaggle token
  and explicitly asks for that experiment.
- **Consequences**: E5/sgmat and Apple/Metal gates stay UNRUN locally; no
  time spent on account setup or payment gates.

## ADR-0009 — Stage-scoped runtime state and truthful `?sg=0`

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: Architect audit found pipeline stages allocated whole-model
  KV/GDN state (and indexed KV by global attention ordinal) while
  `?sg=0` left matrix-unit pipelines enabled because compiler.ts gated them on
  device features alone.
- **Decision**: `layerRangeBounds`/`stageKvIndex`/`stageGdnLayers` make stage
  state stage-local; `allocKVPages`, `allocKVPagesInt8`, `allocKVFor` accept an
  optional `layerRange` and stage callers pass it; `compile()` gates the
  matrix-unit pipelines on `subgroups && device matrix feature` so `?sg=0`
  reaches the chunk-GEMM ladder (falling back to matvec at cap 64).
- **Consequences**: Split stages allocate only their slice; unit tests pin
  allocation counts/ordinals and pipeline gating; split-serve e2e remains
  weight/relay-gated and UNRUN locally.

## ADR-0010 — Free-model provider failure: take over, never switch to paid

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: The software-engineer subagent (`opencode/mimo-v2.6-flash-free`)
  wrote its ZTVM-005 patch and tests, then its run ended with the harness
  message "OpenCode Go is active. Switch to an OpenCode Go model to keep going."
- **Decision**: Do not switch to any paid/Go model. Orchestrator
  (`opencode/deepseek-v4.1-flash-free#max`) reviewed the working-tree changes,
  ran all verification gates, and committed them (`e140dfc`), recording the
  partial validation in `AGENT_ROUTING.md`. Future provider failures follow
  the documented free fallback matrix; the paid provider remains policy-denied.
- **Consequences**: Zero additional spend preserved at the time; the provider
  failure is visible in the validation log and ZTVM-009 remains open for a
  distinct fallback-model dispatch exercise. Superseded in part by ADR-0011.

## ADR-0011 — Lift the `opencode-go` provider deny at the workspace owner's request

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: OpenCode started failing sessions with `AI.Error: Free usage
  limit reached. This workspace has OpenCode Go: switch to an OpenCode Go model
  to keep going (in OpenCode, /connect -> OpenCode Go, then /models)`. The
  account has the OpenCode Go subscription active, but the project policy
  `{ action: provider.use, resource: opencode-go, effect: deny }` (ADR-0002)
  hid that provider: `/api/provider` for the repo returned only `opencode` and
  `openai`, while `opencode-go` resolved with `ModelUnavailableError`. The
  owner asked for help seeing the OpenCode Go models so they could switch and
  continue.
- **Decision**: Remove the project `policies` deny from `opencode.jsonc` so
  `opencode-go` appears in `/models`. Keep every agent pinned to
  `opencode/*-free` and keep the autonomous fallback matrix free-only; the user
  may manually switch a session to an `opencode-go/*` model on the existing Go
  plan. Do not enter payment details or enable paid balance/usage beyond that
  subscription.
- **Consequences**: Repo `/api/provider` now lists `opencode-go` and `/api/model`
  lists 32 Go chat models (plus `opencode` 65 and `openai` 18). Free-only
  selectivity now rests on agent config pins + protocol rather than a provider
  deny. The session model had already been switched to
  `opencode/deepseek-v4.1-flash#max` (paid `opencode` API pricing) before this
  change; the user should prefer `opencode-go/deepseek-v4.1-flash#max` to draw
  from Go instead. The follow-up free-first fallback policy is ADR-0012.

## ADR-0012 — Free-first model selection with OpenCode Go fallback

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: The workspace free quota was exhausted and the user asked the
  configuration to keep using free models whenever quota is available and the
  model is suitable for the subagent, then fall back to OpenCode Go models.
  OpenCode v2.6.6 has no native per-agent fallback chain (ADR-0003), so the
  chain is orchestrated explicitly.
- **Decision**: Keep every agent's primary model pinned to
  `opencode/*-free`. The fallback matrix in `AGENT_ROUTING.md` is now
  free-first: try free fallbacks while quota permits, then re-dispatch to the
  role's suitable `opencode-go/*` model on the existing Go plan (for example
  `opencode-go/deepseek-v4.1-flash#max` for reasoning/architecture/GPU work,
  `opencode-go/mimo-v2.6-flash` for software engineering,
  `opencode-go/hy4-flash#high` for review). Do not deny `opencode-go`; keep the
  `opencode` provider's paid per-token models as a last resort only if the user
  explicitly selects them.
- **Consequences**: Free quota is consumed first when available; Go allowance
  covers exhaustion/unsuitable-free cases without stopping the loop. Actual
  model+variant used for each dispatch remains recorded in the validation log /
  session notes. No payment method, subscription change, or balance top-up is
  authorized by this decision.

## ADR-0013 — Daily model-fit review automation (guarded, online + local evidence)

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: The user asked whether online resources plus our own decisions
  can update the best-fit model daily once to optimize routing. Roster choices
  are currently heuristic + smoke-validated (ZTVM-015), and the catalog can
  change (free models removed/paid, variants changed, new models).
- **Decision**: Run one project-scoped OpenCode automation daily (cron
  `0 9 * * *`, server local timezone by default) that follows
  `MODEL_ROUTING_OPTIMIZER.md`: verify the authoritative `/api/provider` +
  `/api/model` catalog for this repo, check primary sources and optional
  leaderboards as weak evidence, read our validation/experiment/fallback logs,
  run at most two tiny read-only probes if free quota permits, then update
  `AGENT_ROUTING.md` / `.opencode/agents/*.md` only on clear evidence and log
  every decision in `MODEL_ROUTING_LOG.md`. Local commits only; no payment,
  subscription, or global config changes.
- **Consequences**: Catalog breakage (missing model/variant, no-longer-free
  primary) is fixed automatically with evidence; leaderboard hype alone cannot
  churn the roster. The job uses the creating session's selected model, so it
  is free or Go according to that session and free-first fallback rules apply.
  Automations only fire while the OpenCode service is running; missed runs may
  be late/skipped per the automation scheduler and are not fabricated as run.

## ADR-0014 — Reusable project-local kit for the daily model-fit review

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: The user asked whether the daily model-fit review should be
  reusable across multiple projects. OpenCode automations are project-scoped
  (this automation targets this repo's session), and the project-isolation
  rule forbids editing global OpenCode config, other repos, or OS scheduler
  settings. A single global automation/plugin is therefore out of bounds.
- **Decision**: Package the generic playbook, a starter routing doc, a log
  template, a config example, and `scaffold.mjs` under
  `tools/model-routing-optimizer/` inside this repo. Other projects adopt it
  by copying (`scaffold.mjs --target <project>`) into their own
  `docs/model-routing/` and creating their own project-scoped automation from
  the printed prompt. ZeroTVM's own `docs/engineering/MODEL_ROUTING_*` files
  remain its instance. The kit never touches global config or automation state.
- **Consequences**: Reuse without violating project isolation; each project
  keeps its own catalog-scoped roster/fallback matrix, log, and schedule.
  Project-specific tasks/models must not be copied blindly. A truly
  cross-project scheduler/plugin remains out of scope unless the owner
  explicitly relaxes isolation.
- **Verification**: `tests/unit/model-routing-scaffold.test.ts` pins writing
  only under the target's `docs/model-routing/`, placeholder substitution,
  valid JSON config, overwrite refusal unless `--force`, `--print-prompt`
  no-write behavior, and missing-target rejection (4/4 pass); `npm run
  typecheck` exit 0.

## ADR-0015 — Use cmd.exe as the project shell on Windows

- **Date**: 2026-12-22
- **Status**: Accepted (trial verified)
- **Context**: Every shell tool call starts a fresh process, so PowerShell
  5.1's ~904 ms startup was paid on every small call (measured medians:
  PowerShell 904 ms, cmd.exe 141 ms, portable Node 162 ms; consecutive calls
  had different PIDs). The user asked to try cmd.exe.
- **Decision**: Set project-scoped `opencode.jsonc` `"shell":
  "C:\\Windows\\System32\\cmd.exe"` and rewrite `AGENT_PROTOCOL.md` command
  guidance for cmd syntax. Prefer in-process tools and batched commands still.
- **Consequences**: Per-call shell startup drops ~6x. cmd quirks discovered:
  the shell tool passes double quotes backslash-escaped (`echo "x"` prints
  `\"x\"`), so use unquoted no-space tool paths, file-based commit messages
  (`git commit -F`), and Node scripts for complex argv; no PowerShell syntax
  (`$env:`, `$var`, `&` call operator). Read-only agents use the full unquoted
  `git.exe` path (existing `*git.exe <subcommand>*` allow rules match).
  Verified under cmd: `npm run typecheck`, `npm run test` (1541 tests),
  `npm run build`, git status/log/show, mutation-gate `--list`, and OpenCode
  API catalog queries.

## ADR-0016 — Global orchestrator profile for all projects

- **Date**: 2026-12-22
- **Status**: Accepted (owner-requested; global profile installed)
- **Context**: The owner asked for the orchestrator configuration to be active
  for all projects, not only ZeroTVM, and specified the main orchestrator as
  `opencode-go/deepseek-v4.1-flash-fast#max` (DeepSeek V4.1 Flash 1214 Fast,
  max reasoning; the model currently running the session).
- **Decision**: Install a global profile at `~/.config/opencode`:
  - `opencode.jsonc`: `default_agent: orchestrator`, `shell:
    C:\Windows\System32\cmd.exe`, default model object
    `{providerID: opencode-go, model: deepseek-v4.1-flash-fast, variant: max}`,
    the same push/deploy/publish/global-install/`external_directory` guardrails,
    and `context7` MCP plus disabled `chrome-devtools`.
  - `AGENTS.md`: generic global protocol (roles/model policy, safety and
    isolation, verification doctrine, cmd.exe shell discipline with machine tool
    paths, reporting format).
  - `agents/*.md`: `orchestrator` (primary,
    `opencode-go/deepseek-v4.1-flash-fast#max`), `architect`, `gpu-engineer`,
    `software-engineer`, `reviewer`, `qa-engineer`, `researcher` (genericized,
    with the same read-only/test-only permissions).
  - Amend ZeroTVM's project config/roster to the same orchestrator model so the
    project does not override it with the old free pin; specialist agents stay
    free-first with OpenCode Go fallback (ADR-0012). `small_model` uses
    `opencode-go/mimo-v2.6-flash` so free-quota exhaustion does not break title
    helpers. Project configs still override global settings where they differ.
- **Consequences**: Every project on this machine gets the orchestrator, agent
  roster, cmd shell, guardrails, and global protocol by default. The global
  profile lives outside git and autonomous sessions must not edit it; changes
  require an explicit owner request. The portable kit in
  `tools/model-routing-optimizer/` remains project-local. OpenCode automations
  stay project-scoped (no global automation was created).
- **Verification**: Live OpenCode API at a non-ZeroTVM location
  (`C:\Users\azend`) reports `orchestrator` primary model
  `{providerID: opencode-go, model: deepseek-v4.1-flash-fast, variant: max}`
  and all six specialist agents; the config document reports `shell =
  C:\Windows\System32\cmd.exe`, `default_agent = orchestrator`, and the same
  model object. Global `AGENTS.md` was loaded live by the OpenCode service.

## ADR-0017 — Price-aware model routing

- **Date**: 2026-12-22
- **Status**: Accepted
- **Context**: After the orchestrator was pinned to
  `opencode-go/deepseek-v4.1-flash-fast#max`, the owner noted that model
  pricing must also be considered when choosing the "best" orchestrator and
  fallbacks. The catalog exposes `cost.input`/`cost.output` and cache prices per
  model (USD per 1M tokens).
- **Decision**: Make pricing a first-class routing factor: free models first;
  among Go models choose the lowest-cost model that meets the role's suitability
  bar; require role-relevant evidence before moving to a costlier model; capture
  catalog prices in every daily catalog snapshot and record price changes.
  Record the observed 2026-12-22 snapshot in `AGENT_ROUTING.md`, including the
  orchestrator pin (`deepseek-v4.1-flash-fast#max`: 0.30/1.20), the half-price
  same-family alternative (`deepseek-v4.1-flash#max`: 0.15/0.60, same 1M context
  and 384k output), cheaper 1M-context candidates (`muse-ember-1.1#max`:
  0.07/0.35; `qwen3.8-flash#xhigh`: 0.15/0.47; `glm-5.3-flash#max`:
  0.15/0.50; `claude-haiku-5-5#max`: 0.10/0.50 with smaller 432k context), and
  premium candidates (`deepseek-v4-pro#max`: 0.66/1.98; `qwen4-max#xhigh`:
  1.50/4.50; `glm-5.4#max`: 1.40/4.40; `kimi-k3.1-pro#max`: 2/10). Keep the
  orchestrator pin unchanged for now: the owner selected it, and its latency
  premium vs suitability tradeoff is unmeasured (ZTVM-015). Update the daily
  optimizer playbook and the portable kit playbook/routing template with the
  same price-aware rules, and note the policy in the global `AGENTS.md` and
  orchestrator prompt.
- **Consequences**: Routing decisions now have an explicit cost tie-breaker and
  the daily review logs price deltas; no payment details, subscription change,
  or per-token `opencode` provider spending is authorized. Switching the
  orchestrator to a cheaper (e.g. `deepseek-v4.1-flash#max`) or costlier
  candidate remains an explicit owner decision after calibration.
- **Verification**: Catalog snapshot pulled from live `GET /api/model` for this
  repo (prices/contexts recorded in `AGENT_ROUTING.md`); docs/global protocol
  updates only, `npm run typecheck` exit 0; no model pin changed.

## ADR-0018 — Switch main orchestrator pin to half-price DeepSeek V4.1 Flash 1214

- **Date**: 2026-12-22
- **Status**: Accepted (owner-approved)
- **Context**: ADR-0017 recorded pricing as a routing factor and documented
  `opencode-go/deepseek-v4.1-flash#max` at 0.15/0.60 USD per 1M in/out as the
  half-price same-family alternative to the orchestrator pin
  `opencode-go/deepseek-v4.1-flash-fast#max` (0.30/1.20), with identical 1M
  context, 384k output, and low/high/max variants. The owner chose the
  half-price pin.
- **Decision**: Set the global (`~/.config/opencode/opencode.jsonc` and
  `agents/orchestrator.md`) and ZeroTVM project (`opencode.jsonc`,
  `.opencode/agents/orchestrator.md`) orchestrator model to
  `opencode-go/deepseek-v4.1-flash#max` (object form `{providerID: opencode-go,
  model: deepseek-v4.1-flash, variant: max}`). Record the fast tier as the
  alternate (`opencode-go/deepseek-v4.1-flash-fast#max`). Specialist agents
  remain free-first with OpenCode Go fallback.
- **Consequences**: Orchestrator token cost halves (0.15/0.60 vs 0.30/1.20;
  cache read 0.003 vs 0.006) with the same context/output limits and reasoning
  variants; the fast tier's latency advantage is unmeasured (ZTVM-015) and can
  be selected explicitly as an alternate. Sessions already running keep their
  selected model until switched; new sessions pick up the standard tier.
- **Verification**: Live OpenCode API for both `C:\Users\azend` and the ZeroTVM
  repo reports `orchestrator` primary model `{providerID: opencode-go, id:
  deepseek-v4.1-flash, variant: max}`; config documents report the matching
  model object; global `AGENTS.md` update loaded live; `npm run typecheck`
  exit 0; no payment or subscription change.

## ADR-0019 — Generic shared global profile with project-only specialists

- **Date**: 2026-12-22
- **Status**: Accepted (owner-requested)
- **Context**: The owner observed that a shared global roster must be generic —
  for example `gpu-engineer` is meaningless in MarkView — while the shared goal
  is using subagents and model routing as effectively as possible in every
  project. A project-specific specialist should not appear in unrelated
  projects' agent lists.
- **Decision**: Make `~/.config/opencode` a generic shared profile:
  - Remove `gpu-engineer.md` from the global agent roster; it stays a
    ZeroTVM-only project agent in `.opencode/agents/gpu-engineer.md`, so it
    remains available in ZeroTVM and disappears elsewhere.
  - Add `~/.config/opencode/MODEL_ROUTING.md` (shared routing source of truth:
    orchestrator pin, free-first → Go fallback matrix for all shared roles,
    effort mapping, pricing snapshot, decision rules) and load it globally via
    `instructions` in global `opencode.jsonc`.
  - Route built-in subagents globally so generic delegation is cost-aware:
    `explore` -> `opencode/flint-v1.1-free`; `general` ->
    `opencode/muse-ember-1.1-free#max`; hidden `title` ->
    `opencode-go/mimo-v2.6-flash`.
  - Rewrite global `AGENTS.md` and `agents/orchestrator.md` with generic
    delegation rules: delegate independent/parallelizable/adversarial work
    (audits, review, tests, research, broad search, multi-step tasks), keep
    small edits local, give self-contained prompts, parallelize read-only
    investigators, one writer per file, verify subagent claims, and route
    models with the free-first → Go fallback override.
  - Project overlays (ZeroTVM `.opencode/agents/*.md` and
    `docs/engineering/AGENT_ROUTING.md`) keep project-specific wording and
    `gpu-engineer`; projects without overlays (e.g. MarkView) use the generic
    profile directly.
- **Consequences**: Every project gets a working generic orchestrator,
  specialists, built-in subagent routing, delegation guidance, guardrails, and
  cmd shell; only projects that define domain specialists get them. ZeroTVM
  behavior is unchanged (its project agents shadow the generic ones and it
  still has `gpu-engineer`). Changes to the global profile remain owner-only.
- **Verification**: Live OpenCode API for MarkView
  (`C:\Users\azend\OneDrive\Documents\Default Project`) lists orchestrator
  `opencode-go/deepseek-v4.1-flash#max`, architect/software-engineer/reviewer/
  qa-engineer/researcher with their free primaries, `general`
  `opencode/muse-ember-1.1-free#max`, `explore` `opencode/flint-v1.1-free`,
  `title` `opencode-go/mimo-v2.6-flash`, and **no** `gpu-engineer`. The same
  query for ZeroTVM lists all of those plus project `gpu-engineer`
  (`opencode/deepseek-v4.1-flash-free#max`). Config document reports
  `instructions=["~/.config/opencode/MODEL_ROUTING.md"]`; the service loaded
  both global `AGENTS.md` and `MODEL_ROUTING.md` live in this session.

## ADR-0020 — Owner authorizes push/PR/deploy under personal account abgnydn

- **Date**: 2026-12-22
- **Status**: Accepted (owner decision)
- **Context**: The MarkView session was blocked trying to push
  `perf/viewer-render-trims` because the global and ZeroTVM configs denied
  `git push*`, `*git.exe push*`, `gh pr create*`, `gh pr merge*`, and deploy/
  publish commands (ADR-0016/ADR-0019). The owner said they are fine with
  git push, opening PRs, and related operations, provided everything always
  uses their personal GitHub account `abgnydn`.
- **Decision**: Remove the push/PR/deploy/publish deny rules from global
  `~/.config/opencode/opencode.jsonc` and ZeroTVM `opencode.jsonc` (keep
  machine-wide install, OS-change, and `external_directory` denies). Add a
  global GitHub identity rule: always use `abgnydn`; before any push/PR verify
  `gh auth status` shows `abgnydn` active and `git remote -v` points to
  `github.com/abgnydn/<repo>`; otherwise stop and report. Set repo-local git
  identity in ZeroTVM and MarkView to `Ahmet Barış Günaydın
  <45149948+abgnydn@users.noreply.github.com>` (the verified noreply identity
  on abgnydn's GitHub commits). Never force-push or rewrite shared history
  unless explicitly requested. Update prompts/docs, the portable kit, and the
  daily-review playbook accordingly.
- **Consequences**: Agents can push, open/merge PRs, deploy, and publish after
  verification; pushes and `gh` operations authenticate as `abgnydn` (gh CLI
  verified active account `abgnydn`; both remotes `github.com/abgnydn/*`).
  Existing local ZeroTVM/MarkView commits authored before this decision retain
  their old author e-mails; only future commits use the personal noreply
  identity unless history is deliberately rewritten. Daily model-fit
  automations still default to local commits, with push allowed under the same
  account check.
- **Verification**: `gh auth status` reports active `abgnydn`; remotes for
  ZeroTVM (`github.com/abgnydn/zero-tvm.git`) and MarkView
  (`github.com/abgnydn/markview.git`); `git config --local --get user.email` in
  both repos returns `45149948+abgnydn@users.noreply.github.com`; global and
  project configs reloaded live; `npm run typecheck` exit 0; scaffold tests
  pass.
