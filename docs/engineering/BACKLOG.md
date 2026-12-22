# Engineering backlog

Format per item: ID, priority, evidence, affected modules, dependencies,
expected benefit, acceptance criteria, verification commands, hardware
requirements, status, remaining uncertainty.

Priority: P0 = setup/correctness blockers; P1 = high-value verified fixes;
P2 = improvements; P3 = exploratory. Status values: `open`, `in_progress`,
`blocked`, `done`, `deferred`.

---

## ZTVM-001 — Project-scoped autonomous OpenCode setup

- **Priority**: P0
- **Evidence**: No project specialist agents existed; global config has no
  custom agents or MCP servers; tracked `opencode.jsonc` used stale V1 MCP
  enable flags (`context7`, `chrome-devtools`) that resolved to nothing.
- **Affected modules**: `opencode.jsonc`, `.opencode/agents/*.md`,
  `docs/engineering/*`.
- **Dependencies**: None.
- **Expected benefit**: Reproducible zero-cost multi-agent routing with
  hard deny on paid provider and dangerous operations; isolation verified.
- **Acceptance criteria**: 7 specialist agents visible only inside repo;
  `opencode-go` provider denied inside repo; Context7 connects; outside temp
  dir sees only built-ins and both providers; global config untouched; each
  agent validated with a representative task.
- **Verification commands**: `opencode-cli api get "/api/agent?location[directory]=<repo>"`,
  `/api/model`, `/api/mcp`; same queries for an outside temp directory.
- **Hardware requirements**: None.
- **Status**: `in_progress` (config active and isolation checked; agent
  validation pending).
- **Remaining uncertainty**: Live subagent validation results for all 7 roles.

## ZTVM-002 — Baseline verification and local capability matrix

- **Priority**: P0
- **Evidence**: `docs/engineering/BASELINE.md`, `ENVIRONMENT.md`.
- **Affected modules**: `docs/engineering/*`.
- **Dependencies**: Portable Node workspace.
- **Expected benefit**: Honest starting point; separates local PASS from UNRUN.
- **Acceptance criteria**: Typecheck/unit/build results recorded; kernel/e2e/
  cloud gates classified; local Chrome WebGPU adapter probed.
- **Verification commands**: `npm run typecheck`, `npm run test`,
  `npm run build`, `npm run test:kernels`, Chrome probe script.
- **Hardware requirements**: Local laptop (done).
- **Status**: `done` (baseline recorded; e2e weightless run still optional
  follow-up ZTVM-006).
- **Remaining uncertainty**: Kernel suite behaviour under browser f16 path.

## ZTVM-003 — Fix Windows CRLF failure in mutation-gate config test

- **Priority**: P1
- **Evidence**: BASELINE.md; failure "parsed 0 mutations" at 0372074 on
  Windows; passes on Linux CI.
- **Affected modules**: `tests/unit/mutation-gate-config.test.ts`.
- **Dependencies**: None.
- **Expected benefit**: `npm run test` green on Windows checkouts; mutation
  gate config actually parsed.
- **Acceptance criteria**: Test normalizes CRLF; targeted test passes 22/22;
  full unit suite passes.
- **Verification commands**:
  `vitest run tests/unit/mutation-gate-config.test.ts`, `npm run test`,
  `npm run typecheck`.
- **Hardware requirements**: None.
- **Status**: `done` (commit `4f6ff99`).
- **Remaining uncertainty**: None on LF/CRLF; no other line-ending parsers
  audited yet.

## ZTVM-004 — Local f16 WebGPU kernel verification path

- **Priority**: P1
- **Evidence**: `npm run test:kernels` fails at adapter check: D3D12 adapter
  from `@kmamal/gpu` reports `shader-f16: false | subgroups: no`; Chrome 159
  on the same machine exposes `shader-f16` and `subgroups` on Intel gen-12lp
  (EXPERIMENTS.md E-001/E-002).
- **Affected modules**: `tests/kernels/gpu.mjs`, `tests/kernels/run.mjs`,
  possibly a Chrome/CDP kernel runner.
- **Dependencies**: Portable Node, system Chrome, `@kmamal/gpu`/Dawn options.
- **Expected benefit**: Enable real numerical verification of f16/scalar and
  subgroup kernels on this laptop (Workstream B/D local evidence).
- **Acceptance criteria**: A documented command runs the f16 kernel suite on a
  real adapter with `shader-f16` and exits 0 (or explicitly skips only
  subgroups the adapter lacks); unchanged kernels remain verified.
- **Verification commands**: new runner command + negative check that a
  deliberately wrong reference fails.
- **Hardware requirements**: Local Intel UHD via Chrome or Dawn with f16.
- **Status**: `open` (investigation assigned to gpu-engineer).
- **Remaining uncertainty**: Whether Dawn can expose D3D12 f16 via feature
  flags, or whether a browser-hosted runner is needed; subgroup size on Intel
  may be 16/32 and must be probed.

## ZTVM-005 — Cross-platform lock for `scripts/mutation-gate.mjs`

- **Priority**: P1
- **Evidence**: `CLAUDE.md` known gap: mutation gate is not concurrency-safe;
  script relies on `flock(1)` and on Windows just prints a warning and runs
  unlocked (mutates `src/` in place).
- **Affected modules**: `scripts/mutation-gate.mjs`,
  `tests/unit/mutation-gate-config.test.ts` or new unit test.
- **Dependencies**: None.
- **Expected benefit**: Prevents concurrent gate runs corrupting each other on
  Windows/macOS/Linux without `flock`.
- **Acceptance criteria**: Atomic lock acquisition without `flock`; clear
  failure (or serialization) when another run holds the lock; stale-lock
  protection; unit test that fails on old unlocked behaviour; `--list` remains
  side-effect free.
- **Verification commands**: new unit test + `node scripts/mutation-gate.mjs --list`.
- **Hardware requirements**: None.
- **Status**: `open`.
- **Remaining uncertainty**: Stale lock policy (PID liveness check vs timeout).

## ZTVM-006 — Run weightless browser e2e on local Chrome

- **Priority**: P2
- **Evidence**: CI runs `gate.test.ts` and `boot-card-fits-the-panel.test.ts`
  under lavapipe + xvfb; local Windows run not yet attempted. Puppeteer Chrome
  was not downloaded (`PUPPETEER_SKIP_DOWNLOAD=1`), so `PUPPETEER_EXECUTABLE_PATH`
  may need to point at system Chrome.
- **Affected modules**: `tests/e2e/harness.ts`, test run config/env docs.
- **Dependencies**: Portable Node, system Chrome, Vite dev server on port 5301.
- **Expected benefit**: Real-browser UI verification evidence on this machine;
  catches Windows-specific harness issues (path, ports, chrome launch).
- **Acceptance criteria**: Either the two tests run green with a documented
  command/env, or concrete harness defects are reported (with evidence).
- **Verification commands**:
  `PUPPETEER_EXECUTABLE_PATH="C:\Program Files\Google\Chrome\Application\chrome.exe" npx vitest run tests/e2e/gate.test.ts tests/e2e/boot-card-fits-the-panel.test.ts`
- **Hardware requirements**: Local Chrome (system).
- **Status**: `open`.
- **Remaining uncertainty**: Headful Chrome window handling on this desktop
  session; port 5301 availability.

## ZTVM-007 — Audit source/runtime invariants and hidden gaps (Workstreams A, C, E, F, G)

- **Priority**: P1
- **Evidence**: `CLAUDE.md` known gaps (scale gates do not reach shipping
  configuration; CI covers only one kernel suite; dead top-level modules;
  footer drift). A read-only architect audit is in flight.
- **Affected modules**: `src/zero-tvm/*`, `src/compiler/*`, scripts/docs.
- **Dependencies**: ZTVM-001 agent validation.
- **Expected benefit**: Evidence-backed list of correctness/architecture
  issues to fix next instead of guessing.
- **Acceptance criteria**: Findings with file:line evidence, severity, and
  proposed tests; confirmed issues promoted to concrete backlog items.
- **Verification commands**: N/A (audit); follow-up items carry their own.
- **Hardware requirements**: None for static audit; GPU for kernel findings.
- **Status**: `in_progress` (architect subagent launched).
- **Remaining uncertainty**: Findings not yet received.

## ZTVM-008 — Free cloud GPU verification path (Colab/Kaggle/Modal)

- **Priority**: P2
- **Evidence**: ENVIRONMENT.md: no cloud GPU run yet; local Node Dawn lacks
  f16. Free tiers need interactive auth or tokens; payment details forbidden.
- **Affected modules**: `docs/engineering/ENVIRONMENT.md`, potential
  runbook/notebook under `docs/engineering/` or `scripts/`.
- **Dependencies**: Researcher findings on current free-tier terms; existing
  authenticated access if any (not yet found).
- **Expected benefit**: A reproducible way to run the GPU-only gates
  (`test:kernels:qwen35`, etc.) on a free GPU without local hardware.
- **Acceptance criteria**: Documented evidence of whether unattended free cloud
  GPU is possible under zero-cost/no-payment constraints; if possible, run one
  gate there and record raw output; if blocked, state exact blocker.
- **Verification commands**: TBD from research.
- **Hardware requirements**: Free cloud GPU (T4-class) + account auth.
- **Status**: `blocked` pending researcher evidence / auth.
- **Remaining uncertainty**: Whether any existing auth exists; provider terms
  in 2026; Colab MCP interaction.

## ZTVM-009 — Zero-cost model fallback mechanism

- **Priority**: P1
- **Evidence**: Evaluated `VastFuture/opencode-model-fallback` (npm
  `opencode-runtime-fallback` 1.0.4, MIT): read source; plugin hooks session
  events and switches models. Repo says verified with OpenCode 2.2.7; our
  harness is 2.6.6; third-party code would run in the OpenCode server process.
  Not installed. See DECISIONS.md ADR-0003.
- **Affected modules**: `.opencode/agents/*.md`, `docs/engineering/AGENT_ROUTING.md`,
  optional project-local CLI wrapper.
- **Dependencies**: None for manual routing; plugin pilot optional.
- **Expected benefit**: Rate limits/errors never silently switch to paid models.
- **Acceptance criteria**: Fallback matrix documented and exercised at least
  once with a real free fallback model; no paid provider reachable in project.
- **Verification commands**: project model catalog shows only `opencode`;
  agent validation log records actual models.
- **Hardware requirements**: None.
- **Status**: `in_progress` (policy + matrix in place; exercise pending).
- **Remaining uncertainty**: Whether a thin project-local `opencode run`
  wrapper with ordered free models is worth adding; whether the third-party
  plugin is compatible with 2.6.6 and safe.

## ZTVM-010 — Workstream coverage map (A–I)

- **Priority**: P2
- **Evidence**: Brief workstreams A–I.
- **Status of coverage**:
  - A source audit — in progress (ZTVM-007).
  - B numerical correctness — blocked locally for GPU until ZTVM-004;
    unit/tokenizer baseline green after ZTVM-003.
  - C runtime ownership — covered by ZTVM-007 audit scope (agent server /
    station / queue).
  - D GPU perf — blocked locally without subgroup-matrix / weights; adapter
    features measured in ENVIRONMENT.md.
  - E observability — covered by ZTVM-007; local browser e2e via ZTVM-006.
  - F Kev decision inference — unit-testable parts baseline; real-weight
    parity blocked (no `.weights-local/`, no cloud GPU).
  - G distributed inference — room routing e2e needs `wrangler dev`/npx;
    not yet run (UNRUN).
  - H portability — CRLF fix done (ZTVM-003); lock portability open (ZTVM-005).
  - I docs/research — ENVIRONMENT/DECISIONS/EXPERIMENTS in place; cloud GPU
    and free-tier research via researcher.
- **Remaining uncertainty**: Specific fixes depend on audit findings.
