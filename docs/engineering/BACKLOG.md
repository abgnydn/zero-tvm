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
- **Status**: `done` (2026-12-22). Config active and isolation checked; all 7
  roles dispatched representative work: orchestrator, architect, reviewer,
  researcher, gpu-engineer, qa-engineer PASS; software-engineer wrote the
  ZTVM-005 changes then hit a provider error before verification, orchestrator
  verified and committed them (`e140dfc`). Note: the `opencode-go` provider
  deny was lifted later on 2026-12-22 at the workspace owner's request
  (ADR-0011); roster primaries stay free with OpenCode Go fallbacks (ADR-0012).
- **Remaining uncertainty**: Distinct-model fallback dispatch exercise is
  tracked under ZTVM-009.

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
- **Status**: `done` (commit `dc0d653`, 2026-12-22). Root cause: Dawn defaults
  to D3D12 on Windows, which exposes neither feature on this Intel driver;
  `backend=vulkan` exposes both. Verification: `tests/kernels/run.mjs` 33/33
  correct (23 skipped for subgroup size 16 < 32); `int8-affine.mjs` 2/2;
  `compile-all-specs.mjs` 16/16 specs compile; `compile-qwen.mjs` 18/18.
- **Remaining uncertainty**: 32-lane subgroup variants still need real 32-lane
  hardware (Apple Silicon/AMD/NVIDIA); other Windows GPU vendors untested.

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
- **Status**: `done` (commit `e140dfc`, 2026-12-22). `scripts/gate-lock.mjs`
  (mkdir-exclusive + owner.json, stale same-host dead-pid reclaim via atomic
  rename, token-checked release, `ZTVM_GATE_LOCK_DIR` override), `--list`
  before lock, win32 npm/git spawn through cmd.exe with quoting, harness vs
  red-suite separation, and `tests/unit/gate-lock.test.ts`. Verified: targeted
  tests 31/31, typecheck 0, real `node scripts/mutation-gate.mjs think-block`
  exit 0 (baseline green, mutation caught by chatml-generations.test.ts, 1/1
  without holes, src restored, no lock/report left).
- **Remaining uncertainty**: Full all-mutation gate run (~minutes) not run
  locally; only the single `think-block` mutation was exercised plus unit tests.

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
- **Status**: `done` (commit `fde5ef8`, 2026-12-22). Two Windows harness defects
  fixed on the way: spawn of extensionless `node_modules/.bin/vite` (ENOENT)
  replaced with `node node_modules/vite/bin/vite.js`; Vite watcher EBUSY crash
  on the in-repo Chrome profile fixed with
  `server.watch.ignored: ['**/.tests-cache/**']`. Result: 2 files / 6 tests
  passed (52.73s) with `PUPPETEER_EXECUTABLE_PATH` set to system Chrome.
- **Remaining uncertainty**: Weight-gated e2e suites remain UNRUN (no mirror).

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
- **Status**: `done` (2026-12-22, architect `subq-savant-1.4-free#max`).
  Delivered 4 observed findings + 3 open questions, promoted to ZTVM-011..014.
- **Remaining uncertainty**: Open questions (MoE tune probe shape, stale
  comments on hybrid packing / maxChunkCap) tracked in ZTVM-014.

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
- **Status**: `blocked` (research done 2026-12-22, EXPERIMENTS.md E-007): no
  zero-payment, unattended hardware-GPU path without new credentials; GHA
  hosted runners are CPU lavapipe only (already used by CI); Kaggle token flow
  is plausible but requires account token/possible phone verification and its
  WebGPU support is undocumented; Colab/Modal/HF ZeroGPU fail constraints.
- **Remaining uncertainty**: Whether the user already has a Kaggle token and
  wants an unattended Kaggle GPU run attempted; actual WebGPU viability there
  is unverified. No cloud GPU run performed.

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
- **Expected benefit**: Free models are preferred while quota is available;
  rate limits/errors fall back through the documented chain (free first, then
  suitable OpenCode Go models on the existing plan) instead of stopping the
  loop or silently charging per-token.
- **Acceptance criteria**: Fallback matrix documents free-first then OpenCode
  Go targets per role (ADR-0012) and is exercised at least once with a real
  free fallback and once with a real Go fallback after free-quota exhaustion;
  actual model+variant recorded; no silent switch to an unlisted paid model.
- **Verification commands**: `/api/model` provider counts and agent configs;
  agent validation log records actual models; server log shows the free-limit
  error that triggered the Go fallback.
- **Hardware requirements**: None.
- **Status**: `done` (policy + matrix in place; researcher confirmed
  2026-12-22 no native per-agent fallback chain in OpenCode v2.6.6, docs and
  issue #7602. One real provider failure occurred: software-engineer
  `mimo-v2.6-flash-free` hit "OpenCode Go is active. Switch to an OpenCode Go
  model to keep going." after writing its patch; paid model was NOT selected,
  and the orchestrator took over verification/commit. On 2026-12-22 the
  **Go fallback** was exercised for real: reviewer's free attempt errored with
  the quota message, and the same child session was re-dispatched with
  `opencode-go/hy4-flash#high` and returned PASS — `EXPERIMENTS.md` E-013. On
  2026-12-22 the **free-fallback** half was exercised for real: in child
  session `ses_d6364a009ffeiuTU1nW5RwUIPu`, reviewer's primary
  `opencode/hy4-flash-free#high` and documented free fallback
  `opencode/muse-ember-1.1-free#max` both returned `provider.go-active`, and
  the same child re-dispatched with free fallback
  `opencode/subq-savant-1.4-free#max` completed the live read-only git
  permission probe PASS at $0 — E-015. Matrix and validation log updated with
  known-working free models; no paid model was ever selected).
- **Remaining uncertainty**: Whether a thin project-local `opencode run`
  wrapper with ordered free models is worth adding; whether the third-party
  plugin is compatible with 2.6.6 and safe; free model availability is
  per-model/time-dependent (documented free models can be quota-blocked).

## ZTVM-010 — Workstream coverage map (A–I)

- **Priority**: P2
- **Evidence**: Brief workstreams A–I.
- **Status of coverage**:
  - A source audit — done (ZTVM-007), findings fixed in ZTVM-011..014.
  - B numerical correctness — scalar/f16/int8/compile-all/qwen kernel suites
    run green locally after ZTVM-004; subgroup-matrix E5/sgmat and 32-lane
    variants remain hardware-blocked (honest skips).
  - C runtime ownership — audit found stage state duplication and destroy
    list drift; fixed in ZTVM-012 (`4a75683`) and ZTVM-013 (`c9462ea`,
    `6cb18bd`, `e00edd9`); derived ownership + fake-device tests incl. lazy
    readbacks and GDN ring unit coverage are in place; GPU-backed destroy and
    full hybrid-engine ring destruction remain unexercised.
  - D GPU perf — blocked locally without subgroup-matrix / weights; adapter
    features measured in ENVIRONMENT.md; MoE probe shape bug fixed (ZTVM-014).
  - E observability — local browser e2e green (ZTVM-006); destroy guard fix
    in ZTVM-013.
  - F Kev decision inference — unit-testable parts baseline; real-weight
    parity blocked (no `.weights-local/`, no cloud GPU).
  - G distributed inference — stage-scoped state fixed (ZTVM-012); room
    routing e2e needs `wrangler dev`/npx and split e2e needs weights: UNRUN.
  - H portability — CRLF fix (ZTVM-003), Vulkan fallback (ZTVM-004), e2e
    Windows fixes (ZTVM-006), portable mutation-gate lock (ZTVM-005).
  - I docs/research — ENVIRONMENT/DECISIONS/EXPERIMENTS in place; cloud GPU
    and fallback research delivered (E-007, ZTVM-008/009).
- **Remaining uncertainty**: ZTVM-013 derived ownership/test; weight- and
  hardware-gated gates listed in BASELINE.md remain UNRUN.

## ZTVM-011 — `paramForSpec` identity-keyed lookup rejects `?ctx=` specs

- **Priority**: P1
- **Evidence**: `src/zero-tvm/model-registry.ts:93-97` matched
  `SHIPPED_MODELS` by `m.spec === spec`; `specWithCtx` (`:119-126`) returns a
  new object from `makeModelSpec` with the same `id`. `share.ts:547,658` passes
  the `specFromSearch` spec (which applies `?ctx=`, `model-select.ts:54-55`)
  into `paramForSpec` inside `hostRoom`.
- **Affected modules**: `src/zero-tvm/model-registry.ts`,
  `tests/unit/registry-disposition.test.ts`.
- **Dependencies**: None.
- **Expected benefit**: `?ctx=`-resized models can host rooms; hosting links
  resolve to the canonical `?model=` param instead of throwing after boot.
- **Acceptance criteria**: For every shipped model,
  `paramForSpec(specWithCtx(spec, spec.pageSize)) === param`.
- **Verification commands**: `npm run test -- registry-disposition` (exact:
  `node node_modules/vitest/vitest.mjs run tests/unit/registry-disposition.test.ts`),
  `npm run typecheck`.
- **Hardware requirements**: None.
- **Status**: `done` (commit `7a87069`, 2026-12-22). New round-trip test was
  red on HEAD (15 failed / 124 passed), green after fix (139/139).
- **Remaining uncertainty**: No browser-level `share.html?ctx=` e2e run (needs
  weights/signaling); static path is covered by the unit test.

## ZTVM-012 — Pipeline stages allocate whole-model KV/GDN state; `?sg=0` does not reach chunk GEMM

- **Priority**: P1 (memory correctness on split serving) / P2 (`?sg=0`)
- **Evidence**: Architect audit 2026-12-22. `allocKVFor`/`allocKVPages`
  (`engine-core.ts:108-128, 261-269`), GDN conv/recur buffers
  (`:938-949`), and `GdnRewindRing` (`gdn-rewind.ts:51-56`) take no
  `layerRange`; `share.ts:600-602`, `loading-ui.ts:339`, `agent-host.ts:177`
  pass the full spec while `layerRange` reaches only `buildDecodeEngine`.
  `variants.ts:11,170-172` defines `?sg=0` as disabling subgroup shaders, but
  `compile()` builds matrix-unit pipelines from `device.features`
  (`compiler.ts:356-363`) and `buildChunkPrefill` derives availability from
  those pipelines (`engine-core.ts:3723-3724, 3838-3839, 3945-3953`).
- **Affected modules**: `src/zero-tvm/engine-core.ts`,
  `src/zero-tvm/gdn-rewind.ts`, `src/zero-tvm/share.ts`,
  `src/zero-tvm/loading-ui.ts`, `src/zero-tvm/agent-host.ts`,
  `src/compiler/compiler.ts`, `src/zero-tvm/variants.ts`.
- **Dependencies**: None for unit tests; split-serve e2e needs weights + relay.
- **Expected benefit**: A two-machine split holds only its stage's KV/GDN
  state (~half or less per stage instead of whole-model duplication); `?sg=0`
  becomes a truthful bisection arm.
- **Acceptance criteria**: Fake-device unit test counts KV/GDN allocations per
  layer range (fails on HEAD); `node scripts/split-serve-e2e.mjs` token-identical
  (needs weights; UNRUN locally); pure function test asserting
  `subgroups:false => chunk GEMM candidates == ['matvec']`.
- **Verification commands**: new unit test(s), `npm run typecheck`,
  `node scripts/split-serve-e2e.mjs` (hardware/weights required).
- **Hardware requirements**: None for allocation-count test; real GPU + weights
  + Wrangler dev for split e2e.
- **Status**: `done` for both halves (commits `0ac089a` ?sg=0 compiler gate and
  `4a75683` stage-scoped KV/GDN state). Added `layerRangeBounds`,
  `stageKvIndex`, `stageGdnLayers`, `stageAttnCount`; allocators accept
  `layerRange`; share.ts host/helper and loading-ui pass their range; engine
  uses stage-local ordinals and allocates in-range GDN state only. Verified:
  `tests/unit/sg-flag-reaches-chunk-gemm.test.ts` 4/4 (red 2/4 before),
  `tests/unit/stage-state-scope.test.ts` 9/9 (red 8/9 before), typecheck and
  build exit 0, full unit suite 60 files / 1535 tests.
- **Remaining uncertainty**: `node scripts/split-serve-e2e.mjs` token-identity
  proof is UNRUN (needs weights + Wrangler dev); `?sg=0` boot-log check on a
  real subgroup-matrix GPU is UNRUN (hardware absent).

## ZTVM-013 — `destroy()` ownership list is hand-kept and has drifted

- **Priority**: P2
- **Evidence**: Architect audit 2026-12-22. Owned-buffer list at
  `engine-core.ts:5280-5303` omits `specTopkU` (`:1046, 2131`) and the
  optimistic-recorder buffers `optSlotIds`, `optTranslateU`, `optStaging`,
  `ckptResidual/Hidden/Conv/Recur` (`:1329-1350`). `readMoeTrace` is returned
  bare (`:5319`) despite the post-destroy guard comment (`:5306-5313`).
- **Affected modules**: `src/zero-tvm/engine-core.ts`.
- **Dependencies**: None.
- **Expected benefit**: Long-lived engine churn stops leaking per-engine
  buffers; post-destroy trace reads fail synchronously instead of surfacing
  async Dawn validation errors.
- **Acceptance criteria**: allocations go through a `track()` helper (or
  equivalent derived list) so no allocation site bypasses it; unit/GPU test
  confirms post-destroy `readMoeTrace()` throws the named guard error and
  every created buffer is destroyed.
- **Verification commands**: new test + `npm run test:kernels`; mutation-gate
  entry candidate.
- **Hardware requirements**: GPU (buffer creation/destroy behaviour) or a fake
  device in vitest.
- **Status**: `done` (2026-12-22). `c9462ea` fixed the immediate leak list and
  wrapped `readMoeTrace` in `guard()`. Commit `6cb18bd` replaces the hand list
  with derived ownership: `ownedBuffers` Set + tracked `makeBuf`/`uniformBuf`
  shadows inside `buildDecodeEngine`; persistent raw `device.createBuffer`
  sites wrapped in `track()`; transient buffers (tune probe, bench scratch,
  per-call readbacks/profile/staging) use raw allocations destroyed at their
  call sites; `destroy()` drains the set (idempotent); redundant
  `chunkPrefill.destroy()` removed. New `tests/unit/engine-ownership.test.ts`
  builds real PHI3 engines on a fake WebGPU device (subgroups on so chunk
  prefill builds) and asserts every build-created buffer is destroyed exactly
  once, caller KV/weights survive, destroy is idempotent, and post-destroy
  `forwardLogits`/`readMoeTrace`/`generate` throw the guard error. Test teeth:
  removing the `readMoeTrace` guard or `makeBuf` tracking each turns the test
  red. Gates: typecheck 0; full test 61 files / 1537 tests; build 0. Follow-up
  `e00edd9` (2026-12-22): added lazy-readback coverage calling
  `forwardLogits([1])` + `forwardEmbedding([1])` after build on the fake device
  and asserting `logitsReadback`/`hiddenReadback` are created once, destroyed
  exactly once (mutation check: removing `track()` around `logitsReadback`
  turned the test red, 1 failed / 2 passed), and post-destroy throws; added a
  `GdnRewindRing` test for lazy-once snapshot allocation, `buffers()` identity,
  and disabled-ring no-op (targeted tests 7/7, typecheck 0).
- **Remaining uncertainty**: GPU-backed destroy semantics remain exercised via
  fake device only; the GDN rewind ring is covered by its own unit test but a
  full hybrid-engine build with the ring inside `destroy()` is not exercised on
  the fake device; a mutation-gate entry was not added.

## ZTVM-014 — Verify suspected MoE tune-probe shape bug and stale comments

- **Priority**: P2
- **Evidence**: Architect audit 2026-12-22 (hypothesis, not confirmed).
  `engine-core.ts:3891-3894` sets `probeN = cAttnDim` for MoE but the real
  c_attn dispatch binds `qkv*` (`:4202`); on qwen36 `N=9216` against a
  `9x512`-row gate stack suggests out-of-bounds-clamped reads and a tuning
  shape that never ships. Also stale text: `forwardHiddenPacked:3313-3319`
  says "A hybrid cannot pack" while `packedOK` (`:3765`) allows hybrids and
  `CLAUDE.md` says they pack; `model-spec.ts:355-365` still calls
  `maxChunkCap` an unsolved quarantine while `chunk-cap-quarantine.test.ts:46-54`
  records it lifted.
- **Affected modules**: `src/zero-tvm/engine-core.ts`,
  `src/compiler/model-spec.ts`.
- **Dependencies**: None for inspection; qwen36 weights for a real probe run.
- **Expected benefit**: GEMM tuning ranks the shipped shapes; comments match
  actual hybrid packing and chunk-cap status.
- **Acceptance criteria**: Confirm or refute OOB reads by reading the probe
  call and buffer sizes; if real, add a pure/unit check for probe dimensions vs
  bound buffers and fix; correct comments in the same or separate doc commit.
- **Verification commands**: `npm run typecheck`, `npm run test`, targeted
  kernel/spec tests; real qwen36 tune output requires weights (UNRUN).
- **Hardware requirements**: None for static check/comment fixes; GPU+weights
  for measuring any performance effect.
- **Status**: `done` for the confirmed parts (commits `db5a0e1` probe selection
  + tests, `dd40216` stale-comment corrections). Verified with
  `tests/unit/chunk-gemm-probe.test.ts` 7/7 (red before helper), full suite
  green. The suspected OOB read was confirmed for pooled MoE builds: the probe
  now chooses the first layer with fitting dense qkv buffers (cAttnDim rows) or
  skips tuning.
- **Remaining uncertainty**: Real qwen36/qwen36q3 boot tuning output is UNRUN
  (no weights); the timing effect of the old wrong-shape probe on real
  hardware is unmeasured.

## ZTVM-015 — Per-role model suitability calibration

- **Priority**: P2
- **Evidence**: User question 2026-12-22 ("how do you know if that model is the
  best for it"). Validation log records one smoke task per agent; no paired
  comparison against alternative free or Go models; roster/fallback choice is
  heuristic role fit, not measured suitability.
- **Affected modules**: `docs/engineering/AGENT_ROUTING.md`,
  `docs/engineering/EXPERIMENTS.md`, optional calibration script/harness.
- **Dependencies**: Free quota for free candidates; existing Go plan for Go
  candidates; deterministic task fixtures.
- **Expected benefit**: Replace heuristic roster/fallback choices with measured
  per-role winners; detect regressions and catalog changes; justify "best"
  claims with evidence.
- **Acceptance criteria**: Fixed per-role task suite with objective checks and
  rubric (correctness, verification discipline, scope/permission compliance,
  false positives/misses, efficiency); paired runs across primary + at least
  two alternatives (free first, Go when quota exhausted); scores recorded in
  `EXPERIMENTS.md`; roster/fallback updated from results; limitations
  (sample size, variance, model updates) documented.
- **Verification commands**: Run the calibration harness (to be written) on
  the same repo snapshot; compare pass/fail and rubric scores; record actual
  model+variant per run.
- **Hardware requirements**: None for text/code tasks; GPU tasks only where
  the suite includes them and local hardware allows.
- **Status**: `in_progress` (proposed from user question 2026-12-22). Suite
  built 2026-12-22: `scripts/model-calibration.mjs`, fixtures +
  `plan.json` under `tests/fixtures/model-calibration/`,
  `tests/unit/model-calibration.test.ts`, protocol in
  `docs/engineering/MODEL_CALIBRATION.md`; unit tests green (16/16),
  end-to-end reviewer pilot passed 4/4 on `opencode-go/hy4-flash#high`.
  Round 1 (all 7 roles, 28 runs) recorded in `EXPERIMENTS.md` E-014: 22 PASS
  (including 2 free primaries), 5 free-quota errors, 1 Haiku timeout; harness
  full-path `node.exe --test` false negative fixed in `733bd0d` and the
  candidate re-ran PASS. Free-only follow-up E-017 (`5ee8b89` plan): added
  known-working free candidates to the plan; `nemotron-3.5-lightning-free`
  passed all 7 roles' tasks at $0 (21-108s each). No fallback/primary pin was
  displaced by one-task evidence; uniform `deepseek-v4.1-flash` Go fallbacks
  with per-role efforts passed 7/7 roles but carry ~2.1x (off-peak) to ~4.2x
  (peak) price versus hy4/muse and await an owner tradeoff decision
  (`MODEL_ROUTING_LOG.md`). 2026-12-25 daily-review follow-up: `plan.json`
  snapshotDate moved to 2026-12-25, architect primary synced to
  `opencode/deepseek-v4.1-flash-free#max`, and all stale `free-savant-max`
  candidates replaced by current free fallbacks; new unit test asserts every
  role's plan primary equals its `.opencode/agents/<role>.md` model pin
  (`cc857d9`).
- **Remaining uncertainty**: Statistical power with small samples (n=1 per
  role/candidate; repeat rounds needed); free-vs-Go quality comparison still
  open for quota-blocked free models; savant cross-role run not yet done;
  gpu-engineer fixture accepts either fix side; whether model outputs drift
  across catalog updates.

## ZTVM-016 — Phone rendering weight on the entrance page

- **Priority**: P1 (user-facing feedback: page was heavy on a phone)
- **Evidence**: user report; E-016 mobile Chrome baseline (390x844 DPR3,
  coarse pointer, 4x CPU throttle) showed 60fps DPR2 raymarched mascot +
  box-reflect, 5 infinite CSS animations + splash still running, blur(30px)
  fog blobs, backdrop-filter nav/panel, full-screen dust animation and
  per-event parallax.
- **Affected modules**: `src/mascot.ts`, `src/landing.ts`,
  `public/landing.css`, new tests `tests/unit/mascot-render-profile.test.ts`,
  `tests/e2e/mobile-render-weight.test.ts`.
- **Expected benefit**: phones render the static scene without per-frame blur/
  filter/animation cost; mascot capped at 30fps / DPR 1.5 and paused offscreen;
  desktop fidelity unchanged.
- **Acceptance criteria**: coarse-pointer media gets no heavy CSS effects, no
  infinite CSS animations, no splash, no pointer parallax; mascot stride <=1.5
  and ~30fps submits; desktop retains blurs/animations; e2e + unit + full
  gates green.
- **Verification commands**:
  `vitest run tests/unit/mascot-render-profile.test.ts`,
  `vitest run tests/e2e/mobile-render-weight.test.ts`,
  `vitest run tests/e2e/entrance-motion-and-mobile.test.ts`,
  `npm run typecheck && npm run test && npm run build`.
- **Hardware requirements**: local system Chrome for e2e; no GPU/weights for
  the weightless landing tests.
- **Status**: `done` (2026-12-22, commits `d2e6acf` + `694fce0`). First pass
  E-016: GPU submits 186 -> 90-91 per 3s; TaskDuration 2.283s -> 0.71-0.89s;
  style recalcs 88 -> 0; layouts 3 -> 0; infinite animations 5 -> 0; mascot
  buffer 500x600 -> 375x450; box-reflect off (also fixed invalid `none` in the
  pre-existing chat-mode rule by using `initial`). Second pass E-018: phones /
  touch / reduced-motion use pre-rendered WebP portraits generated from the
  same WGSL via `scripts/render-mascots.mjs` (`npm run render:mascots`); the
  landing page on a phone now makes **zero WebGPU adapter/device requests, zero
  queue submits, zero rAF callbacks** and TaskDuration over 3s at 4x CPU
  throttle is 0.0181s (baseline 2.283s); roster faces always use pre-rendered
  thumbs (removed hidden GPU snapshot loop); fine-pointer desktop keeps the
  live WebGPU mascot and falls back to the still portrait when WebGPU is
  absent. Gates: typecheck 0; unit 1576 tests; build 0; new e2e 3/3; existing
  entrance e2e 9/9.
- **Remaining uncertainty**: not profiled on a real phone; iOS Safari and
  low-end Android GPU behavior unmeasured; static portrait shows defaults for
  pool/context picker changes (no body/ear update on phones); standalone
  `zero-tvm.html` shares the mascot profile win but was not separately
  profiled; deploy not run yet.

## ZTVM-017 — Responsive UI/UX audit across phone/tablet/laptop/desktop

- **Priority**: P1 (user-facing layout breakage and touch UX)
- **Evidence**: owner request for an all-sizes UI/UX pass; E-019
  multi-viewport audit (landing 11 sizes + docs/share/zero-tvm at 3 sizes):
  1024x768 stage 124px wide with ENTER overlapping the roster; 1280/1366
  nameplate wrap and 107/154px stage; phone landscape window scroll on paint;
  15-27px touch targets; docs phone H1 at ~422px behind a stacked sidebar;
  chat `.app` 444px wide in a 390px viewport; tablet chat controls 15-29px.
- **Affected modules**: `public/landing.css`, `src/landing.ts`, `docs.html`,
  `zero-tvm.html`, `tests/e2e/harness.ts`, new
  `tests/e2e/responsive-layout.test.ts`.
- **Expected benefit**: every audited screen size has a usable first screen
  (nameplate + stage + verbs), no overlap or horizontal overflow, 40px touch
  targets on coarse pointers, a phone-friendly docs TOC and chat header, and
  desktop keeps its three-column scene.
- **Acceptance criteria**: no horizontal overflow; `scrollY === 0` on load;
  nameplate in viewport; stage/verbs/panel/roster don't overlap; ENTER within
  the first screen on all mobile viewports; 40px touch targets on coarse
  pointers; single-line nameplate across the roster at 1280x720; docs mobile
  TOC toggle + desktop fixed sidebar; chat header fits 390px and tablet
  controls are 40px; typecheck/unit/build/e2e green.
- **Verification commands**:
  `vitest run tests/e2e/responsive-layout.test.ts`,
  `vitest run tests/e2e/mobile-render-weight.test.ts tests/e2e/entrance-motion-and-mobile.test.ts`,
  `npm run typecheck && npm run test:unit && npm run build`.
- **Hardware requirements**: local system Chrome for e2e; weightless, no GPU
  or weights required.
- **Status**: `done` (2026-12-22, commit `621d6ce`; E-019). Post-fix: 1024x768
  stage 996x276 with no overlap; 1280x720 stage 506x217; 1366x768 stage
  550x262; docs phone H1 top 128 with 44px TOC toggle; chat phone header
  390x74 and dialog 15..375; audit small targets 0 on mobile. Gates:
  typecheck 0; e2e responsive-layout (7) + mobile-render-weight (3) +
  entrance-motion-and-mobile (9) = 19/19 (209.20s); unit 65 files / 1576
  tests; build 0.
- **Remaining uncertainty**: not checked on real phone/tablet hardware; no
  Lighthouse/axe accessibility pass; extreme short landscape heights below
  375px untested; inline docs prose links stay 20px; share.html desktop mouse
  targets unchanged; deployment not run.

## ZTVM-018 — CI deployment to Cloudflare Pages

- **Priority**: P1 (deployment automation; owner asked for parity with
  markview)
- **Evidence**: repo had `ci.yml` (five jobs) and `deploy-space.yml` (HF
  Space, `HF_TOKEN` present), but zerotvm.com deployed only from the CLI
  (`npx wrangler pages deploy dist --project-name=zerotvm --branch=main`;
  `scripts/clean-deployments.mjs` records that CLI deploys create no GitHub
  deployment records). Repo secrets had no `CF_API_TOKEN`/`CF_ACCOUNT_ID`
  (markview has both). Markview's deploy.yml exists because its Cloudflare
  git integration broke 2026-05-22.
- **Affected modules**: `.github/workflows/deploy-web.yml` (new),
  `.github/workflows/ci.yml` (e2e-lavapipe adds responsive-layout),
  `CLAUDE.md`.
- **Acceptance criteria**: green `CI` on `main` triggers a Pages deploy;
  PR/cancelled/stale/fork runs never deploy; missing CF secrets skip with a
  notice (no failure, no deploy); deploy writes `dist/release-revision.txt`
  and verifies it at https://zerotvm.com plus page markers on `/`,
  `docs.html`, `zero-tvm.html`, `share.html`; e2e-lavapipe runs
  responsive-layout.
- **Verification commands**: push to main or dispatch CI on main; inspect the
  `CI` run and `Deploy web → Cloudflare Pages` run (`gh run list -R
  abgnydn/zero-tvm`); once secrets exist, confirm
  `https://zerotvm.com/release-revision.txt` equals `git rev-parse main`.
- **Status**: `done` (2026-12-22). Workflow commits `2a41cfb` + `e85a241`
  (nits) + `ed97f2a`/`29275fb` (smoke `--location` for Pages 308 pretty-URL
  redirects). Secrets set: `CF_ACCOUNT_ID` (from dashboard URL) and
  `CF_API_TOKEN` (`cfat_…` Account API token with Pages Read + Pages Write).
  Missing-secrets skip path verified earlier (run `51022719179`). Live deploy
  verified end-to-end on the push-triggered path: CI run `51048472087`
  (after `gh run rerun --failed` cleared a transient mutation-gate `npm ci`
  timeout) → deploy run `51050299044` green (install 12s, build 4s, wrangler
  upload 20s, revision verified at 11:52:21 UTC, smoke passed attempt 1);
  `https://zerotvm.com/release-revision.txt` matched `29275fb…`, and the four
  page markers plus the UI fixes (`toc-toggle` on `/docs`, chat
  `grid-template-columns: minmax(0, 1fr)` on `/zero-tvm`) were confirmed live.
- **Remaining uncertainty**: `workers/share-signal` still deploys manually;
  one transient mutation-gate `npm ci` network timeout observed (rerun cleared
  it; no retry added); accepted race window between the final recheck and the
  wrangler upload; Pages serves canonical extensionless URLs and
  308-redirects `.html` links.

## ZTVM-019 — Chunked-prefill attention scale + page-table verification

- **Priority**: P1 (numerical-correctness verification gap named in CLAUDE.md)
- **Evidence**: CLAUDE.md known gap (`attention_prefill` 5 tokens vs shipped
  1024); `PAGING_PLAN.md` FALSE-1/FALSE-5 (one-page identity fixture;
  prefix precondition undocumented in kernel header).
- **Affected modules**: `tests/kernels/compile-qwen35.mjs`,
  `src/compiler/shaders/attention_prefill.wgsl` and
  `attention_prefill_int8.wgsl` (header comments only), docs.
- **Acceptance criteria**: 1024-token prefill chunk over multi-page shuffled
  table; bit-exact full-vs-split for every row; bit-exact sampled decode at
  page boundaries and chunk edges; identity-table negative control differs;
  passes under qwen35 and qwen38 specs; mutation proves the new test catches
  an error the old 5-token tests miss.
- **Verification commands**: `npm run test:kernels:qwen35`,
  `npm run test:kernels:qwen38` (exit 1 expected locally: 4 sg32 tests UNRUN on
  the 16-lane adapter; new tests PASS), `npm run typecheck`,
  `npm run test:unit`, `npm run build`.
- **Hardware requirements**: adapter with `shader-f16`; no weights needed;
  matrix-unit arm still hardware-blocked.
- **Status**: `done` (2026-12-23, commit `e72c517`; E-020). qwen35 26 passed /
  0 failed / 4 unrun (44.12s); qwen38 26 / 0 / 4 (65.76s); mutation check
  failed the new test with 45,027 sampled-decode mismatches while old tests
  stayed green.
- **Remaining uncertainty**: `attention_prefill_seg` still single-page
  identity; matrix-unit E5 arm and 32-lane `_sg` tests UNRUN; `validate-model`
  still ~20 tokens vs 32k; no real-weight/browser verification.

## ZTVM-020 — Packed-branch attention prefill multi-page verification

- **Priority**: P1 (numerical-correctness verification gap carried over from
  E-020/ZTVM-019)
- **Evidence**: `attention_prefill_seg` had only a 5-slot prefix on one
  identity page (`NUM_PAGES = 1`); real Kev states are hundreds of tokens long,
  can be physically shuffled, and often end mid-page. Kernel loops logical pages
  through `page_table_values` and clips the last page to `state_len`, but no
  test covered >1 page or a shuffle.
- **Affected modules**: `tests/kernels/compile-qwen35.mjs`,
  `src/compiler/shaders/attention_prefill_seg.wgsl` (header comment only), docs.
- **Acceptance criteria**: multi-page shuffled prefix (including a partial last
  page) with several packed branches; every output row bit-exact vs
  branch-by-branch `attention_prefill` over the same shuffled table;
  identity-table negative control differs; one-segment control differs; passes
  under qwen35 and qwen38 specs; mutation proves the new test catches an error
  the old single-page test misses.
- **Verification commands**: `npm run test:kernels:qwen35`,
  `npm run test:kernels:qwen38` (exit 1 expected locally: 4 sg32 tests UNRUN on
  the 16-lane adapter; new test PASS), `npm run typecheck`,
  `npm run test:unit`, `npm run build`.
- **Hardware requirements**: adapter with `shader-f16`; no weights needed;
  matrix-unit arm still hardware-blocked.
- **Status**: `done` (2026-12-23, commit `45618d1`; E-021). qwen35 27 passed /
  0 failed / 4 unrun (44.87s); qwen38 27 / 0 / 4 (65.52s); mutation check
  failed the paged test with 57,278 mismatches while old tests stayed green.
- **Remaining uncertainty**: matrix-unit E5 arm and 32-lane `_sg` tests UNRUN;
  no real-weight/browser or end-to-end Kev run; `validate-model` still ~20
  tokens vs 32k.

## ZTVM-021 — KV page-table writers + llama32 full-model paging gate

- **Priority**: P1 (inference correctness: page-table permuted writes corrupted
  KV silently; blocks Phase 3 allocator)
- **Evidence**: `PAGING_PLAN.md` §2.2; all eight writers computed
  `position / PAGE_SIZE`; pre-fix `paging-test.mjs llama32` gave `max|Δ|`
  9.55–10.4 with all 128,256 logits differing.
- **Affected modules**: `kv_append.wgsl`, `qk_norm_rope_append.wgsl`,
  `kv_quantize_int8.wgsl`, `qkv_fused.wgsl`, `qkv_fused_sg.wgsl`,
  `qkv_fused_sg_vec4.wgsl`, `qkv_fused_tiled_sg.wgsl`,
  `qkv_fused_tiled2sg.wgsl`, `src/zero-tvm/engine-core.ts`,
  `model-smoke.html`, `scripts/paging-test.mjs`, `tests/kernels/*`, docs.
- **Acceptance criteria**: every writer resolves `page_table_values` and keeps
  `slot` from the logical position; engine binds `B.pageValues` at all decode
  and chunk writer sites; shuffled-table kernel tests for each writer; pre-fix
  `paging-test` falsifier fails and post-fix passes with `max|Δ| = 0` for
  scalar, shipped and int8KV; mutation of a writer turns tests red.
- **Verification commands**: `node scripts/paging-test.mjs llama32`,
  `npm run test:kernels`, `npm run test:kernels:qwen`,
  `npm run test:kernels:qwen35`, `npm run test:kernels:qwen38`,
  `node scripts/chunk-prefill-test.mjs llama32`,
  `vitest run tests/e2e/llama32.test.ts`, `npm run typecheck`,
  `npm run test:unit`, `npm run build`.
- **Hardware requirements**: GPU with f16; llama32 mirror (~0.7 GB, public
  mlx-community mirror) for full-model gates; 32-lane subgroups for `_sg`
  variants (UNRUN here).
- **Status**: `done` (2026-12-23, E-022). Pre-fix paging-test max|Δ| 9.55–10.4;
  post-fix 12/12 PASS max|Δ| 0.00; test:kernels 33/33, qwen 18/18, qwen35/38
  27/0/4 unrun; chunk-prefill llama32 token-identical; llama32 e2e PASS;
  mutation teeth confirmed; typecheck/unit(1576)/build green.
- **Remaining uncertainty**: `_sg` qkv_fused variants runtime UNRUN on 16-lane
  adapter; no qwen3/Phi-3 weights so qk_norm_rope_append/qkv_fused* full-model
  UNRUN; MLA flat (Phase 4); engine table still identity until Phase 3.

## ZTVM-022 — qk-norm page-table full-model coverage + embed e2e fixture

- **Priority**: P1 (closes the qkNorm writer end-to-end gap left by ZTVM-021;
  fixes a wrong-inputs test fixture unlocked by the local embed mirror)
- **Evidence**: E-022 limit (qk_norm_rope_append kernel-only); paging-test had
  no mode selecting `fuseQkNorm`; `tests/e2e/embed.test.ts` prompt ids decoded
  to gibberish near-collinear prompts (cosine 0.9994 > 0.99 assertion).
- **Affected modules**: `scripts/paging-test.mjs`, `tests/e2e/embed.test.ts`,
  docs; gitignored mirror `.weights-local/Qwen3-Embedding-0.6B-4bit-DWQ`.
- **Acceptance criteria**: `fuseqk` mode actually builds `fuseqk=on` engines;
  `paging-test embed` bit-identical (`max|Δ| = 0`) across scalar/shipped/fuseqk/
  int8KV; mutation of `qk_norm_rope_append` fails only fuseqk arms + kernel
  test; embed e2e passes with meaningful prompts and unchanged assertions;
  llama32 paging still passes with the new mode.
- **Verification commands**: `node scripts/paging-test.mjs embed`,
  `node scripts/paging-test.mjs llama32`, `npm run test:kernels:qwen`,
  `vitest run tests/e2e/embed.test.ts`, `npm run typecheck`,
  `npm run test:unit`, `npm run build`.
- **Hardware requirements**: GPU with f16; embed mirror (~0.33 GB public
  mlx-community); 32-lane subgroups still not needed for the qk-norm scalar
  writer.
- **Status**: `done` (2026-12-23, E-023). embed paging 16/16 PASS max|Δ| 0.00
  (0/151,669 differ); llama32 paging 16/16 PASS; mutation failed kernel test
  (2.31, 1024 V mismatches) and fuseqk reverse 11.5 / rotate 16.6; embed e2e
  PASS 1/1 (18.95s, fixed cosine -0.05995); typecheck/unit(1576)/build green.
- **Remaining uncertainty**: `qkv_fused*` full-model page-table still UNRUN
  (llama32/embed are affine; no Phi-3/MLC weights); 32-lane `_sg` variants
  runtime UNRUN; MLA Phase 4; engine table still identity until Phase 3.

## ZTVM-023 — PAGING_PLAN Phase 3.1 + 3.2: pool capacity split + page-column allocator

- **Priority**: P1 (Phase 3 foundation now that readers and writers honour the
  page table)
- **Evidence**: `docs/PAGING_PLAN.md` §3.1/§3.2; `maxPages` used for both
  buffer capacity and sequence ceiling; no column allocator existed.
- **Affected modules**: `model-spec.ts`, `engine-core.ts`, `compiler.ts`,
  `shader-prelude.ts`, `model-registry.ts`, `chat-flow.ts`, `loading-ui.ts`,
  new `src/zero-tvm/page-column-pool.ts`, `tests/unit/{pool-pages,
  page-column-pool,engine-ownership,kv-budget,stage-state-scope}.test.ts`,
  `tests/kernels/mlx-repack.mjs`, docs.
- **Acceptance criteria**: `poolPages >= maxPages` derived and validated
  (MLA equality); `maxContext` stays `maxPages × pageSize`; allocations/table/
  uniforms sized by `poolPages`; `specWithCtx` policy tested; allocator with
  free/cold/referenced partition, separate liveRefs/pooled, pin/evict rules,
  double-release throw, null on exhaustion, chainHash lifecycle; seeded
  property test ≥10k ops checks after every op and teardown returns all
  columns free; deleting pinned check goes red within a few hundred ops.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`,
  `npm run build`, `npm run test:kernels`, `npm run test:kernels:qwen`,
  `npm run test:kernels:qwen35`, `npm run test:kernels:qwen38`,
  `node scripts/paging-test.mjs llama32`,
  `node scripts/chunk-prefill-test.mjs llama32`.
- **Hardware requirements**: none for the new unit tests; GPU only for the
  regression runs above.
- **Status**: `done` (2026-12-23, commits `161da8d` + `9dfe0b6`; E-024).
  typecheck 0; unit 1593/1593; build 0; kernels 33/33 (25 skipped); qwen
  18/18; qwen35/qwen38 27/0/4 unrun; paging llama32 16/16 max|Δ| 0.00; chunk
  llama32 identical; allocator property test 3 seeds, pinned mutation failed
  at steps 268/228/86.
- **Remaining uncertainty**: allocator not wired into engine yet — per-sequence
  page tables (3.3), attach/tail COW (3.4), eviction (3.5); engine table still
  identity; no shipped spec sets poolPages > maxPages; MLA pooling blocked on
  Phase 4.

## ZTVM-024 — PAGING_PLAN Phase 3.3: per-sequence page table written at allocation

- **Priority**: P1 (next Phase 3 step; removes the identity-table assumption
  before attach/COW and eviction).
- **Evidence**: `docs/PAGING_PLAN.md` §3.3; engine boot filled `pageValues`
  with the identity and never consulted `page-column-pool.ts`.
- **Affected modules**: new `src/zero-tvm/sequence-page-table.ts`,
  `src/zero-tvm/page-column-pool.ts`, `src/zero-tvm/engine-core.ts`,
  `model-smoke.html`, `scripts/paging-test.mjs`,
  `scripts/kv-export-test.mjs`, new `tests/unit/sequence-page-table.test.ts`,
  `tests/unit/{page-column-pool,engine-ownership}.test.ts`, docs.
- **Dependencies**: ZTVM-021 (writers/readers honour the table), ZTVM-023
  (poolPages split + allocator).
- **Acceptance criteria**: logical pages mapped lazily from the pool in
  logical order; new `pageValues` entries written one 4-byte `writeBuffer` per
  new page before the submit that first touches it (per-token and chunk paths;
  packed chunks read only mapped prefix pages); `nnzPages` checked against the
  table (equality on monotonic first pass, ≤ on replays); replay maps nothing
  new; exhaustion is atomic/refused; `exportKV`/`importKV` gather/scatter
  through `columnOf` keeping logical-page snapshot order; MLA refused;
  `DeferredReleases` gate unit-tested (free not reusable until completion
  through the submits that could read it); reverse allocation (descending
  pool) produces a verified non-identity GPU table with bit-identical logits
  and identical greedy tokens; reuse `max|Δ| = 0`.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`,
  `npm run build`, `npm run test:kernels`,
  `node scripts/paging-test.mjs llama32`, `node scripts/paging-test.mjs embed`,
  `node scripts/chunk-prefill-test.mjs llama32`,
  `node scripts/kv-export-test.mjs llama32 [--int8] [--reverse]`,
  `node scripts/kv-pool-test.mjs llama32`,
  `vitest run tests/e2e/llama32.test.ts`.
- **Hardware requirements**: GPU + weights for browser gates (llama32/embed
  mirrors primed locally); none for the unit tests.
- **Status**: `done` (2026-12-23; E-025). typecheck 0; unit 1612/1612 (68
  files); build 0; kernels 33/33 (25 skipped); paging llama32+embed all PASS
  (permutations/alloc-order/reuse, max|Δ| 0.00); export round trips default/
  int8/reverse/int8+reverse PASS; kv-pool llama32 PASS; chunk-prefill
  token-identical; e2e llama32 PASS. Mutations: DeferredReleases gate (3 unit
  fails), ignored pageColumnOrder (paging-test FAILs), export ignoring
  columnOf (export `--reverse` diverges at token 0).
- **Remaining uncertainty**: phi3/qwen3/qwen35 checkpoints, real-weight
  hybrid/MoE paths, `poolPages > maxPages` on a real GPU, 8-bit weights,
  32-lane subgroups and MLA engines are UNRUN locally; snapshot edge cases
  (`tokens = 0`, non-page-aligned hybrid under descending allocation, import
  into an adopted non-monotonic table) are statically audited only;
  `DeferredReleases` has no engine call site until 3.4/3.5; attach/tail COW
  and eviction (3.4–3.6) remain.

## ZTVM-025 — landing value proposition above the fold on load

- **Priority**: P2 (product feedback after the mobile improvements: page
  works with zero lag, but a newcomer saw no product statement above the
  fold).
- **Evidence**: `src/landing.ts` rendered no product copy above the fold;
  splash sub-line was desktop-first-visit-only for 2.6 s and `aria-hidden`;
  phones skipped the splash; root reserved a second nav-height of dead top
  padding.
- **Affected modules**: `src/landing.ts`, `public/landing.css`,
  `tests/e2e/responsive-layout.test.ts`, docs.
- **Dependencies**: none.
- **Acceptance criteria**: a persistent, semantic header with the value
  proposition is visible above the fold at load on phone portrait, landscape
  phone, tablet and desktop (including a first desktop visit after the
  splash clears); it is the page's single visible h1; it never overlaps the
  nav, nameplate, stage or ENTER; ENTER stays above the fold at all existing
  test viewports (panel bottom check at 360x740/667x375/844x390 included);
  the header is hidden in `cs-chatting`, `cs-deciding`, `cs-swarm`; the no-JS
  path is unchanged.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`,
  `npm run build`,
  `vitest run tests/e2e/responsive-layout.test.ts tests/e2e/entrance-motion-and-mobile.test.ts tests/e2e/mobile-render-weight.test.ts tests/e2e/gate.test.ts tests/e2e/boot-card-fits-the-panel.test.ts`.
- **Hardware requirements**: none beyond system Chrome for e2e.
- **Status**: `done` (2026-12-23; E-026). Header copy: "Run an LLM in your
  browser tab." / "Hand-written WGSL kernels, no ML framework — weights
  download once, then tokens stay on your GPU." Geometry verified at 390x844,
  360x740, 844x390, 667x375, 740x360, 768x1024, 1280x720, 1440x900 (header
  fully within first viewport, no overlaps; ENTER and OPEN A ROOM within fold
  at phone landscape heights too). e2e: responsive-layout 8/8,
  entrance+mobile-render 12/12, gate+boot 6/6; mutation hiding `.cs-value`
  failed the new checks.
- **Remaining uncertainty**: real iOS/Android devices not profiled; no-JS
  fallback still lacks a static value line; copy wording is a product choice
  that may want an owner pass.

## ZTVM-026 — PAGING_PLAN Phase 3.4: resident attach + tail-page COW

- **Priority**: P0/P1 (inference-first paging plan; shared prefixes are the
  resident pool's building block for branching/interleaved turns).
- **Affected modules**: `src/zero-tvm/sequence-page-table.ts`,
  `src/zero-tvm/engine-core.ts`, `tests/unit/sequence-page-table.test.ts`,
  `model-smoke.html`, `scripts/attach-test.mjs`, docs.
- **Status**: `done` for pure-attention whole-model engines (2026-12-23;
  E-027). Full pages shared by reference (`pool.retain`), partial tail page
  copied on write into a fresh private column per KV buffer (and int8 scales)
  through one scratch page; page table entries published before the next
  submit; detached frees routed through `DeferredReleases` after
  `onSubmittedWorkDone`. Guard refuses any rewrite below the attached boundary.
- **Verification commands**:
  `npm run typecheck`, `npm run test:unit`, `npm run build`,
  `node --experimental-strip-types scripts/attach-test.mjs llama32 [--descending]`,
  `node --experimental-strip-types scripts/paging-test.mjs llama32`,
  `node --experimental-strip-types scripts/kv-export-test.mjs llama32 --reverse`.
- **Hardware**: local Chrome/WebGPU + llama32 weights (mirrored).
- **Review / mutations**: independent reviewer (`opencode/hy4-flash-free#high`)
  approved with nits (all fixed: COW-failure rollback, chunk-prefill floor
  guard gate + M4 mutation, stale diagnostic resets, `prefixReuse: false`
  refused); M1–M4 all red then restored green. Gate also covers a divergent
  chunked `generatePipelined` rewind refused by `chunkPrefill.record`.
- **Remaining uncertainty / UNRUN**: phi3/qwen3/qwen35/embed; hybrid GDN blob
  attach (refused); MLA; 32-lane/matrix variants; `poolPages > maxPages`
  pressure; §3.5 eviction + §3.6 decoy; entry cold/storage ownership move on
  in-place extension deferred to the live-entry/eviction slice.

## ZTVM-027 — PAGING_PLAN Phase 3.5: resident entry registry + eviction policy

- **Priority**: P1 (inference-first paging plan; eviction is what makes a
  multi-entry resident pool safe at capacity).
- **Affected modules**: `src/zero-tvm/resident-entry-pool.ts` (new),
  `src/zero-tvm/page-column-pool.ts` (`setReclaimer`),
  `tests/unit/resident-entry-pool.test.ts`, docs.
- **Status**: `done` for the policy + allocator layer (2026-12-23; E-028).
  `ResidentEntryPool` registers entries (pooled entry-owned columns only;
  unpooled sequence columns refused), tracks last-attach ticks, truncates
  tail-first into page-aligned prefixes (floor 4), reclaims up to `needed`
  columns on demand with cost-aware victim order (fewest reclaimable tail
  pages, last-attach LRU tie-break); never frees external-live-ref or pinned
  columns (stops, no holes). `PageColumnPool.alloc()` calls the installed
  reclaimer only after free + cold are exhausted and returns null if it cannot
  free anything; the reclaimer slot is exclusive (`setReclaimer` throws on a
  different installed hook), `clearReclaimer(fn)` removes only its own,
  `ResidentEntryPool.dispose()` clears it (idempotent), and a nested `alloc()`
  from inside the reclaimer returns null instead of recursing.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`
  (1629/1629; 12 new eviction tests), `npm run build`,
  `node --experimental-strip-types scripts/paging-test.mjs llama32`,
  `node --experimental-strip-types scripts/attach-test.mjs llama32`.
- **Mutations**: M5 plain LRU victim order red (1 failed — large-entry test);
  M6 floor off-by-one red (3 failed); restored green. Independent reviewer
  (`opencode/hy4-flash-free#high`): approve with nits, all addressed;
  typecheck/unit/build/paging-test/attach-test re-run green.
- **Remaining uncertainty / UNRUN**: engine-level registry + attach-by-id is
  not wired (no engine path registers entries / triggers eviction yet);
  eviction frees synchronously, so engine wiring must route frees through
  DeferredReleases after GPU completion; cross-entry shared columns refused
  at registration; §3.6 decoy; prior checkpoint/hybrid/MLA/subgroup-matrix
  UNRUN set unchanged.

## ZTVM-028 — PAGING_PLAN Phase 3.6: chain-hash resident lookup + decoy gate + engine registry wiring

- **Priority**: P1 (inference-first paging plan; the decoy is the proof the
  pool refuses a divergent prefix, and engine wiring makes the registry usable).
- **Affected modules**: `src/zero-tvm/resident-prefix-index.ts` (new),
  `src/zero-tvm/resident-entry-pool.ts` (`release` sink + `unmarkPooled`),
  `src/zero-tvm/page-column-pool.ts` (`unmarkPooled`),
  `src/zero-tvm/engine-core.ts` (registry/lookup/attach + touch +
  readResidentRegistry seam + detach drain), `model-smoke.html`
  (`__decoyCheck`), `scripts/decoy-test.mjs` (new),
  `tests/unit/resident-prefix-index.test.ts` (new),
  `tests/unit/resident-entry-pool.test.ts`, docs.
- **Status**: `done` for chain-hash lookup + decoy + overlap + engine wiring
  (2026-12-23; E-029). Manifest rebuilt per lookup (truncation reflected same
  tick); walk stops at first miss; exact-id + chain-hash proof; page-aligned
  only; multiple owners → first registered. Registry `release` sink unmarks
  pooled ownership (`unmarkPooled`) and routes eviction frees through
  `DeferredReleases` (stale re-registration refused while pending);
  `attachResidentPrefix` touches the entry for last-attach LRU and leaves one
  token; `detach()` drains pending eviction releases.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`
  (1634/1634; 70 files), `npm run build`,
  `node --experimental-strip-types scripts/decoy-test.mjs llama32` (15 checks),
  `node --experimental-strip-types scripts/attach-test.mjs llama32`,
  `node --experimental-strip-types scripts/paging-test.mjs llama32`.
- **Measured (llama32, pageSize 16, variants SCALAR_VARIANTS + subgroups/
  matmul/splitK)**: D 1000 tokens = 63 pages; B changed at token 900 +
  4-token suffix → lookup 56 blocks = 896 tokens; attach/reuse startPos 896;
  pooled vs fresh max|Δ| 0.00e+0 (0/128256 differ); forged-leak teeth arm
  startPos 1000, max|Δ| 8.86e-3 (128248/128256 differ); attach touch lastUsed
  1 -> 2; 16-token prompt attach null, 17-token prompt attach 1 block/16
  tokens; 0 GPU errors. Overlap (headless): 56 shared full pages physically
  aliased refcount 2, partials private, counts `{free:2, cold:0,
  referenced:58}` on cap 60.
- **Mutations**: M7 ignore walk boundary red (unit 62 vs 56 blocks; decoy gate
  6 checks incl. pooled max|Δ| 8.86e-3); M8 ignore release sink red (sink test
  `[]` vs `[[5]]`); restored. Independent reviewer
  (`opencode/hy4-flash-free#high`): approve with nits; addressed — attach
  touches entry, unmarkPooled closes stale re-register window, MLA
  explicit-root + lookup-vs-refuse wording, stale comments/pageSize header,
  variant-set caveat, decoy touch + clamp checks.
- **Remaining uncertainty / UNRUN**: GPU capacity-pressure eviction not
  exercised (llama32 poolPages 2048; sink pinned headlessly); automatic attach
  in chat/generation loop not wired; prior checkpoint/hybrid/MoE/GDN-blob/
  MLA/subgroup-matrix UNRUN set unchanged.

## ZTVM-029 — PAGING_PLAN Phase 3.7: engine capacity-pressure headroom + completion-confirmed eviction

- **Priority**: P1 (closes §3.6's UNRUN item; without it a full resident pool
  throws mid-prefill even when idle entries have reclaimable tail pages).
- **Affected modules**: `src/zero-tvm/engine-core.ts`, `model-smoke.html`
  (`__capacityCheck`), `scripts/capacity-test.mjs` (new), docs.
- **Status**: `done` (2026-12-23; E-030). `submitEncoder` returns the
  DeferredReleases ordinal; `awaitGpuCompletion()` confirms completion and
  calls `noteCompleted(through)`; `ensurePoolHeadroom(pagesNeeded)` awaits
  completion, reclaims deficit via the registry (frees unmarked pooled → sink),
  awaits completion so pending frees become FREE, repeats until headroom or no
  victim. `generatePipelined` secures prompt-page headroom before prefill and
  per decode page crossing; `decodeToken` before `writeStepState`.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`
  (1634/1634), `npm run build`,
  `node --experimental-strip-types scripts/capacity-test.mjs llama32`,
  `node --experimental-strip-types scripts/decoy-test.mjs llama32`,
  `node --experimental-strip-types scripts/attach-test.mjs llama32`,
  `node --experimental-strip-types scripts/paging-test.mjs llama32`.
- **Measured (llama32, ctx 256 → poolPages 16 × pageSize 16, chunkedPrefill
  off)**: entries V6 + M4 + F6 fill the pool; prompt 97t/7pg (M 64t + 33);
  lookup/attach M 4 blocks/64 tokens (refs 2, pooled); generatePipelined
  17 tokens (last chained step pos 112) evicts V 6→4 (floor), F 6→5 at
  prefill and F 5→4 at the decode crossing, M intact; pending 0; tokens equal
  control `[37668×17]`; after generate 16 referenced/8 mapped; detach frees
  only 4 private pages → free 4 / referenced 12 / pending 0; registry
  V4 M4 F4. Blocking arm: G 6pg + 192-token/12-page forwardLogits → G 6→4,
  mapped 12, pending 0, logits equal control max|Δ| 0.00e+0, argmax 3715;
  0 GPU errors.
- **Mutations**: M9 disable registry reclaim red ("pool exhausted at logical
  page 4"); M10 drop noteCompleted red at same allocation; restored
  byte-identical. Independent reviewer (`opencode/hy4-flash-free#high`):
  approve with nits; addressed — comments tightened, gate extended with
  decode-crossing + blocking-arm coverage.
- **Remaining uncertainty / UNRUN**: hybrid/GDN rewind under pressure,
  MoE/other checkpoints, MLA, 32-lane/matrix variant stress, chunked prefill
  under pressure, automatic attach in chat/generation loop.

## ZTVM-030 — Phone value header stale-cache fix + Swarm/Docs nav alignment

- **Priority**: P1 (user-facing landing regression report).
- **Affected modules**: `public/_headers`, `public/swarm.css`, `index.html`,
  `share.html`, `tests/e2e/responsive-layout.test.ts`, docs.
- **Status**: `done` (2026-12-23; E-031). Live site was verified correct for the
  value header on phone viewports (390×844 top 75px, 360×740 top 75px,
  landscape headline top 63px); stale unhashed `/landing.css` (max-age 14400)
  explained the phone miss. `_headers` now revalidates unhashed root assets
  (honored on `*.pages.dev`; the custom domain rewrites CSS to the zone 4h
  Browser Cache TTL, so `?v=20261223` in HTML is the actual cache-buster and
  must be bumped when landing.css changes). Nav alignment fixed: swarm.css
  mobile rule uses `inline-flex; align-items:center`, restoring the touch
  rule's centring (Swarm y=12 → aligned with Docs; live post-deploy both
  y=21.656).
- **Verification commands**: `npm run typecheck`,
  `node node_modules/vitest/vitest.mjs run tests/e2e/responsive-layout.test.ts`,
  live headless phone probe against `https://zerotvm.com/`.
- **Mutations**: revert swarm.css rule to `display:inline` → responsive-layout
  nav assertion fails (1 failed | 7 passed); restored byte-identical.
- **Remaining uncertainty**: phones holding pre-fix cached CSS need one reload;
  live probe covers Chromium emulation, not iOS Safari.

## ZTVM-031 — PAGING_PLAN Phase 3.8: shared-prefix child entries (capture while attached)

- **Priority**: P1 (Phase 3 branching/interleaved prefixes; entries can now
  grow/share a parent prefix instead of refused capture or duplicated copy).
- **Affected modules**: `src/zero-tvm/engine-core.ts`,
  `src/zero-tvm/resident-entry-pool.ts`, `model-smoke.html` (`__shareCheck`),
  `scripts/share-entry-test.mjs` (new), `scripts/attach-test.mjs`,
  `tests/unit/resident-entry-pool.test.ts`,
  `tests/unit/resident-prefix-index.test.ts`, docs.
- **Status**: `done` (2026-12-23; E-032). `captureEntry()` on an attached
  sequence produces a child entry sharing prefix columns (refs 2) with private
  suffix columns (refs 1), clearing `attachedFloor`. Registry tracks
  `ownersByColumn` sets, accepts shared columns only when the incoming entry
  brings its own live reference (`refs >= owners + 1`), and eviction drops only
  columns with sole owner = victim, refs 1, unpinned (`privateTail` victim
  order); shared columns are never dropped or unmarked. Lookup picks the child
  for longer prompts, parent for its own prefix.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`
  (1638/1638), `npm run build`,
  `node --experimental-strip-types scripts/share-entry-test.mjs llama32`,
  `node --experimental-strip-types scripts/attach-test.mjs llama32`,
  `node --experimental-strip-types scripts/decoy-test.mjs llama32`,
  `node --experimental-strip-types scripts/capacity-test.mjs llama32`,
  `node --experimental-strip-types scripts/paging-test.mjs llama32`.
- **Measured (llama32)**: E1 4pg/64t → attach 97t + gen 4 tokens → capture
  while attached → E2 100t/7pg shared `[0,1,2,3]` + private `[4,5,6]`, refs
  `[2,2,2,2,1,1,1]` pooled, maps 7→0; promptB 109t → E2 6 blocks/96t startPos
  96, pooled vs fresh max|Δ| 0.00e+0 (0/128256); short prompt 73t → E1 4
  blocks startPos 64; entries-only pool referenced 7/free 2041/pending 0;
  0 GPU errors.
- **Mutations**: M11 drop shared-ref check red (unit); M12 omit attachedFloor
  reset red (share gate); restored byte-identical.
- **Remaining uncertainty / UNRUN**: shared-prefix chain eviction under real
  GPU capacity pressure (headless only), hybrid/GDN blob attach, MoE/other
  checkpoints, MLA, automatic chat/agent attach, whole-entry removal.

## ZTVM-032 — PAGING_PLAN Phase 3.9: whole-entry removal (`unregister`)

- **Priority**: P1 (entry lifecycle; bounded pools and automatic integration
  need entries to leave the registry, not only shrink to the floor).
- **Affected modules**: `src/zero-tvm/resident-entry-pool.ts`
  (`unregister`), `src/zero-tvm/engine-core.ts` (`unregisterResidentEntry`),
  `model-smoke.html` `__shareCheck`, `scripts/share-entry-test.mjs`,
  `tests/unit/resident-entry-pool.test.ts`, docs.
- **Status**: `done` (2026-12-23; E-033). `unregister(id)` removes an entry and
  releases its own refs: shared columns stay pooled for remaining owners and
  drop only this ref; sole-owner columns clear pooled (attached sequence refs
  keep the column referenced); a sole owner's last live reference goes to the
  release sink when present (after GPU completion), else FREE.
  `unregisterResidentEntry(id): Promise<void>` wraps it and awaits completion
  when pending releases were queued. Unknown id throws; MLA/stages/hybrids
  refused.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`
  (1641/1641), `npm run build`,
  `node --experimental-strip-types scripts/share-entry-test.mjs llama32`
  (16 checks), `scripts/{attach,decoy,capacity,paging}-test.mjs llama32`.
- **Measured (llama32 share gate)**: unregister E1 → E2 columns refs [1×7]
  pooled, referenced 7/free 2041/pending 0, registry E2:7pg; unregister E2 →
  `{free:2048,cold:0,referenced:0}` pending 0, registry empty, lookup null/0;
  0 GPU errors.
- **Mutations**: M13 unregister ignores deferred sink → release-sink unit test
  red; restored green.
- **Remaining uncertainty / UNRUN**: unregister while other entries/sequences
  share columns under GPU capacity pressure, hybrid/GDN blob attach, MoE/other
  checkpoints, MLA, automatic chat/agent integration.

## ZTVM-033 — PAGING_PLAN Phase 3.10: shared-prefix chain + unregister under GPU capacity pressure

- **Priority**: P1 (closes the §3.8/§3.9 UNRUN item before automatic
  integration).
- **Affected modules**: `model-smoke.html` (`__chainPressureCheck`),
  `scripts/chain-pressure-test.mjs` (new), docs.
- **Status**: `done` (2026-12-24; E-034). New 23-check gate on small-pool
  llama32 (ctx 256 → 16 pages × 16 tokens): E1 4pg → child E2 7pg (4 shared +
  3 private) → filler X 6pg → attach E2 (6 blocks/96t) → generate 65 evicts
  E2 7→6 then X 6→5 (shared prefix intact; tokens equal no-entry control;
  shared/child-private page bytes diff 0) → unregister E1 while attached
  (shared refs 3→2 stay pooled; lookup serves E2) → detach + re-attach E2
  with E1 gone (refs 2 pooled, mapped 6) → unregister E2 while attached
  (refs 1 unpooled, still referenced, pending 0; registry X only; lookup
  miss) → continuation startPos 96 crosses page 11 (X 5→4; logits equal
  from-zero control max|Δ| 0, 0/128256) → detach (X 4 referenced / free 12 /
  pending 0) → unregister X (all 16 free, pending 0, registry empty) → fresh
  forwardLogits maps 5 unpooled pages from the full pool. No production code
  changed.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`,
  `npm run build`,
  `node --experimental-strip-types scripts/chain-pressure-test.mjs llama32`,
  `scripts/{share-entry,attach,decoy,capacity,paging}-test.mjs llama32`.
- **Measured (llama32)**: 23 checks PASS, 0 GPU errors; see E-034.
- **Mutations**: M14 unregister skips the entry's release when refs > 1 →
  gate fails 4 checks; restored green.
- **Review**: independent reviewer `opencode-go/hy4-flash#high` (free primary
  quota error, Go fallback) approve with nits; all addressed.
- **Remaining uncertainty / UNRUN**: hybrid/GDN blob attach, MoE/other
  checkpoints, MLA, chunked prefill under pressure, LRU tie-break at GPU gate,
  automatic chat/agent integration.

## ZTVM-034 — PAGING_PLAN Phase 3.11: automatic branch retention + resident switching (`autoBranch`)

- **Priority**: P1 (the Phase 3 branching win: agent retries/redirections
  previously rewrote and destroyed the discarded branch).
- **Affected modules**: new `src/zero-tvm/auto-branch.ts`,
  `src/zero-tvm/engine-core.ts`, `src/zero-tvm/agent-host.ts`,
  `model-smoke.html` (`__autoBranchCheck`), new `scripts/auto-branch-test.mjs`,
  new `tests/unit/auto-branch.test.ts`, docs.
- **Status**: `done` (2026-12-25; E-035). `planAutoBranch` +
  `pickAutoBranchVictim` + `AUTO_BRANCH_MAX_ENTRIES = 4`. `autoBranch` option
  active only for whole-model pure-attention engines with `prefixReuse` and a
  page table. `generatePipelined` captures the current absorbed prefix when a
  divergence would overwrite ≥ one page (clean whole-prefix map, not already
  represented) or when escaping an attached floor; registers `auto:<n>`,
  evicts LRU auto entries beyond 4; or detaches when not capturing; then
  re-attempts `attachResidentPrefix` and starts prefill at the attached
  boundary. Also switches without capture when a resident entry proves a
  longer page-aligned prefix than in-place reuse. `unregisterResidentEntry`
  deletes the auto id; cap pass prunes stale ids; `lastPrefill.autoBranch`
  records `{reason, captured, attached}`; `getLastPrefill()` interface widened;
  `readResidentRegistry()` rows include `columns`. `agent-host` enables it
  (`?branch=0` opts out). Gate: 29 checks across per-token and chunked arms.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`,
  `npm run build`,
  `node --experimental-strip-types scripts/auto-branch-test.mjs llama32`,
  `scripts/{paging,attach,decoy,capacity,share-entry,chain-pressure}-test.mjs llama32`,
  `node scripts/chunk-prefill-test.mjs llama32`,
  `node --experimental-strip-types scripts/kv-export-test.mjs llama32 --reverse`.
- **Measured (llama32)**: 29 checks PASS, 0 GPU errors; see E-035.
- **Mutations**: M15 planner retain=false → unit red + gate 18 FAILs; M16 skip
  cap eviction → gate 4 FAILs; M17 drop stale auto-id prune → gate 2 FAILs;
  restored green.
- **Review**: independent reviewer `opencode-go/hy4-flash#high` (free primary
  quota error, Go fallback) approve with nits; all addressed.
- **Remaining uncertainty / UNRUN**: autoBranch under capacity pressure, int8
  KV, hybrid/GDN/MoE/MLA no-op paths (inspection only), agent-host poolSave on
  attached sequences + poolTryRestore into auto-branch engine, byte-level KV
  diff, prompts beyond ~120t, chat-page wiring (closed in ZTVM-036);
  `agent-server-test.mjs` model-name mismatch fixed in `0545b66` (19 PASS).

## ZTVM-035 — PAGING_PLAN Phase 3.12: autoBranch under capacity pressure, int8 KV and export/import

- **Priority**: P1 (closes the §3.11 UNRUN items before relying on autoBranch
  in agent-host).
- **Affected modules**: `model-smoke.html` (`__autoBranchCheck` int8KV support,
  `__autoBranchPressureCheck`, `__autoBranchPoolCheck`),
  `scripts/auto-branch-test.mjs` (4 arms), new
  `scripts/auto-branch-stress-test.mjs`, docs. Verification only — no
  production code changed.
- **Status**: `done` (2026-12-25; E-036). Pressure arm (ctx 256 → 16 pages):
  D prefill needs 3 pages with 1 free → ensurePoolHeadroom reclaim(2) trims
  currently attached auto:1 7→6pg/96t then auto:3 8→7pg/112t; D maps 7 and
  pool is full 16 referenced/0 free; E captures auto:5 (5>4) evicts LRU
  auto:2 (B), frees its 3 private cols and reuses them after attaching auto:1
  4 blocks; registry [auto:1:6pg/96t, auto:3:7pg/112t, auto:4:7pg/103t,
  auto:5:7pg/103t], union 16, tokens = controls. Pool arm (ctx 1024 → 64
  pages, arm ascending + descending columns): exportKV while attached returns
  tokens 103/layers 16; importKV true → 7 mapped/7 referenced/57 free;
  continuation reuses 103, tokens = control, mapped 8/8 referenced/56 free;
  divergent C captures continuation as auto:1 8pg/115t, attaches 64t, tokens
  = control, 11 referenced/53 free. int8 KV: all §3.11 assertions pass on
  per-token and chunked arms.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`,
  `npm run build`,
  `node --experimental-strip-types scripts/auto-branch-test.mjs llama32`,
  `node --experimental-strip-types scripts/auto-branch-stress-test.mjs llama32`,
  `scripts/{decoy,capacity,share-entry}-test.mjs llama32`.
- **Measured (llama32)**: auto-branch-test 57 checks, stress-test 18 checks,
  0 GPU errors; see E-036.
- **Mutations**: M18 exportKV refuses attached (`attachedFloor > 0`) → stress
  gate 8 FAILs (4 per order); restored green. §3.11 M15–M17 unchanged.
- **Review**: independent reviewer `opencode-go/hy4-flash#high` (free primary
  quota error, Go fallback) approve with nits; all addressed.
- **Remaining uncertainty / UNRUN**: hybrid/GDN/MoE/MLA no-op paths
  (inspection only), byte-level KV diff vs control (closed in ZTVM-037),
  prompts beyond ~120t, chat-page wiring (closed in ZTVM-036), OPFS
  poolSave/poolTryRestore fingerprint end-to-end (closed in ZTVM-037),
  autoBranch under pressure with int8 KV (closed in ZTVM-037).

## ZTVM-036 — PAGING_PLAN Phase 3.13: chat/landing autoBranch wiring + warmup isolation

- **Priority**: P1 (closes the §3.11/§3.12 UNRUN item "chat-page wiring
  (agent-host only)": only agent-host passed `autoBranch`).
- **Affected modules**: `src/zero-tvm/auto-branch.ts`,
  `src/zero-tvm/chat-flow.ts`, `src/zero-tvm/agent-host.ts`,
  `src/zero-tvm/engine-core.ts` (option comment),
  `tests/unit/auto-branch.test.ts`, `tests/e2e/llama32.test.ts`, docs.
- **Dependencies**: ZTVM-034/035; local llama32 weights + Chrome for the e2e.
- **Expected benefit**: `zero-tvm.html`, the entrance's in-place chat and
  `landing-kev` (all boot via `bootChatEngine`) retain a discarded reply branch
  on Regenerate and re-attach it by reference; the throwaway warmup no longer
  seeds a bogus `auto:1` branch.
- **Acceptance criteria**: shared flag helper used by chat-flow + agent-host;
  `bootChatEngine` passes `autoBranch`; warmup clears its absorbed record;
  unit test for `?branch=0`; real-chat e2e proves default capture and opt-out.
- **Verification commands**: `npm run typecheck`, `npm run test:unit`,
  `npm run build`, `vitest run tests/e2e/llama32.test.ts` (with
  `PUPPETEER_EXECUTABLE_PATH` + local weights),
  `node --experimental-strip-types scripts/auto-branch-test.mjs llama32`,
  `node --experimental-strip-types scripts/auto-branch-stress-test.mjs llama32`,
  `node --experimental-strip-types scripts/agent-server-test.mjs llama32`.
- **Status**: `done` (2026-12-25; E-037; commit `6cf9fe9`).
  `autoBranchFlagFromSearch(search)` in `auto-branch.ts` defaults on and opts
  out on `?branch=0`; `chat-flow.ts` passes it to `buildDecodeEngine` and calls
  `engine.resetKVTracking()` after warmup; `agent-host.ts` uses the helper.
  Unit flag test red before helper (`TypeError`), then 14/14. E2E red on old
  chat-flow: Regenerate logged only `[engine] prefill: 198 tokens, reused
  prefix 197` with no auto-branch; fixed e2e: default Regenerate logs
  `[engine] auto-branch (retain-discarded)` capturing `auto:1`, first turn
  logs none, `?branch=0` logs none, greedy reply identical in both tests.
- **Measured (llama32)**: typecheck 0; unit 1656/1656 (71 files); build 0;
  `tests/e2e/llama32.test.ts` 3/3 PASS (159.91 s); auto-branch-test 57 checks
  PASS (0 GPU errors); auto-branch-stress-test 18 checks PASS (0 GPU errors);
  agent-server-test 19 PASS (after `0545b66`).
- **Remaining uncertainty / UNRUN**: non-llama32 chat e2e (no real weights
  locally), landing in-place chat and landing-kev not individually driven
  (same `bootChatEngine` path), prompt scale beyond the 198-token e2e prompt,
  hybrid/MLA chat autoBranch is a no-op by design.

## ZTVM-037 — PAGING_PLAN Phase 3.14: autoBranch int8 pressure, KV byte diff, OPFS pool wrapper

- **Priority**: P1 (closes the remaining §3.12 autoBranch UNRUN items before
  relying on autoBranch + the persistent pool together in agent-host).
- **Affected modules**: `model-smoke.html` (`__autoBranchPressureCheck` int8KV
  + byte diff, new `__autoBranchOpfsPoolCheck`),
  `scripts/auto-branch-stress-test.mjs`, docs. Verification only — no
  production code changed.
- **Dependencies**: ZTVM-034/035/036; llama32 weights + Chrome.
- **Expected benefit**: int8 KV autoBranch survives pool exhaustion with the
  same registry/eviction behavior and byte-identical full pages; the real
  agent-host path (`poolSave`/`poolTryRestore` through `kv-pool.ts` with
  autoBranch on, saving while attached) is covered on f16 and int8 KV.
- **Acceptance criteria / status**: `done` (2026-12-25; E-038; commit
  `d0847a6`). `__autoBranchPressureCheck` builds both modes with
  allocKVPagesInt8 + variants.int8KV; after E compares 6 full logical pages ×
  16 layers page bytes (and scales on int8) against control.
  `__autoBranchOpfsPoolCheck` runs `poolSave` while attached to auto:1 and
  `poolTryRestore` into a fresh autoBranch engine, continuation vs control,
  tampered fingerprint refused, f16 + int8.
- **Verification commands**: `npm run typecheck`,
  `node --experimental-strip-types scripts/auto-branch-stress-test.mjs llama32`.
- **Measured (llama32)**: stress gate **37 checks PASS, 0 GPU errors**;
  pressure f16 + int8 both pageDiff 0 / scaleDiff 0 (6/6 pages × 16 layers);
  OPFS f16 + int8 save 103/103, restore 103 (7 mapped / 7 referenced / 57
  free), continuation reuses 103 with tokens = control and mapped 8 / 8
  referenced / 56 free; tampered fingerprint refused.
- **Mutations**: M18 `exportKV` refuses attached (`attachedFloor > 0`) → 14
  FAILs (8 raw export/import + 3 OPFS f16 + 3 OPFS int8); restored green.
- **Remaining uncertainty / UNRUN**: hybrid/GDN/MoE/MLA no-op paths
  (inspection only), prompt/context scale beyond the 120-token pressure
  prompts, tail-page byte comparison (full pages only), OPFS wrapper under
  storage-quota/cross-tab pressure.

## ZTVM-038 — Preflight the storage-binding limit from the manifest; classify it non-retryable

- **Priority**: P2 (a real but device-specific end-user failure; today it
  wastes a full shard download and then mis-advises the user).
- **Evidence**: architect audit 2026-12-27 at `403bc8465e933b24f3595c0bc0c5c93e739c046c`
  — the limit predicate needs only manifest records (`weight-loader.ts:556-562`
  uses `uploadBytes` computable from them, `:549-550`) but runs inside
  `uploadRecord` only AFTER the whole shard was fetched (`:771`, `:776-778`);
  the throw escapes into `mapLimited` with `{ retries: 1 }` (`:789`,
  `map-limited.ts:100-119`) so the deterministic failure is retried and may
  re-download; the outer catch (`:791-801`) wraps it in ad/privacy-blocker
  advice that cannot help. The remedy it prints — "Request a higher
  `requiredLimits.maxStorageBufferBindingSize`" — is impossible:
  `loading-ui.ts:196-199` already requests the adapter maximum at
  `requestDevice` (`:203`). Adjacent: `loading-ui.ts:203-207` reports ANY
  `requestDevice` rejection as "shader-f16 missing".
- **Affected modules**: `src/zero-tvm/weight-loader.ts`,
  `src/zero-tvm/loading-ui.ts`.
- **Dependencies**: none (fake-device unit harness pattern exists).
- **Expected benefit**: a low-limit adapter fails in milliseconds with an
  honest message instead of after a multi-GB download, without a wasted
  transient retry or misleading advice.
- **Acceptance criteria**: (a) fake device with small
  `limits.maxStorageBufferBindingSize` + tiny manifest → `loadWeights`
  throws before ANY shard fetch; (b) no `mapLimited` worker retry on that
  throw; (c) error names the record, needed upload bytes, effective limit,
  and does not advise raising `requiredLimits` or mention ad blockers;
  (d) a `requestDevice` rejection carries its actual cause, not a blanket
  shader-f16 message.
- **Verification commands**: `vitest run tests/unit/weight-limit-preflight.test.ts`
  + `npm run typecheck`. No GPU, no weights.
- **Hardware requirements**: none.
- **Status**: `done` (2026-12-27, branch `fix/agent-limit-preflight` on
  `357ce2d`). (a)(b)(c) met: RED on the unfixed loader 2 failed / 1 passed —
  the oversized record's shard crossed the wire **twice** (download +
  `mapLimited` retry) before the deterministic failure and the message
  carried both wrong advices; GREEN 3/3 after moving the check ahead of any
  fetch. The predicate is shared with `uploadRecord` (`uploadBytesOf`, same
  strict `uploadBytes > limit`), and the test pins the exact threshold
  (nbytes 512 → 1024 == limit loads, 1026 rejects), both manifest shapes
  (flat + nested group in one shard), allocation `max(uploadBytes, 4)`, and
  packing (f32-to-bf16 ×2, raw as-is). **(d) deferred by owner scope
  2026-12-27**: GPU `requestDevice`/shader-f16 messaging stays separate —
  it is not provable from the `loadWeights` source control, and
  `loading-ui.ts` is untouched.
- **Remaining uncertainty**: how often real adapters expose
  `maxStorageBufferBindingSize` below Qwen3-4B's ~194 MB tied-embedding
  record (`loading-ui.ts:191-193`) — needs a device census. The
  `mapLimited`-retry-after-download question is resolved for this path by
  the preflight itself (the throw now precedes `mapLimited`); retry
  behaviour for OTHER per-shard errors is unchanged.

## ZTVM-039 — Browser chat: surface zero-token outcomes, keep engine errors out of history, guard `continueTurn`

- **Priority**: P2 (silent wrong UX on a normal chat path, not data loss).
- **Evidence**: architect audit 2026-12-27 at `403bc8465e933b24f3595c0bc0c5c93e739c046c`
  — a zero-token reply (immediate STOP or out-of-vocab readback) yields
  `fullText: ''` with no notice because the notice is derived only from
  `contextFull`/`stopped` (`chat-flow.ts:506-520`) → blank assistant bubble
  committed to history (`:558-564`); the engine's `lastStop` explains the
  outcome (`engine-core.ts:5886-5902`, `:5942-5948`) and is consumed only by
  `scripts/agent-native.mjs:340-352`, never by browser chat. An engine
  exception is appended as assistant markdown
  (`chat-flow.ts:497` `fullResponse += \n\n_[Error: ${e}]_`) and persisted
  (`:560-564`, `:605-609`), so the next prompt contains the error text as
  something the assistant "said". `continueTurn` (`:594-616`) lacks
  `runTurn`'s `promptIds.length >= engine.maxContext` guard (`:548-555`);
  the engine returns `[]` for `budget <= 0` before its explicit MAX_CONTEXT
  throw (`engine-core.ts:5630-5638`), so over-limit continuation silently
  shows only the "Cut off" notice.
- **Affected modules**: `src/zero-tvm/chat-flow.ts`,
  `src/zero-tvm/engine-core.ts` (read-only use of `lastStop`).
- **Dependencies**: none (fake-engine unit harness).
- **Expected benefit**: a normal user always sees WHY a reply is empty or
  failed, engine errors never poison subsequent prompts, and continuation
  refuses over-limit contexts the same way a fresh turn does.
- **Acceptance criteria**: (a) fake engine returning 0 tokens produces a
  visible notice distinguishing stop-id vs out-of-vocab readback;
  (b) a throwing `generatePipelined` does not write `_[Error: …]_` into
  persisted `history` or the next prompt; (c) `continueTurn` at/over
  `maxContext` behaves like `runTurn`'s explicit refusal.
- **Verification commands**: `npm run test` (new `tests/unit/chat-flow-*`
  case with a fake engine) + `npm run typecheck`. No GPU, no weights.
- **Hardware requirements**: none.
- **Status**: `done` (2026-12-27, branch `fix/agent-chat-outcome` on
  `cd81bfbc`). Red 4 failed / 0 passed on the unfixed surface — both
  zero-token cases produced no notice (blank bubble), the persisted
  assistant turn contained `'\n\n_[Error: Error: boom]_'` verbatim, and
  `continueTurn` at the limit re-entered the engine (budget 0) showing the
  generic "Cut off" instead of the refusal. Green 4/4 through the REAL
  `wireChatSurface` with a fake DOM + fake `DecodeEngine` + real PHI3
  spec/tokenizer (`tests/unit/chat-outcome.test.ts`). **(c) rendering
  deviation**: `continueTurn`'s refusal uses the same message/badge/log as
  `runTurn` but is delivered as a `notice` on the EXISTING bubble (with
  `fullText: entry.content`) — `runTurn`'s `fullText`-overwrite pattern
  would wipe the partial reply it is refusing to extend.
  **Owner hold (2026-12-27, head `e0fd48d`) found two more defects**:
  (d) `Turn` stored only `content`/`ids`, so `restoreHistory` re-rendered
  the bubble WITHOUT the new notice — after a reload the failure/empty
  banner vanished while the old code's persisted error text at least stayed
  visible; (e) `genError` truthiness dropped falsy rejections (`null`/
  `false`/`0`), mislabelling them as "produced no tokens". Fixed by adding
  UI-only `Turn.notice` (stored with the turn, re-rendered by
  `restoreHistory`, NEVER part of `content` — `buildChatPromptFor` reads
  role/content only) plus a `failed` flag independent of the rejection
  value. Red against the held head 3 failed / 6 passed (reload metadata
  missing, falsy mislabelled, stopped-banner not stored), green 9/9 after
  the fix — including preservation controls for normal success (content +
  Regenerate action, clean reload), partial stop (content + Continue live,
  content + banner restored, Continue documented as not surviving) and
  runTurn's refusal (engine never entered, refusal rendered).
- **Remaining uncertainty**: the fake DOM covers the API surface these paths
  use (verified by the green run), not all of chat-ui; `lastStop` wording
  pinned by keyword (`stop token` / `out-of-vocabulary`), not exact copy.
