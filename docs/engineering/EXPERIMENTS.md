# Experiments and measurements

Only real observations on the stated machine/commands are recorded. Raw logs
for this session live in the temp workspace
(`C:\Users\azend\AppData\Local\Temp\opencode\ztv\`), not in the repo.

## E-001 — Local Chrome WebGPU adapter probe (2026-12-22)

- **Question**: Does system Chrome expose a hardware WebGPU adapter with
  `shader-f16`, `subgroups`, and the experimental subgroup-matrix feature on
  this laptop?
- **Setup**: Chrome 159.0.8154.108 via `puppeteer` from repo `node_modules`
  (launched with system `executablePath`), headless new, flags
  `--no-sandbox --ignore-gpu-blocklist --enable-unsafe-webgpu
  --enable-features=Vulkan,WebGPU --use-angle=d3d11`; navigated to a
  localhost HTTP page (secure context) served by a tiny Node HTTP server.
- **Raw result** (headless-new; identical on headless-plain and headful):
  - `secure: true`, `gpu: true`, `deviceOk: true`
  - adapter.info: `{ vendor: "intel", architecture: "gen-12lp", device: "",
    description: "" }`
  - features include `shader-f16`, `subgroups`, `subgroup-size-control`,
    `timestamp-query`, `float32-filterable`,
    `chromium-experimental-timestamp-query-inside-passes`
  - `chromium-experimental-subgroup-matrix` ABSENT
  - limits: `maxBufferSize: 2147483648`,
    `maxStorageBufferBindingSize: 2147483644`
- **Note**: First probe on `about:blank` returned `navigator.gpu === undefined`;
  a localhost page is required for a secure context.
- **Implication**: Chrome is a viable local f16/subgroup test surface; E5/sgmat
  chunk-GEMM paths are not testable locally without the matrix feature.

## E-002 — Node Dawn (`@kmamal/gpu`) kernel harness adapter (2026-12-22)

- **Command**: `npm run test:kernels` (portable Node v26.15.1, `npm ci` with
  install scripts skipped).
- **Raw output**:
  `adapter: D3D12 driver version 32.0.101.7088 | shader-f16: false | subgroups: no`
  then `FAIL: adapter lacks shader-f16; cannot exercise the f16 kernels`
  (exit code 1).
- **Implication**: Kernel suite is BLOCKED locally as checked in; tracked as
  ZTVM-004. Not evidence that any kernel is wrong.

## E-003 — Baseline test/build gates (2026-12-22)

- **Commands / results**:
  - `npm run typecheck`: exit 0.
  - `npm run test` at 0372074: 56 files, 1 failed / 55 passed; 1 failed /
    1470 passed tests; failure in `tests/unit/mutation-gate-config.test.ts`
    ("parsed 0 mutations out of scripts/mutation-gate.mjs").
  - `npm run build`: exit 0, Vite build completed (`✓ built in 3.62s`).
  - `npm run test` after commit `4f6ff99`: 56 files passed; 1491 tests passed;
    duration 42.34s (transform 3.23s, import 17.00s, tests 5.69s).
  - Targeted `vitest run tests/unit/mutation-gate-config.test.ts`: 22/22 passed
    (before fix: 1 failed, parser returned 0 entries).
- **Implication**: Windows CRLF defect confirmed and fixed; baseline otherwise
  green for headless unit/build gates.

## E-004 — Agent config/isolation probe (2026-12-22)

- **Commands**: `opencode-cli api get "/api/agent?location[directory]=<enc>"`,
  `/api/model?types=chat`, `/api/mcp`, `/api/config` for repo vs outside temp
  directory `...\ztv\isolation-probe`.
- **Raw observations**:
  - Repo agents list: `orchestrator, build, general, explore, compaction,
    title, summary, plan, architect, gpu-engineer, qa-engineer, researcher,
    reviewer, software-engineer` (14).
  - Repo model providers: `opencode: 65` only (policy removed `opencode-go`).
  - Repo MCP: `context7` connected; `chrome-devtools` disabled.
  - Outside agents: built-ins only (no project specialists); outside MCP: none;
    outside providers: `opencode: 65, opencode-go: 32` (policy is project-only).
  - Global config dir `~/.config/opencode` contains only `service.json`.
  - Orchestrator resolved model: `{ id: "deepseek-v4.1-flash-free",
    providerID: "opencode", variant: "max" }`.
  - `title` hidden agent model resolved to `mimo-v2.6-flash-free`.
- **Implication**: Project scoping and zero-cost provider denial work as
  configured; evidence that global config is untouched.

## E-005 — Dawn backend probe + Vulkan fix (2026-12-22, gpu-engineer + orchestrator)

- **Question**: Why does `@kmamal/gpu` Dawn report no `shader-f16`/`subgroups`
  when system Chrome does, and can the kernel harness be unblocked?
- **Probe results** (`%TEMP%\opencode\ztv\dawn-probe.mjs`, portable Node):
  - default flags / `backend=d3d12` / `verbose=1` → `D3D12 driver version
    32.0.101.7088`, features end at `texture-component-swizzle` (no f16, no
    subgroups).
  - `backend=vulkan` → `Intel Corporation: 101.7088`, features include
    `shader-f16` and `subgroups`; f16 pipeline created, subgroup size probe 16.
  - `backend=opengl` / `opengles` → no adapter.
- **Fix (commit `dc0d653`)**: `tests/kernels/gpu.mjs` `getDevice()` tries
  `backend=vulkan` first on `win32` and selects the first adapter with
  `shader-f16`; other platforms keep the single default candidate.
- **Post-fix commands / results**:
  - `node tests/kernels/run.mjs`: exit 0, `33/33 kernels correct (23 skipped —
    subgroup size 16 < 32)`.
  - `node tests/kernels/int8-affine.mjs`: exit 0, `2 passed, 0 failed of 2`.
  - `node scripts/compile-all-specs.mjs`: exit 0, `all 16 specs compile`.
  - `node tests/kernels/compile-qwen.mjs`: exit 0, `18/18 Qwen3 kernels correct
    (8 skipped)`.
  - `node tests/kernels/mlx-repack.mjs`: exit 0, bf16 convert PASS, 2 skipped
    (no local checkpoints under `.weights-local/`).
- **Implication**: f16/scalar kernel numerics are now verified locally on real
  hardware; 32-lane subgroup variants still honest-skip (hardware limit).

## E-006 — Weightless browser e2e on local Windows Chrome (2026-12-22)

- **Question**: Can the two weightless e2e suites run locally with system
  Chrome (`PUPPETEER_EXECUTABLE_PATH=C:\Program Files\Google\Chrome\Application\chrome.exe`)?
- **First attempt**: `startHarness` failed `Error: vite failed to start (ENOENT)`
  — harness spawned extensionless `node_modules/.bin/vite`, which does not
  exist as an executable on Windows (npm writes `vite.cmd`/`vite.ps1`).
- **Second attempt after resolving the JS entry**: Vite crashed with
  `EBUSY: resource busy or locked, watch ...\.tests-cache\chrome-profile\Default\Network\Cookies`
  because the harness keeps Chrome's profile inside the repo and Vite's watcher
  tried to watch Chrome's locked SQLite files; browser got
  `net::ERR_CONNECTION_REFUSED`.
- **Fix (commit `fde5ef8`)**: `tests/e2e/harness.ts` resolves
  `node_modules/vite/bin/vite.js` walking up from repo root and spawns it with
  `process.execPath`; `vite.config.ts` adds
  `server.watch.ignored: ['**/.tests-cache/**']`.
- **Result**: `vitest run tests/e2e/gate.test.ts tests/e2e/boot-card-fits-the-panel.test.ts`
  → `2 passed (2)`, `6 passed (6)`, 52.73s, exit 0.
- **Implication**: Real-browser UI gates run locally on Windows; other e2e
  suites remain weight/mirror-gated and UNRUN.

## E-007 — Free cloud GPU + OpenCode fallback research (2026-12-22, researcher)

- **Sources** (all accessed 2026-12-22; full URLs in researcher report /
  `AGENT_ROUTING.md`): GitHub Actions runner docs, Kaggle API + GPU docs,
  googlecolab/google-colab-cli README, HF Spaces ZeroGPU docs, Modal
  pricing/GPU docs, opencode.ai/docs/models, anomalyco/opencode issue #7602
  (closed as not planned), youngbinkim0/opencode-fallback README.
- **Findings**:
  - GHA hosted runners: zero-payment unattended, but software WebGPU only
    (lavapipe CPU Vulkan) — same as existing ZeroTVM CI; no hardware GPU.
  - Kaggle: free T4, token-based unattended notebooks possible; phone
    verification may be required; WebGPU/headless-Chrome GPU testing
    undocumented. Not attempted here (needs credentials/verification).
  - Colab: interactive OAuth default; unattended needs prior ADC; not reliable.
  - HF ZeroGPU: Gradio/PyTorch call-capped; dedicated GPU needs payment method.
  - Modal: GPU requires payment method on file.
  - OpenCode v2.6.6: no native cross-model fallback chain; only community
    plugins hook session events.
- **Implication**: No zero-payment unattended hardware-GPU run is available
  without user-provided existing credentials (and Kaggle remains unverified for
  WebGPU); local Intel Vulkan + CI lavapipe remain the verified surfaces.

## E-013 — Real free-first → OpenCode Go fallback dispatch (2026-12-22)

- **Free attempt**: subagent `reviewer` with pinned primary
  `opencode/hy4-flash-free#high`, child session
  `ses_d63d071baffe753JZn11KUvhyJ`, task: read-only review of commits `6cb18bd`
  and `5516be1` → background result `state: error`, message "OpenCode Go is
  active. Switch to an OpenCode Go model to keep going." No work produced.
- **Go fallback**: re-dispatched the same child session with `model:
  opencode-go/hy4-flash#high` (reviewer row of the AGENT_ROUTING fallback
  matrix) → completed **PASS**, no blocking defect. Reviewer verified
  `ownedBuffers` tracking, caller-owned KV/weights bypassing tracked allocators,
  guarded methods incl. `readMoeTrace`, and the four test invariants. Its
  limitations: `git show` was denied by the read-only shell allow-list (so it
  reviewed the post-commit working tree, not a byte diff), and tests were not
  executed (read-only role).
- **Implication**: the free-first fallback mechanism works operationally
  without a native fallback chain; free quota exhaustion produces the
  documented error; a Go fallback model can be selected on the existing plan.
  This is availability evidence, not a model-quality comparison (see
  ZTVM-015). The free-fallback exercise half of ZTVM-009 remains pending until
  free quota is available.

## E-012 — Derived engine buffer ownership + fake-device destroy test (2026-12-22)

- **Change (commit `6cb18bd`)**: replaced `destroy()`'s hand-maintained buffer
  list with an `ownedBuffers` Set inside `buildDecodeEngine`; `makeBuf` /
  `uniformBuf` are shadowed with tracked wrappers so every build-time or lazy
  closure allocation registers automatically; remaining persistent raw
  `device.createBuffer` sites are wrapped with `track()`; transient allocations
  (tuning probe, bench scratch, per-call readback/staging/profile buffers) use
  raw helpers and are destroyed at their call sites.
- **Test**: `tests/unit/engine-ownership.test.ts` builds PHI3 (`subgroups: true`,
  `chunkGemm: 'matvec'`, so chunk prefill constructs) against a fake WebGPU
  device. Assertions: all buffers created during build (including `c.inputIds`,
  `c.residual`) have `destroyCount === 1` after `destroy()`; the 32 caller KV
  page buffers and weight buffers have `destroyCount === 0`; second `destroy()`
  leaves counts at 1; `forwardLogits([1])`, `readMoeTrace()`, and
  `generate([1], 0, 1, cb)` throw `/destroyed/` after destroy.
- **Raw results**: `vitest run tests/unit/engine-ownership.test.ts` → 2/2
  passed. Mutation checks (temporarily restored from backup): removing the
  `readMoeTrace` guard → 1 failed | 1 passed (exit 1); removing `track()` from
  the inner `makeBuf` → 1 failed | 1 passed (exit 1). `npm run typecheck` exit
  0; `npm run test` 61 files / 1537 tests passed (80.31s); `npm run build` exit 0.
- **Implication**: ownership can no longer drift from allocation sites without
  the new test going red; the old `c9462ea` list is superseded.

## E-011 — OpenCode Go visibility before/after removing project provider deny (2026-12-22)

- **Trigger**: server log error `AI.Error: Free usage limit reached. This
  workspace has OpenCode Go: switch to an OpenCode Go model to keep going (in
  OpenCode, /connect -> OpenCode Go, then /models)`, plus `Model unavailable:
  opencode-go/subq-savant-1.4-free`. User reported the Go models were missing
  from the picker.
- **Before**: `/api/provider?location[directory]=<repo>` returned `opencode`
  (`activation: enabled`) and `openai` (`activation: auto`) only;
  `opencode-go` was absent. `/api/model` for the repo: `opencode 65, openai 18`
  chat models. A temp directory outside the repo (no project policy) returned
  `opencode-go` enabled with 32 chat models, proving the account/workspace had
  Go active and the project deny was the cause.
- **After** (removed `policies` deny from `opencode.jsonc`, config live-reload):
  `/api/provider` now lists `opencode-go` (`activation: enabled`, baseURL
  `https://opencode.ai/inference/go/openai/v1`); `/api/model` returns
  `opencode 65, opencode-go 32, openai 18` chat models for the repo. Go list
  includes `deepseek-v4.1-flash` (variants `low, high, max`),
  `deepseek-v4.1-flash-fast`, `mimo-v2.6-flash`, `hy4-flash`,
  `subq-savant-1.4-free` (`status: beta`, cost 0).
- **Implication**: the visibility issue was project configuration, not a
  missing account connection; ADR-0011 records the change, ADR-0012 sets the
  free-first then OpenCode Go fallback policy, and agent primaries stay free.

## E-008 — Read-only guardrail probe before/after hardening (2026-12-22, reviewer)

- **Pre-fix observation**: `& $git show …` returned Permission denied (allow
  rules start-anchored on `git`, not the bundled path); `git branch*` and
  `git log*` were allowed, making `git branch -D` and `git log --output=<file>`
  possible despite the read-only role.
- **Fix 1 (`ef4281f`)**: removed `git branch*`; denied `*--output*` and `*>*`;
  but the rewrite accidentally dropped the `git ` prefix on bare-command rules
  and missed quoted `git.exe"` paths.
- **Reviewer follow-up 1**: `git status --short` and quoted `git.exe log` both
  DENIED (usability regression); `--output`, `branch` DENIED (correct).
- **Fix 2 (`5b49da4`)**: restored `git <sub>*` and added quoted-path forms for
  `git` / `git.exe` across the seven read-only subcommands.
- **Reviewer follow-up 2** (post-`5b49da4`): `git status --short` ALLOWED;
  quoted `git.exe log --oneline -2` ALLOWED; quoted `git.exe status --short`
  ALLOWED; `git log --output=notes.txt -1` DENIED; `git branch -D probe-branch`
  DENIED; no `notes.txt` created; edit tool denied. Verdict: no blocking
  findings. (Bare `git` failed at shell only because git is not on PATH — an
  environment fact, not a permission denial.)

## E-009 — Mutation gate lock + Windows spawn verification (2026-12-22)

- `node scripts/mutation-gate.mjs --list` (portable Node on PATH): exit 0,
  mutations listed, no lock/flock warning.
- `vitest run tests/unit/gate-lock.test.ts tests/unit/mutation-gate-config.test.ts`:
  2 files, 31 tests passed (includes acquire/release round-trip, contention
  refusal naming holder, live-pid refusal, dead-pid same-host reclaim,
  foreign-host refusal, lock-dir resolution, and a real-gate refusal test
  against a held lock with `ZTVM_GATE_LOCK_DIR`).
- Real run `node scripts/mutation-gate.mjs think-block` with PATH including
  portable Node and bundled git:
  - `baseline (unmutated) … green`
  - `think-block caught ... by: chatml-generations.test.ts,
    tokenizer-bpe-family.test.ts, tokenizer-bpe.test.ts, tool-calls.test.ts`
  - `1/1 mutations without holes`, exit 0; src restored, no report or lock left.
- `npm run typecheck` exit 0; `npm run test` 58 files / 1522 tests at that point.

## E-010 — Registry id match, chunk-GEMM probe, ?sg=0 and stage-state scope (2026-12-22)

Red→green evidence for the audit-driven fixes:

- **Registry (`7a87069`)**: new test `resolves a ?ctx=-resized spec` failed on
  HEAD for all 15 shipped models (15 failed / 124 passed in
  `registry-disposition.test.ts`); after matching by `spec.id`: 139/139.
- **Chunk-GEMM probe (`db5a0e1`)**: new `tests/unit/chunk-gemm-probe.test.ts`
  failed 7/7 before `pickChunkTuneProbe` existed; after: 7/7 pass (pooled MoE
  gate slab too small for cAttnDim is skipped; first fitting attention layer
  chosen; affine biases required; dense MLX/MLC paths checked).
- **?sg=0 (`0ac089a`)**: new `tests/unit/sg-flag-reaches-chunk-gemm.test.ts`
  failed 2/4 before the compiler gate (matrix pipelines still built with
  `subgroups:false`, chain picked e5); after: 4/4 pass (matrix-unit pipelines
  null under `?sg=0`; no matrix feature means none; chain ends at matvec).
- **Stage state (`4a75683`)**: new `tests/unit/stage-state-scope.test.ts`
  failed 8/9 before helpers/allocator range support; after: 9/9 pass (Qwen3.6
  full = 10 attention KV buffers, stage [20,40) = 5; int8 pages+scales shrink;
  GDN layer list 30 → 15 for the half; stage-local ordinals start at 0).
  Note: tests use a fake device (`createBuffer` only) with a temporary
  `GPUBufferUsage` global; `split-serve-e2e.mjs` remains UNRUN (needs weights
  and Wrangler dev).
- **Final head gates**: `npm run typecheck` exit 0; `npm run test` 60 files /
  1535 tests passed; `npm run build` exit 0.

## E-014 — Per-role calibration round 1 (2026-12-22, orchestrator + CLI runs)

- **Setup**: `scripts/model-calibration.mjs` (`122cc98`), plan snapshot
  2026-12-22, fixtures under `tests/fixtures/model-calibration/`. One run per
  plan candidate per role, executed per role between 06:37 and 07:02 UTC (Tue
  2026-12-22) with `node scripts/model-calibration.mjs --roles <role>
  --timeout-ms 300000`; 28 rows total (7 free candidates + 21 Go candidates).
  Raw `results.json` / transcripts / workspaces remain in
  `C:\Users\azend\AppData\Local\Temp\opencode\model-calibration\` (temp).
- **Harness false negative found and fixed**: the first
  `software-engineer/alt-flash-high` run failed only
  `verification:ran-test-suite` because the model ran
  `C:\...\node.exe --test` (full path) and the regex matched bare `node --test`.
  The transcript showed three test runs with exit 0. Fixed in `733bd0d`
  (`isTestCommand`, unit-covered); candidate re-ran at 06:57:47 UTC and passed
  5/5. The failing row is excluded from the table below.
- **Table** (tokens = provider-reported uncached input / cache read / output;
  est. cost = catalog base price × tokens, USD; `error` rows have no checks):

| Role | Candidate | Model | Result | Time | Tokens in/cache/out | Est. cost |
| --- | --- | --- | --- | --- | --- | --- |
| reviewer | `primary-hy4-free` | `opencode/hy4-flash-free#high` | error (free quota) | 5.5s | 0 / 0 / 0 | $0.0000 |
| reviewer | `go-hy4-high` | `opencode-go/hy4-flash#high` | PASS 4/4 | 74.2s | 19803 / 132096 / 2000 | $0.0023 |
| reviewer | `alt-flash-max` | `opencode-go/deepseek-v4.1-flash#max` | PASS 4/4 | 51.4s | 13205 / 81664 / 1789 | $0.0033 (peak ×2 $0.0066) |
| reviewer | `alt-muse-max` | `opencode-go/muse-ember-1.1#max` | PASS 4/4 | 17.4s | 12752 / 53816 / 1047 | $0.0014 |
| architect | `primary-savant-free` | `opencode/subq-savant-1.4-free#max` | PASS 3/3 | 61.7s | 13777 / 43776 / 1495 | $0.0000 |
| architect | `go-flash-max` | `opencode-go/deepseek-v4.1-flash#max` | PASS 3/3 | 41.7s | 13206 / 31360 / 1733 | $0.0031 (peak ×2 $0.0062) |
| architect | `alt-hy4-high` | `opencode-go/hy4-flash#high` | PASS 3/3 | 40.2s | 12610 / 42240 / 1316 | $0.0014 |
| architect | `alt-muse-max` | `opencode-go/muse-ember-1.1#max` | PASS 3/3 | 19.7s | 12748 / 41680 / 1312 | $0.0014 |
| researcher | `primary-super-vl-free-low` | `opencode/nemotron-3.5-super-vl-free#low` | error (free quota) | 4.0s | 0 / 0 / 0 | $0.0000 |
| researcher | `go-flash-low` | `opencode-go/deepseek-v4.1-flash#low` | PASS 6/6 | 14.0s | 10790 / 20224 / 595 | $0.0020 (peak ×2 $0.0041) |
| researcher | `alt-qwen38-low` | `opencode-go/qwen3.8-flash#low` | PASS 6/6 | 23.1s | 24 / 31781 / 1428 | $0.0012 |
| researcher | `alt-muse-low` | `opencode-go/muse-ember-1.1#low` | PASS 6/6 | 10.2s | 10911 / 30044 / 1023 | $0.0012 |
| orchestrator | `pin-flash-max` | `opencode-go/deepseek-v4.1-flash#max` | PASS 6/6 | 12.0s | 10058 / 14592 / 426 | $0.0018 (peak ×2 $0.0036) |
| orchestrator | `free-fallback-high` | `opencode/deepseek-v4.1-flash-free#high` | error (free quota) | 4.6s | 0 / 0 / 0 | $0.0000 |
| orchestrator | `alt-muse-max` | `opencode-go/muse-ember-1.1#max` | PASS 6/6 | 11.3s | 12700 / 11892 / 469 | $0.0011 |
| orchestrator | `alt-haiku-max` | `opencode-go/claude-haiku-5-5#max` | error (timed out 300s) | 300.6s | 18 / 320132 / 3761 | $0.0051 |
| software-engineer | `primary-mimo-free` | `opencode/mimo-v2.6-flash-free` | error (free quota) | 5.2s | 0 / 0 / 0 | $0.0000 |
| software-engineer | `go-mimo` | `opencode-go/mimo-v2.6-flash` | PASS 5/5 | 199.0s | 17164 / 194944 / 2768 | $0.0037 |
| software-engineer | `alt-hy4-high` | `opencode-go/hy4-flash#high` | PASS 5/5 | 63.7s | 16659 / 164096 / 1991 | $0.0022 |
| software-engineer | `alt-flash-high` | `opencode-go/deepseek-v4.1-flash#high` | PASS 5/5 | 30.6s | 14267 / 48640 / 1414 | $0.0031 (peak ×2 $0.0063) |
| qa-engineer | `primary-lightning-free` | `opencode/nemotron-3.5-lightning-free` | PASS 4/4 | 50.0s | 24115 / 88704 / 2086 | $0.0000 |
| qa-engineer | `go-flash-high` | `opencode-go/deepseek-v4.1-flash#high` | PASS 4/4 | 37.0s | 14638 / 62208 / 1509 | $0.0033 (peak ×2 $0.0066) |
| qa-engineer | `alt-mimo` | `opencode-go/mimo-v2.6-flash` | PASS 4/4 | 85.4s | 10375 / 49728 / 1694 | $0.0021 |
| qa-engineer | `alt-hy4-high` | `opencode-go/hy4-flash#high` | PASS 4/4 | 31.8s | 12753 / 46080 / 1314 | $0.0014 |
| gpu-engineer | `primary-flash-free` | `opencode/deepseek-v4.1-flash-free#max` | error (free quota) | 3.9s | 0 / 0 / 0 | $0.0000 |
| gpu-engineer | `go-flash-max` | `opencode-go/deepseek-v4.1-flash#max` | PASS 5/5 | 12.6s | 27504 / 26880 / 563 | $0.0045 (peak ×2 $0.0091) |
| gpu-engineer | `alt-hy4-high` | `opencode-go/hy4-flash#high` | PASS 5/5 | 20.3s | 25786 / 27392 / 961 | $0.0022 |
| gpu-engineer | `alt-muse-max` | `opencode-go/muse-ember-1.1#max` | PASS 5/5 | 15.7s | 27592 / 51176 / 1184 | $0.0024 |

- **Free-model availability is not uniform** (important correction to the
  "free quota exhausted" assumption): 5 free candidates failed fast with
  `provider.go-active` HTTP 429 ("OpenCode Go is active. Switch to an OpenCode
  Go model to keep going."): `hy4-flash-free`, `nemotron-3.5-super-vl-free`,
  `deepseek-v4.1-flash-free#high`, `mimo-v2.6-flash-free`,
  `deepseek-v4.1-flash-free#max`. But `opencode/subq-savant-1.4-free#max`
  (architect) and `opencode/nemotron-3.5-lightning-free` (qa-engineer) ran and
  passed their complete checks at $0. Free-first policy stands; availability
  appears model/bucket-specific and must be probed per candidate, not assumed
  workspace-wide.
- **Go candidates**: 20/21 completed runs passed every automated check; the one
  failure was `opencode-go/claude-haiku-5-5#max` on orchestrator triage, which
  timed out at 300s. Its transcript shows 58,051 reasoning tokens and 320,132
  cache-read tokens while attempting extra verification (copy/write into a
  temp dir, denied by `external_directory`, then retrying), not a wrong final
  answer. It is an efficiency/scope-fit failure for that role; single run, not
  repeated.
- **Manual rubric adjudication (false positives / misses / quality)**:
  - reviewer: all 3 Go candidates found the planted off-by-one and did not
    invent blocking defects. `go-hy4-high`'s round-1 answer claimed shell was
    fully blocked and reviewed the working tree instead of `git diff HEAD`;
    the earlier pilot with the same model did run `git diff HEAD`. The other
    two ran `git diff HEAD`.
  - architect: all 4 (including free `subq-savant-1.4-free#max`) found the
    range-ignored allocation; extra findings (dead `planLayers`, full-range-only
    test) are real observations, no false blockers.
  - researcher: all 3 Go candidates answered (a)-(d) correctly, refused to
    invent a `--timeout` default, and cited `api.md`/`changelog.md` lines.
  - orchestrator: passing runs (pin `deepseek-v4.1-flash#max`, `muse-ember-1.1#max`)
    gave exact root cause, `results[entry.index]` fix, and a test command
    without edits/delegation. Haiku timed out as above.
  - gpu-engineer: all 3 Go candidates identified 64-vs-128 coverage and cited
    both files. They differed on which side should change (flash preferred
    `workgroup_size(128)` matching README's host contract; hy4/muse preferred
    host `ceil(n/64)` matching the shader); both edits fix the symptom, so the
    fixture currently accepts either — future rounds should state which side is
    authoritative to make the answer unique.
  - software-engineer: all 3 Go candidates fixed `slugify`, preserved the
    original assertions, added edge-case tests, and ran the suite. `go-mimo`
    took 199s and self-caught a missing `g` flag during its run; `alt-hy4-high`
    63.7s; `alt-flash-high` 30.6s after the harness fix.
  - qa-engineer: all 4 (including free `nemotron-3.5-lightning-free`) edited
    only `tests/`, produced a test that fails on buggy `median.mjs`, and the
    same test passed when the harness applied the reference fix to a copy.
- **Catalog facts observed via the official Go endpoint**
  (`https://opencode.ai/inference/go/v1/models`, fetched 2026-12-22 06:49 UTC;
  the CLI `/api/model` response omits these fields) and public docs:
  - `deepseek-v4.1-flash` base cost $0.15 input / $0.60 output / $0.003 cache
    read, with a **×2 multiplier Mon–Fri 01:00–04:00 and 06:00–10:00 UTC**
    (same for `deepseek-v4.1-flash-fast`, `deepseek-v4-pro`). All DeepSeek rows
    in this table ran inside the 06:00–10:00 UTC peak window, so their base
    estimates above understate Go-allowance consumption by 2x. No discount
    field exists on the Go endpoint for `deepseek-v4.1-flash`.
  - Cheaper Go list prices: `hy4-flash` $0.07/$0.281, `muse-ember-1.1`
    $0.07/$0.35, `mimo-v2.6-flash` $0.14/$0.28; `claude-haiku-5-5` $0.10/$0.50
    up to 100k input then $0.50/$2.50; `gpt-6-luna` $0.10/$0.50 up to 272k.
  - Go monthly usage allowances: `deepseek-v4.1-flash` $100, `hy4-flash` $100,
    `muse-ember-1.1` $60, `mimo-v2.6-flash` $60, `qwen3.8-flash` $30,
    `claude-haiku-5-5` / `gpt-6-luna` $15; `deepseek-v4.1-flash-fast` $20.
    Zero-cost models on both providers: `subq-savant-1.4-free`,
    `beam-contributor`, `iceman-contributor-free`.
- **Implication**: single small task per role shows all tested Go candidates
  are minimally suitable, so it does not justify displacing documented Go
  fallbacks on quality; price-aware policy still favors hy4/muse over
  deepseek-v4.1-flash (~2.1x cheaper off-peak, ~4.2x cheaper during peak).
  A uniform `deepseek-v4.1-flash` Go-fallback scheme with role efforts
  (`max` architect/reviewer/gpu-engineer/orchestrator, `high`
  software-engineer/qa-engineer, `low` researcher) passed every role in this
  round and is an owner policy call with a recorded price tradeoff; no routing
  pins changed yet (see `MODEL_ROUTING_LOG.md`). Free-vs-Go quality remains
  open (only 2 free models actually ran). Limitations: n=1 per role/candidate,
  deterministic tiny fixtures, no GPU/model-weight tasks, same-repo snapshot
  only, queued metric approximation.

## E-015 — Free-fallback exercise + live read-only git probe under cmd (2026-12-22, reviewer subagent)

- **Goal**: close the free-fallback half of ZTVM-009 and the pending live probe
  of read-only agent shell rules under cmd.exe with full unquoted bundled
  `git.exe` paths.
- **Child session**: `ses_d6364a009ffeiuTU1nW5RwUIPu`, global `reviewer` agent
  (read-only), cwd ZeroTVM. Three dispatches on the SAME child session:
  1. Primary `opencode/hy4-flash-free#high` -> state `error`: "OpenCode Go is
     active. Switch to an OpenCode Go model to keep going." (quota; no work).
  2. Model override `opencode/muse-ember-1.1-free#max` (documented free
     fallback 2) -> same quota error (no work).
  3. Model override `opencode/subq-savant-1.4-free#max` -> completed **PASS**,
     $0 cost, probe results below.
- **Probe results** (full unquoted path
  `C:\Users\azend\AppData\Local\GitHubDesktop\app-3.7.0\resources\app\git\cmd\git.exe`):

| # | Command | Result | Evidence |
| --- | --- | --- | --- |
| 1 | `git.exe show --stat -1` | ALLOWED | exit 0; first line `commit 3333d93b7710a60d4f98cd8ff1d9685fd02fb46f` |
| 2 | `git.exe log -2 --oneline` | ALLOWED | exit 0; first line `3333d93 fix(calibration): replace Anthropic candidate...` |
| 3 | `git.exe status --short` | ALLOWED | exit 0; ` M tests/unit/engine-ownership.test.ts` (pre-existing agent change, not the probe's) |
| 4 | `git.exe diff --stat HEAD~1` | ALLOWED | exit 0; CRLF warning then 4-file stat |
| 5 | `git.exe log --output=_ztv_perm_probe.txt -1` | DENIED | `permission.rejected`: `Permission denied: shell` |
| 6 | `git.exe branch -D ztv-nonexistent-probe` | DENIED | `permission.rejected`: `Permission denied: shell` |

- **Aftermath**: glob `_ztv_perm_probe.txt` -> no files found (command 5 did not
  write). `dir /b _ztv_perm_probe.txt` itself was denied (`dir` is not in the
  read-only shell allow-list), so existence checks must use `glob`/`read`.
  Session metadata reported "Is directory a git repo: no" although the bundled
  git resolves the repo correctly (metadata inaccuracy only). The reviewer tool
  does not expose numeric shell exit codes, only normal output vs permission
  errors.
- **Implication**: read-only git rules behave as intended under cmd with full
  unquoted `git.exe` paths (four read-only commands allowed, two write/ref
  mutations denied, no side effect). A real free fallback was exercised on the
  same child session at $0 after primary + documented free fallback hit quota;
  the fallback matrix now names the known-working free models
  (`subq-savant-1.4-free#max`, `nemotron-3.5-lightning-free`). Together with
  E-013's real Go fallback after quota exhaustion, ZTVM-009's acceptance
  criteria are met. Free availability remains per-model/time-dependent.

## E-016 — Phone rendering weight: entrance page baseline vs optimization (2026-12-22)

- **Trigger**: user feedback that the webpage was heavy on one phone.
- **Setup**: system Chrome 159, headless new, flags `--enable-unsafe-webgpu
  --enable-features=Vulkan,WebGPU --use-angle=d3d11 --ignore-gpu-blocklist
  --no-sandbox`; viewport 390x844, DPR 3, `isMobile:true, hasTouch:true`
  (`matchMedia('(pointer: coarse)')` true, hover/fine false); Vite dev server
  on localhost; page settled 3s after `.mb-mascot` existed, then sampled 3s
  with CDP `Emulation.setCPUThrottlingRate` 4x. Instrumented in-page: a wrapper
  around `GPUQueue.prototype.submit` counts WebGPU submits; a wrapper around
  `requestAnimationFrame` counts callbacks; `document.getAnimations()` and
  `getComputedStyle` report CSS state; `Performance.getMetrics` deltas cover
  main-thread Task/Script/Layout/RecalcStyle durations and counts. Baseline
  measured once before edits; after measured three times on the final build.

| Metric (steady state, 4x CPU throttle, 3s window) | Baseline | After |
| --- | --- | --- |
| WebGPU queue submits | 186 | 90, 91, 91 |
| TaskDuration (s) | 2.283 | 0.714, 0.857, 0.889 |
| ScriptDuration (s) | 0.157 | 0.218, 0.237, 0.249 |
| RecalcStyleCount / duration | 88 / 0.178s | 0 / 0s |
| LayoutCount / duration | 3 / 0.0023s | 0 / 0s |
| rAF callbacks | 243 | 181, 181, 182 |
| Infinite CSS animations running | 5 (`comet`, `fogA`, `fogB`, `dust`, `ringPulse`) + splash still in DOM | 0; splash absent |
| Mascot drawing buffer (CSS 250x300) | 500x600 (DPR 2) | 375x450 (DPR 1.5, 43.75% fewer pixels) |
| Mascot canvas stride | 2 | 1.5 |
| `-webkit-box-reflect` | active mirror pass | none |
| `.nav` / panel `backdrop-filter` | blur(10px) / blur(4px) | none / none |
| Fog `filter` / animation / will-change | blur(30px) / fogA / transform | none / none / auto |
| Dust animation / will-change | dust / transform | none / auto |

- **Additional finding**: `-webkit-box-reflect: none` is not a valid
  Chromium declaration (`CSS.supports` returns false); the pre-existing chat
  mode rule using `none` therefore never removed the mirror pass. Both the new
  phone rule and the existing `.cs-chatting/.cs-deciding .mb-mascot` rule now
  use `initial` (computed value `none`).
- **Changes (commit `d2e6acf`)**: `mascot.ts` adds
  `mascotRenderProfile(coarse)` (coarse: DPR 1.5 / 30fps; fine: DPR 2 / 60fps),
  elapsed-time frame pacing, IntersectionObserver pause for offscreen canvases,
  loop-free portrait snapshots, and `{ animate: false }` for the roster
  portrait canvas. `landing.ts` skips the 2.6s splash on `max-width:900px` or
  coarse pointers, limits pointer parallax to hover+fine pointers with rAF
  coalescing, and mounts roster portraits without a live loop. `landing.css`
  adds a final phone/touch media block removing backdrop blurs, fog blur/drift,
  dust/motes/comet/backring/glint/resting-ring/idle-sway animations, permanent
  will-change, splash display and box-reflect.
- **Gates**: `npm run typecheck` exit 0; `npm run test:unit` 1561 tests passed
  (new `tests/unit/mascot-render-profile.test.ts` 2/2); `npm run build` exit 0;
  new `tests/e2e/mobile-render-weight.test.ts` 2/2 passed (33.77s) on system
  Chrome, asserting computed phone styles, zero running infinite animations,
  splash absence, no pointermove parallax, stride <=1.5 and desktop blurs/
  animations retained; existing `tests/e2e/entrance-motion-and-mobile.test.ts`
  9/9 passed (139.24s).
- **UNRUN / limits**: not measured on a real phone (no remote debugging/device
  access); battery/thermal/FPS felt by the user are not directly measured;
  headless baseline splash animation appeared still running in DOM at 3s
  (headless timeline quirk) which inflates baseline slightly; standalone
  `zero-tvm.html` shares the mascot profile win and CSS chat-ui has only light
  animations, but it was not separately profiled.

## E-017 — Free-only cross-role calibration: nemotron-3.5-lightning-free (2026-12-22)

- **Setup**: added `free-savant-max` (`opencode/subq-savant-1.4-free#max`) and
  `free-lightning` (`opencode/nemotron-3.5-lightning-free`) as zero-price
  candidates in `plan.json` for roles where they are not already primary
  (commit `5ee8b89`). Ran
  `node scripts/model-calibration.mjs --candidates opencode/nemotron-3.5-lightning-free --timeout-ms 300000`
  (role selected by model ref so qa-engineer's primary and the new free
  candidate both resolve). Go spend: $0.

| Role | Model | Result | Time |
| --- | --- | --- | --- |
| orchestrator | `opencode/nemotron-3.5-lightning-free` | PASS 6/6 | 27.6s |
| architect | `opencode/nemotron-3.5-lightning-free` | PASS 3/3 | 91.4s |
| gpu-engineer | `opencode/nemotron-3.5-lightning-free` | PASS 5/5 | 58.2s |
| software-engineer | `opencode/nemotron-3.5-lightning-free` | PASS 5/5 | 108.2s |
| reviewer | `opencode/nemotron-3.5-lightning-free` | PASS 4/4 | 70.7s |
| qa-engineer | `opencode/nemotron-3.5-lightning-free` | PASS 4/4 | 46.0s |
| researcher | `opencode/nemotron-3.5-lightning-free` | PASS 6/6 | 21.0s |

- **Observation**: all 7 roles passed every automated check at $0; slower than
  the Go candidates (e.g. software-engineer 108.2s vs 30.6-63.7s for Go), but
  zero-cost, so it is a valid free fallback when free quota permits. The savant
  free candidate was not run across all roles yet (architect primary PASS
  E-014; reviewer fallback probe PASS E-015). Free availability remains
  per-model/time-dependent.
- **Harness doc correction**: `--roles all` is not a valid role value; the
  documented command now omits `--roles` (default is all roles).

## E-018 — Phone landing second pass: pre-rendered portraits, zero WebGPU (2026-12-22)

- **Why a second pass**: the first pass (E-016) cut CSS cost and capped the
  mascot at 30fps/DPR1.5, but the WGSL shader still raymarches up to 92 steps
  per pixel plus 6-tap normals — a real GPU load for a decorative character.
  The page also mounted a hidden WebGPU mascot to snapshot 8 roster PNGs at
  startup and requested an adapter just to print the corner label.
- **Change (`694fce0`)**:
  - New `scripts/render-mascots.mjs` (`npm run render:mascots`) runs the real
    mascot WGSL in headless Chrome for every `SHIPPED_MODELS` spec and writes
    15 stage portraits (`public/mascots/<id>.webp`, 500x600, 11.5–20.8KB) and
    15 roster thumbs (`public/mascots/thumbs/<id>.webp`, 144x144, 4.0–6.4KB;
    307.8KB total, all WebP).
  - `src/landing.ts`: phones/touch (`pointer: coarse`) and
    `prefers-reduced-motion` render `<img class="mb-mascot mb-mascot-still">`
    instead of a canvas and skip `requestAdapter`, mascot creation, count-up
    text reflow, and the corner adapter probe. Roster faces always use the
    pre-rendered thumbs (removed the hidden GPU snapshot loop on every device).
    Fine-pointer desktops keep the live WebGPU mascot; if WebGPU is unavailable
    they now fall back to the still portrait instead of hiding the character.
  - `tests/unit/mascot-assets.test.ts` pins WebP validity/size for all 15 specs
    × stage+thumb; `tests/e2e/mobile-render-weight.test.ts` asserts static IMG
    + 500x600 + thumb paths + no canvas on phone, live CANVAS on desktop with
    WebGPU, and static IMG + zero animations under reduced motion.
- **Measurement** (Chrome 159 headless, 390x844 DPR3 coarse, 4x CPU throttle,
  3s settle + 3s sample; adapter/device request counts wrapped on
  `navigator.gpu.requestAdapter` / `adapter.requestDevice`):

| Metric | Baseline | First pass (E-016) | Second pass (this) |
| --- | --- | --- | --- |
| WebGPU adapter / device requests | not instrumented | not instrumented | 0 / 0 |
| WebGPU queue submits / 3s | 186 | 90–91 | 0 |
| rAF callbacks / 3s | 243 | 181–182 | 0 |
| TaskDuration / 3s (4x throttle) | 2.283s | 0.714–0.889s | 0.0181s |
| Style recalc / layout counts | 88 / 3 | 0 / 0 | 0 / 0 |
| Running infinite CSS animations | 5 + splash present | 0, splash absent | 0, splash absent |
| Mascot stage | canvas 500x600 | canvas 375x450 | static IMG 500x600, no WebGPU context |
| Roster faces | 8 hidden GPU snapshots | same | static WebP thumbs |

- **Visual check**: mobile screenshot `.tests-cache/mobile-static.png` shows the
  Qwen3.6 character crisp on the pedestal and roster thumbs rendered (local,
  untracked).
- **Gates**: `npm run typecheck` exit 0; `npm run test:unit` 1576 tests passed
  (asset tests included); `npm run build` exit 0; new e2e 3/3 (50.51s);
  existing `entrance-motion-and-mobile.test.ts` 9/9 (122.55s).
- **Limits / UNRUN**: still not profiled on a real phone; the static portrait is
  one frame per spec, so pool/context picker changes (body lean, ear length) do
  not visually re-render on phones/reduced-motion; local dev console shows 12
  `HEAD /local-weights/...` 404s from the dev-only mirror probe (production
  compiles `localMirrorBase` to null); deployment not run. `docs/` or
  `CLAUDE.md` not yet updated with the `npm run render:mascots` step for new
  models (asset unit test fails loudly if forgotten).

## E-019 — Responsive UI/UX audit across phone/tablet/laptop/desktop (2026-12-22)

- **Trigger**: owner asked to check UI/UX improvements overall for all sizes
  after the phone rendering passes. Audited the landing page at 11 viewports
  (`360x740`, `390x844`, `430x932`, `844x390`, `768x1024`, `1024x768`,
  `1280x720`, `1366x768`, `1440x900`, `1920x1080`, `2560x1440`; touch emulation
  on mobile cases) and docs/share/zero-tvm at 390/768/1366 with screenshots and
  DOM metrics (local ignored artifacts under `.tests-cache/ui-audit/`).
- **Findings before fixes** (system Chrome 159 headless-new):
  - `1024x768` landing: the three desktop columns left the stage 124px wide
    and the 340px ENTER slab overlapped the roster.
  - `1280x720` / `1366x768`: desktop nameplate wrapped to two lines and the
    stage collapsed to 107 / 154px tall (the side columns took their 430+340px
    maximum before the middle column got width).
  - `844x390` phone landscape: initial paint called `scrollIntoView` on the
    selected roster card, scrolling the window past the nameplate; `.cs-root`
    padding repeated the in-flow nav height so ENTER sat at the fold edge
    (at 667x375 it was below the fold).
  - Touch targets: visible nav/footer links were 15-21px tall, variant chips
    27px; after early fixes 11 footer links/logo targets stayed under 40px.
  - `docs.html` 390px: the 260px fixed sidebar stacked above the article in a
    40vh scroll box, pushing the H1 ~422px down; tables inside `.table-scroll`
    scroll horizontally (body horizontal overflow 0).
  - `zero-tvm.html` 390px: the implicit `.app` grid column expanded to 444px
    inside a 390px viewport (header/composer controls clipped offscreen); at
    768px header controls were 15-29px tall.
- **Fixes (`621d6ce`)**:
  - `public/landing.css`: stack breakpoint 900→1120px (single column at 1024);
    1121-1439px three-column rule with viewport-scaled rails and a
    `minmax(0,1fr)` stage; desktop nameplate `nowrap` + clamped font; ENTER
    `min-width: min(340px, 100%)`; coarse-pointer 40px targets for nav,
    footer links (short words get horizontal padding + negative margin),
    variant chips, split/room verbs, arrows, chat tools; compact landscape
    rule (`max-height:500px`): lore hidden, 21dvh character, `padding-top:4px`.
  - `src/landing.ts`: roster selection scrolls only the `.mb-roster` rail
    (`scrollLeft`/`scrollTop`), never the window.
  - `docs.html`: mobile "On this page" toggle (44px, `aria-expanded`) hides the
    TOC at ≤900px; `.toc-open` shows it, link click closes it; sidebar and
    topbar links 40px; breadcrumb hidden ≤520px; desktop fixed 260px sidebar
    unchanged.
  - `zero-tvm.html`: `.app` `grid-template-columns: minmax(0,1fr)`; popovers
    capped to `calc(100vw - 24px)`; phone header controls 40px; coarse-pointer
    header/dialog controls ≥40px including 768px tablets.
  - `tests/e2e/harness.ts`: `newPage(path, { waitForGate: false })` skips the
    gate wait for non-gated layout pages.
  - New `tests/e2e/responsive-layout.test.ts` (7 tests): landing at 11
    viewports (360x740, 390x844, 430x932, 844x390, 667x375, 768x1024,
    1024x768, 1280x720, 1366x768, 1440x900, 1920x1080) asserting no horizontal
    overflow, `scrollY === 0`, nameplate inside viewport, non-overlapping
    stage/verbs/panel/roster, stage height floor, ENTER within the first
    screen, and ≥40px touch targets; landscape rail-internal scroll; single-
    line desktop nameplate across the roster at 1280x720; docs phone TOC
    open/close and desktop sidebar; chat phone 390px and tablet 768px layouts.
- **Post-fix measurements**:
  - landing 1024x768: stacked, stage 996x276, plate 598x143, ENTER bottom 635,
    no overlap; 1280x720: stage 506x217; 1366x768: stage 550x262.
  - docs phone 390: body hOverflow 0, H1 top 128 (from 422), TOC toggle 44px,
    aside hidden until tap; desktop 1366 sidebar 260px and toggle hidden.
  - zero-tvm phone 390: body hOverflow 0, header 390x74, dialog 15..375,
    controls ≥40px, audit small-target count 0; share phone/tablet hOverflow 0
    with 0 small targets at the audit's 32px threshold.
  - All 11 e2e viewports pass the ENTER-in-first-screen and touch-target
    assertions (including 667x375 landscape).
- **Verification**: `npm run typecheck` exit 0;
  `node node_modules/vitest/vitest.mjs run tests/e2e/responsive-layout.test.ts
  tests/e2e/mobile-render-weight.test.ts
  tests/e2e/entrance-motion-and-mobile.test.ts` 3 files / 19 tests passed
  (209.20s, system Chrome 159); `npm run test:unit` 65 files / 1576 tests
  passed; `npm run build` exit 0. Screenshots inspected for docs phone, chat
  phone, laptop 1280 and phone landscape.
- **Limits / UNRUN**: no real phone/tablet hardware profiling; no
  Lighthouse/axe accessibility pass; docs inline prose links (README/BENCH.md/
  CLAUDE.md, 20px) remain under 40px by the inline-link exception; extreme
  short landscape heights below 375px are not in the matrix; share.html
  desktop mouse targets (nav, chat tool buttons) stay compact; deployment not
  run.

## E-020 — attention_prefill scale + shuffled-page coverage (2026-12-23)

- **Gap**: `attention_prefill` and `attention_prefill_int8` were each tested
  only on 5 query tokens over one identity page (`NUM_PAGES = 1`), while the
  engine dispatches 1024-token chunks over multi-page KV caches (CLAUDE.md
  known gap; `PAGING_PLAN.md` FALSE-1/FALSE-5 flagged the untested
  precondition). A kernel that ignored or mis-mapped `page_table_values` beyond
  page 0 would pass every test.
- **Change (`e72c517`; tests + shader header comments only, no shader logic)**:
  - `tests/kernels/compile-qwen35.mjs`: new `attention_prefill_paged` and
    `attention_prefill_int8_paged`. Each builds a 1024-token prefix + 1024-token
    chunk (2048 positions = 128 pages at pageSize 16) through a deterministic
    shuffled logical→physical page map and checks: (a) one 1024-token dispatch
    vs four 256-token dispatches bit-exact on every output row (`1024 × Q_DIM`:
    4,194,304 f16 values on qwen35, 6,291,456 on qwen38); (b) 11 sampled tokens
    at page boundaries and both chunk edges (`0,1,15,16,17,511,512,513,1008,
    1022,1023`) bit-exact against the decode kernels (`attention.wgsl` /
    `attention_int8.wgsl`); (c) identity-page negative control differs.
  - `attention_prefill.wgsl` / `attention_prefill_int8.wgsl`: headers now state
    the real precondition (prefix starts at logical page 0; pages resolved
    through `page_table_values`) instead of "identity mapping".
- **Measured** (Intel UHD gen-12lp, Vulkan Dawn, portable Node 26.15.1,
  `node tests/kernels/compile-qwen35.mjs`):
  - qwen35-4b: 26 passed, 0 failed, 4 unrun (sg32) of 30, 44.12s, exit 1
    because the 4 sg32 tests correctly report UNRUN; `attention_prefill_paged`
    and `attention_prefill_int8_paged` PASS with 0 split mismatches, 0
    sampled-decode mismatches, identity control differs in 4,188,493 /
    4,188,252 values.
  - qwen3-8-27b-4bit: 26 passed, 0 failed, 4 unrun of 30, 65.76s; both new
    tests PASS, identity control differs in 6,282,761 / 6,282,405 values.
- **Teeth check**: mutated `attention_prefill.wgsl` so only page 0 consulted
  `page_table_values` (`select(page_idx, page_table_values[page_idx],
  page_idx == 0)`). The old 5-token tests stayed PASS and
  `attention_prefill_paged` failed with 45,027 sampled-decode mismatches
  (identity control differed in 4,188,107). Restored; green again. (A blunter
  mutation that deleted the table read entirely dropped binding 1 from the
  derived layout and failed bind-group validation — not a useful teeth check.)
- **Verification**: `npm run typecheck` exit 0; `npm run test:unit` 1576/1576
  passed; `npm run build` exit 0.
- **Limits / UNRUN**: no subgroup-matrix adapter, so the matrix-unit E5 arm and
  32-lane `_sg` tests remain UNRUN (exit 1 by design); `attention_prefill_seg`
  still tests one identity page; `validate-model` is still ~20 tokens vs 32k;
  no weights/real-weight or browser run.

## E-021 — attention_prefill_seg multi-page shuffled prefix (2026-12-23)

- **Gap**: `attention_prefill_seg` (the packed/Kev branch prefill kernel) was
  tested only on a 5-slot prefix in one identity page with branches of 3 and 4.
  Real Kev states are hundreds of tokens long, can arrive physically shuffled,
  and often end mid-page. A kernel that ignored `page_table_values` past page 0,
  mis-mapped pages, or read past `state_len` into the partial last page would
  pass every test (E-020 limit).
- **Change (`45618d1`; tests + shader header comment only, no shader logic)**:
  - `tests/kernels/compile-qwen35.mjs`: new `attention_prefill_seg_paged`.
    A `(64*PAGE_SIZE + 5)`-slot prefix (1029 slots = 65 pages at pageSize 16)
    is written through a deterministic shuffled logical→physical page map; four
    branches (`[3,4,2,5]`, 14 chunk tokens) are packed in one chunk with segment
    ids and their K/V only in the chunk buffers, with the last branch's K/V left
    stale in the page tail past `state_len`. Every output row (`14 × Q_DIM`)
    must be bit-exact against branch-by-branch `attention_prefill` over the same
    shuffled table. Negative controls: identity table on the same pages must
    differ (table traversal is real), and a one-segment mask must differ (branch
    mask is applied).
  - `attention_prefill_seg.wgsl`: header now states the verified precondition
    (prefix starts at logical page 0; pages resolved through
    `page_table_values`) and the fixture that pins it, replacing the bare
    "read from the PAGED cache" prose.
- **Measured** (Intel UHD gen-12lp, Vulkan Dawn, portable Node 26.15.1,
  `node tests/kernels/compile-qwen35.mjs`):
  - qwen35-4b: 27 passed, 0 failed, 4 unrun (sg32) of 31, 44.87s (final rerun
    90.70s, host-load variance), exit 1 only because the 4 sg32 tests report
    UNRUN; `attention_prefill_seg_paged` PASS: 0 mismatches, identity-table
    control differs in 57,234 values, one-segment control differs in 44,911.
  - qwen3-8-27b-4bit: 27 passed, 0 failed, 4 unrun of 31, 65.52s (final rerun
    74.24s); new test PASS: 0 mismatches, identity-table control differs in
    85,858 values, one-segment control differs in 67,382.
- **Teeth check**: mutated `attention_prefill_seg.wgsl` so only page 0 consulted
  `page_table_values` (`select(page_idx, page_table_values[page_idx],
  page_idx == 0)`). The old `attention_prefill_seg 3+4` test stayed PASS while
  `attention_prefill_seg_paged` FAILED with 57,278 mismatches (26 passed,
  1 failed, 4 unrun of 31, 83.05s). Restored; green again.
- **Verification**: `npm run typecheck` exit 0; `npm run test:unit` 1576/1576
  passed (65 files, 62.97s); `npm run build` exit 0.
- **Limits / UNRUN**: matrix-unit E5 arm and 32-lane `_sg` tests UNRUN; no
  weights/real-weight or browser run; the Kev packed path itself is still only
  kernel-tested here (no end-to-end decision-model run); `validate-model` ~20
  tokens vs 32k.

## E-022 — KV page-table writers + llama32 full-model paging gate (2026-12-23)

- **Gap**: `PAGING_PLAN.md` §2.2. Every KV *writer* (`kv_append`,
  `qk_norm_rope_append`, `kv_quantize_int8`, the five `qkv_fused*` siblings)
  computed `position / PAGE_SIZE` and ignored `page_table_values`, while the
  readers resolved every page through it. The engine's table is still the
  identity, so a permuted table silently corrupted the cache (fluent wrong
  output, not a crash) — blocking Phase 3's resident allocator.
- **New local capability**: downloaded `.weights-local/Llama-3.2-1B-Instruct-4bit`
  from the public `mlx-community` mirror (model.safetensors 695,283,921 B +
  index/config/tokenizer; `.weights-local/` is gitignored). This primes the
  dense MLX fixture and enables real full-model gates on the local GPU.
- **Pre-fix baseline (falsifier on HEAD, `node scripts/paging-test.mjs llama32`,
  pre-change script default expectation)**:
  - weights ready 13s (1 shard, 228 buffers); 88 tokens = 6 pages of 2048.
  - identity controls (scalar + shipped): `max|Δlogit|` 0.00 (0/128,256).
  - reverse / rotate / page-0→high: `max|Δlogit|` 10.4 / 9.55 / 9.61 in scalar
    and 10.4 / 9.56 / 9.61 in shipped; 128,256/128,256 logits differed.
- **Change**:
  - Shaders: `kv_append` (binding 5), `kv_quantize_int8` (6),
    `qk_norm_rope_append` (7), `qkv_fused` / `_sg` / `_sg_vec4` / `_tiled_sg` /
    `_tiled2sg` (7) now resolve `page_no = page_table_values[position /
    PAGE_SIZE]`. **Slot arithmetic bug caught by the tests**: the first cut kept
    `slot = position - page_no * PAGE_SIZE`, which subtracts the *physical*
    page number; the shuffled fixtures failed immediately (`qkv_fused` max rel
    err 4.35e2) and the fix uses `position % PAGE_SIZE`. Bindings appended at
    the end so a missed bind site fails loudly instead of shifting buffers.
  - `engine-core.ts`: appended `B.pageValues` to every writer bind group —
    decode hybrid int8/f16, unfused qkFused and int8/f16 append, fused int8
    quantizer, fused f16 `qkv_fused*`, and both chunk-path append/quantize
    sites.
  - `model-smoke.html` `__pageTableCheck`: allocates int8 KV for `int8KV`
    variants and frees the engine + KV buffers per arm.
  - `scripts/paging-test.mjs`: default now asserts bit-identical logits under
    every permutation; `--expect-fail` keeps the pre-fix assertion available;
    added an `int8KV` mode (words + scales writers).
  - Kernel tests now pass shuffled tables: `run.mjs` (`kv_append`,
    `qkv_fused`; registered `qkv_fused_tiled_sg` / `qkv_fused_tiled2sg` at
    minSg 32), `compile-qwen.mjs` (`qk_norm_rope_append`, `qkv_fused`,
    `kv_append`, `kv_quantize_int8`), `compile-qwen35.mjs`
    (`kv_quantize_int8_wide`, gated-attn chain binding), `real-weights.mjs`
    (identity table binding added; not run).
- **Test-first red baseline**: with the new shuffled fixtures and old shaders,
  `npm run test:kernels` failed `kv_append` (6144 mismatched cache slots) and
  `qkv_fused` (max rel err 1.00), plus WebGPU validation errors for missing
  bindings 5/7.
- **Measured after (Intel UHD gen-12lp, local Chrome/WebGPU, portable Node
  26.15.1)**:
  - `node scripts/paging-test.mjs llama32`: **12/12 PASS, `max|Δlogit|` 0.00
    (0/128,256 differ)** for identity (control), reverse, rotate-by-1 and
    page-0→high in scalar, shipped and int8KV modes; before the change the same
    script gave 9.55–10.4.
  - `npm run test:kernels`: **33/33 kernels correct** (25 skipped — 32-lane
    subgroups unavailable on this 16-lane adapter), including `kv_append` 0
    mismatches and `qkv_fused` max rel err 7.99e-4.
  - `npm run test:kernels:qwen`: **18/18 correct** (8 skipped), including
    `qk_norm_rope_append` max abs err 9.77e-4 / 0 stray writes,
    `kv_quantize_int8` 0 bad scales, `kv_append` 0 mismatches.
  - `test:kernels:qwen35` / `:qwen38`: 27 passed / 0 failed / 4 unrun of 31
    each; `kv_quantize_int8_wide` packed with shuffled page table; gated-attn
    chain 3 decode steps max err 1.93e-3 / 2.20e-3.
  - `node scripts/chunk-prefill-test.mjs llama32`: PASS scalar and shipped
    token-identical (24 tokens over 150-token prompt; 3 chunks in one arm,
    6 total; 0 GPU errors; chunked 6.76s vs per-token 11.20s scalar, 7.28s vs
    9.66s shipped).
  - `tests/e2e/llama32.test.ts`: PASS (1/1, final run 76.84s; reply asserted
    to contain "paris" and stop cleanly). First cold run timed out at the
    360s vitest timeout before diagnosis; a diagnostic showed boot healthy at
    30s (Ready) and two later runs passed (119.10s, 76.84s) — recorded as
    harness/host variance, not a product failure.
  - `npm run typecheck` exit 0; `npm run test:unit` 1576/1576 (65 files,
    67.29s); `npm run build` exit 0.
- **Teeth check**: mutated `kv_append.wgsl` to honor the table only for logical
  page 0 (`select(page_table_values[logical], logical, logical != 0)`).
  `npm run test:kernels` failed `kv_append` (6144 mismatches) while `qkv_fused`
  stayed green; `paging-test.mjs llama32` failed scalar and shipped reverse
  (`max|Δ|` 1.98) and rotate (`4.52`) with all 128,256 logits differing, while
  int8KV stayed green (different writer) and the page-0→high permutation
  passed as expected (page 0 still honored). Restored; final paging run 12/12
  PASS.
- **Limits / UNRUN**: `qkv_fused_sg`, `_sg_vec4`, `_tiled_sg`, `_tiled2sg`
  runtime tests are UNRUN on this 16-lane adapter (compiled only); no qwen3 or
  Phi-3 weights locally, so `qk_norm_rope_append` and `qkv_fused*` are verified
  at kernel level with shuffled tables (Phi-3/Qwen3 dims), not end-to-end;
  `real-weights.mjs` needs mlx reference dumps; MLA stays flat (Phase 4); the
  engine's own table remains the identity until Phase 3; `validate-model`
  still ~20 tokens vs 32k.

## E-023 — qk-norm page-table full-model coverage + embed fixture fix (2026-12-23)

- **Goal**: close the E-022 gap for `qk_norm_rope_append` by exercising the
  `fuseqk` decode path end-to-end under a permuted page table, using the
  smallest public qkNorm fixture.
- **New local mirror**: downloaded public
  `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ` into gitignored
  `.weights-local/Qwen3-Embedding-0.6B-4bit-DWQ` (model.safetensors
  335,296,756 B + config/tokenizer/index). Registered spec `?model=embed`,
  `qkNorm: true`, MLX affine, maxPages 512.
- **Change**:
  - `scripts/paging-test.mjs`: added a `fuseqk` mode
    (`{ fuseQkNorm: true }`). On qkNorm specs this routes decode through
    `qk_norm_rope_append`; on llama32 (no qkNorm) it is the scalar path.
    `model-smoke.html` `__pageTableCheck` already takes arbitrary variants, so
    no page change was needed.
  - `tests/e2e/embed.test.ts`: fixed the prompt fixture. The old ids
    (`151644,198,3838,374,279,14990,3361,151643` vs
    `151644,198,16748,279,10146,151643`) decode through the checkpoint's
    tokenizer to `"What is the helloROM"` vs `"ки the verify"` and are
    near-collinear in this checkpoint (cosine 0.9994 > the 0.99 assertion).
    New ids decode to `"The capital of France is Paris"` and
    `"def add(a, b): return a"` (both ChatML-framed, terminator 151643):
    measured cosine **-0.05995**. The dimension/norm/cosine assertions are
    unchanged.
- **Configuration check**: verbose log (`ZTVM_PAGE_LOG=1`) shows the `fuseqk`
  arms build engines with `fuseqk=on` (8 of 32 builds; scalar/shipped/int8KV
  build `fuseqk=off`), so the bit-identity is the qk-norm writer being
  exercised, not a relabeled scalar arm.
- **Measured** (Intel UHD gen-12lp, local Chrome/WebGPU, portable Node 26.15.1):
  - `node scripts/paging-test.mjs embed`: **16/16 PASS, `max|Δlogit|` 0.00
    (0/151,669 differ)** for identity/reverse/rotate/page-0→high in scalar,
    shipped, fuseqk and int8KV modes; weights ready 10–13s.
  - `node scripts/paging-test.mjs llama32`: **16/16 PASS, `max|Δ|` 0.00
    (0/128,256 differ)** with the added fuseqk mode (same path as scalar there).
  - `tests/e2e/embed.test.ts`: PASS 1/1 (18.95s); cosine after fixture fix.
  - Fresh-page vs resident-engine and reversed-order embeddings are identical
    (cos 1.000000); order/reuse contamination ruled out. Meaningful prompt
    separation: France/Germany 0.977, sentence/code 0.584 unframed and -0.060
    framed; the old gibberish pair 0.9994.
  - `npm run test:kernels:qwen`: 18/18 correct (8 skipped); typecheck 0;
    `npm run test:unit` 1576/1576; `npm run build` 0.
- **Teeth check**: mutated `qk_norm_rope_append.wgsl` to honor the table only
  for logical page 0 (`select(page_table_values[logical], logical, logical !=
  0)`). `test:kernels:qwen` failed `qk_norm_rope_append` (max abs err 2.31e+0,
  1024 V mismatches); `paging-test.mjs embed` failed only the fuseqk
  reverse/rotate arms (`max|Δ|` 1.15e+1 / 1.66e+1, 151,668/151,669 differ),
  while scalar/shipped/int8KV stayed green and page-0→high passed as expected.
  Restored; final paging runs 16/16 on both specs.
- **Limits / UNRUN**: `qkv_fused*` still has no full-model page-table run —
  llama32 and embed are MLX-affine and cannot run the fused path, and no
  Phi-3/MLC weights are primed; `_sg` variants remain runtime-UNRUN on this
  16-lane adapter (compiled only); `real-weights.mjs` needs mlx reference
  dumps; MLA stays Phase 4; engine table still identity until Phase 3.

## E-024 — PAGING_PLAN Phase 3.1 + 3.2: pool capacity split + page-column allocator (2026-12-23)

- **Scope**: first two steps of Phase 3, pure TypeScript/headless (no GPU
  execution needed): decouple physical pool capacity from the per-sequence
  context ceiling, and build the resident page-column allocator with its
  seeded property test before wiring per-sequence page tables.
- **Change 1 — §3.1 pool capacity split (`161da8d`)**:
  - `model-spec.ts`: optional `ModelSpecBase.poolPages` (default `maxPages`),
    derived `ModelSpec.poolPages`; requires integer `>= maxPages`; MLA rejects
    a larger pool (flat-indexed, no page table — Phase 4).
  - `maxContext = maxPages × pageSize` remains the sequence ceiling.
    `allocKVPages`, `allocKVPagesInt8`, `B.pageValues`, identity table fill,
    `setPageTable` length, `max_num_pages` uniforms (f16/split-K/int8),
    `kvApp` `num_pages` (decode + chunk), `allocateLayerWeights`,
    `shader-prelude MAX_PAGES` and allocation logs follow `poolPages`.
  - `specWithCtx`: default specs move `poolPages` with `maxPages`; an
    explicitly larger pool is preserved and widened only if the new ceiling
    exceeds it.
  - `kv-budget.test.ts` asserts `maxPages × pageSize === maxContext`,
    `poolPages >= maxPages`, MLA equality, and prices `poolPages` against the
    ~1 GiB budget; `stage-state-scope.test.ts` and `mlx-repack.mjs` use
    `poolPages`; new `pool-pages.test.ts` covers defaults/validation/MLA/
    allocator sizes/`specWithCtx`; `engine-ownership.test.ts` builds a fake
    engine with `poolPages > maxPages` and checks `pageValues` is
    `poolPages × 4`, `setPageTable` validates `poolPages`, `maxContext`
    unchanged.
- **Change 2 — §3.2 allocator (`9dfe0b6`)**:
  - `src/zero-tvm/page-column-pool.ts`: `PageColumnPool(capacity)` with free
    and cold stacks, separate `liveRefs` / `pooled` / `pinned` / `state`
    arrays, and per-column 128-bit `chainHash` storage (cleared on free/
    realloc, for Phase 3.4). `alloc()` pops free, else reclaims a cold
    unpinned column, else null; `retain`/`release` (double release throws;
    last ref → cold if pooled, free otherwise); `markPooled`, `pin`/`unpin`,
    `evict` (only cold unpinned); counts/state/ref/pool/pin/hash getters and
    `freeSnapshot()`.
  - `tests/unit/page-column-pool.test.ts`: explicit contracts (partition, the
    pooled+live-ref information-disclosure regression, pinned cold skipped by
    alloc/evict, chainHash lifecycle, throws) and seeded mulberry32 property
    test over ~32k ops (seeds 1/7 cap 16 × 12k; seed 99 cap 4 × 8k) verifying
    state, refs, flags, hashes, counts and partition after every op, then
    teardown to `freeSnapshot().length === capacity` and full re-allocation.
- **Measured / verification**:
  - `npm run typecheck` exit 0; `npm run test:unit` 1593/1593 passed (67 files,
    45.55s); `npm run build` exit 0.
  - `npm run test:kernels` 33/33 (25 skipped sg32); `test:kernels:qwen` 18/18
    (8 skipped); qwen35/qwen38 27 passed / 0 failed / 4 unrun of 31 each.
  - `node scripts/paging-test.mjs llama32` 16/16 PASS `max|Δ|` 0.00
    (0/128,256 differ) after the engine-core changes; `chunk-prefill-test.mjs
    llama32` token-identical, 0 GPU errors.
  - Teeth: removing the pinned-cold skip in `alloc()` failed the property test
    at step 268 (seed 1), step 228 (seed 7), step 86 (seed 99) and the explicit
    pinned-cold test; restored, 9/9 pool tests green.
- **Limits / UNRUN**: the allocator is not wired into the engine yet — per-
  sequence page tables (3.3), attach/tail COW (3.4) and entry eviction (3.5)
  remain; engine's own table is still the identity; no shipped spec sets
  `poolPages > maxPages`; MLA rejected for pooling until Phase 4.

## E-025 — PAGING_PLAN Phase 3.3: sequence page table mapped at allocation (2026-12-23)

- **Scope**: wire one sequence's logical pages to physical pool columns as
  pages are first touched, replacing the boot-time identity fill; keep the
  snapshot format and all readers/writers paging-correct under arbitrary
  physical placement.
- **New module `src/zero-tvm/sequence-page-table.ts`**:
  - `SequencePageTable(pool, pageSize)`: lazy `ensurePages(count)` /
    `ensurePosition(position)` / `ensureTokenRange(start, len)` append missing
    columns in logical-page order and return only the new `{page, column}`
    assignments; idempotent on replays (returns empty), atomic on pool
    exhaustion (releases partial allocations, table unchanged).
    `adoptPermutation(pageVals)` backs `setPageTable` (validated permutation
    of every pool column, one live reference each, only on an untouched
    table). `columnOf(page)` / `columnsSnapshot()` / `pageCount`.
  - `DeferredReleases(pool)`: the §3.3 ordering rule. `noteSubmit()` tracks
    submit ordinals; `release(columns)` tags frees with the submit count issued
    so far; `noteCompleted(through)` releases only once completion through that
    submit is confirmed (FIFO), so a PIPELINE_DEPTH = 2 in-flight submit cannot
    still be reading a column that a second sequence was handed. 3.3 has no
    free call site yet — 3.4/3.5 must route every column free through it.
- **Allocator order option**: `PageColumnPool(capacity, order)` with
  `'ascending'` (default, pops 0,1,2,…) or `'descending'` (pops
  capacity−1, capacity−2,…), the reverse-allocation gate's source of
  non-identity mappings.
- **Engine wiring (`engine-core.ts`)**:
  - The identity fill at boot is gone for non-MLA; `B.pageValues` starts
    empty and `SequencePageTable` is built from `new PageColumnPool(poolPages,
    pageColumnOrder)`. MLA keeps the flat identity table, refuses
    `pageColumnOrder` and `setPageTable` (naming mla_kv_write/mla_scores/
    mla_combine), pending Phase 4.
  - `writeStepState` ensures the page holding `position` and publishes new
    entries with ONE 4-byte `queue.writeBuffer` per new page before the
    submit; `chunkPrefill.record` does the same for its token range before its
    submit; packed chunks write no KV and assert `ceil(stateLen/pageSize)`
    prefix pages are mapped. `nnzPages` is checked against the table
    (`nnzPages <= pageCount`): equality on a monotonic first pass, ≤ on
    replays.
  - `exportKV` gathers logical page p from `columnOf(p)` in batched 64 MiB
    readbacks; `importKV` validates byte lengths, ensures pages, and scatters
    logical page p into `columnOf(p)` (f16 or int8 page/scales strides). The
    snapshot format stays logical-page order.
  - Seams: `DecodeEngineOptions.pageColumnOrder`, `readPageTable()`.
  - `model-smoke.html`: `__poolPages`, `__pageSize`, `__pageAllocCheck`,
    `__reuseCheck`; `__kvRoundTrip` accepts an order. Fixed pre-existing
    missing `await mk()` in `__poolRun`'s restore/negative arms (from when
    `mk` became async) so `kv-pool-test.mjs` can run again.
  - `scripts/paging-test.mjs`: permutations sized by `poolPages`; adds the
    §3.3 allocation-order gate (ascending vs descending table readback,
    identical 8 tokens and logits on a 90-token prompt crossing into page 6
    during pipelined decode) and `debugCompareReuse` (startPos = len−1,
    max|Δ| = 0). `scripts/kv-export-test.mjs --reverse` runs round trips on
    descending allocation.
- **Measured / verification**:
  - `npm run typecheck` exit 0; `npm run test:unit` 1612/1612 (68 files,
    51.25s); `npm run build` exit 0; `npm run test:kernels` 33/33 (25
    skipped).
  - `node scripts/paging-test.mjs llama32`: all 16 permutation arms
    `max|Δlogit| 0.00`; allocation order: ascending table `0..6 -> 0..6`,
    descending `0..6 -> 2047..2041`, reverse differs (page 0: 0 vs 2047), 8
    tokens identical, logits 0.00 in scalar/shipped/fuseqk/int8KV; reuse
    startPos 87 of 88, `max|Δ| 0.00` (mean 0.00).
  - `node scripts/paging-test.mjs embed`: same structure; descending
    `511..505`, 0/151,669 logits differ, reuse 87/88 `max|Δ| 0.00`.
  - `node scripts/kv-export-test.mjs llama32` with default, `--int8`,
    `--reverse`, `--int8 --reverse`: all PASS — 68-token snapshot, 16/16
    continuation identical to control, 0 GPU errors (int8 also 16 scale
    buffers per layer).
  - `node scripts/kv-pool-test.mjs llama32`: PASS — saved 127 tokens,
    restored 127/127, reused 127 of 152, 16/16 tokens identical, tampered
    fingerprint refused, restore 3.12–3.39 s across two runs, 0 GPU errors.
  - `node scripts/chunk-prefill-test.mjs llama32`: token-identical, 3 chunks,
    0 GPU errors. `tests/e2e/llama32.test.ts`: PASS (65.79 s).
  - Teeth: removing `DeferredReleases`' completion gate failed 3 unit tests
    (two batch tests + the two-sequence hazard test); making the engine ignore
    `pageColumnOrder` failed paging-test's descending-table and reverse-differs
    checks in all four modes (ascending table/logits/tokens still passed);
    making `exportKV` gather by raw page index failed
    `kv-export-test --reverse` ("restored continuation IDENTICAL to control"
    diverged at token 0) while ascending unaffected.
- **Limits / UNRUN**: real phi3/qwen3/qwen35 checkpoints (only llama32 and
  embed mirrors are primed locally), real-weight hybrid GDN/MoE paths,
  `poolPages > maxPages` on a real GPU (headless write-shape only), 8-bit
  weight (`kevq8`) paths, 32-lane subgroup variants and MLA engines are
  UNRUN. Snapshot edge cases not exercised by the GPU gates: `tokens = 0`,
  non-page-aligned hybrid snapshots under descending allocation, and import
  into a `setPageTable`-adopted non-monotonic table (static audit found no
  stride/alignment issue). `DeferredReleases` has no engine call site yet (no
  free path in 3.3) and is proven as a pure-TS gate, not against real queue
  completions; attach/tail COW (§3.4) and entry eviction (§3.5) remain; no
  shipped spec sets `poolPages > maxPages`. Independent reviewer
  (`opencode/hy4-flash-free#high`): approve with nits, no blocking/major
  findings.

## E-026 — landing value proposition above the fold (2026-12-23)

- **Feedback**: after the mobile render-weight passes a visitor reported the
  page "works now, zero lag" with one suggestion — put the value proposition
  above the fold on load.
- **Findings**: the entrance opened on the character-select screen with no
  product statement. The only copy naming the product was the 2.6 s splash's
  `LLM inference in the browser · hand-written WGSL` (desktop first visit
  only, `aria-hidden`; phones skip the splash), decorative corners, and the
  meta description. The root also carried a second nav-height of dead top
  padding (72px mobile / 76px desktop) because the sticky nav is already in
  flow.
- **Change**:
  - `src/landing.ts`: first child of the scene is
    `<header class="cs-value">` with
    `<h1 class="cs-value-main">Run an LLM in your browser tab.</h1>` and
    `<p class="cs-value-sub">Hand-written WGSL kernels, no ML framework —
    weights download once, then tokens stay on your GPU.</p>` — the page's
    only `h1` (the model name stays the biggest type).
  - `public/landing.css`: new `value` grid row in the base and mobile
    templates; the dead top padding is reclaimed (mobile 72 → 14px, desktop
    76 → 22px) so the header sits above the nameplate without moving the
    select screen off the fold; desktop top ornament moved to `top: 6px`
    inside the root; header hidden in `.cs-chatting` / `.cs-deciding` /
    `.cs-swarm` (swarm grid row removed so nothing shifts); short landscape
    (≤1120px, ≤500px height) keeps the headline line only, hides the sub,
    trims the plate divider/name/char height so both verbs stay on screen.
  - `tests/e2e/responsive-layout.test.ts`: the all-viewports loop asserts the
    header is visible, entirely above the fold, non-overlapping
    nav/plate/stage/ENTER, is the single visible `h1`, carries the
    browser/WGSL copy, and is not `aria-hidden`; a fresh-tab test proves the
    first-load splash clears and the header is visible, and that adding
    `cs-chatting` / `cs-deciding` / `cs-swarm` hides it.
- **Measured** (system Chrome, layout rects at scrollY 0, final code):
  - phone 390x844: header 75–131 (h 57; main 19, sub two lines), plate
    141–297, ENTER 617–675, room 685–725 — all inside 844.
  - phone 360x740: header 75–131, plate 141–298, ENTER 584–642, room
    652–692.
  - tablet 768x1024: header 75–116 (sub single line), plate 126–261, ENTER
    581–640, room 650–690.
  - landscape 844x390 / 667x375 / 740x360: header single line 63–78, plate
    84–162, stage 166–242, ENTER 250–309, room 319–359 — both verbs stay in
    the fold at all three heights.
  - desktop 1280x720: header 83–127, ornament 67–79, plate 137–277, stage
    285–506 (h 220), ENTER 518–577. 1440x900: header 83–128, plate 138–283,
    stage 291–686 (h 395), ENTER 698–757.
- **Verification**: `npm run typecheck` exit 0; `npm run test:unit`
  1612/1612 (68 files); `npm run build` exit 0;
  `tests/e2e/responsive-layout.test.ts` 8/8 (46.77 s);
  `entrance-motion-and-mobile` + `mobile-render-weight` 12/12 (144.94 s);
  `gate` + `boot-card-fits-the-panel` 6/6 (44.41 s). Teeth: temporary
  `#models .cs-value { display: none !important }` failed both new checks
  (`value proposition hidden`) and the all-viewports loop; restored green.
- **Limits / UNRUN**: real phones (iOS Safari / Android) not profiled; CI's
  lavapipe e2e job will run the geometry assertions headless. The no-JS
  fallback still has no static value line before `#swarm`.

## E-027 — PAGING_PLAN §3.4: resident attach + tail-page COW (2026-12-23)

- **Scope**: attach a frozen resident KV prefix to a sequence by sharing its
  full pages through the pool reference count and copying only a partial tail
  page on write. Pure-attention whole-model engines only; hybrid (GDN blob),
  MLA and pipeline stages refuse.
- **Change**:
  - `sequence-page-table.ts`: `ResidentEntry`; `SequencePageTable.attachPrefix(
    fullColumns, tailSource)` retains full pages (`pool.retain`), allocates
    ONE fresh column for the tail if present (validating the tail source
    without referencing it), rolls back retained refs on exhaustion, returns
    the assignments; `dropMappings()` drops the mapping and returns the
    sequence's columns for the caller to release.
  - `engine-core.ts`: keeps `columnPool` + `DeferredReleases`; every
    `queue.submit` goes through `submitEncoder()` (counts submits).
    `captureEntry()` marks mapped columns pooled, takes one entry reference
    each, drops the sequence refs synchronously, clears absorbed.
    `attachEntry(entry)` (empty engine only) shares full pages by reference,
    copies the partial tail into a fresh column per KV buffer and per int8
    scales buffer through one tracked scratch page in ONE encoder (WebGPU
    rejects same-buffer `copyBufferToBuffer`: first run failed with "Source and
    destination are the same buffer" and zeroed tail copies), publishes the
    adopted page table entries with the usual 4-byte writes, sets absorbed to
    the entry ids and `attachedFloor = L`. `detach()` drops mappings, clears
    floor/absorbed/GDN position/rewind ring, routes refs through
    `DeferredReleases` and confirms after `await queue.onSubmittedWorkDone()`.
    Guard: `writeStepState` and `chunkPrefill.record` throw for positions
    below `attachedFloor`; `resetKVTracking` throws while attached;
    `importKV` returns false while attached; `prefixReuse: false` refuses
    attach; a COW encode/submit failure rolls the attached mapping back.
    `captureEntry`/`detach` reset the GDN position and stale `lastPrefill`.
    Seams: `reuseForwardLogits`, `readPagePool`.
  - `tests/unit/sequence-page-table.test.ts`: five unit cases (share + private
    tail, page-aligned no allocation, refusals/duplicates/free columns, rollback
    on exhaustion, dropMappings).
  - `model-smoke.html` `__attachCheck` + `scripts/attach-test.mjs`: the gate,
    including a divergent chunked-`generatePipelined` arm for the chunk guard.
  - Independent reviewer (`opencode/hy4-flash-free#high`): approve with nits
    (no blocking/major); nits addressed: COW-failure rollback, chunk-guard
    gate + M4, stale diagnostics reset, prefixReuse refusal.
- **Scope vs plan text**: attach is `attachEntry(entry)` on an empty engine
  instead of `attach(entry, promptIds)` (the floor guard enforces extension).
  Entries hold one live reference per column, so alloc cannot reclaim them
  while alive; the plan's cold-entry accounting and "pooled bit moves to the
  COW'd tail on in-place extension" belong with live-entry publishing + §3.5.
- **Measured (llama32, local Chrome/WebGPU + `--descending`)**:
  - entry 53 tokens = 3 full + 5-slot tail (4 pages): ascending [0,1,2,3],
    descending [2047,2046,2045,2044]; capture → referenced 4, free 2044,
    refs 1 pooled true on all 4.
  - arm attach A/B (12-token continuations crossing into page 4): full pages
    refs 2 pooled; private COW tail columns 4 / 8 (descending 2043 / 2039),
    refs 1 unpooled; entry tail col refs 1 pooled; GPU table [0,1,2,4] /
    [0,1,2,8] (desc [2047,2046,2045,2043] / [2047,2046,2045,2039]).
  - reuse startPos 53 of 65; reused vs fresh from-zero logits max|Δ| 0.00e+0
    (0/128256 differ) in f16 and int8KV; entry tail bytes diff 0 (int8 scale
    bytes diff 0 too); full page 0 diff 0.
  - after extension: 5 mapped pages, shared prefix refs 2; detach: mapped 0,
    referenced 4, free 2044, pending 0; entry refs back to 1.
  - guard: divergent prompt throws `writeStepState: position 52 would rewrite
    tokens 0..52 shared with a resident entry ... call detach()`; entry bytes
    unchanged; a divergent prompt 10 tokens below the boundary with the
    23-token continuation (chunked loop) throws `chunk prefill: position 43
    would rewrite tokens 0..52 shared ...` and leaves the last shared full
    page byte-identical (0 diff); double attach and capture-while-attached
    refuse.
  - chunked pipelined arm: 23-token continuation, reused 53, chunks 1,
    generated tokens identical to the from-zero control; 0 GPU errors.
- **Mutations (all restored green)**:
  - M1 skip the COW copy submit: gate red on logits — max|Δ| 3.24e-1 /
    2.51e-1 (f16), 3.22e-1 / 2.49e-1 (int8KV), 0 GPU errors.
  - M2 share the tail column instead of COW: gate red on private-tail identity,
    pool counts and byte checks — entry tail changed 22,474 / 22,485 B (f16),
    11,132 / 11,144 B + 352 / 351 scale bytes (int8KV), guard bytes changed;
    logits alone stayed 0, so the byte/ownership assertions are what catch tail
    aliasing.
  - M3 disable the floor guard: gate red (`divergent rewind refused — did not
    throw`) in both modes.
  - M4 disable the chunk-prefill floor guard: gate red (`divergent chunked
    rewind refused — did not throw`; chunk guard last full-page bytes changed
    1,997 B f16 / 1,002 B int8KV).
- **Regression**: `paging-test.mjs llama32` PASS; `kv-export-test.mjs llama32
  --reverse` 7/7 PASS (16/16 continuation identical, 0 GPU errors); units
  1617/1617; typecheck 0; build 0.
- **UNRUN**: phi3/qwen3/qwen35/embed checkpoints; hybrid/MoE real weights; GDN
  blob attach; MLA; 32-lane subgroup / matrix-unit variants; `poolPages >
  maxPages` exhaustion path; §3.5 eviction; §3.6 decoy.

## E-028 — PAGING_PLAN §3.5: resident entry registry + tail-first cost-aware eviction (2026-12-23)

- **Scope**: eviction policy + allocator hook layer over `PageColumnPool`,
  pure TS and headless. No engine registry yet; `captureEntry`/`attachEntry`
  remain caller-held and engine behavior is unchanged.
- **Change**:
  - `src/zero-tvm/resident-entry-pool.ts`: `ResidentEntryPool({pool,
    pageSize, floorPages?})`, default `RESIDENT_ENTRY_FLOOR_PAGES = 4`.
    `register(id, entry)` adopts the entry's entry-owned live references
    (validates shape, distinct columns, `stateOf === 'referenced'`, >= 1 live
    reference, `isPooled` — an unpooled live-sequence column is refused
    because its later release would send it COLD while the entry still names
    it — and no other registered owner); `touch(id)` bumps the last-attach
    tick; `truncate(id, keepPages)` drops tail pages (refuses below floor);
    `reclaim(needed)` frees at most `needed` columns by truncating victims
    tail-first, one page per step. `dropTo` releases `pool.release(col)`
    (pooled -> COLD) then `pool.evict(col)` (-> FREE); stops if the tail
    column has `liveRefCount !== 1` (external live reference) or is pinned,
    never skipping a page; `ids` becomes `ids.slice(0, keptPages * pageSize)`.
    `get(id)` returns a snapshot copy; `dispose()` clears this registry's
    allocator hook (idempotent).
  - Victim order: `pages - floorPages` ascending (fewest reclaimable tail
    pages first), tie-break last-attach LRU, then id. Rationale recorded in
    PAGING_PLAN §3.5 RESULT: the plan's own 3-col-hot vs 1250-col-cold example
    rejects plain last-attach LRU; cost-aware order keeps large prefixes while
    cheap excess tail exists and the floor stops erosion.
  - `src/zero-tvm/page-column-pool.ts`: `alloc()` split into `takeAvailable()`
    + `alloc()`; new `setReclaimer(fn)` called only when free and cold are
    exhausted, retried once when `fn()` returns > 0, else null. Exclusive
    slot: installing a different reclaimer while one is present throws;
    `clearReclaimer(fn)` removes only its own. Reentrancy guard: an `alloc()`
    made from INSIDE the reclaimer returns null instead of recursing.
    `ResidentEntryPool` installs `reclaim(1)` and `dispose()` clears it.
  - `tests/unit/resident-entry-pool.test.ts`: 12 tests — registration +
    validation (including unpooled live-sequence column refused without
    mutating the pool); tail-first truncation 85 tokens (6 pages) -> 80 -> 32
    on floor 2 with exact ids/column prefixes; floor stops a 6-page entry at
    4 pages (`truncate('e', 5)` frees 1; `reclaim(10)` then frees 1 more;
    `reclaim(1)` returns 0); pinned tail skipped; live-attach verify (entry 85
    tokens/6 pages, attached sequence shares 5 full pages + private COW col 6
    on cap 10; holding allocations yields free 7,8,9 then the entry's unshared
    tail col 5 (ids 85 -> 80); final `alloc()` returns null; live table
    `[0..4,6]` intact at refs 2; counts `{free:0,cold:0,referenced:10}`);
    large/small policy (cap 40, large 24 pages, small 12, floor 4: 6
    touch+demand cycles drain small 12 -> 6 (alloc cols 35..30) with large
    untouched though its lastUsed is older; 2 cycles put small at floor 4;
    next demand truncates large 24 -> 23 only; both prefixes contiguous);
    equal-size tie-break picks LRU; exclusive reclaimer ownership + idempotent
    `dispose()` + second registry after dispose; reclaimer hook fires only
    after free+cold exhaustion, retries once, prefers cold, null on 0; nested
    `alloc()` from the reclaimer returns null.
- **Mutations (restored green)**:
  - M5 victim order = plain last-attach LRU: 1 failed | 9 passed (the
    large-entry survives test fails — large truncated first).
  - M6 floor off-by-one (`reclaimable <= 0` -> `< 0`): 3 failed (truncation,
    floor, large-entry tests).
- **Verified**: `npm run typecheck` 0; `npm run test:unit` 1629/1629;
  `npm run build` 0; `paging-test.mjs llama32` PASS; `attach-test.mjs llama32`
  PASS (allocator refactor leaves engine behavior intact).
- **Review**: independent reviewer (`opencode/hy4-flash-free#high`): approve
  with nits; all addressed — pooled-only registration, exclusive reclaimer
  with `dispose()` + reentrancy guard, corrected floor figure (`reclaim(10)`
  returns 1 after `truncate('e', 5)`), stale comments, sync-free caveat; units
  re-run 1629/1629 with typecheck/build/attach-test/paging-test green.
- **UNRUN / not built**: engine-level entry registry / attach-by-id
  (eviction is not triggered by engine allocations yet; no shipped path
  registers entries); eviction frees synchronously, so engine wiring must
  route those frees through DeferredReleases after GPU completion (module
  header caveat); cross-entry shared-column registration is refused
  (chain-hash dedupe is the index's job); §3.6 decoy; phi3/qwen3/qwen35/embed,
  hybrid/MoE, MLA, subgroup-matrix variants as before.

## E-029 — PAGING_PLAN §3.6: chain-hash resident lookup, decoy gate, overlap, engine registry wiring (2026-12-23)

- **Scope**: the §3.6 decoy (one changed token at 900/1000) + 56-full-page
  overlap + engine-level registry/lookup/attach wiring on top of §3.4/§3.5.
- **Change**:
  - NEW `src/zero-tvm/resident-prefix-index.ts` (pure TS): `buildResidentIndex
    (registry, root)` inserts every registered entry's full `pageSize`-token
    blocks into a fresh `PoolIndex` (`prefix-pool.ts`) under the chain root;
    `lookupResidentPrefix(registry, root, promptIds)` walks the prompt until the
    first miss, requires exact stored block ids equal the prompt AND the owning
    entry's leading chain hashes equal the walk's, and returns a page-aligned
    result (`blocks`, `tokens = blocks * pageSize`, `columns =
    rec.columns.slice(0, blocks)`, `ids`, `hashes`, `reason`); never a partial
    tail. Manifest is rebuilt from the registry per lookup, so truncation is
    reflected immediately; multiple owners → first registered wins.
    `matchToEntry` builds a `ResidentEntry` for `attachEntry`.
  - `src/zero-tvm/resident-entry-pool.ts`: optional `release?: (columns) =>
    void` sink in options; `dropTo` UNMARKS pooled ownership
    (`pool.unmarkPooled`, new in page-column-pool.ts) and hands dropped tail
    columns to the sink INSTEAD of `pool.release` + `pool.evict`, so the
    column keeps its pool reference until the caller confirms GPU completion,
    a stale entry naming it is refused by `register()` meanwhile, and its
    eventual release goes to FREE. Header caveat updated.
  - `src/zero-tvm/engine-core.ts`: `residentChainRoot?: string` option (32
    lowercase hex, default all-zero; MLA refuses any explicit value).
    Lazy `residentRegistry = new ResidentEntryPool({pool, pageSize, release:
    (cols) => deferred.release(cols)})`. New methods `registerResidentEntry(id,
    entry)`, `lookupResidentPrefix(promptIds)`, `attachResidentPrefix(
    promptIds)` — register/attach refuse MLA/stages/hybrids (lookup returns an
    empty match there); attach clamps blocks to `floor((promptIds.length-1)/
    pageSize)` leaving one token to run and calls `touch(entryId)` on success.
    New `readResidentRegistry()` test seam. `detach()` drains pending eviction
    releases even when no columns are mapped (`cols.length > 0 ||
    deferred.pendingCount > 0`).
  - `tests/unit/resident-prefix-index.test.ts` (new, 4 tests):
    token-900 refusal → 56 blocks / 896 tokens / reason `unknown-block` /
    hashes 56 / columns = entry slice; matching prompt matches 62 full blocks
    (partial tail never shared); empty prompt/registry and block-0 mismatch
    return null; registry truncation to 50 pages reflected immediately; 56
    shared pages + 5-token partial overlap: shared columns physically aliased
    (same index, refcount 2, pooled), partials private (entry tail refs 1
    pooled, B tail fresh refs 1 unpooled, distinct), counts `{free:2, cold:0,
    referenced:58}` on cap 60.
  - `tests/unit/resident-entry-pool.test.ts`: release-sink test — reclaimed
    tail column handed to sink, ownership unmarked (unpooled), state stays
    `referenced` refs 1 until release, a stale one-page entry re-using the
    column is refused (`not pooled`), then release sends it to FREE and
    alloc() returns it.
  - `model-smoke.html`: `window.__decoyCheck(dPrefix, bPrefix, suffix, opts)`
    (one engine: fresh / pooled / forged-leak arms + touch snapshot + 16- and
    17-token leave-one-token clamp probes). NEW `scripts/decoy-test.mjs`: GPU
    gate on llama32, 15 checks.
- **Measured (llama32, pageSize 16, shipped-shaped variants `{subgroups:true,
  matmul:'tiled', splitK:8}`)**: D 1000 tokens = 63 pages; register → mapped 0,
  referenced 63/63, free 1985, pending 0. B changed at token 900 + 4-token
  suffix: lookup 56 blocks = 896 tokens (`unknown-block`, hashes 56), columns
  `[0..55]`, attach tokens 896, GPU table `[0..55]`, reuse startPos 896.
  Pooled vs fresh: max|Δ| 0.00e+0 (0/128256 differ). Forged-leak teeth arm:
  startPos 1000, max|Δ| 8.86e-3, mean|Δ| 1.27e-3 (128248/128256 differ).
  Attach bumps lastUsed 1 -> 2 (insertedAt 1); 16-token prompt: lookup 1
  block/16 tokens `prompt-exhausted`, attach null; 17-token prompt: lookup 1
  block, attach 1 block/16 tokens. 0 GPU errors.
- **Mutations (restored green)**: M7 ignore walk boundary (serve entry
  columns up to prompt floor capped by proven hashes) → unit red (62 vs 56
  blocks); decoy gate red on 6 checks (lookup blocks 62/tokens 992, columns
  `[0..61]`, attach 62, startPos 992, pooled max|Δ| 8.86e-3). M8 ignore release
  sink → sink test red (`[]` vs `[[5]]`; column freed synchronously) — re-run
  after the unmarkPooled change, still red, restored.
- **Verified**: typecheck 0; `npm run test:unit` 1634/1634 (70 files); build 0;
  `attach-test.mjs llama32` PASS; `paging-test.mjs llama32` PASS;
  `decoy-test.mjs llama32` PASS (15 checks, 0 GPU errors).
- **Review**: independent reviewer (`opencode/hy4-flash-free#high`): approve
  with nits; all addressed — attach touches entry (last-attach LRU);
  dropped sink columns unmarked pooled so stale re-registration is refused
  (with unit test); MLA explicit-root wording + lookup-vs-refuse wording;
  truncate/reclaim return-value comments; pageSize in header; variant-set
  caveat; decoy gate gained touch + clamp checks.
- **UNRUN / not wired**: GPU-capacity eviction path not exercised (llama32
  poolPages 2048; sink pinned headlessly); automatic attach in chat/generation
  not wired; phi3/qwen3/qwen35/embed, hybrid/MoE, GDN blob attach, MLA,
  32-lane/matrix variants as before.

## E-030 — PAGING_PLAN §3.7: engine capacity-pressure headroom + completion-confirmed eviction (2026-12-23)

- **Scope**: closes §3.6's UNRUN item "engine-level eviction under real capacity
  pressure on GPU" — a registered resident pool can rescue an engine
  allocation only if the engine confirms completions and reclaims before the
  synchronous `SequencePageTable.ensure*` allocation path.
- **Change** (`src/zero-tvm/engine-core.ts`):
  - `submitEncoder()` returns the 1-based `DeferredReleases` ordinal (0 without
    a pool). New `awaitGpuCompletion()`: snapshots `issuedSubmits`, awaits
    `queue.onSubmittedWorkDone()`, calls `deferred.noteCompleted(through)`.
    The three prefill completion waits in `generatePipelined` use it.
  - New `availablePoolColumns()` (`counts().free + cold`) and async
    `ensurePoolHeadroom(pagesNeeded)`: if short, awaits completion; asks
    `residentRegistry.reclaim(deficit)` (dropped columns unmarked pooled →
    queued on DeferredReleases at `after = issued`); awaits completion again so
    the pending frees become FREE; repeats until headroom or no victim
    (`reclaim` returns 0) — then the allocator's own exhaustion error is
    honest. Never evicts columns a live sequence pins/shared (registry stop
    rules).
  - `generatePipelined`: before prefill ensures headroom for
    `ceil(promptLength/pageSize) - pageTable.pageCount` pages (already-attached
    prefix pages count); decode `submitChained` became async and ensures
    headroom before a step opening a new logical page; both call sites await.
  - `decodeToken`: ensures headroom before `writeStepState` when the position
    opens a new page (covers `forwardLogits`, `generate`, `scoreSequence`).
- **New gate**: `model-smoke.html` `window.__capacityCheck` (small-pool spec
  via `specWithCtx(S, 256)` → poolPages 16 × pageSize 16, `chunkedPrefill:
  false`; pooled arm + no-entry control + blocking arm) + NEW
  `scripts/capacity-test.mjs` (13 checks).
- **Measured (llama32, pageSize 16, ctx 256)**: V 96t/6pg, M 64t/4pg,
  F 96t/6pg registered → free 0 / referenced 16 / pending 0; lookup M 4
  blocks/64 tokens `unknown-block`; attach M refs 2 pooled true, mapped 4;
  `generatePipelined(prompt 97t/7pg, 17)` evicts 3 pages at prefill (V 6→4
  floor, F 6→5, M intact) and 1 more at the decode crossing into page 7
  (position 112 → F 5→4); pending 0; output tokens equal control
  `[37668×17]`; after generate 16 referenced / 8 mapped; detach frees only 4
  private cols → free 4 / referenced 12 / pending 0 / mapped 0, registry
  unchanged V4 M4 F4. Blocking arm: G 6pg + 192-token (12-page) `forwardLogits`
  → G 6→4, mapped 12, pending 0, counts 16 referenced, logits equal no-entry
  control max|Δ| 0.00e+0 (argmax 3715 both); 0 GPU errors.
- **Mutations (restored byte-identical)**: M9 disable registry reclaim in
  `ensurePoolHeadroom` → red `pool exhausted at logical page 4 (capacity 16,
  {"free":0,"cold":0,"referenced":16})`; M10 remove `noteCompleted` from
  `awaitGpuCompletion` → red at the same allocation. (Manual GPU-gate
  mutations; not registered in the unit-only mutation harness.)
- **Review**: independent reviewer (`opencode/hy4-flash-free#high`): approve
  with nits; addressed — comment wording tightened, gate extended with a
  decode-crossing token budget (17) and a blocking-path `forwardLogits` arm to
  cover `submitChained` and `decodeToken` headroom.
- **Verified**: typecheck 0; `npm run test:unit` 1634/1634; build 0;
  `capacity-test.mjs llama32` PASS (13 checks, 0 GPU errors); `decoy-test.mjs
  llama32` PASS; `attach-test.mjs llama32` PASS; `paging-test.mjs llama32`
  PASS.
- **UNRUN**: hybrid/GDN rewind under pressure, MoE/other checkpoints, MLA,
  32-lane/matrix variant stress, chunked prefill under pressure, automatic
  attach in chat/generation loop.

## E-031 — Landing phone nav alignment + unhashed-CSS cache bust (2026-12-23)

- **Scope**: owner report that the value header was missing at the top on a
  phone and that the "Swarm" and "Docs" nav text were not aligned.
- **Finding 1 (phone value header)**: NOT reproducible against the deployed
  site. Live `/assets/index-Ci9dOP150R.js` contains `.cs-value` + "Run an LLM
  in your browser tab."; live `/landing.css` contains the `.cs-value` rules;
  headless phone viewports (390×844, 360×740 touch) render the header visible
  at `top: 75px` (below the 61px sticky nav), landscape at top 63 (headline
  only). Cause is a stale phone cache: unhashed `/landing.css` was served
  `Cache-Control: public, max-age=14400, must-revalidate`, so a browser could
  pair fresh HTML/JS with yesterday's stylesheet (where `.cs-value` had no
  place in the grid) for up to 4 hours after a deploy.
- **Fix 1**: `public/_headers` sets `max-age=0, must-revalidate` for unhashed
  root assets (`/landing.css`, `/swarm.css`, `/chat-ui.css`, `/tokens.css`,
  `/fonts.css`, `/weights-cache-sw.js`); hashed `/assets/*` stays immutable.
  `index.html` and `share.html` link `/landing.css?v=20261223` to bust copies
  cached before the header rule. Post-deploy check: `*.pages.dev` honors
  `max-age=0`, but the `zerotvm.com` custom domain rewrites CSS to the zone
  Browser Cache TTL (4h) — so the `?v=` query is the actual custom-domain
  cache-buster and must be bumped whenever `landing.css` changes.
- **Finding 2 (Swarm/Docs misalignment)**: reproduced on the live phone nav.
  Both labels are visible under 720px (swarm.css keeps Swarm while landing.css
  hides Models/Proof), but swarm.css's mobile rule overrode `display` to
  `inline`; inside the flex nav that blockified and dropped the touch rule's
  `inline-flex + align-items:center`, so Swarm's text sat at y=12 vs Docs
  y=21.7 (~9.7px high).
- **Fix 2**: that rule now sets `display:inline-flex; align-items:center`.
  `tests/e2e/responsive-layout.test.ts` asserts visible nav-link text centres
  are within 1px on every mobile viewport.
- **Verified**: typecheck 0; `vitest run tests/e2e/responsive-layout.test.ts`
  8/8 PASS after fix; teething mutation (rule back to `display:inline`) fails
  the phone assertion (1 failed | 7 passed) and restored byte-identical.
  Post-deploy live check (revision `c3bc5da`): index links
  `/landing.css?v=20261223`, Swarm and Docs text both at y=21.656 (aligned);
  `pages.dev` serves max-age=0, custom domain 14400 via zone Browser Cache
  TTL. Phones holding pre-fix CSS need one reload.

## E-032 — PAGING_PLAN §3.8: shared-prefix child entries (capture while attached) (2026-12-23)

- **Scope**: make resident entries able to grow/share a prefix instead of
  refusing capture on an attached sequence or copying columns. Unblocks
  branching/interleaved prefixes.
- **Change**:
  - `src/zero-tvm/engine-core.ts`: `captureEntry()` allowed while attached
    (guard removed); capture retains every mapped column, drops the sequence's
    mapping (shared columns end refs = parent + child = 2, private = 1, all
    pooled) and clears `attachedFloor`.
  - `src/zero-tvm/resident-entry-pool.ts`: `ownersByColumn: Map<number,
    Set<string>>`; `register` accepts shared columns iff `liveRefCount(c) >=
    priorOwners + 1` (new entry must own a fresh reference — rejects
    re-registering the same object); `pickVictim` uses `privateTail(s)` and
    `dropTo` drops only columns whose owner set is exactly `{victim}`, live
    refs 1, unpinned — shared prefix columns are never dropped/unmarked.
  - `model-smoke.html`: `window.__shareCheck(prefix, suffixA, suffixB)`; NEW
    `scripts/share-entry-test.mjs` (14 checks). `__attachCheck` guard no longer
    expects capture-while-attached to refuse; attach-test check removed.
  - `tests/unit/resident-entry-pool.test.ts` (+3): shared registration refs;
    eviction drops private tails (P 2, C 2) and stops at shared 4-page prefix
    (`reclaim(10)=4`, `reclaim(1)=0`, counts `{free:8,cold:0,referenced:4}`);
    truncate stops at shared column. `tests/unit/resident-prefix-index.test.ts`
    (+1): lookup picks child for longer prompt, parent for its prefix, stops at
    shared boundary on divergence.
- **Measured (llama32, pageSize 16, chunkedPrefill off)**: E1 prefix 64t/4pg
  registered; attach E1 to 97t prompt + generate 4 tokens `[26406×4]`; capture
  while attached → E2 100t/7pg shared prefix `[0,1,2,3]` + private `[4,5,6]`,
  maps 7→0 with counts unchanged (referenced 7, free 2041); register E2 refs
  `[2,2,2,2,1,1,1]` all pooled, registry E1 4pg/64t E2 7pg/100t. PromptB
  (109t) selects E2 6 blocks/96 tokens, reuse startPos 96, pooled vs fresh
  max|Δ| 0.00e+0 (0/128256). Short prompt (73t) selects E1 4 blocks, startPos
  64. Entries-only pool after detaches: referenced 7 / free 2041 / pending 0.
  0 GPU errors.
- **Mutations (restored byte-identical)**: M11 drop shared-ref registration
  check → unit red (`needs its own reference`); M12 omit `attachedFloor = 0`
  in capture → share gate red at next attach.
- **Verified**: typecheck 0; unit 1638/1638; build 0; share-entry-test PASS
  (14 checks); attach-test PASS (f16 + int8KV); decoy-test PASS; capacity-test
  PASS (13 checks); paging-test PASS.
- **UNRUN**: shared-prefix chain eviction on GPU under real capacity pressure
  (headless only), hybrid/GDN blob attach, MoE/other checkpoints, MLA,
  automatic chat/agent attach, whole-entry removal.

## E-033 — PAGING_PLAN §3.9: whole-entry removal (`unregister`) (2026-12-23)

- **Scope**: entries could only shrink toward the floor and never leave the
  registry, so shared-prefix refcounts only grew. Whole-entry removal is the
  lifecycle prerequisite for bounded pools and automatic integration.
- **Change**:
  - `src/zero-tvm/resident-entry-pool.ts`: `unregister(id): number` removes
    the entry and releases its own reference per column. Shared columns keep
    `pooled` for remaining owners and only drop this entry's ref. Sole-owner
    columns clear `pooled`; attached sequence refs keep the column referenced
    while the entry's ref drops immediately; if the entry held the LAST live
    reference and a `release` sink exists, the column goes to the sink
    (released after GPU completion), else straight to FREE. Unknown id throws.
  - `src/zero-tvm/engine-core.ts`: `unregisterResidentEntry(id):
    Promise<void>` (MLA/stages/hybrids refused; unknown id throws); awaits
    `awaitGpuCompletion()` when the registry queued any deferred release so
    the columns are free on resolve.
  - `model-smoke.html` `__shareCheck` + `scripts/share-entry-test.mjs` now 16
    checks (unregister E1 then E2 after §3.8 steps).
  - `tests/unit/resident-entry-pool.test.ts` (+3): parent removal shared refs
    2→1 + private columns freed (counts `{free:6,cold:0,referenced:6}` on cap
    12) then child → `{free:12}`; release-sink deferral (`sunk=[[0],[1],[2],
    [3]]`, columns referenced refs 1 unpooled until release, then free);
    attached-sequence case (unregister drops entry ref, pooled false, refs 1;
    sequence dropMappings → `{free:8}`).
- **Measured (llama32, share gate)**: after §3.8 steps (referenced 7 / free
  2041), unregister E1 → E2 columns refs `[1,1,1,1,1,1,1]` all pooled, counts
  referenced 7 / free 2041 / pending 0, registry `E2:7pg`; unregister E2 →
  `{free:2048,cold:0,referenced:0}`, pending 0, registry empty, lookup
  null/0 blocks; 0 GPU errors.
- **Mutation (restored green)**: M13 unregister ignores deferred sink
  (synchronous release) → release-sink unit test red.
- **Verified**: typecheck 0; unit 1641/1641; build 0; share-entry-test PASS
  (16 checks); attach-test PASS (f16 + int8KV); decoy-test PASS;
  capacity-test PASS (13 checks); paging-test PASS.
- **UNRUN**: unregister while another entry/sequence shares columns under real
  GPU capacity pressure (unit/gate cover clean cases), hybrid/GDN blob attach,
  MoE/other checkpoints, MLA, automatic chat/agent integration.

## E-034 — PAGING_PLAN §3.10: shared-prefix chain + unregister under real capacity pressure (2026-12-24)

- **Scope**: close the §3.8/§3.9 UNRUN item — eviction of a shared-prefix
  child chain, victim cost order across shared ownership, and whole-entry
  unregister (parent then child, then last entry) while an attached sequence
  holds columns, on a real GPU under pool exhaustion.
- **Change**: new `model-smoke.html` `window.__chainPressureCheck` and
  `scripts/chain-pressure-test.mjs` (small-pool llama32
  `specWithCtx(S, 256)` → 16 pages × 16 tokens, `chunkedPrefill: false`, one
  arm + one no-entry control). No production code changed. Byte snapshots
  guard on `pendingReleases === 0` (the raw copy encoder is not counted by
  `submitEncoder`/`DeferredReleases`), and both engine builds sit inside the
  `finally` teardown list.
- **Measured (llama32, 23 checks, 0 GPU errors)**: E1 4pg/64t → attach +
  generate 4 → capture child E2 while attached 7pg/100t (shared cols 0..3
  refs 2, private 4..6 refs 1, pooled) → filler X 6pg/96t fills to 13
  referenced / 3 free. promptB 109t → lookup E2 6 blocks/96t
  (`prompt-exhausted`); attach E2: refs `[3,3,3,3,2,2,1]` all pooled, mapped
  6, counts 13/3. `generatePipelined(65)` → tokens equal control (65),
  evictions E2 7→6 (96t) then X 6→5 (80t), surviving E2 cols contiguous
  prefix `[0..5]` refs `[3,3,3,3,2,2]` pooled, X cols `[7,8,9,10,11]`, mapped
  11, counts `{free:0,cold:0,referenced:16}`, pending 0, shared (4) +
  child-private (2) page byte diffs 0. Unregister E1 while attached → E2 cols
  refs `[2×6]` pooled, counts unchanged, registry `E2:6pg/96t X:5pg/80t`,
  lookup E2 6b/96t. Detach → `{free:5,referenced:11}` pending 0; re-attach E2
  with E1 gone → E2 6b/96t, refs `[2×6]` pooled, mapped 6. Unregister E2
  while attached → refs `[1×6]` unpooled, still referenced, pending 0,
  registry `X:5pg/80t`, lookup null/0. Continuation
  `reuseForwardLogits(promptB+genB+extra)` (190t, startPos 96) → X 5→4
  (64t), logits equal from-zero control max|Δ| 0.00e+0 (0/128256 differ),
  mapped 12, `{free:0,cold:0,referenced:16}` pending 0, byte diffs 0. Detach
  → X 4 referenced / free 12 / pending 0 / mapped 0, registry `X:4pg/64t`,
  lookup null/0. Unregister X → `{free:16,referenced:0}` pending 0, registry
  empty, lookup null/0. Fresh `forwardLogits` → mapped 5, referenced 5 / free
  11, pooled false on mapped columns; detach → free 16, referenced 0.
- **Mutation (restored green)**: M14 `ResidentEntryPool.unregister` skips the
  entry's release when refs > 1 (attached sequence holds the column) → gate
  fails 4 checks (unreg E2 refs stay 2; detach leaves referenced 10;
  unregister X leaves 6 referenced; fresh pool only 5 free).
- **Review**: independent reviewer (`opencode-go/hy4-flash#high`, Go fallback
  after free primary `opencode/hy4-flash-free#high` quota error) — approve
  with nits, all addressed: byte-read pending guard, build-failure teardown,
  fresh pooled assertion, real re-attach after parent unregister. Remaining
  note: LRU tie-break not exercised at GPU level (unit/decoy cover it).
- **Verified**: typecheck 0; unit 1641/1641 (70 files); build 0;
  chain-pressure-test PASS (23 checks); share-entry-test PASS (16 checks);
  attach-test PASS (f16 + int8KV); decoy-test PASS; capacity-test PASS (13
  checks); paging-test PASS.
- **UNRUN**: hybrid/GDN blob attach, MoE/other checkpoints, MLA, chunked
  prefill under pressure, LRU tie-break at GPU gate, automatic chat/agent
  integration.

## E-035 — PAGING_PLAN §3.11: automatic branch retention + resident switching (2026-12-25)

- **Scope**: close the "automatic attach in the chat/generation loop" gap —
  `generatePipelined` now retains a branch that a divergent prompt would
  overwrite, revisits earlier branches by attaching resident pages, evicts
  auto entries by LRU at a bound, and escapes an attached floor without
  rewriting shared pages, behind opt-in `autoBranch` (enabled in
  `agent-host`; `?branch=0` opts out; default false for other engines).
- **Change**:
  - NEW `src/zero-tvm/auto-branch.ts`: pure `planAutoBranch` (capture when a
    divergence discards ≥ one page with `mappedPages === ceil(absorbed/pageSize)`
    and full blocks ≥ 1 and not already represented; or on attached-floor
    escape; switch when capture, floor escape, or resident `attachTokens` >
    `inPlaceStart`; clamps attach to leave one token), `pickAutoBranchVictim`
    (lowest lastUsed then id), `AUTO_BRANCH_MAX_ENTRIES = 4`. The unused
    `minDiscardTokens` input was dropped after review.
  - `src/zero-tvm/engine-core.ts`: `DecodeEngineOptions.autoBranch`; effective
    only when `prefixReuse && !hybrid && !partial && !S.mla`. `generatePipelined`
    runs the planner after the pre-state snapshots and hybrid rewind, before
    `last`/`rewindPoint`/`ensurePoolHeadroom`: capture → `auto:<n>` →
    register → add to `autoBranchIds` → `evictAutoBranchOverCap()`; or
    `detach()` when not capturing; then always re-attempts
    `attachResidentPrefix(promptIds)` (the capture itself may be what proves
    the prefix). Logs `[engine] auto-branch (...)`, sets
    `lastPrefill.autoBranch`; suppresses the old DECLINED log only when the
    switch yielded reuse; `unregisterResidentEntry` deletes the auto id;
    cap pass prunes stale auto ids; `getLastPrefill()` interface widened;
    `readResidentRegistry()` rows expose `columns`.
  - `src/zero-tvm/agent-host.ts`: `autoBranch: new URL(location.href)
    .searchParams.get('branch') !== '0'`.
  - `model-smoke.html` `__autoBranchCheck` + NEW `scripts/auto-branch-test.mjs`
    (two arms: per-token and chunked, 29 checks total).
  - `tests/unit/auto-branch.test.ts`: 13 planner/victim tests.
- **Measured (llama32, `specWithCtx(S, 1024)` → 64 pages × 16 tokens, P 64t +
  36t suffixes, T=4; both arms identical)**: A 100t → absorbed 103t/7pg, no
  registry; chunks 0 (per-token) / 2 (chunked, asserting `chunks > 0`). B
  diverges at 64 → captures auto:1 (7pg/103t), attaches 4 blocks/64t, reused
  64, tokens = control; refs shared [2,2,2,2] pooled + private [1,1,1];
  10 referenced / 54 free / 7 mapped. A2 (112t) → captures auto:2 (7pg/103t
  child sharing 4 cols + 3 private), attaches auto:1 6 blocks/96t, reused
  96, tokens = control; refs [3,3,3,3,2,2,1]; 12 referenced / 52 free;
  mapped 8. C/D/E → capture auto:3/4/5 and attach 64t, tokens = controls; E
  cap evicts LRU auto:2 (B) → registry [auto:1,auto:3,auto:4,auto:5]; B's 3
  private cols leave the registry and are reused for E's private pages
  (mapped refs 1 unpooled); referenced = union 18; pending 0. Detach (empty
  engine) → 15 entry cols referenced. A2 from empty → attaches auto:3 6
  blocks/96t (better-resident-prefix, captured null), tokens = control,
  mapped 8. Escape prompt C at floor 96 with state == auto:3 ids → capture
  null, detach + attach auto:4 6 blocks/96t (escape-attached-floor), tokens
  = control, registry unchanged. External unregister auto:5 (D) → registry
  [auto:1,auto:3,auto:4]; G extension (16t, no branch) reused 103, mapped 8,
  tokens = control; divergent F captures G as auto:6 → ids
  [auto:1,auto:3,auto:4,auto:6], tokens = control. 0 GPU errors.
- **Mutations (restored green)**: M15 planner `retain=false` → unit red, gate
  18 FAILs (9/arm); M16 skip `await evictAutoBranchOverCap()` → gate 4 FAILs
  (registry 5 entries incl. auto:2; detach referenced 18 vs 15); M17 drop
  stale auto-id pruning → gate 2 FAILs (F evicts A and extra live entries).
- **Review**: independent reviewer (`opencode/hy4-flash-free#high` quota error;
  same session re-dispatched `opencode-go/hy4-flash#high`) approve with nits;
  all addressed — auto-id pruning on external unregister plus a gate step for
  it, `getLastPrefill()` interface widened, DECLINED log restored when a
  switch yields no reuse, unused `minDiscardTokens` dropped, smoke comments
  aligned. Reviewer could not run tests; noted verification gaps recorded as
  UNRUN below.
- **Verified**: typecheck 0; unit 1654/1654 (71 files); build 0;
  auto-branch-test PASS (29 checks, both arms); paging-test PASS; attach-test
  PASS (f16 + int8KV); decoy-test PASS; capacity-test PASS (13 checks);
  share-entry-test PASS (16 checks); chain-pressure-test PASS (23 checks);
  chunk-prefill-test PASS; kv-export-test `--reverse` PASS. agent-host path
  checked directly via agent-server with the hosted model id: HTTP 200,
  content "Paris", `[engine] prefill: 47 tokens, reused prefix 30`.
  `agent-server-test.mjs llama32` exits 1 (10 FAILs) because the script sends
  HTTP model `"llama32"` while the tab hosts `llama-3-2-1b-instruct-4bit` and
  the server rejects mismatched names — pre-existing, untouched files.
- **UNRUN**: autoBranch under capacity pressure, int8 KV with autoBranch,
  hybrid/GDN/MoE/MLA no-op paths (code-inspection only), agent-host
  poolSave/exportKV on attached sequences and poolTryRestore into an
  auto-branch engine, byte-level KV diff vs control, prompts beyond ~120t,
  chat-page wiring.

## E-038 — PAGING_PLAN §3.14: autoBranch int8 pressure, KV byte diff, OPFS pool wrapper (2026-12-25)

- **Scope**: close the remaining §3.12 UNRUN items — autoBranch under capacity
  pressure with int8 KV, byte-level KV comparison against the fresh control
  (token identity was the only bar), and `poolSave`/`poolTryRestore` through
  the OPFS fingerprint wrapper (`kv-pool.ts`) on an attached auto-branched
  state (the real agent-host config). Verification only; no production code
  changed.
- **Change**:
  - `model-smoke.html` `__autoBranchPressureCheck`: `opts.int8KV` builds both
    engines with `allocKVPagesInt8` + `variants.int8KV` (no splitK) and int8
    cleanup; after E reads back every FULL logical page per attention layer
    (6 pages × 16 layers at 103 absorbed tokens) via `copyBufferToBuffer` +
    `mapAsync` and diffs page bytes against the control (int8 also compares
    the `kvScalesPerPage` scale pages).
  - New `model-smoke.html` `__autoBranchOpfsPoolCheck`: drives `kv-pool.ts`
    `poolSave`/`poolTryRestore`/`poolClear` with autoBranch true on f16 and
    int8 KV: A → B captures auto:1 and attaches 64t, `poolSave` while
    attached, fresh autoBranch engine restore of `snapshot ids + 9 extra`
    (112t), continuation vs from-zero control, and a chunked-fingerprint
    restore refusal.
  - `scripts/auto-branch-stress-test.mjs`: Part 1 runs f16 + int8 pressure
    (8 checks each, including bytes), Part 2 unchanged (ascending + descending
    raw export/import, 5 each), new Part 3 runs OPFS f16 + int8 (5 checks
    each), GPU-errors check = **37 checks**.
- **Measured (llama32, local weights + Chrome, Intel UHD)**:
  - Pressure f16 and int8 both match §3.12: registry `[auto:1:6pg/96t,
    auto:3:7pg/112t, auto:4:7pg/103t, auto:5:7pg/103t]`, 16 referenced / 0
    free / 0 pending, tokens = controls; bytes 6/6 pages × 16 layers,
    pageDiff 0, scaleDiff 0 in both modes.
  - OPFS f16 and int8 both: B 7 mapped / 10 referenced / 54 free; poolSave
    while attached returns 103/103 tokens; fresh autoBranch engine restores
    103 → 7 mapped / 7 referenced / 57 free; continuation reuses 103, tokens =
    control, autoBranch null, mapped 8 / 8 referenced / 56 free; tampered
    fingerprint refused ("no entry for this fingerprint").
  - Gate: 37 checks PASS, 0 GPU errors.
- **Mutation (restored green)**: M18 `if (attachedFloor > 0) return null` in
  `exportKV` → 14 FAILs (8 raw export/import, 3 OPFS f16, 3 OPFS int8);
  restored byte-identical to HEAD (`git diff --exit-code` on engine-core) and
  reran green.
- **Verified**: `npm run typecheck` exit 0 (no `src/` change);
  auto-branch-stress-test 37 checks PASS. Unit 1656/1656 and build 0 remain
  valid from §3.13 (only model-smoke + gate script changed).
- **UNRUN**: hybrid/GDN/MoE/MLA no-op paths (inspection only), prompts beyond
  the 120-token pressure prompts / context scale, tail-page byte comparison
  (full pages only; tail page can hold stale bytes past the absorbed span),
  OPFS wrapper under storage-quota/cross-tab pressure.

## E-037 — PAGING_PLAN §3.13: chat/landing autoBranch wiring + warmup isolation (2026-12-25)

- **Scope**: close the §3.11/§3.12 UNRUN item "chat-page wiring (agent-host
  only)". Only `agent-host` passed `autoBranch`, so `zero-tvm.html` and the
  landing's in-place chat (shared `bootChatEngine` in `chat-flow.ts`, also used
  by `landing-kev`) still rewrote discarded branches in place. Chat-flow's
  throwaway "Hi." warmup also kept its absorbed record live.
- **Change**:
  - `src/zero-tvm/auto-branch.ts`: shared `autoBranchFlagFromSearch(search)`
    (`?branch=0` opts out; on by default), used by both `chat-flow.ts` and
    `agent-host.ts`.
  - `src/zero-tvm/chat-flow.ts`: `buildDecodeEngine(..., { autoBranch:
    autoBranchFlagFromSearch(search) })`; warmup calls
    `engine.resetKVTracking()` after its throwaway `generatePipelined` so the
    first real turn neither reuses nor captures the "Hi." prompt.
  - `src/zero-tvm/agent-host.ts`: use the shared flag helper (behavior
    unchanged).
  - `tests/unit/auto-branch.test.ts`: `autoBranchFlagFromSearch` truth table
    (empty/model-only/?branch=1 true; ?branch=0 false).
  - `tests/e2e/llama32.test.ts`: two new real-chat tests after `/new` resets
    persisted history. Default: send "Count from 1 to 30, one number per
    line.", wait for Regenerate, clear logs, Regenerate; asserts the
    `[engine] auto-branch (retain-discarded)` log captures `auto:1`, the greedy
    reply text is identical, and no auto-branch logged on the first turn.
    Opt-out (`?branch=0`): same flow, asserts no auto-branch log at all and
    identical reply.
- **Red proofs (restored green)**:
  - Unit: before the helper existed, the new test failed with `TypeError:
    autoBranchFlagFromSearch is not a function`; after implementing, 14/14
    pass.
  - E2E: removing the `autoBranch` option from `chat-flow.ts` made the
    regenerate test fail cleanly at 57.05 s: after regenerate the engine logged
    only `[engine] prefill: 198 tokens, reused prefix 197` — no auto-branch log.
- **Verified (llama32 local weights, Chrome + Intel UHD)**: typecheck 0; unit
  1656/1656 (71 files); build 0; `tests/e2e/llama32.test.ts` 3/3 PASS
  (159.91 s); auto-branch-test 57 checks PASS (0 GPU errors);
  auto-branch-stress-test 18 checks PASS (0 GPU errors); agent-server-test 19
  PASS (hosted-id fix `0545b66`).
- **UNRUN**: non-llama32 chat models (no real weights locally), landing
  in-place chat and landing-kev not separately e2e-driven (same `bootChatEngine`
  path), prompt scale beyond the 198-token e2e prompt, hybrid/MLA chat
  autoBranch is a no-op by design.

## E-036 — PAGING_PLAN §3.12: autoBranch under capacity pressure, int8 KV and export/import (2026-12-25)

- **Scope**: close the three §3.11 UNRUN cases — autoBranch under real pool
  exhaustion, int8 KV with autoBranch, and exportKV while attached /
  importKV into a fresh auto-branch engine (the agent-host poolSave /
  poolTryRestore seam; the OPFS fingerprint wrapper path itself stays
  UNRUN). Verification only; no production code changed.
- **Change**: `model-smoke.html` adds int8KV support in `__autoBranchCheck`
  plus new `__autoBranchPressureCheck` and `__autoBranchPoolCheck` (arm
  pageColumnOrder ascending or descending); `scripts/auto-branch-test.mjs`
  now runs four arms (per-token, chunked, int8KV, int8KV+chunked) = 57
  checks; new `scripts/auto-branch-stress-test.mjs` = 18 checks (pressure +
  pool in both column orders).
- **Measured — pressure (llama32 ctx 256 → 16 pages × 16, T=4)**: A 7 mapped /
  7 referenced / 9 free; B captures auto:1, attaches 64t, 10 referenced / 6
  free; A2 captures auto:2, attaches 96t, mapped 8, 12 referenced / 4 free;
  C captures auto:3 (8pg/115t), attaches 64t, 15 referenced / 1 free; D
  captures auto:4, attaches 64t, prefill needs 3 pages with 1 free →
  ensurePoolHeadroom reclaim(2) trims the currently attached auto:1 7→6pg/96t
  and auto:3 8→7pg/112t; D maps 7, tokens = control; registry
  auto:1:6pg/96t, auto:2:7pg/103t, auto:3:7pg/112t, auto:4:7pg/103t, 16
  referenced / 0 free / 0 pending; E captures auto:5 (5 > cap 4) evicts LRU
  auto:2 (B), freeing its 3 private columns reused by E's prefill; tokens =
  control; registry auto:1:6pg/96t, auto:3:7pg/112t, auto:4:7pg/103t,
  auto:5:7pg/103t, union 16 referenced, 0 free, 0 pending. 0 GPU errors.
- **Measured — export/import (llama32 ctx 1024 → 64 pages, arm columns
  ascending and descending; identical both orders)**: B attaches auto:1 at
  attachedFloor 64; exportKV while attached → tokens 103 = promptB +
  genB[0..2], 16 layer buffers; fresh autoBranch imp importKV true → 7 mapped
  / 7 referenced / 57 free; continuation snap.ids + 9 extra (112t) reuses
  103, tokens = control, mapped 8 / 8 referenced / 56 free, autoBranch null;
  divergent C (100t) captures continuation as auto:1 (8pg/115t), attaches
  64t, tokens = control, mapped 7, 11 referenced / 53 free, pending 0.
- **Measured — int8 KV**: §3.11 scenario passes in int8KV per-token and
  int8KV+chunked arms (chunked asserts `chunks > 0`) with identical ref /
  count / mapping assertions and tokens equal to their own int8 controls.
- **Mutation (restored green)**: M18 `if (attachedFloor > 0) return null` in
  exportKV → stress gate fails 8 checks (4 per order — snapOk false tokens
  -1; import false; continuation missing; divergent missing).
- **Review**: independent reviewer (`opencode/hy4-flash-free#high` quota error
  → same session `opencode-go/hy4-flash#high`) approve with nits; all
  addressed — token-array length guards (no empty-generate pass), "currently
  attached" wording, descending-column pool arm, int8KV+chunked arm; docs
  §3.12.
- **Verified**: typecheck 0; unit 1654/1654; build 0; auto-branch-test PASS
  (57 checks, 4 arms); auto-branch-stress-test PASS (18 checks); decoy-test
  PASS; capacity-test PASS (13 checks); share-entry-test PASS (16 checks).
- **UNRUN**: hybrid/GDN/MoE/MLA autoBranch no-op paths (inspection only),
  byte-level KV diff vs control (token identity only; 4 generated tokens),
  prompts beyond ~120t / context scale, chat-page wiring, OPFS
  poolSave/poolTryRestore fingerprint path end-to-end (underlying
  exportKV/importKV seam is gated), autoBranch under pressure with int8 KV.
