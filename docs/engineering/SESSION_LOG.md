# Session log

## Agent-host terminal delivery follow-up

- PR #22 merge `cb58e0dc5aec026eb8aedd75f101a13d2111bb94` matched
  `https://zerotvm.com/release-revision.txt`. Dot independently checked
  PR/main CI and both deployments.
- A terminal POST withheld before receipt leaves a live SSE host connected
  with the first request active and the next queued. A single-attempt
  emitter failed the local Node regression against the server at `cb58e0d`.
- Proposed recovery: bounded retry of the same serialized terminal only;
  after exhaustion, reconnect SSE with the failed job ID so the server
  fails that job if it is still active. Never replay deltas as part of
  terminal recovery. If SSE reconnect is unavailable, recovery cannot be
  confirmed; the host reports the problem and points to restarting the server.
- Verification command: `node --experimental-strip-types --test
  tests/agent-terminal-delivery.test.mjs` (also in CI). Real server and host
  queue/emitter; fake generation and injected transport faults, no GPU.
- Independent review of PR #23 at `b4afd2f` found that the new terminal
  deadline also applied to deltas, dropping a simulated 3.2 s send.
  Restricted the deadline to terminals. The real-server fixture now
  asserts one delta send with no deadline, including when its response
  is lost.
- Independent approval and CI run `52015462252` matched PR #23 head `d04aeb7`.
  Merged using an exact-head guard as `af30d788373581486b75a8c3cc784b4e7908d3fa`.
  The HF workflow `52018776994` completed its deploy step for that merge.
- Terminal-overtake fix, isolated branch `fix/agent-drain-deltas`: the
  real-server fixture holds a batch-timer delta's send BEFORE it is issued,
  then takes the host's ordinary empty-buffer flush → done path. Red on the
  old emitter: the terminal overtook the held delta in both the one- and
  two-batch controls (`terminal did not overtake the pending delta`), while
  all 8 existing terminal modes stayed green (8 pass / 2 fail, exit 1).
  Fix: `Emitter` serializes every send on one promise tail and `flush()`
  awaits that tail even with an empty buffer — no delta retry, no new
  deadline (terminals keep their bounded retry). Green: 11/11, exit 0.
- PR #24 merged with an exact-head guard as
  `797aea61b2649319ac3ff743facd4dfb59d6d1b6` after independent review
  (`opencode/iceman-free`, approve) and green CI run `52046454705`.
  Post-merge: main CI `52047133756` green (5/5), HF `52047133639` success,
  Cloudflare `52047758224` success incl. release-revision + smoke checks;
  public marker fetched directly and matched the merge commit.
- Incomplete-stream protocol, branch `fix/agent-incomplete-stream` on
  `797aea6`: a delta request lost BEFORE delivery ended the stream as a
  silent empty successful DONE (red proof: role chunk → `{}` finish →
  `[DONE]`, no error; 14 pass / 1 fail, exit 1). Nonstream is unaffected
  by delta loss because its content comes from the terminal
  (`done.text ?? text`) — pinned as a kept-behavior control; the lost-ACK
  case (server received, host saw failure) still returns full text.
  Fix: the done terminal carries `hostDeltas` (deltas ATTEMPTED, counted at
  call time — the #24 tail guarantees they settled first), the server
  compares it with what arrived and, for streams only, answers the job with
  an explicit `incomplete stream` error plus
  `{ok:true, incomplete:true, expected, received}` to the host. No delta
  retries, no dedupe, no exactly-once claim; old hosts omit the field and
  keep the old behaviour. Green: 16/16, exit 0.
- PR #25 merged with an exact-head guard as
  `403bc8465e933b24f3595c0bc0c5c93e739c046c` after independent review
  (`opencode/iceman-free`, approve-with-nits) and green exact-head CI run
  `52053008456`. Post-merge: main CI `52053786912` green (5/5), HF
  `52053786821` success, Cloudflare `52054415921` success incl.
  release-revision + smoke checks; public marker fetched directly and
  matched the merge commit. **Owner independently confirmed the release
  live on 2026-12-27 — the terminal-delivery series (#21–#25) is closed.**

## 2026-12-27 — inference-path audit at `403bc846` + weight-resume fix

- Owner directive: continuous actual-code improvement; architect audit of a
  DISTINCT end-user inference path at exact `403bc8465e933b24f3595c0bc0c5c93e739c046c`,
  priority download/cache-resume → device-limit selection → runtime I/O
  correctness; 2–3 falsifiable hypotheses, one picked normal-user case.
- Architect (free `opencode/deepseek-v4.1-flash-free#max`) returned three
  hypotheses; picked: **an MLC shard resume discards ALL partial bytes on
  any pre-header failure of a Range-resume attempt** while the retry log
  promises `resuming at X MB` — the range-hostile-proxy rationalization in
  the catch cannot distinguish a transient TLS/DNS/reset failure. Mechanism
  verified in source before acting (`weight-loader.ts` fetch catch).
- Proof delegated to the free qa-engineer
  (`opencode/nemotron-3.5-lightning-free`) twice: first delivery was a
  one-line stub claiming completion; second wrote a broken test (`.mock.calls`
  on a plain function, a script that cannot produce the two-strike sequence)
  into the ROOT repo plus four scratch files. All debris removed; root
  restored to pristine (`?? .worktrees/` only). Per task terms — free route
  unavailable — the bounded test was written by the orchestrator:
  `tests/unit/weight-resume.test.ts`, scripted `fetch`, no network/GPU/weights.
- Red on unfixed code (3 failed, exit 1): resume attempt after the
  pre-header failure lost its Range (`[undefined,'bytes=4-',undefined]`),
  **12 bytes served instead of 8**, plain fallback after ONE strike instead
  of two. Test-helper bug found during the first red: `controller.error()`
  immediately after `enqueue()` discards the queued chunk (stream spec clears
  the queue on error), so the partial-progress path never ran — switched to a
  pull-based stream; the second red exercised the real path.
- Fix (`weight-loader.ts`): keep partial bytes on the FIRST ranged
  pre-header failure; reset the strike count on any response (transport
  accepted the request); drop bytes and restart plain only on the SECOND
  consecutive ranged pre-header failure — preserving the author's
  Range-hostile-proxy fallback. `fetchBufWithRetry` exported as the test
  seam. Green 3/3; typecheck exit 0; `npm run test` 78 files / 1690 tests.
- Deferred from the same audit: BACKLOG **ZTVM-038** (storage-binding limit
  discovered only after download, retried as transient, impossible remedy
  advice) and **ZTVM-039** (browser chat blank zero-token replies, engine
  errors persisted as assistant history, `continueTurn` missing the context
  guard) — both spot-checked in source, not fixed here.
- Independent HOLD on head `828f3a7` found a retry-**budget** regression in
  the two-strike policy: the loop is `attempt <= retries`, so keeping bytes
  on a ranged pre-header failure could spend the FINAL attempt on a doomed
  ranged retry where the pre-#26 always-clear code recovered with a plain
  final attempt (retries=4: plain-fail ×2 → 4-byte stream → Range-hostile →
  baseline completes, candidate throws; retries=2: stream → Range-hostile →
  same). Two deterministic controls added: **red on the candidate** (2
  failed / 3 passed, `TypeError: Failed to fetch` from budget exhaustion;
  the three original tests stayed green), green after the fix. Fix: a ranged
  pre-header failure also drops the bytes when `retries - attempt <= 1`
  (final attempt reserved for plain); `FETCH_RETRIES` untouched, no extra
  attempt added. Green 5/5; typecheck exit 0; `npm run test` 78 files /
  1692 tests. Old-head CI `52062864423` (5/5) and the old-head review are
  superseded — merge requires fresh exact-head CI + review.
- **ZTVM-038 closed** (branch `fix/agent-limit-preflight` on `357ce2d`):
  preflight storage-binding limit moved to the manifest, before any shard
  fetch. Red on `357ce2d` (2 failed / 1 passed): the oversized tied-embed
  record's shard crossed the wire **twice** (download + `mapLimited`
  `{retries:1}` retry) before the deterministic failure, and the error
  carried both the impossible "Request a higher requiredLimits" advice and
  the OPFS/ad-blocker wrapper. Fix: shared `uploadBytesOf` predicate (same
  strict `uploadBytes > limit`, same bf16→f32 packing math as
  `uploadRecord`), preflight loop before the `try` so the wrapper cannot
  apply, factual error (record + needed bytes + effective limit + shard +
  "nothing was downloaded"). Green 3/3, including the exact-threshold
  boundary (nbytes 512 → 1024 == limit loads; 1026 rejects), both manifest
  shapes grouped into one shard, allocation `max(uploadBytes, 4)` and
  packing (f32-to-bf16 ×2, raw as-is) asserted on the real `loadWeights`
  with a fake device. `requestDevice`/shader-f16 messaging left untouched
  per owner scope (BACKLOG (d) deferred). typecheck exit 0; `npm run test`
  79 files / 1695 tests. Merged `cd81bfbc` after independent review
  (`opencode/iceman-free`, approve-with-nits) + green exact-head CI
  `52068613498`; main CI `52069481340` (5/5), HF `52069481381` success,
  Cloudflare `52070137360` success (verify + smoke), public marker fetched
  and matched.
- **ZTVM-039 closed** (branch `fix/agent-chat-outcome` on `cd81bfbc`):
  browser-chat outcome handling, driven through the REAL `wireChatSurface`
  with a fake DOM + fake `DecodeEngine` + real PHI3 spec/tokenizer. Red
  4 failed / 0 passed: both zero-token scenarios rendered no notice
  (blank bubble — `lastStop` existed on the engine but chat never read
  it), the persisted assistant turn contained `'\n\n_[Error: Error: boom]_'`
  verbatim (engine errors were appended to the reply text and re-sent to
  the model next turn), and `continueTurn` at the limit re-entered the
  engine with budget 0 under a generic "Cut off" notice while `runTurn`
  refuses explicitly. Fix: `genError` kept out of `fullResponse` and shown
  as a notice; zero-token notices distinguish immediate-stop / OOV-readback
  / no-tokens via `engine.getLastStop()`; `continueTurn` gained the same
  maxContext refusal as `runTurn` (same message/badge/log), rendered as a
  notice so the partial reply survives. Green 4/4; typecheck exit 0;
  `npm run test` 80 files / 1699 tests. **Independent root review HOLD on
  `e0fd48d`** found two more: (d) `restoreHistory` re-rendered without the
  new notice — after a reload the failure banner vanished (the old
  persisted error text, for all its prompt-poisoning, was at least
  visible); (e) `genError` truthiness dropped falsy rejections (`null` /
  `false` / `0`), mislabelling them as "produced no tokens". Fix: UI-only
  `Turn.notice` persisted with the turn and re-rendered by
  `restoreHistory` (prompt stays `content`-only — `buildChatPromptFor`
  reads role/content), plus a `failed` flag independent of the rejection
  value; the continueTurn refusal is persisted too. Red against the held
  head (production file stashed) 3 failed / 6 passed — reload metadata
  missing, falsy mislabelled, stopped-banner not stored, with all
  preservation controls green — then 9/9 green. New exact-head review +
  green CI required before merge (owner hold).

## 2026-12-22 — Session 1: environment, isolation, baseline, project setup

**Starting point**: Empty workspace cloned from `abgnydn/zero-tvm` at `0372074`
(`main`). No files had been modified before this session's work.

**Done**:

1. Environment discovery (Windows 11, i5-13420H, 15.67 GB RAM, Intel UHD
   gen-12lp, Chrome 159, OpenCode v2.6.6 CLI, bundled Git, authenticated
   `gh`). No system changes made.
2. Portable Node v26.15.1 unpacked to temp; `npm ci` with
   `PUPPETEER_SKIP_DOWNLOAD=1`.
3. Baseline gates: typecheck PASS; build PASS; unit 1 failure (CRLF parser bug)
   fixed in commit `4f6ff99`; post-fix unit 56 files / 1491 tests PASS; kernel
   suite BLOCKED on Node Dawn adapter lacking shader-f16/subgroups.
4. Local Chrome WebGPU probe: hardware Intel adapter with shader-f16,
   subgroups, timestamp-query; no subgroup-matrix; 2 GiB buffer limit.
5. Project OpenCode config: `opencode.jsonc` migrated to V2 schema (default
   agent `orchestrator`, default model `deepseek-v4.1-flash-free`, free
   `small_model`, policies denying `opencode-go`, guardrail permissions, MCP
   servers `context7` remote connected, `chrome-devtools` disabled).
6. Seven project agents created in `.opencode/agents/` with pinned free models
   and role permissions (read-only architect/reviewer/researcher; tests-only QA;
   GPU/software/orchestrator edit-capable).
7. Isolation verified via `/api/agent`, `/api/model`, `/api/mcp` inside repo vs
   outside temp directory; global config directory untouched.
8. Evaluated `opencode-model-fallback` source; decided not to auto-install
   (ADR-0003) and documented zero-cost fallback matrix.
9. Engineering memory docs created under `docs/engineering/`.

**Verification**: see `BASELINE.md` and `EXPERIMENTS.md` E-001..E-004.

**UNRUN / blocked**: f16 kernel suite locally (Node Dawn), e2e browser tests,
mutation gate full run, qwen/qwen35/qwen38/int8/sgmat/mlx/real kernel gates,
real-weight fidelity/quality/perf, cloud GPU gates, Apple Silicon gates.

**Next**: launch specialist validation tasks (architect audit, reviewer check,
researcher free-tier/fallback, gpu-engineer local f16 path, qa-engineer
red/green verification, software-engineer small fix), then promote confirmed
findings into backlog and fixes.

## 2026-12-22 — Session 1, phase 2: specialist validation, fixes, and doc sync

**Commits made this phase** (still local only; nothing pushed/deployed):

- `cf35a11` chore(opencode): project-scoped multi-agent setup, zero-cost
  policy, engineering baseline docs.
- `dc0d653` fix(kernels): `tests/kernels/gpu.mjs` tries Dawn `backend=vulkan`
  first on Windows; f16/scalar kernel suite now runs (33/33, 23 skips for
  subgroup size 16 < 32).
- `fde5ef8` fix(e2e): harness launches Vite via `node_modules/vite/bin/vite.js`
  with `process.execPath`; `vite.config.ts` ignores `.tests-cache/`. Weightless
  e2e (gate + boot-card) 6/6 pass on system Chrome.
- `7a87069` fix(registry): `paramForSpec` matches by `spec.id`, fixing
  `?ctx=`-resized hosting specs; red→green unit test added.
- `ef4281f` + `5b49da4` fix(opencode): read-only agent git rules hardened
  (drop `git branch*`, deny `--output`/redirection, cover `$git`, bundled
  `git.exe`, quoted paths), zero-cost wording corrected.

**Agent validation completed** (details in `AGENT_ROUTING.md`):
architect (audit: 4 findings → ZTVM-011..014), reviewer (request changes;
found real read-only escapes + wording issues, fixed; probe re-run after
5b49da4), researcher (cloud GPU + fallback, E-007), gpu-engineer
(E-005 root cause + plan), qa-engineer (independent gates; saw fixed kernel
adapter because working tree already had the ZTVM-004 edit), orchestrator.
software-engineer (ZTVM-005) still running at time of writing.

**Additional local gates run**: `int8-affine` 2/2 pass; `compile-all-specs`
16 specs compile; `compile-qwen` 18/18 pass (8 skips); `mlx-repack` bf16
weightless pass with 2 checkpoint skips; `npm run typecheck` / `npm run build`
pass.

**Uncertainty / UNRUN**: full `npm run test` after all edits (to run before
commit), mutation-gate real run, qwen35/qwen38/sgmat/mlx-real kernel suites,
room routing e2e, weight-gated e2e and fidelity/perf, cloud GPU, Apple Metal.

## 2026-12-22 — Session 1, phase 3: audit fixes, mutation-gate portability, doc close-out

**Commits added** (still local only; nothing pushed/deployed):

- `7a87069` fix(registry): `paramForSpec` matches by spec id; ?ctx= hosts
  resolve. Red→green `registry-disposition.test.ts` (15 failed → 139/139).
- `db5a0e1` fix(engine): `pickChunkTuneProbe` selects autotune probe by fitting
  dense rows; MoE probe no longer reads a too-small pooled gate slab OOB.
  New `chunk-gemm-probe.test.ts` 7/7 after red.
- `e140dfc` fix(mutation-gate): portable mkdir-based lock, stale same-host
  reclaim, `--list` before lock, win32 shell-quoted npm/git spawn, harness
  failure vs red suite separation. `gate-lock.test.ts`; real
  `think-block` run green 1/1. (Software-engineer subagent wrote the patch
  then its free model errored; orchestrator reviewed/verified/committed.)
- `dd40216` docs(engine): correct stale hybrid-packing and maxChunkCap
  comments (qwen38 quarantine lifted 2026-09-28).
- `0ac089a` fix(compiler): `?sg=0` (subgroups:false) now disables matrix-unit
  pipelines; new `sg-flag-reaches-chunk-gemm.test.ts` red 2/4 → green 4/4.
- `4a75683` fix(engine): stage-scoped KV/GDN state allocation and stage-local
  attention ordinals; `allocKVPages`/`Int8`/`allocKVFor` take `layerRange`;
  share.ts and loading-ui pass stage ranges. New `stage-state-scope.test.ts`
  red 8/9 → green 9/9.
- `c9462ea` fix(engine): destroy() covers leaked optimistic/spec-decode
  buffers; `readMoeTrace` guarded. Behavioural GPU proof still open (ZTVM-013).

**Final local gates**: `npm run typecheck` exit 0; `npm run test` 60 files /
1535 tests passed; `npm run build` exit 0 (2.31s). Kernel suites earlier:
run.mjs 33/33 (23 skips), int8-affine 2/2, compile-all-specs 16 specs,
compile-qwen 18/18 (8 skips), mlx-repack bf16 pass (2 skipped). E2E weightless
6/6 on system Chrome.

**Still UNRUN / blocked**: full all-mutation gate run; qwen35/qwen38/sgmat/mlx
real-weight kernel suites; room routing e2e; split-serve e2e token identity;
weight-gated e2e/fidelity/quality/perf; cloud GPU; Apple Silicon Metal gates;
behavioural post-destroy GPU test (ZTVM-013).

**Next**: derived ownership (`track()`) + a fake-device/GPU test for destroy
and `readMoeTrace` (ZTVM-013); then weightless room-routing gate
(`scripts/room-routing-test.mjs` needs wrangler dev/npx — not on PATH) or
exercise a distinct free fallback model (ZTVM-009).

## 2026-12-22 — Session 1, phase 4: OpenCode Go visibility (user request)

- **Symptom**: Session failed with `AI.Error: Free usage limit reached. This
  workspace has OpenCode Go: switch to an OpenCode Go model to keep going`; the
  user could not see any `opencode-go` models in `/models`.
- **Root cause**: project policy in `opencode.jsonc` denied `provider.use` for
  `opencode-go` (ADR-0002), so `/api/provider` for the repo listed only
  `opencode` and `openai`. Attempts to use `opencode-go/subq-savant-1.4-free`
  failed with `ModelUnavailableError` in the server log.
- **Change**: removed the project `policies` deny (ADR-0011); updated
  `AGENT_PROTOCOL.md`, `README.md`, `AGENT_ROUTING.md`, `BACKLOG.md` to keep
  autonomous agent pins/fallbacks free-only while allowing the workspace owner
  to select `opencode-go` models on the active Go plan. No code/test changes.
- **Verification**: live reload confirmed — `/api/provider` for the repo lists
  `opencode-go` (`activation: enabled`) and `/api/model` returns `opencode 65,
  opencode-go 32, openai 18` chat models. Session currently selected
  `opencode/deepseek-v4.1-flash#max`; switching to `opencode-go/...` uses the Go
  plan.
- **Uncertainty**: none for visibility; free-only agents will still hit the
  workspace free usage limit until it resets or the owner asks to retarget
  them to Go models.

## 2026-12-22 — Session 1, phase 5: free-first, OpenCode Go fallback policy

- **User request**: keep using free models when quota is available and they
  are suitable for the subagents, then fall back to OpenCode Go models.
- **Change**: `AGENT_PROTOCOL.md`, `README.md`, `AGENT_ROUTING.md` fallback
  matrix, `opencode.jsonc` comment, `BACKLOG.md` ZTVM-009 and `DECISIONS.md`
  (ADR-0012) now define a free-first chain: agent primaries stay
  `opencode/*-free`, free fallbacks are tried while quota allows, and each role
  has a suitable `opencode-go/*` fallback (e.g. `opencode-go/deepseek-v4.1-flash#max`,
  `opencode-go/mimo-v2.6-flash`, `opencode-go/hy4-flash#high`) for exhaustion,
  unavailability, or unsuitability. No payment method/subscription change.
- **Session**: this session is running on `opencode-go/deepseek-v4.1-flash-fast#max`
  after the user switched from the free model when the workspace free quota was
  exhausted.
- **Verification**: config/docs release note only; agent configs unchanged
  (still pinned free), `/api/provider` still lists `opencode-go` enabled. A real
  Go fallback dispatch and free fallback exercise remain to be recorded under
  ZTVM-009.

## 2026-12-22 — Session 1, phase 6: ZTVM-013 derived buffer ownership closed

- **Commit `6cb18bd`**: `buildDecodeEngine` now tracks every engine-owned buffer
  in an `ownedBuffers` Set (tracked `makeBuf`/`uniformBuf` shadows + explicit
  `track()` on persistent raw `device.createBuffer` sites); transient buffers
  use raw allocation and call-site destroy. `destroy()` drains the set
  (idempotent); `readMoeTrace` guard from `c9462ea` now covered by test.
- **New test**: `tests/unit/engine-ownership.test.ts` (fake WebGPU device,
  PHI3 scalar + subgroups so chunk prefill builds). Passes 2/2; two mutations
  (remove readMoeTrace guard; remove makeBuf tracking) each turn it red. Gates:
  `npm run typecheck` 0; `npm run test` 61 files / 1537 tests; `npm run build` 0.
- **Still open under ZTVM-013**: GPU-backed buffer destroy semantics not run
  (fake device only); lazy readback/rewind buffers covered by construction, not
  individually asserted; no mutation-gate entry.

## 2026-12-22 — Session 1, phase 7: real Go fallback verified; calibration item added

- **Fallback exercise**: reviewer free attempt (`opencode/hy4-flash-free#high`,
  child session `ses_d63d071baffe753JZn11KUvhyJ`) errored with the free-quota
  message; re-dispatched the same child session with
  `opencode-go/hy4-flash#high` per ADR-0012 → PASS, no blocking defect on
  ZTVM-013 (`6cb18bd`) / routing docs (`5516be1`). Recorded in AGENT_ROUTING
  validation log and EXPERIMENTS E-013; ZTVM-009 notes the Go half exercised,
  free-fallback half pending quota.
- **Orchestrator alignment**: commit `2e87504` updates
  `.opencode/agents/orchestrator.md` rules 2/6 and the protocol/routing notes
  to free-first then role-specific Go fallback via the subagent `model`
  override.
- **Calibration backlog**: added ZTVM-015 (per-role model suitability
  calibration) after the user asked how a model is known to be best; current
  roster is heuristic role fit + one smoke task, not measured.

## 2026-12-22 — Session 1, phase 8: daily model-fit review automation

- **User request**: use online resources plus recorded decisions to update the
  best-fit model once daily to optimize routing.
- **Created**: `MODEL_ROUTING_OPTIMIZER.md` (guardrails: free-first, zero
  payment changes, project isolation, local commits only, evidence thresholds,
  max two tiny probes only if free quota permits) and `MODEL_ROUTING_LOG.md`
  (dated decision log). Added ADR-0013 and README index entries.
- **Scheduled**: OpenCode project automation `aut_29c354934001t5miCVhpzygIzA`
  "ZeroTVM daily model-fit review", cron `0 9 * * *` in `Asia/Bangkok`, next
  due `2026-12-23T09:00:00+07:00`, prompt action to the creating session
  directing it to follow the playbook. Requires the OpenCode service running at
  trigger time; missed runs are not back-filled as fabricated.
- **First run**: expected 2026-12-23 09:00 +07; no model pin changes made now.

## 2026-12-22 — Session 1, phase 9: portable model-routing optimizer kit

- **User request**: consider making the daily model-fit reviewer reusable
  across multiple projects.
- **Constraint**: OpenCode automations are project-scoped and project isolation
  forbids global config/other repos/OS schedulers; a cross-project service
  would need explicit relaxation of isolation.
- **Created**: `tools/model-routing-optimizer/` — `README.md`, generic
  `PLAYBOOK.md`, starter `ROUTING.md`, `LOG.md`, `config.example.json`, and
  `scaffold.mjs` (`--target`, `--project`, `--cron`, `--tz`, `--force`,
  `--dry-run`, `--print-prompt`; writes only into target `docs/model-routing/`).
  Tests: `tests/unit/model-routing-scaffold.test.ts` 4/4 pass (writes/JSON/
  refusal/print-prompt/missing target); typecheck exit 0. ADR-0014 added.
- **Decision**: keep one project-local instance per project; ZeroTVM's own
  `docs/engineering/MODEL_ROUTING_*` remains its instance.

## 2026-12-22 — Session 1, phase 10: cmd.exe shell trial

- **Measured**: fresh process per shell call (distinct PIDs); startup median
  PowerShell 5.1 904 ms vs cmd.exe 141 ms vs portable Node 162 ms (7 runs).
  OpenCode accepts only powershell and cmd; no pwsh 7, no Git Bash in bundled
  git, WSL bash unused.
- **Changed**: project `opencode.jsonc` `"shell": "C:\\Windows\\System32\\cmd.exe"`
  (ADR-0015); AGENT_PROTOCOL tooling example and Shell discipline rewritten for
  cmd syntax. Observed cmd quirks: shell tool backslash-escapes double quotes
  (`echo "x"` -> `\"x\"`); `node -e` with parentheses/quoting fails. Workaround:
  unquoted no-space tool paths, file-based `git commit -F`, Node scripts for
  complex logic, `set PATH=...;%PATH% && ...` for Node/npm, URL-encoded API
  queries pass `%5B`/`%5D` literally unquoted.
- **Verified under cmd**: `npm run typecheck` exit 0; `npm run test` 1541 tests
  passed; `npm run build` exit 0; bundled git status/log/show; mutation-gate
  `--list`; OpenCode catalog API query returned providers.
- **Uncertainty**: other PowerShell-specific commands in old docs/git history
  are historical; live agent prompts rely on AGENT_PROTOCOL. Read-only agent
  git permission probe under cmd not yet re-run (patterns match unquoted full
  path by inspection).

## 2026-12-22 — Session 1, phase 11: optional Windows shell guidance in portable kit

- Added `WINDOWS_SHELL.md` (cmd.exe rationale, project-scoped config, cmd
  syntax/no-quote caveats, verification checklist) and
  `cmd.shell.example.jsonc` to `tools/model-routing-optimizer/`.
- `scaffold.mjs` now copies both into the target's `docs/model-routing/`;
  `README.md` adoption steps mention merging the snippet into the target
  project's `opencode.jsonc` only (never global). Test updated and passing 4/4;
  `npm run typecheck` exit 0.

## 2026-12-22 — Session 1, phase 12: global orchestrator profile for all projects

- **User request**: make the orchestrator configuration active for all
  projects, with main orchestrator
  `opencode-go/deepseek-v4.1-flash-fast#max` (DeepSeek V4.1 Flash 1214 Fast,
  max reasoning — the model currently running).
- **Installed globally** at `C:\Users\azend\.config\opencode\` (explicit owner
  request; previously only `service.json` existed): `opencode.jsonc`
  (`default_agent: orchestrator`, shell cmd.exe, default model object
  `opencode-go/deepseek-v4.1-flash-fast#max`, guardrail permissions, MCP
  context7 + disabled chrome-devtools), `AGENTS.md` (generic global protocol),
  and `agents/{orchestrator,architect,gpu-engineer,software-engineer,reviewer,qa-engineer,researcher}.md`.
  ADR-0016 added.
- **Repo alignment**: `.opencode/agents/orchestrator.md` and `opencode.jsonc`
  now pin the orchestrator to `opencode-go/deepseek-v4.1-flash-fast#max`; the
  root default model uses the object form with variant max and `small_model`
  uses `opencode-go/mimo-v2.6-flash`. Specialist agents remain free-first with
  Go fallback. AGENT_PROTOCOL, README, and AGENT_ROUTING updated to reflect the
  owner-approved global profile (autonomous sessions still must not modify it).
- **Verified live**: OpenCode API for a non-ZeroTVM location (`C:\Users\azend`)
  returns `orchestrator` primary with model
  `{id: deepseek-v4.1-flash-fast, providerID: opencode-go, variant: max}` plus
  all six specialists; config document reports shell cmd.exe, default_agent
  orchestrator, and the variant-max model object. Global `AGENTS.md` loaded
  live in this session. ZeroTVM session now resolves the project orchestrator
  to the same Go fast max model.
- **Scope**: OpenCode automations remain project-scoped; no global automation
  was created. Kit docs still describe project-local adoption; global profile
  is machine config outside the repo.

## 2026-12-22 — Session 1, phase 13: price-aware routing policy

- **User request**: consider model pricing when judging the "best" model for
  the orchestrator and fallbacks.
- **Catalog snapshot** (live `/api/model` for this repo, USD per 1M in/out):
  orchestrator pin `opencode-go/deepseek-v4.1-flash-fast#max` 0.30/1.20;
  half-price same-family `opencode-go/deepseek-v4.1-flash#max` 0.15/0.60 (same
  1M ctx/384k out); cheaper candidates `muse-ember-1.1#max` 0.07/0.35,
  `claude-haiku-5-5#max` 0.10/0.50 (432k ctx), `qwen3.8-flash#xhigh` 0.15/0.47,
  `glm-5.3-flash#max` 0.15/0.50; premium `deepseek-v4-pro#max` 0.66/1.98,
  `qwen4-max#xhigh` 1.50/4.50, `glm-5.4#max` 1.40/4.40,
  `kimi-k3.1-pro#max` 2/10. Specialist free primaries cost 0/0; Go fallbacks
  chosen include hy4-flash 0.07/0.281, mimo-v2.6-flash 0.14/0.28,
  deepseek-v4.1-flash 0.15/0.60.
- **Changed**: `AGENT_ROUTING.md` pricing section + snapshot + price-aware
  fallback rule; `MODEL_ROUTING_OPTIMIZER.md` and portable kit
  `PLAYBOOK.md`/`ROUTING.md` price-aware guardrails, catalog cost capture, and
  price tie-breaker; global `AGENTS.md` and global orchestrator prompt updated
  with the same policy (owner-requested); ADR-0017 added. Orchestrator pin
  left unchanged (owner-selected; half-price alternative documented for an
  explicit decision).
- **Verification**: prices read from live API; docs/global config only;
  `npm run typecheck` exit 0; targeted scaffold tests run; no model pin
  changed.

## 2026-12-22 — Session 1, phase 14: orchestrator pin switched to half-price tier

- **User request**: "yeah lets make half price" — choose the half-price
  same-family orchestrator model after the price snapshot.
- **Changed**: orchestrator pin set to `opencode-go/deepseek-v4.1-flash#max`
  (0.15/0.60 USD per 1M in/out; same 1M context, 384k output, low/high/max
  variants) in global `~/.config/opencode/opencode.jsonc`,
  `~/.config/opencode/agents/orchestrator.md`, `~/.config/opencode/AGENTS.md`,
  and ZeroTVM `opencode.jsonc` + `.opencode/agents/orchestrator.md`; the fast
  tier `opencode-go/deepseek-v4.1-flash-fast#max` (0.30/1.20) recorded as
  alternate. Updated AGENT_ROUTING pricing/roster/fallback matrix,
  AGENT_PROTOCOL, README, ADR-0018, and MODEL_ROUTING_LOG row.
- **Verification**: live OpenCode API for both `C:\Users\azend` and the repo
  reports orchestrator primary `{providerID: opencode-go, id:
  deepseek-v4.1-flash, variant: max}`; config documents match; global
  AGENTS.md update loaded live; `npm run typecheck` exit 0; no payment change.
- **Note**: this running session was started on the fast tier and keeps its
  selected model until switched; new sessions pick up the standard tier.
- **Live session switch (owner, after commit)**: session
  `ses_d642a24b9ffdaStkUwzoWSKasU` now reports agent `orchestrator` with model
  `{providerID: opencode-go, id: deepseek-v4.1-flash, variant: high}` (half-price
  model, variant `high`; the configured agent default is variant `max` across
  all projects). Later API check showed the session on variant `max` again.

## 2026-12-22 — Session 1, phase 15: generic shared global profile

- **User request**: share only generic configuration across projects (e.g.
  `gpu-engineer` makes no sense in MarkView); the overall goal is using
  subagents and model routing as effectively as possible.
- **Changed globally** (`~/.config/opencode`, ADR-0019): removed
  `agents/gpu-engineer.md` (stays ZeroTVM-only in `.opencode/agents/`); added
  `MODEL_ROUTING.md` (generic roster, free-first → Go fallback matrix, effort
  mapping, prices, decision rules) loaded via global config `instructions`;
  added global built-in agent routing (`explore` ->
  `opencode/flint-v1.1-free`, `general` -> `opencode/muse-ember-1.1-free#max`,
  `title` -> `opencode-go/mimo-v2.6-flash`); rewrote global `AGENTS.md` with
  generic delegation playbook (parallel independent read-only subagents, prompt
  requirements, verification of claims, fallback re-dispatch) and
  `agents/orchestrator.md` with generic delegation guidance.
- **Verified live**: MarkView location has orchestrator
  `opencode-go/deepseek-v4.1-flash#max`, 5 generic specialists, routed
  `general`/`explore`/`title`, and no `gpu-engineer`; ZeroTVM has the same plus
  its project `gpu-engineer`; config docs list `MODEL_ROUTING.md` instruction;
  service loaded global `AGENTS.md` and `MODEL_ROUTING.md` changes live.
- **Docs here**: ADR-0019, AGENT_ROUTING, AGENT_PROTOCOL, README, this log,
  MODEL_ROUTING_LOG row.

## 2026-12-22 — Session 1, phase 16: MarkView adopts the daily model-fit review

- **User request**: "yep go for it" — scaffold the portable kit into MarkView
  and create a MarkView-scoped automation.
- **Scaffolded** in MarkView (`C:\Users\azend\OneDrive\Documents\Default Project`,
  package `markview`; git branch `perf/viewer-render-trims`): `docs/model-routing/`
  with `OPTIMIZER.md` (+ MarkView specifics noting global profile is read-only,
  overlay policy for `.opencode/agents/`, project verification commands from
  CLAUDE.md), `ROUTING.md` (inherited generic roster + fallback matrix +
  pricing snapshot + setup validation), `LOG.md` (setup row), `WINDOWS_SHELL.md`,
  `cmd.shell.example.jsonc`, `config.json` (automation id/session, global
  agents/routing paths, maxDailyProbes 2). Committed locally in MarkView as
  `ee38d1e` on the current branch.
- **Automation created**: `aut_29c5b1f89001SMyi57HebP6EVG` "MarkView daily
  model-fit review", directory MarkView, target session
  `ses_d63a50eefffeZ1dujZ9FM2HbFJ` (agent `orchestrator`, model
  `opencode-go/deepseek-v4.1-flash#max`), cron `0 9 * * *` in `Asia/Bangkok`,
  next due 2026-12-23 09:00 +07; active; prompt points at MarkView docs and
  read-only global profile, local commits only.
- **Verified**: config.json parses; live OpenCode API reports automation active
  with MarkView directory and correct session; automation list shows both
  ZeroTVM and MarkView daily reviews.
- **Push blocker observed in MarkView (owner report)**: the global profile's
  guardrails deny `git push*`/`*git.exe push*` and `gh pr create*`/`gh pr merge*`
  for all projects, so a MarkView agent trying to push the feature branch was
  rejected with `permission.rejected: shell`; `git ls-remote` is not denied.
  This is the intended guardrail (stricter than MarkView's PR workflow); owner
  may push manually or request a MarkView-only project permission override.

## 2026-12-22 — Session 1, phase 17: push/PR authorized under personal account abgnydn

- **Owner decision**: okay to git push, open PRs, and related operations, but
  always use personal GitHub account `abgnydn`.
- **Removed** the push/deploy/publish/PR deny rules from global
  `~/.config/opencode/opencode.jsonc` and ZeroTVM `opencode.jsonc` (kept
  machine-wide install/OS/`external_directory` guardrails). ADR-0020 added.
- **Account verification and enforcement**: `gh auth status` active account
  `abgnydn`; gh CLI at `C:\Users\azend\AppData\Local\Temp\opencode\gh\bin\gh.exe`;
  remotes `github.com/abgnydn/zero-tvm.git` and `github.com/abgnydn/markview.git`;
  repo-local git identity set in both repos to `Ahmet Barış Günaydın
  <45149948+abgnydn@users.noreply.github.com>`. Global `AGENTS.md` and
  orchestrator/software-engineer/qa-engineer prompts, ZeroTVM project agent
  prompts, AGENT_PROTOCOL, README, MODEL_ROUTING_OPTIMIZER, and portable kit
  PLAYBOOK/scaffold prompt updated to allow authorized push/PR/deploy/publish
  under `abgnydn` with pre-push verification; no force-push without explicit
  owner request.
- **Note**: ZeroTVM/MarkView commits created before this phase retain earlier
  author e-mails; push them as-is unless the owner asks to rewrite history.
- **Verification**: see ADR-0020; `npm run typecheck`, scaffold tests, and live
  config reload checked below.

## 2026-12-22 — Session 1, phase 18: push main, ZTVM-015 calibration suite, round 1, and live pricing check

- **Pushed `main`**: after verifying `gh auth status` = `abgnydn` and remote
  `github.com/abgnydn/zero-tvm.git`, re-ran `npm run typecheck` (exit 0) and
  `npm run test` (62 files / 1541 tests passed), then pushed
  `0372074..2f523e6` (25 commits) to `origin/main`.
- **ZTVM-015 suite built** (`122cc98`): `scripts/model-calibration.mjs`
  (plan validation incl. no paid `opencode`-provider candidates, per-role
  isolated fixture workspaces, transcript/token/cost accounting, objective
  checks, results JSON), fixtures + `plan.json` for all 7 roles under
  `tests/fixtures/model-calibration/`, `tests/unit/model-calibration.test.ts`
  (15 tests green; 63 files / 1556 unit tests), and
  `docs/engineering/MODEL_CALIBRATION.md`; BACKLOG ZTVM-015 → in_progress.
- **Harness false negative fixed** (`733bd0d`): full-path `node.exe --test`
  was not matched by the test-command regex; `isTestCommand` centralized and
  unit-covered (16 calibration tests), first `software-engineer/alt-flash-high`
  run excluded and candidate re-ran PASS 5/5.
- **Round 1 run** (06:37–07:02 UTC): 28 runs across 7 roles (7 free + 21 Go) →
  22 PASS, 5 free `provider.go-active` errors (`hy4-flash-free#high`,
  `nemotron-3.5-super-vl-free#low`, `deepseek-v4.1-flash-free#high` on
  orchestrator, `mimo-v2.6-flash-free`, `deepseek-v4.1-flash-free#max` on
  gpu-engineer), 1 timeout (`claude-haiku-5-5#max` orchestrator 300s, 58k
  reasoning tokens). Free `subq-savant-1.4-free#max` (architect) and
  `nemotron-3.5-lightning-free` (qa-engineer) ran and passed at $0. Recorded
  in `EXPERIMENTS.md` E-014 with manual false-positive/miss notes.
- **Live pricing check (owner asked whether `deepseek-v4.1-flash` is cheapest
  and should back all subagents with role efforts)**: official Go endpoint
  fetched 06:49 UTC + docs (`opencode.ai/docs/console/go`,
  `opencode.ai/inference/go/v1/models`) show `deepseek-v4.1-flash` $0.15/$0.60
  base with a **×2 multiplier Mon–Fri 01:00–04:00 & 06:00–10:00 UTC** (active
  during round 1), no discount field; `hy4-flash` $0.07/$0.281 and
  `muse-ember-1.1` $0.07/$0.35 are cheaper (~2.1x off-peak, ~4.2x in peak);
  Go allowances: $100 deepseek/hy4, $60 muse/mimo, $30 qwen3.8, $15
  haiku/luna; zero-cost Go models `subq-savant-1.4-free`, `beam-contributor`,
  `iceman-contributor-free`. All 7 deepseek-v4.1-flash role-variant runs
  passed round 1, but one-task results do not prove superiority; **no routing
  pin changed** pending owner's price-tradeoff decision. Pricing snapshot,
  limitations, routing log, backlog, and playbook updated.
- **Verification**: `npm run typecheck` exit 0; full unit suite 63 files /
  1556 tests passed; calibration unit tests 16/16; gpu-engineer repo-mode run
  verified clean before/after (`git status --short` empty). Round-1 raw
  transcripts/results remain in temp
  `C:\Users\azend\AppData\Local\Temp\opencode\model-calibration\`.

## 2026-12-22 — Session 1, phase 19: Console API "60% off" vs Go pricing (owner screenshot)

- **Owner evidence**: Console API Models page screenshot showed DeepSeek V4.1
  Flash 1214 at "60% off · $0.12 / $0.48" (cache $0.0024) and "Go 62% used".
- **Verified provider split** via live `/api/model` and official Go endpoint
  (07:10 UTC): `opencode/deepseek-v4.1-flash` (pay-as-you-go/Zen) is
  $0.12/$0.48/cache $0.0024 (60% off list $0.30/$1.20/$0.006), while
  `opencode-go/deepseek-v4.1-flash` (Go subscription) is $0.15/$0.60/cache
  $0.003 with the ×2 weekday peak multiplier (active now). API-only models
  (`muse-ember-1.0`, `qwen3.8-omni-flash`) are absent from Go; Go-only
  `hy4-flash` ($0.07/$0.281) is absent from the API page. Web docs confirm the
  60% discount is Console pay-as-you-go since November 2026, separate from Go.
- **Decision**: no routing change. Paid per-token `opencode` models stay
  forbidden by the zero-additional-spend policy; switching to the discounted API
  model would require an explicit owner policy change and API credits (real
  spend), and the console shows Go already 62% used, so extra Go-heavy runs
  should be avoided. Recorded in `AGENT_ROUTING.md` pricing section and
  `MODEL_ROUTING_LOG.md`; awaiting owner choice between existing Go routing and
  an explicit policy/billing change.

## 2026-12-22 — Session 1, phase 20: Console audit "anthropic vendor settings" traced and prevented

- **Owner question**: Console audit showed `Created anthropic Vendor settings`
  at Dec 22, 2026, 13:44:32 GMT+7, `Changed by System`, `Source System`,
  `Event 20285469`; owner asked whether the agent created it.
- **Trace**: yes, indirectly, as a side effect of the ZTVM-015 calibration run
  `2026-12-22T06-44-01-432Z`. The only Anthropic-family request was
  `orchestrator / alt-haiku-max` (`opencode-go/claude-haiku-5-5#max`, provider
  package `@opencode/ai/providers/anthropic`), whose transcript first event is
  06:44:33.608Z = 13:44:33.608 GMT+7 and which timed out after 300s
  (cache read 320,132 / cache write 75,878 / output 3,761 tokens). The other
  orchestrator candidates (deepseek-v4.1-flash, free deepseek, muse-ember-1.1)
  completed before 06:44:30Z. No manual vendor-settings edit, API key, payment
  data, or billing action was performed by the agent; OpenCode Console logged
  the record as System-created when the Anthropic model was first invoked.
- **Prevention**: removed `alt-haiku-max` from the default calibration plan and
  replaced it with `alt-qwen38-xhigh` (`opencode-go/qwen3.8-flash#xhigh`, 0.15/
  0.47, allowance $30, cache write 0.20); documented in `plan.json` notes and
  `MODEL_CALIBRATION.md`. Historical E-014 results still record the Haiku
  timeout. The existing Console audit record itself is workspace metadata
  outside the repo and was not modified by the agent (no Console access).
- **Verification**: `node scripts/model-calibration.mjs --list` shows the
  replacement candidate and still validates the plan; calibration unit tests /
  typecheck rerun (see final gates).

## 2026-12-22 — Session 1, phase 21: free-fallback exercise, live read-only git probe, and lazy-ownership test coverage

- **Free fallback exercised at $0** (E-015): reviewer child session
  `ses_d6364a009ffeiuTU1nW5RwUIPu` — primary `opencode/hy4-flash-free#high`
  errored with `provider.go-active`; re-dispatch with documented free fallback
  `opencode/muse-ember-1.1-free#max` errored the same; re-dispatch with
  `opencode/subq-savant-1.4-free#max` completed **PASS** and returned the probe
  results below. Same child session preserved, no Go spend.
- **Live read-only git permission probe under cmd** (full unquoted bundled
  `git.exe`): `show --stat -1`, `log -2 --oneline`, `status --short`,
  `diff --stat HEAD~1` ALLOWED (exit 0 with expected output);
  `log --output=_ztv_perm_probe.txt -1` and `branch -D ztv-nonexistent-probe`
  DENIED (`permission.rejected: shell`); glob confirmed no
  `_ztv_perm_probe.txt` created; `dir` denied in read-only profile (use
  glob/read for existence checks). Verdict: read-only rules behave as intended.
- **Routing docs updated**: `AGENT_ROUTING.md` matrix now lists known-working
  free fallbacks (`subq-savant-1.4-free#max`, `nemotron-3.5-lightning-free`),
  reviewer row includes savant after muse, validation log row added; "how to
  apply" now says try free fallbacks (including known-working free models)
  before Go; ZTVM-009 marked **done** (real free fallback E-015 + real Go
  fallback E-013 both exercised); `MODEL_ROUTING_LOG.md` and `EXPERIMENTS.md`
  E-015 updated.
- **ZTVM-013 follow-up** (`e00edd9`): `tests/unit/engine-ownership.test.ts`
  now calls `forwardLogits([1])` + `forwardEmbedding([1])` on the fake device
  and asserts `logitsReadback`/`hiddenReadback` are lazily created once,
  destroyed exactly once, and post-destroy throws. Teeth check: temporarily
  removing `track()` around `logitsReadback` made the test fail (1 failed /
  2 passed), restored green. `tests/unit/gdn-rewind-ring.test.ts` asserts the
  ring allocates 4 slots × (conv+recur) once on first save, exposes stable
  `buffers()`, and allocates nothing when disabled. Targeted tests 7/7;
  `npm run typecheck` exit 0.
- **Remaining**: GPU-backed destroy semantics and full hybrid-engine ring
  destruction on fake device unexercised; Go remains 62% used (avoid
  Go-heavy runs); routing decision on DeepSeek Go/API fallback still pending
  owner.

## 2026-12-22 — Session 1, phase 22: phone rendering performance on the entrance page

- **Owner feedback**: a user reported the webpage was heavy on a phone. Pivoted
  from routing meta-work to the landing/entrance rendering path.
- **Baseline** (system Chrome 159 headless-new, mobile 390x844 DPR3 touch,
  4x CPU throttle, 3s settle + 3s sample via CDP Performance + wrapped
  `GPUQueue.prototype.submit`/rAF): 186 WebGPU submits/3s (60fps DPR2 mascot
  500x600 with box-reflect), 2.283s TaskDuration, 88 style recalcs, 3 layouts,
  5 infinite CSS animations (`comet`, `fogA`, `fogB`, `dust`, `ringPulse`) with
  splash still in DOM, nav/panel backdrop-filter blurs, fog blur(30px),
  full-screen dust background-position animation, pointermove parallax.
- **Implementation** (`d2e6acf`):
  - `src/mascot.ts`: `mascotRenderProfile(coarse)` (DPR 1.5/30fps coarse;
    DPR 2/60fps fine), elapsed-time frame pacing, IntersectionObserver pause
    for offscreen canvases, loop-free posed `snapshot()`, `{animate:false}`
    for roster portrait capture.
  - `src/landing.ts`: splash skipped on `max-width:900px` or coarse pointer;
    pointer parallax limited to hover+fine with rAF coalescing; roster
    portraits mounted with `{animate:false}`.
  - `public/landing.css`: final phone/touch block removes nav/panel/chat
    backdrop-filter, fog blur/drift + permanent will-change, dust/motes/comet/
    backring/readyGlint/resting-ring/idle-sway animations, splash display and
    box-reflect. Fixed the pre-existing invalid `-webkit-box-reflect: none`
    in chat mode (Chromium rejects `none`; use `initial`).
  - Tests added: `tests/unit/mascot-render-profile.test.ts`,
    `tests/e2e/mobile-render-weight.test.ts`.
- **After** (3 runs): 90-91 GPU submits/3s (51% fewer), TaskDuration
  0.714/0.857/0.889s, style recalcs 0, layouts 0, infinite animations 0, splash
  absent, mascot buffer 375x450 (43.75% fewer pixels), box-reflect none.
- **Gates**: typecheck 0; unit 1561 tests pass (64 files); build exit 0; new
  e2e 2/2 (33.77s); existing entrance-motion-and-mobile e2e 9/9 (139.24s) with
  `PUPPETEER_EXECUTABLE_PATH` = system Chrome.
- **UNRUN**: real-phone profiling (iOS Safari/Android), deployment (not run).
  Recorded E-016 and ZTVM-016 (done).

## 2026-12-22 — Session 1, phase 23: phone landing second pass — pre-rendered mascot, zero WebGPU

- **Owner**: asked whether we even need the WebGPU mascot and pushed for more
  improvements. Conclusion: the mascot is decorative; only the chat engine
  needs WebGPU. Phones should not pay for a raymarcher.
- **Implementation** (`694fce0`):
  - `scripts/render-mascots.mjs` (+ `npm run render:mascots`) renders all 15
    `SHIPPED_MODELS` specs with the real mascot WGSL in headless Chrome to
    `public/mascots/<id>.webp` (500x600, 11.5–20.8KB) and
    `public/mascots/thumbs/<id>.webp` (144x144, 4.0–6.4KB); 307.8KB total.
  - `src/landing.ts`: `staticPortrait` for `(pointer: coarse)` or
    `prefers-reduced-motion` renders `<img class="mb-mascot mb-mascot-still">`
    and makes **no WebGPU adapter/device request, no canvas, no mascot loop**;
    roster faces always use pre-rendered thumbs (removed hidden GPU snapshot
    capture loop at startup); count-up text reflow skipped in static mode;
    corner adapter probe skipped in static mode; fine-pointer desktop keeps
    the live WebGPU mascot and now falls back to the still image if WebGPU is
    unavailable instead of hiding the character.
  - `public/landing.css`: `.mb-mascot-still` sizing.
  - Tests: `tests/unit/mascot-assets.test.ts` (15 specs × stage+thumb WebP
    validity), `tests/e2e/mobile-render-weight.test.ts` extended to assert
    static IMG 500x600 + thumb path + no canvas on phone, live CANVAS on
    desktop WebGPU, static IMG + zero animations under reduced motion.
- **Measured** (same mobile setup 390x844 DPR3 coarse, 4x CPU throttle, 3s
  settle + 3s sample): adapter requests 0, device requests 0, GPU submits 0,
  rAF callbacks 0, TaskDuration 0.0181s (baseline 2.283s; first pass
  0.714-0.889s), style recalcs/layouts 0; mascot IMG 500x600 loaded; roster
  thumbs served from `/mascots/thumbs`; infinite animations 0. Visual check:
  `.tests-cache/mobile-static.png` (local, ignored) shows the character and
  roster thumbs correctly.
- **Gates**: `npm run typecheck` 0; `npm run test:unit` 1576 tests passed (65
  files); `npm run build` exit 0; e2e mobile-render-weight 3/3 (50.51s);
  existing entrance-motion-and-mobile 9/9 (122.55s).
- **Notes**: 12 dev-only `/local-weights/...` 404s observed in Vite dev from
  the dev mirror probe (`localMirrorBase` returns null in production);
  static portrait does not reflect pool/context picker ear/body changes;
  new-model workflow needs `npm run render:mascots` (unit test enforces);
  deployment still not run. Recorded E-018.

## 2026-12-22 — Session 1, phase 24: responsive UI/UX audit and fixes (all sizes)

- **Owner**: asked to check UI/UX improvements overall for all sizes after the
  phone rendering passes.
- **Audit**: landing at 11 viewports (360x740, 390x844, 430x932, 844x390,
  768x1024, 1024x768, 1280x720, 1366x768, 1440x900, 1920x1080, 2560x1440;
  touch emulation on mobile cases) plus docs/share/zero-tvm at 390/768/1366,
  collecting screenshots and rect/overflow/target-size metrics into local
  ignored `.tests-cache/ui-audit/`.
- **Findings / fixes (`621d6ce`)**:
  - 1024x768: desktop columns left the stage 124px wide with ENTER overlapping
    the roster → stack breakpoint 900→1120px.
  - 1280x720 / 1366x768: wrapped nameplate and 107/154px stage → 1121-1439px
    viewport-scaled rails + `minmax(0,1fr)` stage, nowrap clamped nameplate
    (stage 506x217 / 550x262, single-line nameplate across the roster).
  - Phone landscape: `scrollIntoView` scrolled the window; duplicated nav
    padding pushed ENTER to/below the fold at 667x375 → rail-internal scroll in
    `landing.ts`, compact landscape rule with `padding-top:4px`.
  - Touch targets: nav/footer links and variant chips 15-27px → 40px minimum
    on coarse pointers (footer short words padded); audit small targets 0.
  - docs phone: sidebar stacked above the article (H1 ~422px) → collapsible
    "On this page" TOC (44px toggle, closes after link click), H1 top 128,
    desktop fixed 260px sidebar unchanged.
  - zero-tvm phone/tablet: `.app` expanded to 444px in a 390px viewport and
    header controls were 15-29px at 768px → `minmax(0,1fr)` column, viewport-
    capped popovers, 40px controls on phone and coarse-pointer tablets.
  - New `tests/e2e/responsive-layout.test.ts` (7 tests) plus harness
    `waitForGate:false` option.
- **Verification**: `npm run typecheck` 0; e2e responsive-layout (7) +
  mobile-render-weight (3) + entrance-motion-and-mobile (9) = 19/19 passed
  (209.20s, system Chrome 159); `npm run test:unit` 65 files / 1576 tests
  passed; `npm run build` exit 0; visual screenshots checked.
- **UNRUN / notes**: no real-device profiling, no Lighthouse/axe pass, extreme
  landscape heights below 375px untested, docs inline prose links stay 20px,
  share desktop mouse targets unchanged, deployment not run. Recorded E-019
  and ZTVM-017.

## 2026-12-22 — Session 1, phase 25: CI deployment to Cloudflare Pages

- **Owner question**: why was there no CI deploy like markview has?
- **Findings**: ZeroTVM already had CI (`ci.yml`, five jobs) and an HF Space
  deploy workflow (`deploy-space.yml`, `HF_TOKEN` set since 2026-10-08), but
  zerotvm.com was deployed only from the CLI
  (`npx wrangler pages deploy dist --project-name=zerotvm --branch=main`).
  `scripts/clean-deployments.mjs` records that CLI deploys create no GitHub
  deployment records. Repo secrets had no `CF_API_TOKEN`/`CF_ACCOUNT_ID`
  (markview has both). Markview's `deploy.yml` exists because its Cloudflare
  git-integration auto-deploy broke on 2026-05-22; it triggers on CI
  completion, guards stale/fork runs, deploys with `wrangler-action@v4`, and
  verifies the public revision.
- **Changes** (commits `2a41cfb`, nit fixes `e85a241`, smoke fixes `ed97f2a` + `29275fb`):
  - New `.github/workflows/deploy-web.yml` (`Deploy web → Cloudflare Pages`):
    `workflow_run` on `CI` completed for `main`; guards success +
    push/workflow_dispatch + same repo; concurrency `deploy-web-main`; checks
    HEAD equals `origin/main` before and after build; checks
    `CF_API_TOKEN`/`CF_ACCOUNT_ID` and skips with `::notice::` when absent
    (matching `deploy-space.yml`); `npm ci` (Puppeteer skipped) + `npm run
    build`; writes `dist/release-revision.txt`; deploys with
    `cloudflare/wrangler-action@v4` (`pages deploy dist
    --project-name=zerotvm --branch=main`); polls
    `https://zerotvm.com/release-revision.txt` 18×10s with cache-busting;
    smoke-checks page markers on `/`, `docs.html`, `zero-tvm.html`,
    `share.html`.
  - `.github/workflows/ci.yml`: `e2e-lavapipe` also runs
    `tests/e2e/responsive-layout.test.ts` (weightless geometry/touch checks,
    no pixel assertions) so layout regressions block the deploy gate.
  - `CLAUDE.md`: deploy section now documents the workflow and secrets.
  - Follow-up smoke fixes: `ed97f2a` retried page checks up to 12×5s after the
    first live run failed on docs.html (initially misdiagnosed as rollout
    timing); `29275fb` added `curl --location`, the actual root cause —
    Cloudflare Pages 308-redirects legacy `.html` URLs (`/docs.html` →
    `/docs`, `/zero-tvm.html` → `/zero-tvm`, `/share.html` → `/share`), and
    `curl --fail` exits 0 on a 3xx body that has no marker.
- **Verification (pre-secrets)**: local `js-yaml` parse exit 0; smoke markers
  validated against live `zerotvm.com` (4/4); CI run `51021556294` green on
  `2a41cfb` (e2e-lavapipe 2m4s including responsive-layout); deploy run
  `51022719179` green with build/deploy skipped and notice emitted; reviewer
  (`opencode-go/hy4-flash#high`; free quota blocked) approved with nits fixed
  in `e85a241`.
- **Activation + live deploy (owner + orchestrator, 2026-12-22 11:16–11:52 UTC)**:
  - Secrets: orchestrator set `CF_ACCOUNT_ID` from the Cloudflare dashboard
    URL (`41e136d9f4de064bed69b0e1c07ba984`); owner created a `cfat_…` Account
    API token with Pages Read + Pages Write (current Account API tokens UI;
    there is no "Edit Cloudflare Pages" template) and set `CF_API_TOKEN`.
  - First live deploy: `workflow_dispatch` CI run `51045022054` green → deploy
    run `51046195829` built, deployed and verified `release-revision.txt` =
    `a865286…`; the smoke step failed on the `.html` 308 redirect. `ed97f2a`
    deployed revision `ed97f2a…` in run `51047865063` but smoke still failed
    on all 12 attempts until `29275fb` added `curl --location`.
  - Push-triggered CI run `51048472087` (`29275fb`): first attempt failed
    transiently in mutation-gate `npm ci` (`onnxruntime-node` postinstall
    ETIMEDOUT; other four jobs green) and its deploy run `51049614266` was
    correctly skipped by the conclusion guard; `gh run rerun --failed` made CI
    green. Deploy run `51050299044` then passed every step: install 12s,
    build 4s, wrangler upload 20s, revision verified at 11:52:21 UTC, smoke
    passed attempt 1.
  - Independent live checks: `https://zerotvm.com/release-revision.txt` =
    `29275fb00ff65ebf3cea932bd6e26b5e7e7640f6`; the four markers are served
    and the previously pending UI fixes are live (`/docs` has `toc-toggle`,
    `/zero-tvm` has `grid-template-columns: minmax(0, 1fr)`).
- **Remaining / notes**: `workers/share-signal` still deploys manually
  (`npx wrangler deploy`); mutation-gate `npm ci` had one transient
  `onnxruntime-node` download timeout (rerun cleared it; no retry added);
  accepted race window remains (`main` can move between final recheck and
  upload; concurrency serializes, revision poll fails loudly); Pages pretty-URL
  redirects mean `.html` links 308 to extensionless canonical pages (`/docs`,
  `/zero-tvm`, `/share`).

## 2026-12-23 — Session 1, phase 26: chunked-prefill attention scale + page-table gate

- **Owner**: continue the ZeroTVM main improvements plan after UI/UX fixes and
  CI deployment.
- **Gap chosen**: CLAUDE.md's known-gap note that `attention_prefill` was
  tested at 5 tokens against a shipped 1024; `PAGING_PLAN.md` FALSE-1/FALSE-5
  also flagged the one-page identity fixture and the undocumented prefix
  precondition. `attention_prefill_int8` had the same 5-token/one-page gap.
- **Change (`e72c517`)**:
  - `tests/kernels/compile-qwen35.mjs`: added `attention_prefill_paged` and
    `attention_prefill_int8_paged` — 1024-token chunk after a 1024-token prefix
    over 128 physically shuffled pages; full vs 4×256 dispatch bit-exact on
    every row, 11 page-boundary/edge tokens bit-exact vs the decode kernels,
    and an identity-table negative control.
  - `attention_prefill.wgsl` / `attention_prefill_int8.wgsl`: header
    preconditions corrected (logical page 0 prefix, pages resolved through
    `page_table_values`); no shader logic changed.
- **Verification**: qwen35-4b 26 passed / 0 failed / 4 unrun (32-lane sg
  hardware limit) of 30 in 44.12s; qwen3-8-27b-4bit 26 / 0 / 4 in 65.76s (exit
  1 only because UNRUN is not a pass). Both new tests PASS with 0 split
  mismatches and 0 sampled-decode mismatches; identity controls differ in
  4.19M / 6.28M values. Teeth check: mutating `attention_prefill.wgsl` to use
  the table only on page 0 left the old 5-token tests green and failed
  `attention_prefill_paged` with 45,027 sampled-decode mismatches; restored
  green. `npm run typecheck` 0; `npm run test:unit` 1576 tests passed
  (53.96s); `npm run build` exit 0.
- **UNRUN / notes**: matrix-unit E5 arm and 32-lane `_sg` tests still
  hardware-blocked; `attention_prefill_seg` remains single-page identity;
  `validate-model` still ~20 tokens vs 32k; no weights/real-weight run.
  Recorded E-020 and ZTVM-019.

## 2026-12-23 — Session 1, phase 27: packed attention prefill shuffled-page gate

- **Owner**: continue the ZeroTVM main improvements plan.
- **Gap chosen**: E-020's remaining limit — `attention_prefill_seg` (packed/Kev
  branch prefill) had only a 5-slot prefix on one identity page while real Kev
  states span many pages and can end mid-page.
- **Change (`45618d1`)**:
  - `tests/kernels/compile-qwen35.mjs`: added `attention_prefill_seg_paged` —
    a (64*PAGE_SIZE+5)-slot prefix (1029 slots, 65 shuffled pages) with four
    packed branches (`[3,4,2,5]`, 14 chunk tokens), K/V only in chunk buffers,
    stale branch K/V in the page tail past state_len; all 14×Q_DIM output
    values bit-exact vs branch-by-branch `attention_prefill` over the same
    shuffled table; identity-table and one-segment negative controls.
  - `attention_prefill_seg.wgsl`: header preconditions corrected (logical page
    0 prefix, pages resolved through `page_table_values`); no logic change.
- **Verification**: qwen35-4b 27 passed / 0 failed / 4 unrun (32-lane sg,
  hardware limit) of 31 in 44.87s; qwen3-8-27b-4bit 27 / 0 / 4 in 65.52s (exit
  1 only because UNRUN is not a pass). New test PASS with 0 mismatches;
  identity-table control differs in 57,234 / 85,858 values; one-segment control
  differs in 44,911 / 67,382. Teeth: mutating the kernel to honor the table
  only on page 0 left the old 3+4 test green and failed the paged test with
  57,278 mismatches; restored green. `npm run typecheck` 0; `npm run test:unit`
  1576 tests passed (62.97s); `npm run build` exit 0. Final reruns after
  restoring the shader: 90.70s / 74.24s (host-load variance).
- **UNRUN / notes**: matrix-unit E5 arm and 32-lane `_sg` tests remain
  hardware-blocked; no weights/real-weight/browser run; Kev packed path is
  kernel-verified, not run end-to-end here. Recorded E-021 and ZTVM-020.

## 2026-12-23 — Session 1, phase 28: KV page-table writers + llama32 gate

- **Owner**: continue the ZeroTVM main improvements plan, now inference-first.
- **Gap chosen**: PAGING_PLAN §2.2 — writers ignored `page_table_values`
  (`position / PAGE_SIZE`) while readers resolved the table, so any permuted
  table silently corrupted KV.
- **Local weights unlock**: downloaded public
  `mlx-community/Llama-3.2-1B-Instruct-4bit` (695,283,921 B safetensors +
  config/tokenizer/index) into gitignored
  `.weights-local/Llama-3.2-1B-Instruct-4bit`; full-model gates now run on
  local Chrome/WebGPU.
- **Pre-fix baseline** (`node scripts/paging-test.mjs llama32`): identity
  controls 0; reverse/rotate/page-0→high `max|Δ|` 9.55–10.4, all 128,256 logits
  differ, both scalar and shipped modes; weights ready 13s.
- **Change**:
  - 8 writers take a trailing `page_table_values` binding and resolve
    `page_no` through it (`kv_append` b5, `kv_quantize_int8` b6,
    `qk_norm_rope_append` b7, five `qkv_fused*` b7); slot fixed to logical
    `position % PAGE_SIZE` (the tests caught `position - page_no * PAGE_SIZE`
    using the physical page).
  - `engine-core.ts` binds `B.pageValues` at all writer bind-group sites
    (decode hybrid/unfused/fused/qkFused and chunk path).
  - `model-smoke.html` `__pageTableCheck` gains int8 KV allocation + per-arm
    cleanup; `scripts/paging-test.mjs` defaults to bit-identity, adds
    `--expect-fail` and an `int8KV` mode.
  - Kernel tests use shuffled tables for all writers (`run.mjs`,
    `compile-qwen.mjs`, `compile-qwen35.mjs`; `real-weights.mjs` binding).
- **Verification**: test-first red on old shaders (`kv_append` 6144
  mismatches, `qkv_fused` rel err 1.00, binding validation errors). After:
  `paging-test.mjs llama32` 12/12 PASS `max|Δ|` 0.00 (0/128,256 differ) across
  scalar/shipped/int8KV × 4 permutations; `test:kernels` 33/33 (25 skipped
  sg32); `test:kernels:qwen` 18/18 (8 skipped); qwen35/qwen38 27/0/4 unrun
  each; `chunk-prefill-test llama32` PASS token-identical (24 tokens/150
  prompt, 3 chunks/6 total, 0 GPU errors); `tests/e2e/llama32.test.ts` PASS
  1/1 (76.84s; one cold run hit the 360s vitest timeout before a diagnostic
  showed 30s boot — two subsequent runs passed); `typecheck` 0; `test:unit`
  1576/1576; `build` 0. Teeth: mutating `kv_append` to honor the table only on
  page 0 failed `kv_append` (6144) and paging scalar/shipped reverse 1.98 /
  rotate 4.52 (128,256/128,256 differ); int8 stayed green; restored green.
- **UNRUN / notes**: 32-lane subgroup qkv_fused variants runtime UNRUN
  (compiled); no qwen3/Phi-3 weights, so qk_norm_rope_append/qkv_fused*
  end-to-end UNRUN; `real-weights.mjs` UNRUN; MLA flat (Phase 4); engine table
  still identity until Phase 3. Recorded E-022 and ZTVM-021.

## 2026-12-23 — Session 1, phase 29: qk-norm page-table full-model gate + embed fixture

- **Owner**: continue inference-first; close E-022's qk_norm_rope_append
  end-to-end gap.
- **New mirror**: primed public `Qwen3-Embedding-0.6B-4bit-DWQ` (335,296,756 B
  safetensors + config/tokenizer/index) into gitignored
  `.weights-local/Qwen3-Embedding-0.6B-4bit-DWQ`; `?model=embed`, `qkNorm:true`,
  MLX affine, maxPages 512.
- **Change**:
  - `scripts/paging-test.mjs`: added `fuseqk` mode (`{ fuseQkNorm: true }`) —
    on qkNorm specs routes decode through `qk_norm_rope_append`.
  - `tests/e2e/embed.test.ts`: replaced gibberish prompt ids (decoded
    "What is the helloROM" vs "ки the verify", cosine 0.9994) with meaningful
    ChatML-framed prompts ("The capital of France is Paris" vs
    "def add(a, b): return a", cosine -0.05995). Assertions unchanged.
- **Verification**: `paging-test.mjs embed` 16/16 PASS `max|Δ|` 0.00
  (0/151,669 differ) in scalar/shipped/fuseqk/int8KV; verbose engine log shows
  the fuseqk arms build `fuseqk=on`. `paging-test.mjs llama32` 16/16 PASS with
  the new mode. Mutation of `qk_norm_rope_append` to ignore the table past
  page 0 failed the kernel test (max abs err 2.31, 1024 V mismatches) and only
  the embed fuseqk reverse/rotate arms (max|Δ| 11.5 / 16.6, 151,668/151,669
  differ); restored green. Embed e2e PASS 1/1 (18.95s); fresh-page/order
  determinism cos 1.000000; meaningful prompts separate 0.977 / 0.584 / -0.060.
  `test:kernels:qwen` 18/18 (8 skipped); typecheck 0; unit 1576/1576; build 0.
- **UNRUN / notes**: `qkv_fused*` full-model page-table still UNRUN (llama32
  and embed are affine; no Phi-3/MLC weights); 32-lane `_sg` variants runtime
  UNRUN (compiled); `real-weights.mjs` needs mlx refs; MLA Phase 4; table
  still identity until Phase 3. Recorded E-023 and ZTVM-022.

## 2026-12-23 — Session 1, phase 30: PAGING_PLAN Phase 3.1 + 3.2

- **Owner**: continue inference-first; start Phase 3 after both readers and
  writers honour the page table.
- **Change 1 (`161da8d`, §3.1)**: `ModelSpec.poolPages` (optional base,
  default `maxPages`, integer >= maxPages, MLA must equal maxPages) decouples
  physical page-columns from `maxContext = maxPages × pageSize`. Buffers,
  pageValues table, setPageTable, max_num_pages/kvApp uniforms, compiler
  kvPages, shader-prelude MAX_PAGES, allocation logs, mlx-repack budget and
  stage-state-scope now follow poolPages; specWithCtx moves poolPages with
  maxPages for default specs and preserves/widens an explicit pool. Tests:
  new pool-pages.test.ts, engine-ownership poolPages/pageValues/setPageTable
  test, kv-budget separate-ceiling + pool-budget assertions.
- **Change 2 (`9dfe0b6`, §3.2)**: `src/zero-tvm/page-column-pool.ts`
  `PageColumnPool` — free/cold stacks, separate liveRefs/pooled/pinned/state,
  per-column 128-bit chainHash, alloc (free → cold unpinned → null),
  retain/release (double release throws; pooled → cold, unpooled → free),
  markPooled, pin/unpin, evict (cold unpinned only). New
  tests/unit/page-column-pool.test.ts: explicit contracts + seeded property
  test ~32k ops re-verifying state/refs/flags/hashes/counts/partition each op
  and teardown to all-free.
- **Verification**: typecheck 0; test:unit 1593/1593 (67 files, 45.55s); build
  0; test:kernels 33/33 (25 skipped); test:kernels:qwen 18/18 (8 skipped);
  qwen35/qwen38 27/0/4 unrun each; paging-test llama32 16/16 max|Δ| 0.00;
  chunk-prefill llama32 token-identical 0 GPU errors. Teeth on allocator:
  deleting pinned-cold skip failed property test at steps 268/228/86
  (seeds 1/7/99) + explicit pinned test; restored green.
- **UNRUN / notes**: allocator not wired into engine yet (3.3 page tables,
  3.4 attach/COW, 3.5 eviction); engine table still identity; no shipped spec
  sets poolPages > maxPages; MLA pooling rejected until Phase 4. Recorded
  E-024 and ZTVM-023.

## 2026-12-23 — Session 1, phase 31: PAGING_PLAN Phase 3.3 sequence page table

- **Owner**: continue inference-first; Phase 3.3 after 3.1/3.2 shipped and the
  page table was honoured on both sides.
- **Change (§3.3)**: new `src/zero-tvm/sequence-page-table.ts` —
  `SequencePageTable` (lazy ordered page→column mapping, replay-idempotent,
  atomic on pool exhaustion, `adoptPermutation` for the setPageTable seam) and
  `DeferredReleases` (completion-gated column frees; no call site yet — 3.4/
  3.5 must route frees through it). `PageColumnPool(capacity, order)` gains
  ascending/descending order. `engine-core.ts`: removed the boot identity fill
  for non-MLA, maps pages at first touch in `writeStepState` and
  `chunkPrefill.record` with one 4-byte `pageValues` write per new page before
  the submit, asserts nnz-pages against the table (≤ because replays reuse
  mappings), makes `exportKV`/`importKV` gather/scatter logical pages through
  `columnOf`, refuses page-column pooling for MLA, adds `pageColumnOrder` and
  `readPageTable` seams. Harness: `model-smoke.html` gets `__pageAllocCheck`,
  `__reuseCheck`, `__poolPages`/`__pageSize`, order-aware `__kvRoundTrip`, and
  the pre-existing missing `await mk()` in `__poolRun` is fixed;
  `paging-test.mjs` adds allocation-order + reuse gates (permutations now
  sized by poolPages); `kv-export-test.mjs` adds `--reverse`.
- **Verification**: typecheck 0; test:unit 1612/1612 (68 files, 51.25s); build
  0; test:kernels 33/33 (25 skipped); paging llama32 & embed — 16/16
  permutations `max|Δ| 0.00`, allocation order asc `0..6` vs desc
  `2047..2041`/`511..505` with table readback differing, 8 tokens identical,
  logits 0.00 in all four modes, reuse startPos 87/88 max|Δ| 0.00;
  kv-export llama32 default/`--int8`/`--reverse`/`--int8 --reverse` all PASS
  16/16; kv-pool llama32 PASS 127/127 restored, 16/16 identical, 3.12–3.39 s;
  chunk-prefill llama32 token-identical 0 GPU errors; e2e llama32 PASS 65.79 s.
  Teeth: DeferredReleases gate removed → 3 unit failures (two batch + hazard
  integration); engine ignoring pageColumnOrder → paging-test FAIL on
  descending table/reverse differs in all modes; export gather ignoring
  columnOf → kv-export `--reverse` FAIL diverge at token 0.
- **UNRUN / notes**: phi3/qwen3/qwen35 checkpoints not primed; real-weight
  hybrid/MoE paths, 32-lane subgroups, MLA engines UNRUN. Recorded E-025 and
  ZTVM-024. Independent reviewer (`opencode/hy4-flash-free#high`, configured
  primary; no fallback observed): **approve with nits** — no blocking/major
  findings; two pre-existing stale-text nits fixed (packed-mode error text no
  longer names hybrids, page-column-pool header no longer implies 3.4/3.5 are
  wired).

## 2026-12-23 — Session 1, phase 32: landing value proposition above the fold

- **Owner feedback**: after the mobile improvements a visitor reported "works
  now, zero lag" and advised putting the value proposition above the fold on
  page load.
- **Change**: `src/landing.ts` renders a `<header class="cs-value">` as the
  scene's first element — h1 "Run an LLM in your browser tab." + support line
  "Hand-written WGSL kernels, no ML framework — weights download once, then
  tokens stay on your GPU." — the page's only h1. `public/landing.css` adds a
  `value` grid row and reclaims the dead top padding (72→14px mobile,
  76→22px desktop), moves the desktop ornament to top:6px, hides the header in
  chat/deciding/swarm modes (swarm grid row removed), and in short landscape
  shows only the headline with a compact plate name/divider/char height so
  ENTER and OPEN A ROOM stay in the fold. `tests/e2e/responsive-layout.test.ts`
  pins above-fold visibility/non-overlap/single-h1 at all 11 viewports, the
  fresh-tab first-load splash → header path, and mode hiding.
- **Verification**: typecheck 0; test:unit 1612/1612; build 0;
  responsive-layout 8/8 (46.77s); entrance-motion-and-mobile +
  mobile-render-weight 12/12 (144.94s); gate + boot-card-fits-the-panel 6/6
  (44.41s). Teeth: temporary `.cs-value { display:none !important }` failed
  both new assertions and the all-size loop; restored green. Measured header
  rects: phone 75–131, tablet 75–116, landscape 63–78, desktop 83–128 (all
  inside the first viewport, no overlaps; ENTER within fold at every size,
  including 740x360 landscape room bottom 359).
- **UNRUN / notes**: real phones not profiled; no-JS fallback still has no
  static value line. Recorded E-026 and ZTVM-025.

## 2026-12-23 — Session 1, phase 33: PAGING_PLAN Phase 3.4 attach + tail COW

- **Owner**: continue inference-first; §3.4 after 3.1–3.3 shipped.
- **Change**: `sequence-page-table.ts` gains `ResidentEntry`,
  `attachPrefix(fullColumns, tailSource)` (full pages retained through
  `pool.retain`, one fresh tail column allocated, atomic rollback on
  exhaustion) and `dropMappings()`. `engine-core.ts` exposes `captureEntry`,
  `attachEntry`, `detach`, `reuseForwardLogits` and the `readPagePool` seam;
  keeps `columnPool` + `DeferredReleases`; routes every `queue.submit` through
  `submitEncoder` so `detach` can gate frees on `onSubmittedWorkDone`. Tail
  COW copies through one tracked scratch page (same-buffer `copyBufferToBuffer`
  is a WebGPU validation error — caught on the first run). Attached sequences
  refuse rewinds below the entry boundary in `writeStepState` / chunk
  `record`; `resetKVTracking` throws and `importKV` returns false while
  attached. Hybrid (GDN blob), MLA and stages refuse attach.
- **Verification**: `npm run typecheck` 0; `npm run test:unit` 1617/1617;
  `npm run build` 0; `node --experimental-strip-types scripts/attach-test.mjs
  llama32` PASS in ascending and `--descending` (f16 + int8KV: full pages
  shared refs 2, private COW tail, table reflects attach, reuse startPos 53 of
  65, max|Δ| 0.00e+0 0/128256 differ, entry bytes untouched, detach frees
  private pages pending 0, divergent rewind refused, chunked attach tokens
  match fresh, 0 GPU errors). Regression: `paging-test.mjs llama32` PASS;
  `kv-export-test.mjs llama32 --reverse` 7/7 PASS. Mutations: skip COW submit
  → red on logits (3.24e-1 etc.); share tail column → red on column/refs/bytes
  (22,474 B changed) while logits stayed 0; disable floor guard → red ("did
  not throw"); disable the chunk-prefill guard → red ("did not throw", last
  full-page bytes changed 1,997 B f16 / 1,002 B int8KV). Restored green.
  Independent reviewer (`opencode/hy4-flash-free#high`): approve with nits (no
  blocking/major); nits fixed — COW-failure rollback in `attachEntry`, chunk
  guard exercised by a divergent chunked `generatePipelined` arm, stale
  `lastPrefill`/GDN diagnostics reset, `prefixReuse: false` refused on attach.
  Re-ran typecheck, unit, attach-test (ascending + descending) green. Recorded
  E-027, ZTVM-026, PAGING_PLAN §3.4 RESULT.
- **UNRUN / notes**: phi3/qwen3/qwen35/embed, hybrid/MoE weights, GDN blob
  attach, MLA, 32-lane/matrix variants, `poolPages > maxPages` pressure;
  pool-cold ownership move and live-entry publish deferred to §3.5.

## 2026-12-23 — Session 1, phase 34: PAGING_PLAN Phase 3.5 eviction layer

- **Owner**: continue inference-first; §3.5 after §3.4 shipped and deployed
  (`688987c`).
- **Change**: new `src/zero-tvm/resident-entry-pool.ts` — `ResidentEntryPool`
  registry (`register` adopts entry-owned POOLED columns only — an unpooled
  live-sequence column is refused — `touch`, `truncate`, `reclaim`, `get`,
  `dispose`) with tail-first truncation to page-aligned prefixes,
  `RESIDENT_ENTRY_FLOOR_PAGES = 4` floor, external-live-ref and pin
  protection, and cost-aware victim order (fewest reclaimable tail pages, then
  last-attach LRU, then id). `PageColumnPool` gains `setReclaimer(fn)` called
  only when free + cold are exhausted (retries once when > 0 freed, null
  otherwise; exclusive slot — a second registry throws; `clearReclaimer(fn)`;
  nested `alloc()` from the reclaimer returns null instead of recursing); the
  registry installs `reclaim(1)` and `dispose()` clears it. 12 headless tests
  in `tests/unit/resident-entry-pool.test.ts` including the plan's live-attach
  and large-vs-small-touches scenarios, disposal/reclaimer ownership and the
  recursion guard.
- **Verification**: typecheck 0; unit 1629/1629; build 0; `paging-test.mjs
  llama32` PASS; `attach-test.mjs llama32` PASS. Mutations: M5 plain LRU victim
  order → 1 failed (large-entry test); M6 floor off-by-one → 3 failed; both
  restored green. Independent reviewer (`opencode/hy4-flash-free#high`):
  approve with nits; nits fixed (pooled-only registration, reclaimer
  exclusivity + `dispose()` + recursion guard, corrected `reclaim(10)` figure,
  stale comments, sync-free caveat). Recorded E-028, ZTVM-027, PAGING_PLAN
  §3.5 RESULT.
- **UNRUN / notes**: no engine registry/attach-by-id yet (eviction not
  triggered by engine paths; eviction frees synchronously, so wiring must
  route frees through DeferredReleases after GPU completion); §3.6 decoy;
  prior UNRUN set unchanged.

## 2026-12-23 — Session 1, phase 35: PAGING_PLAN Phase 3.6 chain lookup + decoy + engine registry wiring

- **Owner**: continue inference-first; §3.6 after §3.5 shipped and deployed
  (`6b77a88`).
- **Change**: new `src/zero-tvm/resident-prefix-index.ts` — chain-hash lookup
  over registered resident entries (`buildResidentIndex` rebuilds a manifest
  from the registry per lookup; `lookupResidentPrefix` walks the prompt until
  the first miss and requires exact stored ids + matching leading chain
  hashes; page-aligned result, never a partial tail; `matchToEntry`).
  `resident-entry-pool.ts` gains optional `release` sink (dropped tail columns
  are unmarked pooled via new `PageColumnPool.unmarkPooled` and handed to the
  sink instead of synchronous release/evict, keeping refs until GPU
  completion; a stale entry naming a dropped column is refused meanwhile).
  `engine-core.ts`: `residentChainRoot` option (MLA refuses any explicit
  value); lazy `ResidentEntryPool` with sink → `DeferredReleases`;
  `registerResidentEntry` / `lookupResidentPrefix` / `attachResidentPrefix`
  (register/attach refuse MLA/stages/hybrids; lookup returns an empty match
  there; attach clamps to `floor((len-1)/pageSize)` and calls `touch` on
  success); `readResidentRegistry` seam; `detach()` drains pending eviction
  releases even with zero mapped columns. `model-smoke.html` `__decoyCheck`
  also probes lastUsed touch and the 16/17-token leave-one-token clamp; new
  `scripts/decoy-test.mjs` (15 checks); new
  `tests/unit/resident-prefix-index.test.ts` (4 tests) + release-sink test in
  `tests/unit/resident-entry-pool.test.ts` (incl. stale re-register refused).
- **Verification**: typecheck 0; unit 1634/1634 (70 files); build 0;
  `decoy-test.mjs llama32` PASS — pageSize 16, D 1000 tokens / 63 pages,
  register mapped 0 referenced 63 free 1985; B changed at 900 + 4 suffix →
  lookup 56 blocks = 896 tokens (`unknown-block`, hashes 56), columns `[0..55]`,
  attach 56, GPU table `[0..55]`, reuse startPos 896; pooled vs fresh max|Δ|
  0.00e+0 (0/128256 differ); forged-leak teeth arm startPos 1000, max|Δ|
  8.86e-3, mean|Δ| 1.27e-3 (128248/128256 differ); attach touch lastUsed 1 ->
  2; clamp probes: 16-token prompt attaches null, 17-token prompt attaches
  1 block/16 tokens; 0 GPU errors. Regression:
  `attach-test.mjs llama32` PASS (f16 + int8KV), `paging-test.mjs llama32`
  PASS. Mutations: M7 ignore walk boundary → unit red (62 vs 56) and decoy
  gate red on 6 checks (lookup 992, columns `[0..61]`, attach 62, startPos
  992, pooled max|Δ| 8.86e-3); M8 ignore release sink → sink test red (`[]` vs
  `[[5]]`, re-run after unmarkPooled change); restored. Independent reviewer
  (`opencode/hy4-flash-free#high`): approve with nits; all addressed —
  attach touches entry for LRU, unmarkPooled closes stale re-register window,
  MLA explicit-root + lookup-vs-refuse wording, return-value comments,
  pageSize header, variant-set caveat, decoy touch/clamp checks. Recorded
  E-029, ZTVM-028, PAGING_PLAN §3.6 RESULT.
- **UNRUN / notes**: GPU capacity-pressure eviction not exercised (llama32
  poolPages 2048; sink pinned headlessly); automatic attach in
  chat/generation loop not wired; prior UNRUN set (phi3/qwen3/qwen35/embed,
  hybrid/MoE weights, GDN blob attach, MLA, 32-lane/matrix variants)
  unchanged.

## 2026-12-23 — Session 1, phase 36: PAGING_PLAN Phase 3.7 engine capacity-pressure headroom

- **Owner**: continue inference-first; closes §3.6's UNRUN item: engine-level
  eviction under real capacity pressure.
- **Change**: `engine-core.ts` — `submitEncoder` returns the DeferredReleases
  ordinal; new `awaitGpuCompletion()` (captures issuedSubmits, awaits
  onSubmittedWorkDone, `noteCompleted(through)`; used by the three prefill
  waits in `generatePipelined`); new `availablePoolColumns()` and async
  `ensurePoolHeadroom(pagesNeeded)` (await completion → ask registry to
  `reclaim(deficit)` → await completion so sunk pending frees become FREE →
  repeat). `generatePipelined` secures headroom for the prompt pages before
  prefill and for each decode page crossing (`submitChained` async);
  `decodeToken` secures headroom before `writeStepState` (covers forward/
  generate/score blocking paths). `model-smoke.html`
  `window.__capacityCheck` + new `scripts/capacity-test.mjs` (llama32 with
  `specWithCtx(S, 256)` → 16 × 16-token pages, chunkedPrefill false, pooled
  arm + no-entry control).
- **Verification**: typecheck 0; unit 1634/1634; build 0; new
  `capacity-test.mjs llama32` PASS (13 checks, 0 GPU errors): entries V6 +
  M4 + F6 fill 16/16; lookup/attach M 4 blocks/64 tokens refs 2 pooled;
  generatePipelined on 97-token/7-page prompt (17 tokens, last chained step
  pos 112 → page 7) evicts 3 pages at prefill (V 6→4 floor, F 6→5, M intact)
  and 1 more at the decode crossing (F 5→4); pending 0; output tokens equal
  control `[37668×17]`; after generate 16 referenced / 8 mapped; detach frees
  only 4 private pages → free 4 / referenced 12 / pending 0, registry
  V4 M4 F4. Blocking arm: G 6pg + 192-token/12-page forwardLogits → G 6→4,
  mapped 12, pending 0, logits equal no-entry control max|Δ| 0.00e+0 (argmax
  3715 both). Regression: `decoy-test.mjs llama32` PASS, `attach-test.mjs
  llama32` PASS, `paging-test.mjs llama32` PASS. Mutations: M9 disable
  registry reclaim in ensurePoolHeadroom → red "pool exhausted at logical
  page 4"; M10 remove noteCompleted → red at same allocation; restored
  byte-identical. Independent reviewer (`opencode/hy4-flash-free#high`):
  approve with nits; addressed — comment tightening + decode-crossing and
  blocking-arm gate coverage. Recorded E-030, ZTVM-029, PAGING_PLAN §3.7
  RESULT.
- **UNRUN / notes**: hybrid/GDN rewind under pressure, MoE/other checkpoints,
  MLA, 32-lane/matrix variant stress, chunked prefill under pressure,
  automatic attach in chat/generation loop.

## 2026-12-23 — Session 1, phase 37: phone value-header cache fix + Swarm/Docs nav alignment

- **Owner report**: value text not visible at top on phone; Swarm and Docs nav
  text misaligned.
- **Findings**: deployed site correct for the header (live JS/CSS contain it;
  headless phone viewports show it at top 75 below 61px nav; landscape headline
  top 63). Root cause of the phone miss: unhashed `/landing.css` default
  `max-age=14400` lets a browser pair fresh HTML/JS with a stale stylesheet.
  Nav misalignment reproduced live: phone Swarm text y=12 vs Docs y=21.7
  because swarm.css's mobile `display:inline` override dropped the touch
  rule's inline-flex/align-center.
- **Change**: `public/_headers` revalidate (`max-age=0, must-revalidate`) for
  unhashed root assets (landing/swarm/chat-ui/tokens/fonts CSS,
  weights-cache-sw.js); `/landing.css?v=20261223` in index.html + share.html;
  swarm.css mobile rule `display:inline-flex; align-items:center`;
  responsive-layout e2e asserts visible nav text centres within 1px on mobile
  viewports.
- **Verification**: typecheck 0; responsive-layout 8/8 PASS; mutation back to
  `display:inline` → 1 failed | 7 passed; restored byte-identical. Deployed
  `c3bc5da`; post-deploy live check: index links
  `/landing.css?v=20261223`, Swarm/Docs text both y=21.656, revision matches;
  `_headers` max-age=0 honored on pages.dev but custom domain keeps zone 4h
  Browser Cache TTL, so bump `?v=` when landing.css changes. Recorded E-031.
- **Note**: existing phones holding the old CSS need one reload; the new `?v`
  URL bypasses their cached `/landing.css`.

## 2026-12-23 — Session 1, phase 38: PAGING_PLAN Phase 3.8 shared-prefix child entries

- **Owner**: continue inference-first; Phase 3 branching/interleaved prefixes.
- **Change**: `captureEntry()` allowed while attached (removed refusal; clears
  `attachedFloor`; shared columns end with parent+child refs 2 and private
  suffix refs 1, all pooled). `resident-entry-pool.ts`: `ownersByColumn`
  sets; `register` accepts shared columns iff `liveRefCount >= priorOwners+1`;
  `pickVictim` uses `privateTail`; `dropTo` drops only columns with sole owner
  = victim, refs 1, unpinned. New `__shareCheck` + `scripts/share-entry-test.mjs`
  (14 checks); attach-test/`__attachCheck` capture-while-attached refusal
  removed; +4 unit tests.
- **Verification**: typecheck 0; unit 1638/1638; build 0; share-entry-test
  llama32 PASS (14 checks, 0 GPU errors): E1 4pg/64t; attach→promptA 97t,
  gen 4 tokens [26406×4]; capture while attached → E2 100t/7pg shared prefix
  [0,1,2,3] + private [4,5,6]; maps 7→0 with counts referenced 7/free 2041;
  refs [2,2,2,2,1,1,1] pooled; promptB 109t → E2 6 blocks/96 tokens, startPos
  96, pooled logits max|Δ| 0 (0/128256); detach → entries-only (7/2041/pending
  0); short prompt 73t → E1 4 blocks startPos 64. Regression: attach-test
  PASS (f16+int8KV), decoy-test PASS, capacity-test PASS (13 checks),
  paging-test PASS. Mutations: M11 drop shared-ref check → unit red; M12 omit
  attachedFloor reset → share gate red at next attach; restored byte-identical.
  Recorded E-032, ZTVM-031, PAGING_PLAN §3.8 RESULT.
- **UNRUN / notes**: shared-prefix chain eviction on GPU under real capacity
  pressure (headless only), hybrid/GDN blob attach, MoE/other checkpoints,
  MLA, automatic chat/agent attach, whole-entry removal.

## 2026-12-23 — Session 1, phase 39: PAGING_PLAN Phase 3.9 whole-entry removal (unregister)

- **Owner**: continue inference-first; entry lifecycle prerequisite for bounded
  pools and automatic integration.
- **Change**: `ResidentEntryPool.unregister(id)` releases the entry's own ref
  per column (shared cols keep pooled for remaining owners; sole-owner cols
  clear pooled; last live ref goes to release sink else FREE); engine
  `unregisterResidentEntry(id): Promise<void>` awaits `awaitGpuCompletion()`
  when pending. Extended `__shareCheck`/`scripts/share-entry-test.mjs` (16
  checks) with unregister E1→E2 cleanup; +3 unit tests.
- **Verification**: typecheck 0; unit 1641/1641; build 0; share-entry-test
  llama32 PASS (16 checks, 0 GPU errors): after §3.8 steps unregister E1 →
  refs [1×7] pooled, referenced 7/free 2041/pending 0, registry E2:7pg;
  unregister E2 → {free:2048, referenced:0}, pending 0, registry empty, lookup
  null/0. Regression: attach-test PASS (f16+int8KV), decoy-test PASS,
  capacity-test PASS (13 checks), paging-test PASS. Mutation M13 (unregister
  ignores sink) → release-sink unit test red; restored green. Recorded E-033,
  ZTVM-032, PAGING_PLAN §3.9 RESULT.
- **UNRUN / notes**: unregister under GPU capacity pressure with other
  entries/sequences sharing columns (unit/gate cover clean cases),
  hybrid/GDN blob attach, MoE/other checkpoints, MLA, automatic chat/agent
  integration.

## 2026-12-24 — Session 1, phase 40: PAGING_PLAN Phase 3.10 chain + unregister under GPU capacity pressure

- **Owner**: continue inference-first; close the §3.8/§3.9 UNRUN item
  (shared-prefix chain eviction + whole-entry unregister on GPU under real
  pool exhaustion).
- **Change**: new `model-smoke.html` `__chainPressureCheck` +
  `scripts/chain-pressure-test.mjs` (23 checks; small-pool llama32 ctx 256 →
  16 pages × 16 tokens, arm + no-entry control). No production code changed.
  Scenario: E1 4pg → child E2 7pg (4 shared + 3 private) → filler X 6pg →
  attach E2 (6 blocks/96t) → generate 65 (evictions E2 7→6 then X 6→5; tokens
  = control; shared/child-private bytes diff 0) → unregister E1 while
  attached (shared refs 3→2 pooled; lookup serves E2) → detach + re-attach E2
  with E1 gone (refs 2 pooled, mapped 6) → unregister E2 while attached
  (refs 1 unpooled, still referenced, pending 0) → continuation startPos 96
  crosses page 11 (X 5→4; logits = from-zero control max|Δ| 0, 0/128256) →
  detach → unregister X (all 16 free) → fresh forwardLogits from full pool.
- **Verification**: typecheck 0; unit 1641/1641 (70 files); build 0;
  chain-pressure-test llama32 PASS (23 checks, 0 GPU errors, max|Δ| 0.00e+0
  0/128256); share-entry-test PASS (16 checks); attach-test PASS (f16 +
  int8KV); decoy-test PASS; capacity-test PASS (13 checks); paging-test PASS.
  Mutation M14 (unregister skips release when refs > 1) → gate fails 4
  checks; restored byte-identical green. Reviewer: free primary
  `opencode/hy4-flash-free#high` hit the workspace quota error; same session
  re-dispatched on Go fallback `opencode-go/hy4-flash#high` → approve with
  nits, all addressed (byte-read pending guard, build-failure teardown, fresh
  pooled assertion, real re-attach after parent unregister). Recorded E-034,
  ZTVM-033, PAGING_PLAN §3.10 RESULT.
- **UNRUN / notes**: hybrid/GDN blob attach, MoE/other checkpoints, MLA,
  chunked prefill under pressure, LRU tie-break at GPU gate, automatic
  chat/agent integration.

## 2026-12-25 — Session 1, phase 41: PAGING_PLAN Phase 3.11 automatic branch retention + resident switching

- **Owner**: continue inference-first; close the automatic attach gap —
  `generatePipelined` now uses the resident pool automatically behind
  `autoBranch` (enabled in `agent-host`, `?branch=0` opts out; default off).
- **Change**: new pure planner `src/zero-tvm/auto-branch.ts` (capture on
  ≥1-page discarded suffix or attached-floor escape, switch on capture /
  floor escape / longer resident prefix, 4-entry auto cap + LRU victim);
  engine wiring before prefill (capture→register→cap-evict or detach, then
  re-attempt `attachResidentPrefix`, set `lastPrefill.autoBranch`, widened
  `getLastPrefill` interface, `readResidentRegistry` columns, auto-id prune on
  unregister + stale prune); `agent-host` option; `__autoBranchCheck` +
  `scripts/auto-branch-test.mjs`; +13 unit planner tests.
- **Verification**: typecheck 0; unit 1654/1654 (71 files); build 0;
  auto-branch-test llama32 PASS (29 checks across per-token and chunked arms,
  0 GPU errors; chunked arm saw chunks 2). Mutations: M15 planner retain=false
  → unit red + gate 18 FAILs; M16 skip cap eviction → gate 4 FAILs; M17 drop
  stale auto-id prune → gate 2 FAILs; all restored green. Regression:
  paging-test PASS, attach-test PASS (f16+int8KV), decoy-test PASS,
  capacity-test PASS (13 checks), share-entry-test PASS (16 checks),
  chain-pressure-test PASS (23 checks), chunk-prefill-test PASS,
  kv-export-test `--reverse` PASS. agent-host generation checked directly via
  agent-server with the hosted model id: HTTP 200 "Paris", reused prefix 30.
  `agent-server-test.mjs llama32` exits 1 (10 FAILs: it sends HTTP model
  `llama32` vs hosted `llama-3-2-1b-instruct-4bit`; pre-existing).
  Reviewer: free primary `opencode/hy4-flash-free#high` quota error; same
  session `opencode-go/hy4-flash#high` approve with nits, all addressed
  (auto-id pruning + gate step, interface type widened, DECLINED log restored,
  unused `minDiscardTokens` dropped, smoke comments aligned). Recorded E-035,
  ZTVM-034, PAGING_PLAN §3.11 RESULT.
- **UNRUN / notes**: autoBranch under capacity pressure, int8 KV with
  autoBranch, hybrid/GDN/MoE/MLA no-op paths (inspection only), agent-host
  poolSave/exportKV on attached sequences and poolTryRestore into an
  auto-branch engine, byte-level KV diff vs control, prompts beyond ~120t,
  chat-page wiring.

## 2026-12-25 — Session 1, phase 42: PAGING_PLAN Phase 3.12 autoBranch pressure + int8 KV + export/import gate

- **Owner**: continue inference-first; close §3.11 verification gaps.
- **Change** (verification only, no production code): `__autoBranchCheck`
  int8KV support; new `__autoBranchPressureCheck` (ctx 256, 16-page pool) and
  `__autoBranchPoolCheck` (ctx 1024, arm columns ascending/descending);
  `scripts/auto-branch-test.mjs` four arms (per-token, chunked, int8KV,
  int8KV+chunked) = 57 checks; new `scripts/auto-branch-stress-test.mjs` =
  18 checks.
- **Verification**: typecheck 0; unit 1654/1654; build 0; auto-branch-test
  PASS (57 checks, 0 GPU errors); auto-branch-stress-test PASS (18 checks, 0
  GPU errors): pressure D reclaim(2) trims currently attached auto:1 7→6pg/96t
  and auto:3 8→7pg/112t (16 referenced / 0 free after D), E cap evicts LRU
  auto:2 (B) and reuses freed columns; exportKV while attached returns tokens
  103/layers 16, import maps 7 pages, continuation reuses 103 (tokens =
  control), divergent C captures auto:1 8pg/115t (both column orders).
  Mutation M18 (exportKV refuses attached) → stress gate 8 FAILs (4 per
  order); restored green. Reviewer: free primary quota error → same session
  `opencode-go/hy4-flash#high` approve with nits; addressed (token length
  guards, wording, descending-column pool arm, int8KV+chunked arm, docs
  §3.12). Regression: decoy-test PASS, capacity-test PASS (13 checks),
  share-entry-test PASS (16 checks). Recorded E-036, ZTVM-035, PAGING_PLAN
  §3.12 RESULT.
- **UNRUN / notes**: hybrid/GDN/MoE/MLA no-op paths (inspection only),
  byte-level KV diff vs control, prompts beyond ~120t/context scale,
  chat-page wiring, OPFS poolSave/poolTryRestore fingerprint end-to-end,
  autoBranch under pressure with int8 KV.

## 2026-12-25 — Session 1, phase 43: sync calibration plan fixture with current model routing

- **Owner**: continue autonomous loop while Colab MCP is paused; clear the
  stale-fixture item left by the 2026-12-25 daily routing review.
- **Change**: `tests/fixtures/model-calibration/plan.json` snapshotDate moved
  to 2026-12-25; architect primary synced from removed
  `opencode/subq-savant-1.4-free#max` to
  `opencode/deepseek-v4.1-flash-free#max`; the six stale `free-savant-max`
  candidates replaced with the roles' documented free fallbacks
  (`muse-ember-1.1-free#max`, `deepseek-v4.1-flash-free#high`/`#max`,
  `flint-v1.1-free`). New test in `tests/unit/model-calibration.test.ts`
  asserts every role's first plan candidate equals the `model:` pin in
  `.opencode/agents/<role>.md`. `agent-server-test.mjs` model-selection fix is
  the next slice.
- **Verification**: new test failed on the old fixture (architect expected
  `opencode/deepseek-v4.1-flash-free#max`, received
  `opencode/subq-savant-1.4-free#max`); after the fix targeted vitest 17/17
  PASS and `npm run typecheck` exit 0. Commit `cc857d9`.
- **UNRUN / notes**: no live calibration round rerun (plan fixture hygiene
  only); full unit suite rerun queued with the next slice.

## 2026-12-25 — Session 1, phase 44: agent-server-test sends the hosted model id

- **Owner**: continue autonomous loop; clear the pre-existing agent-server
  e2e failure recorded in phase 41/42 (`agent-server-test.mjs llama32`).
- **Change**: `scripts/agent-server-test.mjs` reads `health.hosting` after the
  tab connects and uses that id as the request `model` for completion,
  streaming, multipart, tool, second-turn, error and overflow checks; the CLI
  arg remains the spec param for `agent-host.html` and the mismatch probe.
- **Verification**: red baseline (pre-fix) `node --experimental-strip-types
  scripts/agent-server-test.mjs llama32` -> exit 1, 10 FAIL (all completions
  400 on `"llama32"` vs hosted `"llama-3-2-1b-instruct-4bit"`; overflow check
  passed only because the same 400 arrived first). Post-fix same command ->
  exit 0, 19 PASS / 0 FAIL / 0 SKIP: non-streaming "Paris" 47 in / 1 out 2.2s,
  stream 26 frames with role/finish_reason, get_weather tool call + round trip,
  overflow HTTP 400 "prompt is 200035 tokens, context is 32768". Typecheck 0.
  Commit `0545b66`.
- **UNRUN / notes**: llama32 local weights only; no server/engine code changed.

## 2026-12-25 — Session 1, phase 45: PAGING_PLAN §3.13 chat/landing autoBranch wiring

- **Owner**: continue autonomous loop; close §3.11/§3.12 UNRUN "chat-page wiring
  (agent-host only)".
- **Change**: new `autoBranchFlagFromSearch(search)` in
  `src/zero-tvm/auto-branch.ts` (default on, `?branch=0` opts out) used by
  `chat-flow.ts` and `agent-host.ts`; `bootChatEngine` passes `autoBranch` to
  `buildDecodeEngine`; its warmup calls `engine.resetKVTracking()` after the
  throwaway generation so first-turn does not reuse/capture "Hi."; engine-core
  option comment updated; unit flag truth table; two real-chat e2e tests in
  `tests/e2e/llama32.test.ts` (reset persisted history via `/new`).
- **Verification**: unit flag test red before helper (`TypeError`), then 14/14;
  e2e red with chat-flow option removed (only `[engine] prefill: 198 tokens,
  reused prefix 197` after Regenerate, no auto-branch; 57.05s), green after:
  default Regenerate logs `[engine] auto-branch (retain-discarded)` and captures
  `auto:1`, first turn logs none, `?branch=0` logs none, greedy reply equal in
  both; full `tests/e2e/llama32.test.ts` 3/3 PASS (159.91s); typecheck 0;
  unit 1656/1656 (71 files); build 0; auto-branch-test 57 checks PASS,
  auto-branch-stress-test 18 checks PASS, agent-server-test 19 PASS (all 0
  failures). Commit `6cf9fe9`.
- **UNRUN / notes**: non-llama32 chat e2e (no weights), landing in-place chat
  and landing-kev not individually driven (same `bootChatEngine` path),
  prompt scale beyond 198 tokens, hybrid/MLA chat autoBranch no-op by design.

## 2026-12-25 — Session 1, phase 46: PAGING_PLAN §3.14 autoBranch int8 pressure, KV byte diff, OPFS wrapper

- **Owner**: continue autonomous loop; close the remaining §3.12 autoBranch
  UNRUN items.
- **Change** (verification only, no production code):
  `model-smoke.html` `__autoBranchPressureCheck` supports `opts.int8KV` and
  compares every full logical page per attention layer against the fresh
  control (int8 also scale pages); new `__autoBranchOpfsPoolCheck` drives
  `kv-pool.ts` poolSave/poolTryRestore on autoBranch attached state for f16 and
  int8; `scripts/auto-branch-stress-test.mjs` now 37 checks (Part 1 f16+int8
  with bytes, Part 2 ascending/descending raw export/import, Part 3 OPFS
  f16+int8).
- **Verification**: stress gate 37 checks PASS, 0 GPU errors. Pressure bytes:
  6/6 full pages × 16 layers, pageDiff 0, scaleDiff 0 for f16 and int8. OPFS
  f16/int8 save 103/103, restore 103 (7 mapped / 7 referenced / 57 free),
  continuation reuses 103 with tokens = control and mapped 8 / 8 referenced /
  56 free; tampered fingerprint refused. Mutation M18 (exportKV refuses
  attached) → 14 FAILs (8 raw + 3 OPFS f16 + 3 OPFS int8); restored
  byte-identical and reran green. `npm run typecheck` exit 0. Commit `d0847a6`.
- **UNRUN / notes**: hybrid/GDN/MoE/MLA no-op paths (inspection only),
  prompt/context scale beyond the 120-token pressure prompts, tail-page bytes
  (full pages only), OPFS wrapper under quota/cross-tab pressure.
