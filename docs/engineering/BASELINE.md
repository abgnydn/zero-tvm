# Baseline

Audited commit: `0372074905118bb74152c04cf379e4bd006f1a3b` (`main`, 2026-10-06,
"feat: 8-bit dense kernels serve kev-0.6b at 21/21 (kevq8) (#9)").
Working tree was clean before autonomous work started.

Environment: see `ENVIRONMENT.md`. All commands used portable Node v26.15.1
and the bundled git binary, with `PUPPETEER_SKIP_DOWNLOAD=1` for `npm ci`.

## Baseline gate results (at 0372074)

| Gate | Command | Result | Notes |
| --- | --- | --- | --- |
| Install | `npm ci` | PASS (with warnings) | 7 install scripts skipped by npm allowScripts policy; 23 audit advisories reported by npm (not addressed here) |
| Typecheck | `npm run typecheck` | PASS (exit 0) | `tsc --noEmit && tsc -p tsconfig.tests.json` |
| Unit + tokenizer | `npm run test` | **1 FAIL / 55 files pass** | 1471 tests: 1 failed, 1470 passed. Failure: `tests/unit/mutation-gate-config.test.ts > parses a non-empty MUTATIONS array` — "parsed 0 mutations out of scripts/mutation-gate.mjs" (Windows CRLF vs LF-only parser) |
| Build (site) | `npm run build` | PASS (exit 0) | Vite built `dist/` |
| Kernel numerics | `npm run test:kernels` | **BLOCKED (exit 1)** | Node Dawn adapter (D3D12, driver 32.0.101.7088) reports `shader-f16: false | subgroups: no`, so the suite fails at adapter check |
| Browser e2e | `npm run test:e2e` | UNRUN | Needs Puppeteer Chrome + mirror-gated tests; not yet run locally |
| Kernel qwen/qwen35/qwen38/int8/sgmat/mlx/real | npm scripts | UNRUN | GPU/weight preconditions; local Dawn f16 gap and missing `.weights-local/` |
| Mutation gate | `node scripts/mutation-gate.mjs` | UNRUN | ~40 s suite-mutating run; not yet run locally (Linux CI runs it) |
| Release checklist | `node scripts/release-check.mjs --list` | UNRUN | Not yet run |

## Baseline defects found

1. **CRLF portability defect in the mutation-gate config test.**
   `tests/unit/mutation-gate-config.test.ts` parsed `scripts/mutation-gate.mjs`
   with LF-only markers (`\n]`, `\n  {\n`). On Windows checkouts
   (`core.autocrlf=true`), `entries()` returned `[]`, failing the
   `parses a non-empty MUTATIONS array` guard. Linux CI checks out LF and stays
   green, so this is Windows-only. Fixed in commit `4f6ff99` (normalize
   `\r\n` -> `\n` before parsing).

2. **Local kernel suite cannot exercise f16 on this machine.**
   `tests/kernels/gpu.mjs` gets a D3D12 adapter through `@kmamal/gpu` that
   lacks `shader-f16` and `subgroups`, while system Chrome exposes both. This
   is an environment/harness gap, not a kernel defect. Tracked as ZTVM-004.

## Post-fix re-verification (commit 4f6ff99)

| Gate | Command | Result |
| --- | --- | --- |
| Unit + tokenizer | `npm run test` | **56 test files passed, 1491 tests passed** (exit 0) |
| Typecheck | `npm run typecheck` | PASS (exit 0) |
| Targeted regression | `vitest run tests/unit/mutation-gate-config.test.ts` | 22/22 passed |

The pre-fix failure and post-fix pass were both observed on this machine.

## Post-setup verification (2026-12-22, commits dc0d653..ef4281f)

| Gate | Command | Result |
| --- | --- | --- |
| Kernel suite (scalar) | `node tests/kernels/run.mjs` after `dc0d653` | PASS — adapter `Intel Corporation: 101.7088 \| shader-f16: true \| subgroups: yes (size 16)`, 33/33 kernels correct, 23 skips all "needs subgroup size >= 32" |
| int8 affine kernels | `node tests/kernels/int8-affine.mjs` | PASS — 2 passed, 0 failed (max rel err 4.73e-4 / 4.82e-4) |
| All specs compile | `node scripts/compile-all-specs.mjs` | PASS — all 16 specs compile |
| Qwen3 kernel suite | `node tests/kernels/compile-qwen.mjs` | PASS — 18/18 correct, 8 skips (subgroup size 16 < 32) |
| MLX repack | `node tests/kernels/mlx-repack.mjs` | PASS for weightless bf16 convert; 2 checks SKIPPED (no `.weights-local/` bundles) |
| Weightless browser e2e | `vitest run tests/e2e/gate.test.ts tests/e2e/boot-card-fits-the-panel.test.ts` with `PUPPETEER_EXECUTABLE_PATH=<system Chrome>` after `fde5ef8` | PASS — 2 files, 6 tests passed (52.73s). Fixed on the way: Vite spawned via `node_modules/vite/bin/vite.js` + `vite.config.ts` ignores `.tests-cache/` |
| Registry ctx round-trip | `vitest run tests/unit/registry-disposition.test.ts` | Red on HEAD (15 failed / 124 passed), green after `7a87069` (139/139) |
| Typecheck / build | `npm run typecheck`, `npm run build` | PASS (exit 0) after harness/registry/kernel changes |
| Final head gates (2026-12-22, after `c9462ea`) | `npm run typecheck`, `npm run test`, `npm run build` | PASS — typecheck 0; 60 test files / 1535 tests passed; build 0 |
| Mutation gate (real run) | `node scripts/mutation-gate.mjs think-block` (portable Node + bundled git on PATH) | PASS — baseline green, mutation caught by `chatml-generations.test.ts` (plus tokenizer/tool-calls), 1/1 mutations without holes, exit 0; src restored, lock/report cleaned |

## What this baseline does NOT establish

- Subgroup-matrix / E5 chunk-GEMM kernels on this machine (adapter lacks
  `chromium-experimental-subgroup-matrix`; 32-lane `_sg` variants honest-skip
  with subgroup size 16).
- Qwen3.5 hybrid, Qwen3.6 MoE, int8/MLX/real-weight kernel suites as complete
  suites: `npm run test:kernels:qwen35` etc. were NOT run in full (only the
  compile-all-specs and qwen/int8/mlx-repack/weightless paths above).
- Real-model fidelity/quality/performance (no weights downloaded; no cloud GPU).
- Apple Silicon / Metal MLX gates (no Mac hardware).
- Mutation gate: lock + Windows spawn fixed (`e140dfc`); one mutation
  (`think-block`) run end-to-end green locally (`think-block` 1/1). The full
  all-mutation run was NOT run locally.
- Production deploy state or remote branch synchronization (no push allowed).
