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

## What this baseline does NOT establish

- GPU kernel correctness on this machine (UNRUN; Node Dawn adapter lacks f16).
- Real-model fidelity/quality/performance (no weights downloaded; no cloud GPU).
- Apple Silicon / Metal MLX gates (no Mac hardware).
- Mutation gate green on Windows (not run; known non-concurrency-safe without
  `flock(1)`).
- Production deploy state or remote branch synchronization (no push allowed).
