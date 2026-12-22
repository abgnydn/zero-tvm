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
