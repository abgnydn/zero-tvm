# Environment and capability matrix

Observed 2026-12-22 on the user's Windows laptop. Do not extrapolate beyond what
was measured here.

## Machine

| Item | Value |
| --- | --- |
| OS | Windows 11 Home 10.0.26300 (64-bit) |
| Laptop | Lenovo model 83K0 |
| CPU | Intel Core i5-13420H (8 cores / 12 threads) |
| RAM | 15.67 GB total (~2.5 GB free at discovery time) |
| GPU | Intel(R) UHD Graphics (integrated; `adapter.info`: vendor `intel`, architecture `gen-12lp`) |
| GPU driver | 32.0.101.7088 (driver date 2026-07-06) |
| Disk | C: ~194 GB free of ~475 GB |
| Browsers | Chrome 159.0.8154.108, Brave 159.1.101.67, Firefox |
| Weights mirror | `.weights-local/` absent (no model weights downloaded) |
| OpenCode | Desktop app, CLI `opencode-cli.exe` v2.6.6, shared service `http://127.0.0.1:28894` |

## Tool paths (not on default PATH)

| Tool | Path |
| --- | --- |
| Portable Node v26.15.1 / npm 11.21.3 | `C:\Users\azend\AppData\Local\Temp\opencode\tools\node-v26.15.1-win-x64\` |
| Git 2.56.1.windows.1 (bundled with GitHub Desktop) | `C:\Users\azend\AppData\Local\GitHubDesktop\app-3.7.0\resources\app\git\cmd\git.exe` |
| OpenCode CLI | `C:\Users\azend\AppData\Local\Programs\ai.opencode.desktop\opencode-cli.exe` |
| GitHub CLI 2.108.0 (already authenticated as `abgnydn`) | `C:\Users\azend\AppData\Local\Temp\opencode\gh\bin\gh.exe` |
| Chrome | `C:\Program Files\Google\Chrome\Application\chrome.exe` |

`node_modules/` was installed with `npm ci` and `PUPPETEER_SKIP_DOWNLOAD=1`
using the portable Node. npm 11 reported install scripts not yet covered by
`allowScripts` for `@kmamal/gpu`, `esbuild`, `onnxruntime-node`, `puppeteer`,
`protobufjs`, `sharp`, `webgpu`; no script was approved or run. `tsc`, vitest,
vite build, and `@kmamal/gpu` loading all worked anyway.

## Local WebGPU (Chrome, measured via Puppeteer probe)

Probe: system Chrome 159 headless on a localhost secure-context page,
`--enable-unsafe-webgpu --enable-features=Vulkan,WebGPU --use-angle=d3d11`.
Script saved at `%TEMP%\opencode\ztv\webgpu-probe.cjs` (temp only).

- `navigator.gpu` present; `requestAdapter()` returned a hardware adapter:
  `vendor: intel`, `architecture: gen-12lp` (NOT SwiftShader/fallback adapter).
- `requestDevice()` succeeded.
- Adapter features include: `shader-f16`, `subgroups`, `subgroup-size-control`,
  `timestamp-query`, `float32-filterable`, `chromium-experimental-timestamp-query-inside-passes`, etc.
- Adapter features do NOT include `chromium-experimental-subgroup-matrix`
  (so E5/sgmat chunk-GEMM kernels are unreachable locally; engine falls back to
  matvec/tiled per its ladder).
- Adapter limits observed: `maxBufferSize = 2147483648` (2 GiB),
  `maxStorageBufferBindingSize = 2147483644` (~2 GiB).
- Note: `about:blank` reported `navigator.gpu === undefined` (opaque origin);
  a localhost HTTP page is a secure context and exposes WebGPU. Use a real
  http://127.0.0.1 or https page in future probes.

## Local WebGPU (Node Dawn via `@kmamal/gpu` 0.2.1, measured)

`npm run test:kernels`:
- adapter: `D3D12 driver version 32.0.101.7088 | shader-f16: false | subgroups: no`
- result: `FAIL: adapter lacks shader-f16; cannot exercise the f16 kernels`
  (exit 1).

So the native Node kernel harness does not exercise f16/subgroup kernels on
this machine as checked in, while system Chrome does expose both features.
Closing this gap (running f16 kernels through Chrome or a Dawn config that
exposes f16) is backlog item ZTVM-004.

## Cloud GPU status (free tiers, zero-cost constraint)

Not yet verified for unattended use. Colab/Kaggle require interactive sign-in
and/or account tokens; Modal/cloud providers require account setup and
typically payment verification, which is out of scope (no payment details).
No cloud GPU run has been performed; cloud-only gates are UNRUN locally.

## Isolation facts

- Global OpenCode config directory contains only `service.json`; untouched.
- Project `opencode.jsonc` + `.opencode/agents/` load only when the location
  directory is the ZeroTVM repo: `/api/agent` in an outside temp directory
  lists only built-ins, `/api/mcp` has no project servers, and the model
  catalog outside still shows both providers (policy is project-scoped).
- Context7 MCP (remote `https://mcp.context7.com/mcp`) connects from the
  project; `chrome-devtools` MCP is declared local but disabled because `npx`
  is not on the OpenCode service PATH.
