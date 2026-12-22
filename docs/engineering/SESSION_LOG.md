# Session log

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
