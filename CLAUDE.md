# zerotvm.com

## Goal

Browser-native LLM inference on hand-written WGSL kernel roles and
TypeScript — replacing the TVM-autotuned shaders WebLLM ships. The
pedagogical thesis: the entire LLM forward pass is readable end-to-end
in a single sitting.

Do NOT publish file, kernel or line counts. They have been wrong on every
surface that carried them, in both directions, and they rot on every commit.
"10 kernel roles" is the claim that does not.

Head-to-head vs WebLLM numbers live in `BENCH.md`.

## Architecture

Vite-built multi-page static site. Each HTML file is a standalone demo:

- `index.html` — the ENTRANCE: a full-screen character-select screen
  (`src/landing.ts` renders the value-proposition header, splash, stage,
  roster, sheet, deeds into `#model-browser`; the header is the page's only
  `h1` — "Run an LLM in your browser tab." — and stays above the fold at load;
  it hides in chat/deciding/swarm modes). ENTER mounts
  the chat IN PLACE (`landing-chat.ts`) rather than navigating; the ⟁ Room
  tool hosts from there (`landing-room.ts` over `room-host.ts`). The hero,
  kernel window and carousel left with the 2026-08-15 redesign; docs.html
  carries the why. The screen has TWO stage-modes, both classes on `.cs-root`:
  `cs-chatting` and `cs-swarm`. The swarm (`src/landing-swarm.ts`) opens from
  the "Too big for one machine? Split it" button under ENTER — the RAM line
  states a fact and stops — turns the stat sheet into the host/helper/guest
  link builder and the summoning ring into one arc per machine, and builds
  every URL from `room-url.ts`, the same grammar share.ts routes on, so a link
  the entrance hands out cannot be read as another role. The first machine is
  this one: "Open here" boots that stage in the same tab, and
  `landing-room.ts`'s `paintSplit` writes the other machines' links once the
  room id exists. `index.html`'s `#swarm` section and `public/swarm.css` are
  the NO-JS FALLBACK for that mode and nothing else — landing.ts hides the
  section once the scene renders.
- `zero-tvm.html` — the hand-written chat surface
- `docs.html`, `validate.html` — docs and the validation harness
- `share.html` — host a model for other devices; `agent-host.html` — the
  local agent-server surface (noindex, needs `npm run agent`)

Three root HTML files are dev-only and excluded from the Vite build:
`wllama-bench.html` and `tjs-bench.html` (external benchmark harnesses) and
`model-smoke.html` (the probe `scripts/validate-model.mjs` drives;
see `vite.config.ts:383-392`).

DELETED 2026-08-14 (pre-publish review): `architecture.html`, `demo.html`,
`compiler-chat.html`, `dump.html`, `shaders.html`, `webllm-bench.html`. All
were orphaned yet in the sitemap; `dump`/`shaders`/`webllm-bench` started
multi-GB downloads on page load. Their src/ modules remain, unbuilt.
- `src/zero-tvm/` — the hand-written engine. There is ONE decode loop:
  `engine-core.ts`'s `buildDecodeEngine(device, weights, kv, opts)`,
  driven by BOTH pages. `validate.html` (via `loading-ui.ts`'s
  `bootEngine`) runs the default unfused/scalar config with blocking
  `generate`/`forwardLogits`; `zero-tvm.html`'s `chat.ts` is a thin
  page module that boots the fused config with URL-flag shader
  variants (`variants.ts`, e.g. `?sg=0`, `?matmul=`, `?kv8=1`) and
  streams via `generatePipelined`. Support modules: `tokenizer.ts`,
  `weight-loader.ts`, `spec-sim.ts`, `markdown.ts` (chat's renderer),
  `bench-console.ts` (window.bench/benchBatched/specSim harnesses).
- `src/compiler/` — despite the name, this is where OUR kernels live.
  `compiler.ts` is the hand-written pipeline builder: `compile()`
  creates every GPU compute pipeline (no codegen, no TVM); activation
  buffers and bind groups are owned by `engine-core.ts`.
  The engine is **spec-parameterized**: `model-spec.ts` defines
  `ModelSpec` (base dims + derived address math + weight naming +
  HF repo) with `PHI3` as the default everywhere and `QWEN3_4B` as a
  second spec for the GQA port. `shaderPrelude(spec)` injects the WGSL
  const block; `compile()`, `buildDecodeEngine()`, and `loadWeights()`
  all take an optional spec (default PHI3 — Phi-3 behavior unchanged).
  `npm run test:kernels:qwen` runs under QWEN3_4B dims — it compiles every
  shader AND asserts numerics (maxRel < 0.02), so it needs a GPU.
  `src/compiler/shaders/` holds the WGSL files (10 roles +
  tiled/subgroup/int8/f32 variants; `int4_matmul.gen.ts` emits the int4/int3
  matmul family on top of them — `INT4_MATMUL_VARIANTS` is the list). The
  WebLLM/TVM reference path is `chat-v2.ts` (the `compiler-chat` page), which
  is the only file here that imports `@mlc-ai/web-llm`.
- `src/shaders/` — 3 *unwired* "max-fusion" experiments
  (`fused-norm-matmul`, `fused-ffn`, `argmax`). Documented in
  `architecture.html` but NOT imported by the engine, which still uses
  the `src/compiler/shaders/` versions.
- `src/tvm-shaders/` — the WGSL a whole WebLLM session dumps, for
  apples-to-apples inspection against `src/compiler/shaders/`.
- `src/webllm-bench/` — the head-to-head benchmarker (imports
  `@mlc-ai/web-llm`).
- `src/{engine,capture,ui}.ts` — an older engine generation +
  TVM-capture tooling. Not in the Vite build graph and not imported by
  the shipped pages (`capture.ts`/`dump-tvm.ts` back the RESEARCH.md
  interception work).
- `sites.json` — synced from `~/sites-shared/sites.ts` (consumed by the
  sibling-link renderer in the HTML pages); edit the source there, not the
  generated file — `sites.json:294-297` carries the DO NOT EDIT warning.

`index.html` embeds the JSON-LD `Person` + `sameAs` block and the
"Related work" grid; the "More by Ahmet" footer is repeated (non-identical)
across ~5 pages. Update by hand until sites-shared HTML partials land.

## Commands

```bash
npm install
npm run dev          # Vite dev server
npm run build        # tsc && vite build → dist/
npm run preview      # preview built dist/
npm run typecheck    # tsc --noEmit
npm run test         # vitest run
npm run test:e2e     # puppeteer end-to-end
npm run check        # typecheck + test
```

Deploy: on a green `CI` run for `main`, `.github/workflows/deploy-web.yml` builds
`dist/`, writes `dist/release-revision.txt`, deploys to CF Pages (project
`zerotvm`) via `cloudflare/wrangler-action@v4`, then verifies the public
revision at `https://zerotvm.com/release-revision.txt` and page markers on
`/`, `docs.html`, `zero-tvm.html`, `share.html`. Requires repo secrets
`CF_API_TOKEN` (Cloudflare Pages: Edit) and `CF_ACCOUNT_ID`; without them the
job skips with a notice. Manual fallback: `npx wrangler pages deploy dist
--project-name=zerotvm --branch=main`.

## Qwen3-4B (`?model=qwen3`)

Second architecture on the same engine (GQA 32/8, QK-norm, byte-level BPE,
tied lm_head, ChatML non-thinking). Qwen3.6-35B-A3B is the URL default
(a bare page with no `?model=`); `model-select.ts` maps `?model=qwen3` → `QWEN3_4B`. The Qwen chat path
keeps the QKV matmul unfused (QK-norm is incompatible with the fused QKV
kernel) but since the 2026-07-29 tuning round runs the fused
`qk_norm_rope_append` kernel after it (**8 dispatches/layer**; `?fuseqk=0`
restores the 10-dispatch reference chain) and the `_vec4h` K%512 matmul
variants on d=2560 / ffn=9728 (`?vec4h=0` opts out). int8 KV works here since 2026-08-17 (`?kv8=1`,
opt-in) — see BENCH.md's Qwen sections for the measured WebLLM gap.

```bash
node scripts/download-weights.mjs --model qwen3   # ~2.3 GB → .weights-local/
npm run dev                                       # then zero-tvm.html?model=qwen3
                                                  #  or validate.html?model=qwen3
npm run test:kernels:qwen                         # compile + numerics (needs a GPU)
npm run test:e2e                                  # includes tests/e2e/qwen.test.ts —
                                                  # skips loudly if the mirror isn't primed
BENCH_QUERY="?model=qwen3" npm run bench          # same-session A/B vs WebLLM's
                                                  # prebuilt Qwen3-4B; never writes results.json
```

## Qwen3.5-4B hybrid (`?model=qwen35`)

Third model, first hybrid: 24 gated-DeltaNet layers + 8 gated-attention
layers (GQA 16/4, head_dim 256, partial RoPE 64/256, sigmoid attention
gate), 248k vocab, tied lm_head; `model-select.ts` maps `?model=qwen35` →
`QWEN35_4B`. The GDN decode kernels are **scalar** (no subgroup variants
yet). Since 2026-07-29 the four GDN input projections are **fused into one
12352-row int4 matmul** (loader packs qkv‖z‖a‖b at upload; downstream
kernels read regions via 256-aligned bind offsets — 340 dispatches/token),
and the blocking `generate()` is **incremental** (a `gdnStatePos` tracker
reuses the non-idempotent recurrent state when it matches `startPos`
instead of replaying the prompt). Prompt PREFILL on the chat page is
**chunked** (perf round A): tokens run in chunks of ≤`CHUNK_CAP` — every projection
one `int4_matmul_batched_dyn` dispatch (runtime M), rope/kv_append/conv/
gates/norm batched, ONE `gdn_recur` dispatch per layer per chunk, causal
`attention_prefill` for the 8 attention layers; `?chunk=0` opts out
(engines without 32-lane subgroups fall back per-token automatically).
All engines also do **cross-turn prefix reuse** (`?reuse=0` opts out): the
engine tracks the exact absorbed (position, token) record and prefills only
the delta on the next turn — hybrid reuse requires the new prompt to extend
EVERY absorbed token. It used to, because the ChatML builder re-rendered every
past assistant turn WITH an empty `<think>` block — which no Qwen template
does. Since 2026-08-19 the builder follows each checkpoint's own rule
(`chatml` / `chatml-q35` / `chatml-q38` in `tokenizer-bpe.ts`), so on the first
two a turn's prompt diverges a few tokens before the end of the previous one.
Qwen3.8 still extends, because its template really does keep the block on every
turn.

The rewind point that makes hybrid reuse survive that is the START OF THE
TRAILING GENERATION PROMPT — the next turn re-renders this turn's reply in its
place, so that index is exactly where the two sequences diverge. Only the caller
knows it, so `buildChatPromptFor(spec, msgs, tok, split)` reports it and
`generatePipelined(..., rewindAt)` takes it: the chunk loop shortens a chunk so a
boundary lands on it, and the per-token path snapshots there. Chat, the entrance,
and both agent hosts pass it.

Two things that must stay true, both got wrong once: `saveGdnCkpt`'s argument is
a COUNT of absorbed tokens (`submitStep` sets `gdnStatePos = position + 1`, so a
per-token snapshot is `prefillPos + 1` — labelling it one short replays a token
into the recurrence, and a gate asserting `reused > 0` still passes); and
snapshots on the `CHUNK_CAP` grid alone are useless here, because the last
boundary lands at the END of the prompt, above the divergence.
A ring of **four GDN state snapshots** lets the turn replay from the nearest one
at or below the divergence instead of prefilling from zero (~0.19-0.24 GB of
VRAM). They are taken at chunk boundaries AND, since 2026-08-19, every 64 tokens
on the per-token path — without that, any build that cannot chunk (a pooled MoE,
a hybrid without subgroups, `?chunk=0`) kept an empty ring and got no reuse at
all. Lookback is 4 x CHUNK_CAP, so ~4k tokens where the matrix unit gives cap
1024, and only ~256 on a browser without the matrix unit. Agent clients that
rewrite a trailing metadata block every turn hit this constantly: measured
392.50s → 12.76s. WebLLM A/B
needs `@mlc-ai/web-llm` ≥ 0.2.84 (Qwen3.5 first ships in the v0_2_84
prebuilt libs).

```bash
node scripts/download-weights.mjs --model qwen35  # ~2.6 GB → .weights-local/
npm run dev                                       # then zero-tvm.html?model=qwen35
                                                  #  or validate.html?model=qwen35
npm run test:kernels:qwen35                       # GDN + chunked-prefill kernels vs CPU reference
npm run test:e2e                                  # includes tests/e2e/qwen35.test.ts —
                                                  # skips loudly if the mirror isn't primed
BENCH_QUERY="?model=qwen35" npm run bench         # same-session A/B vs WebLLM's
                                                  # prebuilt Qwen3.5-4B; never writes results.json
```

## Qwen3.6-35B-A3B (`?model=qwen36`, `?model=qwen36q3`)

Fourth model, first MoE and first MLX-format checkpoint: 40 layers (30 GDN +
10 gated-attention, GQA 16/2), 256 experts top-8 plus a shared expert, untied
lm_head, MLX-affine quantization (`w = s·q + b`, group 64, per-tensor biases).
`model-select.ts` maps `?model=qwen36` → `QWEN36_35B_A3B` (4-bit, 19.7 GB
resident, needs ~24 GB free RAM) and `?model=qwen36q3` → `QWEN36_35B_A3B_Q3`
(3-bit expert stacks, 15.7 GB resident, ~66 t/s on a quiet 32 GB M2 Max (65.56, protocol round 2026-08-13; supersedes the earlier ~55 single run)).

Engine notes: the MoE block is 7 dispatches (router_logits → router_topk →
gate/up/silu/down → combine) with the expert index in grid `z` and the shared
expert stacked as index E of every expert tensor (its gate is router row E) —
no special cases anywhere. Since 2026-08-13 MoE CHUNKS its prefill like every
other spec: `moeIds`/`moeScores` are `[chunk, slots]`, the router's two kernels
and `moe_combine` take the token in grid `y`, and the expert matmul takes it in
grid `y` with the slot still in `z`. Experts never mix tokens, so this is a
re-indexing, not a grouped GEMM — see `docs/MOE_CHUNK_PLAN.md` for what Phase B
would add. MLA is now the only spec shape that cannot chunk (no chunked
attention path). MoE specs require subgroups — there is no scalar router/expert
path and `buildDecodeEngine` throws rather than running the dense FFN.

```bash
node scripts/chunk-prefill-test.mjs qwen30b      # MoE, pure attention, no shared expert
PROMPT=400 node scripts/chunk-prefill-test.mjs qwen36q3   # MoE + GDN + shared + 3-bit
```

Weights load via `weight-loader-mlx.ts`: byte-range fetches (never a whole
5.3 GB shard), OPFS keyed by BUILT buffer, bf16 conversion at load. The dev
mirror serves both checkpoints; `?model=qwen36q3` resolves to
`abgunaydin/Qwen3.6-35B-A3B-MLX-q3exp`, which is uploaded. The dev mirror
reads the locally-converted `.weights-local/Qwen3.6-35B-A3B-MLX-q3exp`
(16.36 GB); a browser without it fetches the same shards from the Hub.

```bash
# 4-bit: huggingface-cli download lmstudio-community/Qwen3.6-35B-A3B-MLX-4bit \
#          --local-dir .weights-local/Qwen3.6-35B-A3B-MLX-4bit
# 3-bit experts (from the 4-bit, ~16 s):
#   cd ~/dev/ml-research && uv run python ~/dev/zero-tvm/scripts/convert-q3-experts.py
npm run test:kernels          # includes the synthetic affine/q3 matmul tests
npm run test:kernels:mlx      # byte-exact repack + loader replay + model budget
npm run test:kernels:real     # kernels vs mlx_lm's own modules on real weights
```

## Chunk-prefill GEMM (`chunkGemm`)

The chunk path picks a GEMM: **measured at boot since 2026-09-28**
(`gemm-tune.ts` times the runnable ladder candidates on projection-shaped
work and persists the winner per device+spec; explicit `chunkGemm` bypasses,
single-candidate and probe failure fall back to the ladder). **`e5` is what
the tune finds** where the device has `chromium-experimental-subgroup-matrix`,
degrading to `sgmat` (E1 on the same unit) when the cap does not tile by 64, else `matvec`. (`tiled` exists
but is unreachable by default — nothing sets `chunkTiled`, and `pickChunkGemm`
never selects it on its own; it is an explicit `chunkGemm:'tiled'` only.) E5 is
that unit at a 64(M)x32(N) tile with a swizzled B — 18-22% over E1 in isolation,
**13-15% on real prefill** (BENCH.md, "Sweep round 3" and "E5 in the engine").
It cleared the opt-in bar it was written under — token identity vs per-token
prefill on llama32, qwen3mlx and qwen35 (both MLC-symmetric and hybrid GDN).
`engine-core.ts` is the authority on the ladder; this paragraph said "opt-in"
for a week after that stopped being true.

An EXPLICIT `chunkGemm` that cannot run now **throws** instead of falling back.
Silent substitution is how a kernel A/B measures the same code twice.

```bash
npm run test:kernels:sgmat    # numerics for both matrix-unit kernels, both
                              # quant flavors, ragged M/N/K — exits non-zero
                              # on failure (needs a GPU + `npm i --no-save webgpu`)
node --experimental-strip-types scripts/gemm-sweep-native.mjs   # the tile sweep,
                              # ranked against the SHIPPED kernel in the same run
node --experimental-strip-types scripts/prefill-gemm-ab.mjs llama32
                              # in-engine A/B: two engines, one weight load,
                              # arms alternated; throws if a round did not chunk
GEMM=e5 node scripts/chunk-prefill-test.mjs llama32   # token identity
```

Read the sweep's header before trusting any number it prints: rounds 1 and 2
ranked configs against the harness's own reconstruction of E1 rather than the
shipped kernel, and were wrong by 26%.

## Adding models (`scripts/add-model.mjs`)

Covered-architecture MLX checkpoints are added by pipeline, not by hand:

```bash
npm run add-model -- <hf-repo> [--param <url>] [--check-only]
# green: spec generated into model-spec.ts (ADD-MODEL:SPECS marker) + registry
#        rows (model-registry.ts markers) + compile gate under the new dims
# red:   per-failure {rule, detail, needs-this-kernel} report, exit 1
npm run add-model -- --compat        # regenerate docs/COMPAT.md from constraints.ts
npm run render:mascots               # refresh public/mascots/ phone portraits (asset test fails if a spec has none)
node tests/kernels/compile-spec.mjs <SPEC_EXPORT>   # generic compile gate

# numerical trust (weights required locally):
hf download <repo> --local-dir .weights-local/<repo-tail>
cd ~/dev/ml-research && uv run python ~/dev/zero-tvm/scripts/mlx-ref.py \
    --model ~/dev/zero-tvm/.weights-local/<tail> --out /tmp/ref-<param>
node scripts/validate-model.mjs <param> --ref /tmp/ref-<param>
```

Constraint matrix lives in `src/compiler/constraints.ts` (checks + the
SUPPORT_MATRIX docs/COMPAT.md is generated from). The registry
(`model-registry.ts`) is the single source for `?model=` params, landing
cards, switcher and branding — `specFromSearch` derives from it. Proof run
2026-08-06: `mlx-community/Qwen3-4B-4bit` → `?model=qwen3mlx`, logits cosine
0.999879 vs mlx_lm, greedy token-exact ("The capital of France is
**Paris**."); dense MLX models run the affine FFN chain (gate_up matmul →
silu_mul → down; fused_ffn is symmetric-only).

## Kev decision models (`?model=kev`, `?model=kev4b`)

Not chat: jaredpalmer/kev is Qwen3 + a LoRA + a POINTER HEAD that answers typed
questions about one state (TypeSafe's Jev / `/v1/systemone` shape) — one
probability per option, nothing generated. `src/zero-tvm/kev.ts` ports
kev/model.py's `encode` and `PointerHead` (two d→256 projections, `q` on the
`<decide>` row and `k` on each option row; evaluated on the CPU); the engine side
is `forwardHiddenPacked`:
prefill (or reuse) the state, then run EVERY question branch in ONE chunk with
`attention_prefill_seg.wgsl` — prefix from the pages, the chunk's own K/V from
the chunk buffers, causal within a branch, nothing written to the cache. Branch
by branch (`forwardHiddenAtMany`) it was ~31 ms per question on the 0.6B flat
in branch length, dispatch-bound; packed, 25 questions cost 189 ms.

The chain, every step measured against the step before (2026-09-22):

```bash
# 1. merge + quantize (+ head sidecar). The adapter wraps the BARE backbone:
#    peft over the CausalLM matches NOTHING and only warns — the script
#    fails hard on that, because half a day of numbers were once measured
#    on base Qwen3 + kev's head. --revision MUST match on every script below:
#    kev-4b@main and kev-4b@qwen3 ship heads of the same shape.
cd ~/dev/ml-research && uv run --with peft python ~/dev/zero-tvm/scripts/kev-merge.py \
    --adapter jaredpalmer/kev-4b --revision qwen3 --out ~/dev/zero-tvm/.weights-local/kev-4b-mlx-4bit
uv run python -m mlx_lm convert --hf-path .weights-local/kev-4b-merged-bf16 --mlx-path .weights-local/kev-4b-mlx-bf16
# 2. references: kev's own encoder + head over torch f32, and over mlx_lm on the 4-bit file
uv run python ~/dev/zero-tvm/scripts/kev-ref.py --merged … --records tests/fixtures/kev-records.json --kev-src /tmp/kev --adapter jaredpalmer/kev-4b --revision qwen3 --out /tmp/ref-kev4b
uv run python ~/dev/zero-tvm/scripts/kev-ref-mlx.py --mlx … --adapter jaredpalmer/kev-4b --revision qwen3 --out /tmp/ref-kev4b-mlx
# 3. does the checkpoint SURVIVE 4 bits? (in-memory, no engine)
uv run python ~/dev/zero-tvm/scripts/kev-quant-sweep.py --mlx-bf16 … --ref /tmp/ref-kev4b --adapter jaredpalmer/kev-4b --revision qwen3 --quick
# 4. engine == mlx_lm on the same 4-bit weights (ids, readout positions, argmax, max |Δp|)
node --experimental-strip-types scripts/kev-parity.mjs --ref /tmp/ref-kev4b-mlx --model kev4b
node --experimental-strip-types scripts/kev-bench.mjs kev4b       # latency shapes
node --experimental-strip-types scripts/openjev-bench.mjs kev-4b  # same shapes, ORT WebGPU, same Chrome
npm run test:kernels:qwen35    # includes attention_prefill_seg, bit-exact vs branch-by-branch
```

Measured: engine vs mlx_lm 21/21 argmax on both checkpoints (max |Δp| 0.0019 /
0.0016). Quantization is per checkpoint, not per recipe: kev-0.6b at 4-bit/g64
keeps 17/21 argmaxes against its own f32, so since 2026-09-28 the 0.6B to
serve is `?model=kevq8` — the same merge at 8-bit/g64, 21/21 vs the committed
torch-f32 dump (max |Δp| 0.093) via the int8 kernel twins (`int8_affine_*`,
selected by `spec.weightBits`; scalar only, so chunked prefill pays the
scalar tax against E5 — BENCH.md has the shapes). kev-4b@qwen3 at 4-bit keeps
20/21 (max |Δp| 0.15). Nico Martin's ONNX q4 kev-0.6b scores the same 17/21
against the same reference (`~/dev/open-jev-test/kev-records-vs-ref.mjs`).
Latency numbers live in BENCH.md.

`?model=kev4bq35` is kev-4b@main — Qwen3.5-4B-Base, the DeltaNet HYBRID, the
best kev (0.837 OOD on its locked test) and the one no browser runtime served
before this. A hybrid packs too, since the second commit:
`gdn_conv_seq_packed.wgsl` reads the prefix's ring for taps before a branch
start and `gdn_recur_packed.wgsl` reloads the prefix's state at every branch
start, neither writing anything — so one chunk carries every branch and
147 / 313 / 599 / 1488 ms buys 1 / 5 / 10 / 25 questions (BENCH.md). The
REWIND path (state once, `saveGdnCkpt`, one branch per replay with
`restoreGdnCkpt` between, state left resident) remains the fallback where
packing is off (int8 KV, pooled, MoE). Both exact against plain
`state + branch` rows (`scripts/kev-packed-check.mjs kev4bq35`, max |Δ| 0) and
21/21 vs mlx_lm (max |Δp| 0.0078). Two things it needed: the merge goes through
a config-patched sibling dir (`*-mlxsrc`) because mlx_lm's loader does not know
transformers' `qwen3_5_text`, and kev's delimiters are resolved BY NAME from the
checkpoint's tokenizer (`resolveKevDelimiters`) — Qwen3.5 renumbered every
special token for its 248k vocab, and hard-coded Qwen3 ids produced 17/21 with
"rec 1 ids MISMATCH", not a crash.

Gotchas: `?model=kev*` weights are the LOCAL merges (`.weights-local/`, nothing
uploaded); the OPFS cache is keyed by spec id, so a re-merge under the same id
serves the OLD buffers — bump the id. Packed mode needs f16 pages, pure
attention or GDN hybrid, no MoE, no pooling; anything else takes the rewind
path (hybrid) or branch by branch.

## Sharing + peer weights (`share.html`, `workers/share-signal/`)

`share.html?model=<param>` hosts the model running in that tab; `share.html#<room>`
is the guest. Prompts and tokens ride a DTLS-encrypted WebRTC DataChannel; the
Cloudflare Durable Object at `workers/share-signal/` relays SDP/ICE only. The
room id is 128 random bits in the link fragment (never sent to the static host).
The guest renders with `chat-ui.ts` + `public/chat-ui.css` — the same surface as
the chat page, which is why the two cannot drift.

`share.html` has **no stylesheet of its own**: it renders the ENTRANCE'S SCENE
(`public/landing.css` — plate, summoning ring, `.mb-panel` sheet, `.cs-boot`,
`.cs-room-consent`, `.sw-arc`, `.cs-chat`), one character on the stage, per
role. It used to carry ~130 lines of inline CSS re-implementing that
chrome as a parallel design language. Anything new on this page comes from a
component the entrance already has, or it does not go on.

A SECOND channel (`weights`) replicates the host's OPFS weight cache to the
guest's device, so a second machine never re-downloads gigabytes the first one
has: `peer-weights.ts` streams the model's OPFS **directory** (format-agnostic —
MLC shards and MLX built buffers are both flat files there) in 240 KB pieces,
each with a SHA-256 the receiver checks. The guest then runs the model locally.
The hash catches corruption, NOT a dishonest host — in a room you already trust
the host to run the model.

A room holds MANY hosts. `?model=X#<room>` serves an EXISTING room from this
device — the URL a guest is offered after it copies the weights, which is how a
room grows into a swarm. The DO assigns each guest to the least-loaded host and
REASSIGNS its guests when a host's tab closes; the guest rebuilds its peer
connection and keeps the conversation (history lives on the guest, and the host
is stateless between requests).

```bash
npx wrangler deploy                      # in workers/share-signal (prod relay)
node scripts/room-routing-test.mjs       # multi-host routing, no browser, ~10s
node scripts/share-e2e.mjs               # vite + wrangler dev + 2 tabs, real RTC
node scripts/peer-weights-e2e.mjs        # TWO browser profiles; replicates 2.26 GB
MODEL=qwen35 node scripts/peer-weights-e2e.mjs
```

Room routing (assignment, relaying, takeover, departure) is tested with plain
WebSocket clients against `wrangler dev` — seconds, deterministic. Do NOT test
it by booting two engines in one browser: two full models on one GPU hangs long
before it proves anything about routing (tried; the tab never answered).

## Pipeline stages (`layerRange`)

`buildDecodeEngine(..., { layerRange: { start, end } })` builds ONE stage of a
split model: no embedding when `start > 0`, no final norm / LM head / argmax
when `end < layers`, and bind groups only for the layers in range (so a stage
can run without ever loading the others' weights). Drive a stage with
`pipelineStep(input, position)` — token id in / residual out on the first,
residual in / token out on the last. The hand-off is the bare RESIDUAL (d f16
= 4-5 KB per token): every stage re-normalises with its own first layer's
gamma, so no stage needs a weight from its neighbour. Each stage keeps the KV
cache and GDN state of its own layers.

```bash
node scripts/pipeline-split-test.mjs --ref /tmp/ref-llama32 llama32
node scripts/pipeline-split-test.mjs qwen35     # hybrid GDN path
```

`loadWeights(..., spec, { start, end })` loads ONE stage's weights — its
layers, the embedding only if it starts the model, the lm_head / final norm
only if it ends it. MLX checkpoints only: the MLC path fetches whole shards, so
skipping layers would save no download. A tied lm_head IS the embedding table,
so a tied model carries that table on BOTH ends (Qwen3.6-35B is untied and does
not).

`share.html?model=X&layers=0-k` hosts a room holding the first layers;
`share.html?model=X&layers=k-N#<room>` joins it holding the rest (the helper
signs in as a GUEST and offers compute — the relay never learns a third role).
A normal guest chats with the pair; a third DataChannel, `pipeline`, carries
one residual per token.

```bash
node scripts/split-serve-e2e.mjs          # two Chrome profiles, real WebRTC
MODEL=qwen3mlx SPLIT=18 node scripts/split-serve-e2e.mjs
```

Measured 2026-08-07: llama32 split 0-8 / 8-16 answers "The capital of France
is Paris." at 25.3 ms per token across the two stages.

Verified 2026-08-07: splits at layers 1 / mid / N-1 reproduce the whole model
token-for-token on llama32 (real prompt; the whole model's answer matches
mlx_lm) and on qwen35 (32 layers, GDN state per stage). With each stage loading
only its own layers — the real arrangement — llama32 is 0.42 + 0.42 GB against
0.70 GB whole, still token-identical.

Gotchas: `?sig=<port|url>` overrides the signaling relay in DEV ONLY (two test
drivers run their own wrangler concurrently; in prod a link could otherwise
point a guest's signaling at a third party). The host tab needs the "keep this
tab awake" checkbox when backgrounded — Chrome throttles it to ~1 MB/s serving
and ~23 tok/s generating otherwise. DataChannel backpressure must re-CHECK
`bufferedAmount` in a loop; waiting on a single `bufferedamountlow` event
deadlocks when the queue drains between the check and the listener.

## Agent server (`scripts/agent-server.mjs`, `agent-host.html`)

An OpenAI-shaped front door for the model running in a browser tab, so pi and
Cline can drive the engine. The engine cannot leave the browser (weight-loader
reads `GPUBufferUsage` at module scope; weights live in OPFS), so the server
comes to the model: SSE jobs down to the tab, POSTed token batches back, no
WebSocket dependency.

```bash
npm run agent -- qwen3mlx   # ONE command: vite + server + Chrome tab + pi
                            # config patched (providers.zerotvm -> id "ztvm",
                            # contextWindow matched to the real engine ctx),
                            # waits for hosting, prints the pi/Cline/curl lines.
                            # --ctx 65536 raises the window; --pool 0 opts out.
npm run test:agent-server   # e2e: real Chrome, real weights, tool round trip
```

`pi --model ztvm` always means "whatever the launcher started" — relaunching
with a different model rewrites the entry, and the server 400s any OTHER model
name instead of silently serving the resident one (the LM Studio failure mode,
deliberately closed).

Native tool calling is mandatory — Cline removed its XML fallback in v4.0.0
and pi has no text fallback at all. tool-calls.ts renders/parses three
dialects (pinned byte-exact against vendor jinja). Verified end to end:
streaming with finish_reason on the last chunk (pi hard-fails without it),
multi-part content arrays, `developer`/`tool` role folding, a full
get_weather round trip, and 4xx (never 5xx) for unrecoverable errors — pi
retries 5xx with backoff and hangs ~2 min. One request at a time: a single KV
cache; concurrent generations would interleave. Keep the host tab visible —
Chrome throttles backgrounded tabs to ~1/3 throughput.

## Station (`scripts/station.mjs`) — the desktop surface

`npm run agent` spawns an engine and walks away, so swapping models meant
killing a process by hand and every client's endpoint went down with it. The
station OWNS lifecycle: it holds :8017, runs the engine as a CHILD on :8019,
and proxies `/v1` through — so a model swap never changes the URL a client is
configured with.

```bash
npm run station          # then http://127.0.0.1:8017/
```

Everything the UI shows is measured or registry-derived; it estimates nothing.
`/api/state` carries phase, the loaded model, the child's recent log and the
request history; the engine's own `/health` carries `last` (per-request
prefill/decode rates, TTFT, context used), `live` (in-flight progress), and the
flags below.

Serving another machine: `tailscale serve --bg --http=1234 8017`. **`tailscale
serve` is a VHOST proxy** — the raw tailnet IP 404s ("404 page not found" is
the Go mux), only the MagicDNS name matches. LM Studio worked by IP because it
binds 0.0.0.0; this binds 127.0.0.1 by design, since it has no auth.

### Engine flags (`scripts/agent-native.mjs`)

| flag | what it does |
|---|---|
| `--ctx N` | context window; the KV allocation follows it |
| `--pool 0` | turn OFF the KV prefix pool on disk (on by default) |
| `--kv8 0` | turn OFF the int8 KV cache (on by default, same as the browser) |
| `--reuse 0` | turn OFF cross-turn prefix reuse AND the GDN rewind ring (a diagnostic) |
| `--experts N` | expert SLOTS per MoE layer, a memory build |

**Two different things are called "pool" and confusing them cost a 43k-token
prefill twice.** `--pool` is the KV prefix cache on disk, which is what makes a
prefill survive a restart. `--experts` is a memory build that holds fewer
expert tensors — and it DISABLES chunked prefill, because the pooled path
structurally cannot chunk, so it trades minutes of prefill for gigabytes of
RAM. Never turn it on to serve long prompts.

int8 KV and the disk pool used to be mutually exclusive — `exportKV`/`importKV`
refused under int8 — which is why int8 was opt-in here longer than in the
browser. The snapshot carries the per-row scales now (on-disk format 2), so
both run together: verified across a real restart at `pool: restored 1033
tokens` with `kv8=true`. Cost of int8 is ~5-8% of prefill throughput against
half the KV memory.

## Quality vs fidelity (`docs/QUALITY.md`)

Everything the repo verified before 2026-08-10 was **fidelity** — does the
engine compute what the reference computes? `scripts/mlx-ref.py:29` is
`mlx_lm.load(args.model)`, the SAME quantized checkpoint, so a model quantized
into gibberish passes every gate (verified by requantizing Llama-1B to 2-bit:
the reference itself emits `-a-a-m-mowcarecare…` and `validate-model.mjs`
prints "model validates against mlx_lm"). The one pre-existing quality gate is
the five-prompt lexical battery in `tests/e2e/*.test.ts` — 4 of 9 models,
neither MoE build, and CI cannot run it.

```bash
# compare two CHECKPOINTS — the tool to reach for. Runs on the reference.
cd ~/dev/ml-research && uv run python ~/dev/zero-tvm/scripts/quality-ab.py \
    --a <baseline> --b <candidate> --windows 24 --window 512
# build a known-degraded build to prove the harness can see damage
uv run python ~/dev/zero-tvm/scripts/requantize.py --src <4bit> --dst <out> \
    --bits 3 --scope experts|mlp|all
# the ENGINE's own perplexity (browser), plus a fidelity check vs mlx_lm
npm run quality -- llama32 --tokens 256 --dump-ids /tmp/ids.json   # no GPU
npm run quality -- llama32 --tokens 256 --ref /tmp/ppl.json
```

`quality-ab.py` is **paired** — both arms score identical windows, so
differencing per window cancels between-window difficulty. On the OLMoE run
the same data gave unpaired z = 0.8 ("not distinguishable") and paired
z = 14.7. Validated on four builds; expert-only 3-bit on a real 64-expert MoE
costs **+8.4%**, dense 3-bit costs +76% to +194%.

`requantize.py` and `convert-q3-experts.py` both REFUSE a zero-conversion run.
The expert markers are layout-specific (`.mlp.switch_mlp.` fused vs
`.mlp.experts.<N>.` per-expert, both live in one model family), and a
converter that matches nothing writes a valid byte-identical copy that the A/B
then reports as "no significant difference".

`?model=` fixtures for this live in `.weights-local/`; `OLMoE-1B-7B-0125-4bit`
(3.6 GB) is the MoE fixture, `Llama-3.2-1B-Instruct-4bit` the dense one.

## KV paging + prefix pool (`docs/PAGING_PLAN.md`)

The table is honoured on both sides: `attention*.wgsl` resolve every page
through it, and so do the writers (`kv_append`, `qk_norm_rope_append`,
`kv_quantize_int8`, and the five `qkv_fused*` siblings) — 2026-12-23,
PAGING_PLAN §2.2 (E-022). `mla_kv_write` still computes `position * L` (Phase
4; MLA is not shipped) and MLA refuses a page-column pool request.

Phase 3 has started (E-024/E-025/E-027): `ModelSpec.poolPages` (default
`maxPages`) sizes the physical per-layer KV buffers and page table while
`maxContext = maxPages × pageSize` remains the per-sequence ceiling;
`src/zero-tvm/page-column-pool.ts` is the pure-TS allocator (§3.2) and
`src/zero-tvm/sequence-page-table.ts` (§3.3) maps a sequence's logical pages to
pool columns lazily. The engine no longer fills `page_table_values` with the
identity at boot (MLA still does): each new page gets one 4-byte `writeBuffer`
entry before the submit that first touches it (`writeStepState`, chunk
`record`), replays map nothing new, and `exportKV`/`importKV` gather/scatter
logical-page snapshots through the table. Since §3.4 the engine also exposes
`captureEntry()` / `attachEntry(entry)` / `detach()`: a resident entry holds
one pooled live reference per page-column, attach shares its full pages by
reference and copies only a partial tail page on write (into a fresh column,
through one scratch page — WebGPU forbids same-buffer `copyBufferToBuffer`),
and while attached any pass that would rewrite below the entry boundary throws
(`writeStepState`, chunk `record`). Every `queue.submit` goes through
`submitEncoder()`, so `detach()` routes its column frees through
`DeferredReleases` and confirms them after `onSubmittedWorkDone`. Hybrid
(GDN blob), MLA and stage attach are refused. `pageColumnOrder`,
`readPageTable`/`readPagePool` are seams (`paging-test.mjs`,
`attach-test.mjs`), `kv-export-test.mjs --reverse` runs export/import on
descending allocation. §3.5's eviction policy layer landed in
`src/zero-tvm/resident-entry-pool.ts`: a registry over one pool with
`register`/`touch`/`truncate`/`reclaim`, cost-aware victim order (fewest
reclaimable tail pages first, then last-attach LRU), tail-first page drops, a
floor (`RESIDENT_ENTRY_FLOOR_PAGES = 4`), and no reclaim of columns with an
external live reference or pinned; `PageColumnPool.setReclaimer` lets
exhausted `alloc()` ask it for one column and still return null otherwise
(slot exclusive — a second registry throws, `dispose()` clears it; a nested
`alloc()` from the reclaimer returns null; pinned by
`tests/unit/resident-entry-pool.test.ts`). Registration accepts only pooled
entry-owned columns. §3.6 landed on the same layers:
`src/zero-tvm/resident-prefix-index.ts` walks a prompt against every
registered entry's full blocks in a fresh `PoolIndex` manifest under a chain
root (`h_i = H(h_{i-1} ‖ block)`), requires exact stored ids + matching
leading hashes, and returns a PAGE-ALIGNED prefix (never a partial tail;
manifest rebuilt per lookup so truncation shows immediately). The engine
exposes `registerResidentEntry(id, entry)`, `lookupResidentPrefix(promptIds)`
and `attachResidentPrefix(promptIds)` (register/attach refuse MLA, stages and
hybrids; lookup returns an empty match there; attach clamps to leave one token
to run and touches the entry for last-attach LRU); its lazy registry takes an
optional `release` sink so eviction frees route through `DeferredReleases`
(confirmed after `onSubmittedWorkDone`; dropped columns are unmarked pooled so
a stale re-register is refused, and `detach()` drains pending eviction
releases even with no mapped columns) — `residentChainRoot` sets the 32-hex
root, default all-zero; MLA refuses any explicit value. §3.7 adds engine
capacity-pressure headroom: `awaitGpuCompletion()` confirms queue completion
and releases pending `DeferredReleases` frees; `ensurePoolHeadroom(pages)`
reclaims idle entry tails through the registry and confirms the resulting
frees BEFORE `generatePipelined` prefill / decode page crossings and
`decodeToken` enter the synchronous page-table allocation (which can only
throw on exhaustion). §3.8 adds shared-prefix child entries: `captureEntry()`
is allowed on an attached sequence (shared columns end with parent + child
references, private suffix refs 1, `attachedFloor` cleared) and
`ResidentEntryPool` tracks owner sets per column — `register` accepts shared
columns only when the new entry brings its own live reference
(`liveRefCount >= owners + 1`), eviction drops only sole-owner exclusive tail
pages (`privateTail`), and shared columns are never dropped or unmarked. The
child serves longer prompts via lookup/attach while the parent still serves
its own prefix. §3.9 adds whole-entry removal: `ResidentEntryPool.unregister
(id)` releases the entry's own refs (shared columns stay pooled for remaining
owners; sole-owner last references defer through the release sink) and engine
`unregisterResidentEntry(id): Promise<void>` awaits completion so columns are
actually free. §3.10 adds the GPU capacity-pressure closure for that
lifecycle: `scripts/chain-pressure-test.mjs` (`__chainPressureCheck`, llama32
`specWithCtx(S, 256)` → 16 pages) proves eviction trims only the child's sole
private tail (E2 7→6) before X (6→5) with shared prefix refs/bytes intact,
parent unregister keeps shared refs pooled and the child re-attachable,
child unregister leaves an attached sequence valid (refs 1 unpooled) through
a page-11 continuation whose logits equal the from-zero control (max|Δ| 0),
and unregistering the last entry returns all 16 columns. §3.11 adds automatic
branch retention and resident switching behind the opt-in
`DecodeEngineOptions.autoBranch` (enabled in `agent-host` and in the shared
chat surfaces through `chat-flow.ts`'s `bootChatEngine`, `?branch=0` opts out;
active only on whole-model pure-attention engines with `prefixReuse` and
a page table): `generatePipelined` captures the current absorbed prefix when a
divergence would overwrite ≥ one page or escape an attached floor, registers
an `auto:<n>` entry (auto entries capped at 4, LRU-evicted), or detaches when
it cannot capture, then re-attaches the longest resident page-aligned prefix
for the prompt (also when it beats in-place reuse); `scripts/auto-branch-test.mjs`
(`__autoBranchCheck`, per-token + chunked + int8KV + int8KV+chunked arms)
proves retained branches, bit-identical tokens, cap eviction, empty-engine
attach, attached-floor escape and stale auto-id pruning, and
`scripts/auto-branch-stress-test.mjs` (§3.12) adds a 16-page capacity-pressure
arm (headroom trims the currently attached entry's private tail, cap eviction
frees the LRU branch's columns, tokens equal controls) plus exportKV while
attached / importKV into a fresh auto-branch engine in ascending and
descending column orders. §3.13 wires the chat surfaces: the shared
`autoBranchFlagFromSearch` in `auto-branch.ts` (`?branch=0` opts out) feeds
both `agent-host` and `chat-flow`, whose `bootChatEngine` passes `autoBranch`
to `buildDecodeEngine` and clears the throwaway warmup record with
`engine.resetKVTracking()`; `tests/e2e/llama32.test.ts` drives the real chat
page (default captures `auto:1` on Regenerate with the greedy reply unchanged;
`?branch=0` logs no auto-branch). §3.14 extends the stress gate to int8 KV
under pressure, full-page KV byte diffs against the fresh control (page + scale
diff 0), and the OPFS `poolSave`/`poolTryRestore` wrapper on attached
auto-branch state (f16 + int8), 37 checks.

```bash
node scripts/paging-test.mjs llama32     # writers honour the table; --expect-fail for pre-§2.2 behaviour
node scripts/attach-test.mjs llama32     # §3.4 attach + tail-page COW; --descending for reverse pool order
node scripts/decoy-test.mjs llama32      # §3.6 decoy: 1 token changed at 900/1000; teeth arm proves it
node scripts/capacity-test.mjs llama32   # §3.7 engine eviction under small-pool capacity pressure
node scripts/share-entry-test.mjs llama32 # §3.8 capture while attached → shared-prefix child entry
node scripts/chain-pressure-test.mjs llama32 # §3.10 shared-prefix chain + unregister under capacity pressure
node scripts/auto-branch-test.mjs llama32 # §3.11 automatic branch retention + resident switching (4 arms)
node scripts/auto-branch-stress-test.mjs llama32 # §3.12/§3.14 pressure f16+int8 + KV byte diff + export/import + OPFS wrapper
node scripts/paging-measure.mjs --full   # the four transfer rates
node scripts/prefix-stability-test.mjs --list
```

Phase 0 is complete and its four results are load-bearing:
- **K is RoPE'd BEFORE the cache write on every path**, so a cached page is
  valid only at the positions it was written at. This is a *prefix* pool and
  can never be a vLLM-style relocatable block pool.
- Agent prompts ARE append-only in token ids — nine real transcripts, ~340
  transitions, 0 breaks, tool traffic included. Phi-3 (SPM) untested and is
  the one template BENCH.md already records breaking.
- Save 0.29 s / restore 0.36 s for 625 MiB, 56x under the threshold.
  `writeBuffer` is the slowest link, not the disk.
- A permuted table leaves logits bit-identical now that the writers take it:
  `paging-test.mjs llama32` asserts max|Δ| = 0 in scalar, shipped and int8KV
  modes (E-022); before §2.2 it recorded max|Δ| 9.55–10.4, all 128,256 logits
  differing. `paging-test.mjs embed` covers the qk-norm `fuseqk` writer path
  (`qk_norm_rope_append`) with the same max|Δ| = 0 bar (E-023).

## Cross-site context

`sites.json` is synced from `~/sites-shared/sites.ts`. Edit URLs,
taglines, and the `sameAs` identity list there.

## Pre-push gates (`lefthook.yml`)

`lefthook install` once per clone. pre-commit is the house template (biome +
gitleaks on staged files). pre-push is where this repo differs, because its
bugs differ: **every defect that reached a user here was SILENT** — fluent
wrong output, never a crash.

- `npm run typecheck`
- `npm run test` (~3 s headless)
- `node scripts/regression-test-gate.mjs` — **a commit whose SUBJECT claims a
  fix and which touches `src/`, `scripts/` or `workers/` must also touch a
  test.** Escape when the fix genuinely needs hardware this machine cannot
  give a hook: `SKIP_TEST_GATE=1 git push`, and say why in the message.

Why the third one exists, from this repo's own history: the Phi-3 `ropeFreqs`
P0 ran broken for ten days through two deploys; `kv_quantize_int8` wrote half
of every head-dim-256 row and produced *fluent wrong text* rather than noise,
while the suite covering it tested head-dim 128, so re-introducing it would
still have passed; a GDN rewind restored a dead conversation's state in 2,929
of 20,000 simulated conversations while six live turns looked perfect. None of
those were caught by reading a diff.

**The test that matters is the one that FAILS on the old code.** Write it, run
it against the bug, watch it fail, then fix. A test written after the fix and
never seen red proves nothing. `node scripts/mutation-gate.mjs` re-checks that
against bugs that actually shipped (`--list` names them) — a suite can lose
its teeth in a refactor and still look green.

**`docs/VERIFICATION.md` is the doctrine.** Its top rule, and the only line
worth memorising: **something that looks like a check is not a check.** Every
defect found here — and every mistake made while fixing them — has been
something occupying the position of a verification without performing one. Four
families: right assertion on the wrong inputs; right inputs on the wrong
subject; a value produced but never compared; a conclusion that outran its
evidence.

Four questions to ask of any gate before trusting its green: at what **scale**
does it run versus ship; does it assert the **subject** or a copy/metric/the
tool; is the value **compared** or only produced; under what **configuration**
was it true, and is that still the configuration?

The GPU suites are NOT all in the hook. CI runs the scalar suite
(`npm run test:kernels`) on Mesa lavapipe (`.github/workflows/ci.yml:74-92`),
which compiles the WGSL kernels on a CPU Vulkan device and skips subgroup
variants loudly; the `routing` job runs the relay suite (no GPU at all), and
the `e2e-lavapipe` job runs the weightless UI tests (responsive layout, gate,
boot-card) through real Chrome on lavapipe under xvfb, with
`scripts/check-vitest-skips.mjs` failing on any skip the allowlist does not
name. Entrance-motion stays out (pixel tolerances fail under software
rasterization) and so does the Phi-3 battery (300s timeouts on lavapipe). The subgroup, MLX, and qwen35 suites need a real GPU and run
in a human's shell (`lefthook.yml:40-49`):

```bash
npm run test:kernels:qwen35   # hybrid + the int8 pack at head-dim 256
npm run test:kernels:mlx      # loader replay, byte-exact
node scripts/chunk-prefill-test.mjs <spec>   # token identity
```

A hook that skipped those silently would be worse than one that names them,
because it would read as coverage.

## Known gaps

- **qwen38 chunked prefill corrupted at long context — RESOLVED 2026-09-28.**
  At ~16k the model was correct per-token and at cap 256 and invented tool
  names at 1024. The mechanism is found: the dense chunk FFN epilogue
  (`cSiluMul`) recorded n * ffn/256 workgroups in grid x — 69632 on qwen38
  at n=1024, past the 65535 limit — and the invalid command buffer poisoned
  every pass after it while every kernel's numerics stayed exact. The
  dispatch folds across z now (`foldGridX`, same as the LM head); CAP=1024
  holds token identity on both arms at PROMPT=2000 (twice) and 4000 with 0
  GPU errors, `gdn_chunk_chain_scale` is bit-exact at 1024 on qwen38 dims,
  and the `maxChunkCap: 256` quarantine is lifted. Honest boundary: the 16k
  `--long` reference arm needs ~4 h (quadratic per-token prefill on 27B) and
  is still unrun — `tests/unit/chunk-grid-limits.test.ts` pins the folded
  set so the next over-limit spec fails before it can corrupt.
- **The scale gates still do not reach that configuration.**
  `gdn_chunk_chain_scale` runs at 1024 through `int4_matmul_batched_dyn`, and
  the kernel harness never requests the subgroup-matrix feature. Cap 1024 is
  reached by DEFAULT only where that feature exists, which is exactly when the
  engine picks E5 — so the arm and the configuration that fails never coincide.
  `attention_prefill` / `attention_prefill_int8` now run a 1024-token chunk
  over 128 shuffled pages (full-vs-4x256 on every row, sampled decode at page
  boundaries, identity-table control) in `tests/kernels/compile-qwen35.mjs`
  (E-020); `attention_prefill_seg` covers a (64*PAGE_SIZE+5)-slot shuffled
  prefix with four packed branches and the partial last page (E-021). But
  `validate-model` is still ~20 tokens against 32k. The suite
  takes the spec as a CLI argument since 2026-09-03
  (`npm run test:kernels:qwen38`); the matrix-unit arm is still missing.
- **CI runs one of the kernel suites; the GDN suite runs only in a human's
  shell.** `test:kernels:qwen35` / `:qwen38` need a real adapter. Since
  2026-09-03 a test the adapter cannot run reports UNRUN and the run exits
  non-zero (`FORCE_NO_SG32=1` shows that path going red); before that `skip()`
  returned `pass: true` and a machine without 32-lane subgroups reported PASS
  while running nothing. With no adapter at all it exits 1.
- **`scripts/mutation-gate.mjs` is not concurrency-safe.** It mutates `src/` in
  place, so two runs in one worktree each see a false red baseline.
- **No ESLint.** Fixed 2026-08-10: ci.yml calls `npm run typecheck` directly
  and the misleading `lint` alias is gone. An actual ESLint config is still a
  future addition — `biome` is the house choice per the global setup.
- The "More by Ahmet" footer is repeated (and has drifted out of sync)
  across ~5 HTML pages. The JSON-LD `Person` block and "Related work" grid
  live only in `index.html`. Will migrate to sites-shared HTML partials.
- **Dead top-level modules.** `src/{engine,capture,ui}.ts` are
  unreferenced by the build; some are research/capture tooling. Prune
  or relocate under a `tools/` dir.
