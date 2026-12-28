/**
 * COMPILER — Creates GPU pipelines from our WGSL shaders.
 *
 * No TVM. We create every pipeline, buffer, and bind group ourselves.
 *
 * The model shape comes from a ModelSpec (src/compiler/model-spec.ts);
 * compile() defaults to PHI3:
 *   D=3072, HEADS=32, HEAD_DIM=96, LAYERS=32
 *   FFN=8192, VOCAB=32064
 *   Q4: group_size=32, zero_point=7
 *   KV cache: page_size=16, max_pages=257
 */

// Shader sources imported as strings by Vite; the int4_matmul family is
// generated (see shaders/int4_matmul.gen.ts). Every source is piped through
// withPrelude() so model-shape constants come from one place (shader-prelude.ts).
import { withPrelude, PHI3, type ModelSpec } from './shader-prelude'
import { activationMulSrc } from './activation'
import { int4MatmulWGSL, int4MatmulEntry, int4MatmulTiledStWGSL, int4MatmulSgE1WGSL, int4MatmulSgE5WGSL } from './shaders/int4_matmul.gen'
import embeddingAffineSrc from './shaders/embedding_affine.wgsl?raw'
import embeddingAffineInt8Src from './shaders/embedding_affine_int8.wgsl?raw'
import int8AffineMatvecSrc from './shaders/int8_affine_matvec.wgsl?raw'
import int8AffineBatchedSrc from './shaders/int8_affine_batched.wgsl?raw'
import moeRouterLogitsSrc from './shaders/moe_router_logits.wgsl?raw'
import moeRouterLogitsF16Src from './shaders/moe_router_logits_f16.wgsl?raw'
import moeRouterTopkSrc from './shaders/moe_router_topk.wgsl?raw'
import moeCombineSrc from './shaders/moe_combine.wgsl?raw'
import moeSlotTranslateSrc from './shaders/moe_slot_translate.wgsl?raw'
import rmsNormSrc from './shaders/rms_norm.wgsl?raw'
import addNormSrc from './shaders/add_norm.wgsl?raw'
import ropeSrc from './shaders/rope.wgsl?raw'
import kvAppendSrc from './shaders/kv_append.wgsl?raw'
import qkNormSrc from './shaders/qk_norm.wgsl?raw'
import qkNormRopeAppendSrc from './shaders/qk_norm_rope_append.wgsl?raw'
import gatedQkvSplitSrc from './shaders/gated_qkv_split.wgsl?raw'
import attnGateSrc from './shaders/attn_gate.wgsl?raw'
import gdnConvSrc from './shaders/gdn_conv.wgsl?raw'
import gdnConvSeqSrc from './shaders/gdn_conv_seq.wgsl?raw'
import gdnConvSeqPackedSrc from './shaders/gdn_conv_seq_packed.wgsl?raw'
import gdnRecurPackedSrc from './shaders/gdn_recur_packed.wgsl?raw'
import gdnConvCommitSrc from './shaders/gdn_conv_commit.wgsl?raw'
import gdnGatesSrc from './shaders/gdn_gates.wgsl?raw'
import gdnRecurSrc from './shaders/gdn_recur.wgsl?raw'
import gdnNormOutSrc from './shaders/gdn_norm_out.wgsl?raw'
import qkvFusedSrc from './shaders/qkv_fused.wgsl?raw'
import qkvFusedSgSrc from './shaders/qkv_fused_sg.wgsl?raw'
import qkvFusedSgVec4Src from './shaders/qkv_fused_sg_vec4.wgsl?raw'
import qkvFusedTiledSgSrc from './shaders/qkv_fused_tiled_sg.wgsl?raw'
import qkvFusedTiled2SgSrc from './shaders/qkv_fused_tiled2sg.wgsl?raw'
import qkvFusedScratchSrc from './shaders/qkv_fused_scratch.wgsl?raw'
import kvQuantizeInt8Src from './shaders/kv_quantize_int8.wgsl?raw'
import attentionInt8Src from './shaders/attention_int8.wgsl?raw'
import attentionSrc from './shaders/attention.wgsl?raw'
import attentionPrefillSrc from './shaders/attention_prefill.wgsl?raw'
import attentionPrefillInt8Src from './shaders/attention_prefill_int8.wgsl?raw'
import attentionPrefillSegSrc from './shaders/attention_prefill_seg.wgsl?raw'
import attentionSgSrc from './shaders/attention_sg.wgsl?raw'
import attentionSplitkSrc from './shaders/attention_splitk.wgsl?raw'
import attentionSplitkSgSrc from './shaders/attention_splitk_sg.wgsl?raw'
import attentionCombineSrc from './shaders/attention_combine.wgsl?raw'
import mlaQSplitSrc from './shaders/mla_q_split.wgsl?raw'
import mlaKvWriteSrc from './shaders/mla_kv_write.wgsl?raw'
import mlaProjSrc from './shaders/mla_proj.wgsl?raw'
import mlaScoresSrc from './shaders/mla_scores.wgsl?raw'
import mlaCombineSrc from './shaders/mla_combine.wgsl?raw'
import mlaNarrowSrc from './shaders/mla_narrow.wgsl?raw'
import fusedFfnSrc from './shaders/fused_ffn.wgsl?raw'
import fusedFfnTiledSgSrc from './shaders/fused_ffn_tiled_sg.wgsl?raw'
import fusedFfnPrologueSrc from './shaders/fused_ffn_prologue.wgsl?raw'
import fusedFfnTiledSgPrologueSrc from './shaders/fused_ffn_tiled_sg_prologue.wgsl?raw'
import siluMulSrc from './shaders/silu_mul.wgsl?raw'
import add3NormSrc from './shaders/add3_norm.wgsl?raw'
import embeddingSrc from './shaders/embedding.wgsl?raw'
import argmaxSrc from './shaders/argmax.wgsl?raw'
import argmaxSgSrc from './shaders/argmax_sg.wgsl?raw'
import samplerSrc from './shaders/sampler.wgsl?raw'

// ============================================================
// Constants
// ============================================================

// PHI3 / QWEN3_4B live in model-spec.ts (single source of truth for TS and
// WGSL, via shader-prelude.ts); re-exported here so existing importers keep
// working.
export { PHI3, QWEN3_4B, QWEN35_4B } from './shader-prelude'
export type { ModelSpec } from './shader-prelude'

// ============================================================
// Types
// ============================================================

export interface Pipelines {
  embedding: GPUComputePipeline
  /** MLX-affine embedding table (w = s·q + b, group 64). embedding.wgsl is
   *  hard-symmetric with no bias binding, and binding an affine table to it is
   *  in-bounds and error-free — just wrong. */
  embeddingAffine: GPUComputePipeline
  /** 8-bit twin (kevq8): byte unpack where the int4 reads nibbles. Same
   *  bindings, so the engine swaps pipelines, not plumbing. */
  embeddingAffineInt8: GPUComputePipeline
  rmsNorm: GPUComputePipeline
  qkvMatmul: GPUComputePipeline      // int4 matmul, K=3072→9216
  int4Matmul: GPUComputePipeline     // alias to the scalar int4_matmul (shared across QKV/O/FFN-down)
  int4MatmulSg: GPUComputePipeline | null  // subgroup variant, null if feature absent
  int4MatmulTiled: GPUComputePipeline | null  // tiled subgroup variant (4 rows/WG)
  int4MatmulTiled8: GPUComputePipeline | null // wider tile (8 rows/WG)
  int4MatmulF32Sg: GPUComputePipeline | null  // subgroup variant of LM head matmul
  int4MatmulF32Tiled: GPUComputePipeline | null  // tiled subgroup variant of LM head matmul
  int4MatmulF32Tiled8: GPUComputePipeline | null // wider tile variant of LM head matmul
  int4MatmulBatchedM4: GPUComputePipeline | null // M=4 batched GEMM (for spec decode / prefill chunks)
  int4MatmulBatchedDyn: GPUComputePipeline | null // runtime-M batched GEMM (chunked prefill projections)
  /** The same GEMM for MLX-affine weights (w = s*q + b, group 64). Without it
   *  every affine checkpoint prefills one token at a time. */
  int4MatmulBatchedDynAffine: GPUComputePipeline | null
  /** Tiled batched GEMM (32x32 tile, workgroup memory, NO subgroups needed) —
   *  the prefill kernel. Engine picks it over batched_dyn when K%64==0 and the
   *  chunk capacity is a multiple of 32; see the generator's header. */
  int4MatmulTiledM: GPUComputePipeline
  int4MatmulTiledMAffine: GPUComputePipeline
  /** Subgroup-matrix GEMM — Metal's matrix unit. Present only when the DEVICE
   *  was created with chromium-experimental-subgroup-matrix; the shader's
   *  `enable` fails to compile otherwise. Same empirical token-identity bar
   *  as every other chunk-path kernel. */
  int4MatmulSgMat: GPUComputePipeline | null
  int4MatmulSgMatAffine: GPUComputePipeline | null
  /** E5 — the same matrix unit at a 64(M)x32(N) tile with a swizzled B.
   *  Measured 18-22% over E1 at M=256 on every chunk shape (BENCH.md, "Sweep
   *  round 3"). THE DEFAULT since 2026-08-13 where this pipeline exists and the
   *  cap tiles by 64 — it cleared the in-engine A/B bar this comment was written
   *  under (token identity on llama32, qwen3mlx and qwen35). engine-core.ts's
   *  GEMM ladder is the authority; isolated-kernel TF is not prefill tok/s. */
  int4MatmulSgE5: GPUComputePipeline | null
  int4MatmulSgE5Affine: GPUComputePipeline | null
  // vec4-load variants — default ON since 2026-07-25 (+7.1% with the qkv
  // sibling on M2 Max, BENCH.md); ?vec4=0 opts out:
  int4MatmulSgVec4: GPUComputePipeline | null       // vec4-load _sg variant
  int4MatmulTiledVec4: GPUComputePipeline | null    // vec4-load tiled variant (4 rows/WG)
  int4MatmulF32SgVec4: GPUComputePipeline | null    // vec4-load _sg LM-head variant
  int4MatmulF32TiledVec4: GPUComputePipeline | null // vec4-load tiled LM-head variant
  // K%512 half-unroll siblings (_vec4h): vec2<u32> weight loads for the
  // shapes the K%1024 gate excludes (Qwen3 d=2560 / ffn=9728); ?vec4h=0 opts out:
  int4MatmulSgVec4h: GPUComputePipeline | null
  int4MatmulTiledVec4h: GPUComputePipeline | null
  int4MatmulF32SgVec4h: GPUComputePipeline | null
  int4MatmulF32TiledVec4h: GPUComputePipeline | null
  rope: GPUComputePipeline
  kvAppend: GPUComputePipeline
  qkNorm: GPUComputePipeline           // Qwen3 per-head q/k RMSNorm (in place, pre-RoPE)
  qkNormRopeAppend: GPUComputePipeline // fused qk_norm + rope + kv_append (qkNorm decode path)
  // Qwen3.5 hybrid kernels — compiled under every spec (the prelude's GDN
  // consts collapse to attention dims elsewhere); only hybrid specs dispatch.
  gatedQkvSplit: GPUComputePipeline    // c_attn [Q|gate]‖K‖V unpack → qkv + gate
  attnGate: GPUComputePipeline         // attn_out *= sigmoid(gate), in place
  gdnConv: GPUComputePipeline          // depthwise causal conv + SiLU (ring state)
  gdnConvSeq: GPUComputePipeline       // chunked-prefill conv (reads ring, no rotate)
  gdnConvCommit: GPUComputePipeline    // chunked-prefill ring commit (last RING raw tokens)
  gdnGates: GPUComputePipeline         // per-v-head exp(g) decay + beta
  gdnRecur: GPUComputePipeline         // gated delta rule recurrence (f32 state)
  /** Packed-branch twins (record's packed mode on a hybrid): conv taps before a
   *  branch start read the prefix's ring; the recurrence reloads the prefix's
   *  state at every branch start and persists nothing. */
  gdnConvSeqPacked: GPUComputePipeline
  gdnRecurPacked: GPUComputePipeline
  gdnNormOut: GPUComputePipeline       // per-head gated RMSNorm · silu(z)
  qkvFused: GPUComputePipeline       // decode-path fusion: QKV matmul + RoPE + KV append
  qkvFusedSg: GPUComputePipeline | null  // subgroup variant of qkvFused
  qkvFusedSgVec4: GPUComputePipeline | null  // ?vec4qkv=1 vec4-load variant (32-thread)
  qkvFusedTiledSg: GPUComputePipeline | null  // tiled+subgroup variant (input cache, 4 pairs/WG)
  qkvFusedTiled2Sg: GPUComputePipeline | null  // 2-subgroup, 2-pair tile (keeps 64 threads/WG)
  qkvFusedScratch: GPUComputePipeline  // int8-KV variant: writes K,V to scratch f16
  kvQuantizeInt8: GPUComputePipeline   // quantize scratch K,V → int8 pages + f16 scales
  attentionInt8: GPUComputePipeline    // int8-KV variant of paged attention
  attention: GPUComputePipeline
  attentionPrefill: GPUComputePipeline // chunked-prefill causal attention (per-token kv_len)
  /** The same chunked causal attention reading the packed int8 cache. Without
   *  it int8 KV forces per-token prefill, which is unusable on exactly the
   *  long prompts it saves memory for. */
  attentionPrefillInt8: GPUComputePipeline
  /** attention_prefill for a chunk holding several independent branches of
   *  one cached prefix (kev.ts): prefix from the pages, the chunk's own K/V
   *  from the chunk buffers, causal within a branch only. */
  attentionPrefillSeg: GPUComputePipeline
  attentionSg: GPUComputePipeline | null  // subgroup variant; null if `subgroups` feature absent
  // ?splitk=N experiment (measured ~+3% at short context on M2 Max,
  // 2026-07-25; opt-in until a long-context A/B — BENCH.md):
  attentionSplitK: GPUComputePipeline     // split-K partial pass (tree reduction)
  attentionSplitKSg: GPUComputePipeline | null  // split-K partial pass (subgroupAdd)
  attentionCombine: GPUComputePipeline    // merges split-K partials per head
  oProjMatmul: GPUComputePipeline     // int4 matmul, K=3072→3072
  addNorm: GPUComputePipeline
  fusedFfn: GPUComputePipeline        // gate+up+SiLU fused
  fusedFfnTiledSg: GPUComputePipeline | null  // tiled subgroup variant (4 rows/WG)
  // ?fuseprologue=1 experiment (measured −13.7% on M2 Max, 2026-07-25 —
  // falsified there; kept for A/B on other GPUs — BENCH.md):
  fusedFfnPrologue: GPUComputePipeline          // add_norm folded into the FFN's phase 1
  fusedFfnTiledSgPrologue: GPUComputePipeline | null  // same, on the tiled_sg kernel
  siluMul: GPUComputePipeline         // chunked-prefill FFN epilogue: SiLU(gate)·up
  add3Norm: GPUComputePipeline        // 3-way residual merge + norm (layer tail)
  ffnDownMatmul: GPUComputePipeline   // int4 matmul, K=8192→3072
  lmHead: GPUComputePipeline          // int4 matmul f32 output
  argmax: GPUComputePipeline
  argmaxSg: GPUComputePipeline | null // subgroup variant; null if `subgroups` feature absent
  // Temperature / top-p / min-p sampler — dispatched INSTEAD of argmax when
  // the engine is built with `sampling`. Two passes: per-partition
  // online-softmax partials, then one workgroup that merges, thresholds and
  // draws. Compiled always; a greedy engine simply never dispatches it.
  sampleReduce: GPUComputePipeline
  sampleSelect: GPUComputePipeline
  // ── MLX affine dense family (Qwen3.6). Same bindings as the symmetric
  // siblings plus a per-group bias at @binding(5); SCALES_PER_ROW is K/64.
  int4MatmulAffine: GPUComputePipeline
  int4MatmulF32Affine: GPUComputePipeline
  int4MatmulSgAffine: GPUComputePipeline | null
  int4MatmulTiledAffine: GPUComputePipeline | null
  int4MatmulF32SgAffine: GPUComputePipeline | null
  int4MatmulF32TiledAffine: GPUComputePipeline | null
  // Wide-load affine sibling, K%512. Only the HALF width ships: the full vec4
  // body measured slower than narrow loads on the one affine model that can
  // take either (see resolveMatmul). resolveMatmul falls through to the
  // scalar-load affine kernels when the shape does not clear K%512.
  int4MatmulSgVec4hAffine: GPUComputePipeline | null
  int4MatmulTiledVec4hAffine: GPUComputePipeline | null
  int4MatmulF32SgVec4hAffine: GPUComputePipeline | null
  int4MatmulF32TiledVec4hAffine: GPUComputePipeline | null
  // ── 8-bit affine dense twins (kevq8). Same bindings and PODArgs as the
  // int4 scalar/batched-dyn affine pair (K_PACKED = K/4 here, not K/8), so
  // the engine swaps pipelines, not plumbing. Scalar (no subgroups needed),
  // always built: one GEMV + one batched kernel covers every projection.
  int8AffineMatvec: GPUComputePipeline
  int8AffineBatched: GPUComputePipeline
  // ── Sparse MoE block (Qwen3.6). Seven dispatches: router logits, top-k,
  // gate, up, silu_mul, down, combine. moeMatmul folds the expert into grid z.
  moeRouterLogits: GPUComputePipeline
  /** 4-bit sibling — see the entry-point note in moe_router_logits.wgsl. */
  moeRouterLogitsQ4: GPUComputePipeline
  /** Unquantized router (DeepSeek). Its own module: no scales/biases bindings,
   *  so its bind group is four buffers rather than six. */
  moeRouterLogitsF16: GPUComputePipeline
  /** null without subgroups — moe_router_topk.wgsl declares `enable subgroups`,
   *  so the shader module itself fails to create. There is no scalar fallback:
   *  the engine throws for a MoE spec without subgroups rather than silently
   *  running the dense FFN. */
  moeRouterTopk: GPUComputePipeline | null
  moeMatmul: GPUComputePipeline | null
  /** 3-bit sibling of moeMatmul (MLX bits=3 bitstream) — used when the spec's
   *  MoeDims.bits is 3. Same bindings, different unpack. */
  moeMatmulQ3: GPUComputePipeline | null
  /** Wide-load (vec4h) sibling of moeMatmul — 4-bit experts only. Picked per
   *  MATMUL where K % 512 == 0 (?vec4moe=1, opt-in awaiting measurement). */
  moeMatmulWide: GPUComputePipeline | null
  moeCombine: GPUComputePipeline
  /** Expert id → pool slot id through a device-resident map — the optimistic
   *  pooled recorder's hit path (docs/MOE_CHUNK_PLAN.md 2026-08-15). */
  moeSlotTranslate: GPUComputePipeline
  // ── Multi-head latent attention (DeepSeek-V2). Six dispatches replacing the
  // rope/kv_append/attention chain, and the only attention family in the repo
  // that caches something other than K and V: one 512-wide latent plus one
  // 64-wide shared RoPE key per token, 7x less than MHA at these dims.
  //
  // Every dim arrives in a uniform, none from the prelude, so these compile
  // under every spec exactly like the GDN family and only an MLA spec
  // dispatches them.
  mlaQSplit: GPUComputePipeline    // q_proj out → q_nope + half-split-RoPE'd q_pe
  mlaKvWrite: GPUComputePipeline   // kv_a out → RMSNorm'd latent + RoPE'd shared key
  /** ONE pipeline object, dispatched twice per layer with different uniforms:
   *  q_nope → q_lat through kv_b's K half, and o_lat → o_head through its V
   *  half. Two structurally identical pipelines would own two DISTINCT
   *  layout:'auto' layout objects, so a bind group built against one and
   *  dispatched on the other is a validation error — the same reason moeMM is
   *  resolved once in engine-core.ts. The two directions differ only in
   *  {N, K} and in which region of the kv_b buffer is bound. */
  mlaProj: GPUComputePipeline
  mlaScores: GPUComputePipeline    // (q_lat·c_t + q_pe·k_pe_t) * scale, per (position, head)
  mlaCombine: GPUComputePipeline   // softmax in place, then the latent-weighted sum
  mlaNarrow: GPUComputePipeline    // f32 → f16 between mlaCombine's output and mlaProj's input
}

/** Per-layer weight buffers */
export interface LayerWeights {
  qkvWeights: GPUBuffer    // 14.16MB (9216 × 384 u32)
  qkvScales: GPUBuffer     // 1.77MB  (9216 × 96 f16)
  oProjWeights: GPUBuffer  // 4.72MB  (3072 × 384 u32)
  oProjScales: GPUBuffer   // 589KB   (3072 × 96 f16)
  normGamma1: GPUBuffer    // 6.1KB   (3072 f16) — attention norm
  normGamma2: GPUBuffer    // 6.1KB   (3072 f16) — FFN norm
  ffnWeights: GPUBuffer    // 25.17MB (16384 × 384 u32) — gate+up
  ffnScales: GPUBuffer     // 3.15MB  (16384 × 96 f16)
  ffnDownWeights: GPUBuffer // 12.58MB (3072 × 1024 u32)
  ffnDownScales: GPUBuffer  // 1.57MB  (3072 × 256 f16)
  kvPages: GPUBuffer        // 50.53MB per layer (257 pages × 98304 f16)
}


// ============================================================
// Compile
// ============================================================

function createPipelineFor(device: GPUDevice, src: string, entry: string, spec: ModelSpec): GPUComputePipeline {
  const module = device.createShaderModule({ code: withPrelude(src, spec) })
  return device.createComputePipeline({
    layout: 'auto',
    // The entry point IS the kernel's name — carrying it as the label is what
    // lets a bind-group error say WHICH pipeline instead of '?'.
    label: entry,
    compute: { module, entryPoint: entry },
  })
}

function createBuf(device: GPUDevice, size: number, usage: number, label?: string): GPUBuffer {
  return device.createBuffer({
    size: Math.max(size, 4), // WebGPU minimum
    usage: usage | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    label,
  })
}

// Lazy — see weight-loader.ts. Module-scope reads of a WebGPU IDL global
// throw on browsers without WebGPU, before any importer can run.
const storage = (): number => GPUBufferUsage.STORAGE

export function compile(
  device: GPUDevice,
  opts: { subgroups?: boolean } = {},
  spec: ModelSpec = PHI3,
): { pipelines: Pipelines } {
  console.log(`[compiler] Creating pipelines (${spec.id})...`)
  const subgroups = !!opts.subgroups
  if (subgroups) console.log('[compiler] subgroups feature enabled — compiling _sg variants')
  // The matrix-unit kernels are subgroup shaders too: ?sg=0 (which reaches
  // compile as opts.subgroups=false) must disable them, not just the _sg
  // family below. Gating on device.features alone let a bisection arm called
  // "no subgroup shaders" keep running E5/sgmat in chunked prefill.
  const subgroupMatrix = subgroups && device.features.has('chromium-experimental-subgroup-matrix')

  // Bind createPipeline to this spec so the big literal below stays readable.
  const createPipeline = (device: GPUDevice, src: string, entry: string) =>
    createPipelineFor(device, src, entry, spec)
  // Same, for generated int4 variants: the entry name is derived from the opts
  // rather than repeated as a literal.
  const mm = (o: Parameters<typeof int4MatmulWGSL>[0]) =>
    createPipelineFor(device, int4MatmulWGSL(o), int4MatmulEntry(o), spec)

  const pipelines: Pipelines = {
    embedding: createPipeline(device, embeddingSrc, 'embedding'),
    embeddingAffine: createPipeline(device, embeddingAffineSrc, 'embedding_affine'),
    embeddingAffineInt8: createPipeline(device, embeddingAffineInt8Src, 'embedding_affine_int8'),
    rmsNorm: createPipeline(device, rmsNormSrc, 'rms_norm'),
    qkvMatmul: createPipeline(device, int4MatmulWGSL(), 'int4_matmul'),
    int4Matmul: createPipeline(device, int4MatmulWGSL(), 'int4_matmul'),
    int4MatmulSg: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true }), 'int4_matmul_sg') : null,
    int4MatmulTiled: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, rowsPerWG: 4 }), 'int4_matmul_tiled') : null,
    int4MatmulTiled8: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, rowsPerWG: 8 }), 'int4_matmul_tiled8') : null,
    int4MatmulF32Sg: subgroups ? createPipeline(device, int4MatmulWGSL({ outF32: true, subgroups: true }), 'int4_matmul_f32_sg') : null,
    int4MatmulF32Tiled: subgroups ? createPipeline(device, int4MatmulWGSL({ outF32: true, subgroups: true, rowsPerWG: 4 }), 'int4_matmul_f32_tiled') : null,
    int4MatmulF32Tiled8: subgroups ? createPipeline(device, int4MatmulWGSL({ outF32: true, subgroups: true, rowsPerWG: 8 }), 'int4_matmul_f32_tiled8') : null,
    int4MatmulBatchedM4: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, rowsPerWG: 4, m: 4 }), 'int4_matmul_batched_m4') : null,
    int4MatmulBatchedDyn: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, rowsPerWG: 4, mDyn: true }), 'int4_matmul_batched_dyn') : null,
    int4MatmulBatchedDynAffine: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, rowsPerWG: 4, mDyn: true, affine: true }), 'int4_matmul_batched_dyn_affine') : null,
    // v2 (staged dequant, f32-staged): the measured winner — v1 lost to the
    // matvec it was meant to replace. gemm-bench.mjs is the scoreboard.
    int4MatmulTiledM: createPipeline(device, int4MatmulTiledStWGSL(false), 'int4_matmul_tiled_st'),
    int4MatmulTiledMAffine: createPipeline(device, int4MatmulTiledStWGSL(true), 'int4_matmul_tiled_st_affine'),
    int4MatmulSgMat: subgroupMatrix
      ? createPipeline(device, int4MatmulSgE1WGSL(false), 'int4_matmul_sg_e1') : null,
    int4MatmulSgMatAffine: subgroupMatrix
      ? createPipeline(device, int4MatmulSgE1WGSL(true), 'int4_matmul_sg_e1_affine') : null,
    int4MatmulSgE5: subgroupMatrix
      ? createPipeline(device, int4MatmulSgE5WGSL(false), 'int4_matmul_sg_e5') : null,
    int4MatmulSgE5Affine: subgroupMatrix
      ? createPipeline(device, int4MatmulSgE5WGSL(true), 'int4_matmul_sg_e5_affine') : null,
    int4MatmulSgVec4: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, vec4: true }), 'int4_matmul_sg_vec4') : null,
    int4MatmulTiledVec4: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, rowsPerWG: 4, vec4: true }), 'int4_matmul_tiled_vec4') : null,
    int4MatmulF32SgVec4: subgroups ? createPipeline(device, int4MatmulWGSL({ outF32: true, subgroups: true, vec4: true }), 'int4_matmul_f32_sg_vec4') : null,
    int4MatmulF32TiledVec4: subgroups ? createPipeline(device, int4MatmulWGSL({ outF32: true, subgroups: true, rowsPerWG: 4, vec4: true }), 'int4_matmul_f32_tiled_vec4') : null,
    int4MatmulSgVec4h: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, vec4Half: true }), 'int4_matmul_sg_vec4h') : null,
    int4MatmulTiledVec4h: subgroups ? createPipeline(device, int4MatmulWGSL({ subgroups: true, rowsPerWG: 4, vec4Half: true }), 'int4_matmul_tiled_vec4h') : null,
    int4MatmulF32SgVec4h: subgroups ? createPipeline(device, int4MatmulWGSL({ outF32: true, subgroups: true, vec4Half: true }), 'int4_matmul_f32_sg_vec4h') : null,
    int4MatmulF32TiledVec4h: subgroups ? createPipeline(device, int4MatmulWGSL({ outF32: true, subgroups: true, rowsPerWG: 4, vec4Half: true }), 'int4_matmul_f32_tiled_vec4h') : null,
    rope: createPipeline(device, ropeSrc, 'rope_kernel'),
    kvAppend: createPipeline(device, kvAppendSrc, 'kv_append'),
    qkNorm: createPipeline(device, qkNormSrc, 'qk_norm'),
    qkNormRopeAppend: createPipeline(device, qkNormRopeAppendSrc, 'qk_norm_rope_append'),
    gatedQkvSplit: createPipeline(device, gatedQkvSplitSrc, 'gated_qkv_split'),
    attnGate: createPipeline(device, attnGateSrc, 'attn_gate'),
    gdnConv: createPipeline(device, gdnConvSrc, 'gdn_conv'),
    gdnConvSeq: createPipeline(device, gdnConvSeqSrc, 'gdn_conv_seq'),
    gdnConvCommit: createPipeline(device, gdnConvCommitSrc, 'gdn_conv_commit'),
    gdnGates: createPipeline(device, gdnGatesSrc, 'gdn_gates'),
    gdnRecur: createPipeline(device, gdnRecurSrc, 'gdn_recur'),
    gdnConvSeqPacked: createPipeline(device, gdnConvSeqPackedSrc, 'gdn_conv_seq_packed'),
    gdnRecurPacked: createPipeline(device, gdnRecurPackedSrc, 'gdn_recur_packed'),
    gdnNormOut: createPipeline(device, gdnNormOutSrc, 'gdn_norm_out'),
    qkvFused: createPipeline(device, qkvFusedSrc, 'qkv_fused'),
    qkvFusedSg: subgroups ? createPipeline(device, qkvFusedSgSrc, 'qkv_fused_sg') : null,
    qkvFusedSgVec4: subgroups ? createPipeline(device, qkvFusedSgVec4Src, 'qkv_fused_sg_vec4') : null,
    qkvFusedTiledSg: subgroups ? createPipeline(device, qkvFusedTiledSgSrc, 'qkv_fused_tiled_sg') : null,
    qkvFusedTiled2Sg: subgroups ? createPipeline(device, qkvFusedTiled2SgSrc, 'qkv_fused_tiled2sg') : null,
    qkvFusedScratch: createPipeline(device, qkvFusedScratchSrc, 'qkv_fused_scratch'),
    kvQuantizeInt8: createPipeline(device, kvQuantizeInt8Src, 'kv_quantize_int8'),
    attentionInt8: createPipeline(device, attentionInt8Src, 'attention_int8'),
    attention: createPipeline(device, attentionSrc, 'attention'),
    attentionPrefill: createPipeline(device, attentionPrefillSrc, 'attention_prefill'),
    attentionPrefillInt8: createPipeline(device, attentionPrefillInt8Src, 'attention_prefill_int8'),
    attentionPrefillSeg: createPipeline(device, attentionPrefillSegSrc, 'attention_prefill_seg'),
    attentionSg: subgroups ? createPipeline(device, attentionSgSrc, 'attention_sg') : null,
    attentionSplitK: createPipeline(device, attentionSplitkSrc, 'attention_splitk'),
    attentionSplitKSg: subgroups ? createPipeline(device, attentionSplitkSgSrc, 'attention_splitk_sg') : null,
    attentionCombine: createPipeline(device, attentionCombineSrc, 'attention_combine'),
    oProjMatmul: createPipeline(device, int4MatmulWGSL(), 'int4_matmul'),
    addNorm: createPipeline(device, addNormSrc, 'add_norm'),
    fusedFfn: createPipeline(device, activationMulSrc(spec, fusedFfnSrc), 'fused_ffn_kernel'),
    fusedFfnTiledSg: subgroups ? createPipeline(device, activationMulSrc(spec, fusedFfnTiledSgSrc), 'fused_ffn_tiled_sg') : null,
    fusedFfnPrologue: createPipeline(device, activationMulSrc(spec, fusedFfnPrologueSrc), 'fused_ffn_prologue'),
    fusedFfnTiledSgPrologue: subgroups ? createPipeline(device, activationMulSrc(spec, fusedFfnTiledSgPrologueSrc), 'fused_ffn_tiled_sg_prologue') : null,
    siluMul: createPipeline(device, activationMulSrc(spec, siluMulSrc), 'silu_mul'),
    add3Norm: createPipeline(device, add3NormSrc, 'add3_norm'),
    ffnDownMatmul: createPipeline(device, int4MatmulWGSL(), 'int4_matmul'),
    lmHead: createPipeline(device, int4MatmulWGSL({ outF32: true }), 'int4_matmul_f32'),
    argmax: createPipeline(device, argmaxSrc, 'argmax_kernel'),
    argmaxSg: subgroups ? createPipeline(device, argmaxSgSrc, 'argmax_sg') : null,
    sampleReduce: createPipeline(device, samplerSrc, 'sample_reduce'),
    sampleSelect: createPipeline(device, samplerSrc, 'sample_select'),
    // Entry names come from int4MatmulEntry(opts), not literals: these differ
    // from their symmetric siblings by one suffix, and compile() runs on EVERY
    // model's boot path, so a typo here breaks Phi-3 too.
    int4MatmulAffine: mm({ affine: true }),
    int4MatmulF32Affine: mm({ outF32: true, affine: true }),
    int4MatmulSgAffine: subgroups ? mm({ subgroups: true, affine: true }) : null,
    int4MatmulTiledAffine: subgroups ? mm({ subgroups: true, rowsPerWG: 4, affine: true }) : null,
    int4MatmulF32SgAffine: subgroups ? mm({ outF32: true, subgroups: true, affine: true }) : null,
    int4MatmulF32TiledAffine: subgroups ? mm({ outF32: true, subgroups: true, rowsPerWG: 4, affine: true }) : null,
    int4MatmulSgVec4hAffine: subgroups ? mm({ subgroups: true, vec4Half: true, affine: true }) : null,
    int4MatmulTiledVec4hAffine: subgroups ? mm({ subgroups: true, rowsPerWG: 4, vec4Half: true, affine: true }) : null,
    int4MatmulF32SgVec4hAffine: subgroups ? mm({ outF32: true, subgroups: true, vec4Half: true, affine: true }) : null,
    int4MatmulF32TiledVec4hAffine: subgroups ? mm({ outF32: true, subgroups: true, rowsPerWG: 4, vec4Half: true, affine: true }) : null,
    int8AffineMatvec: createPipeline(device, int8AffineMatvecSrc, 'int8_affine_matvec'),
    int8AffineBatched: createPipeline(device, int8AffineBatchedSrc, 'int8_affine_batched'),
    moeRouterLogits: createPipeline(device, moeRouterLogitsSrc, 'moe_router_logits'),
    moeRouterLogitsQ4: createPipeline(device, moeRouterLogitsSrc, 'moe_router_logits_q4'),
    moeRouterLogitsF16: createPipeline(device, moeRouterLogitsF16Src, 'moe_router_logits_f16'),
    moeRouterTopk: subgroups ? createPipeline(device, moeRouterTopkSrc, 'moe_router_topk') : null,
    moeMatmul: subgroups ? mm({ affine: true, moe: true, subgroups: true, rowsPerWG: 4 }) : null,
    moeMatmulQ3: subgroups ? mm({ affine: true, moe: true, subgroups: true, rowsPerWG: 4, q3: true }) : null,
    moeMatmulWide: subgroups ? mm({ affine: true, moe: true, subgroups: true, rowsPerWG: 4, vec4Half: true }) : null,
    moeCombine: createPipeline(device, moeCombineSrc, 'moe_combine'),
    moeSlotTranslate: createPipeline(device, moeSlotTranslateSrc, 'moe_slot_translate'),
    mlaQSplit: createPipeline(device, mlaQSplitSrc, 'mla_q_split'),
    mlaKvWrite: createPipeline(device, mlaKvWriteSrc, 'mla_kv_write'),
    mlaProj: createPipeline(device, mlaProjSrc, 'mla_proj'),
    mlaScores: createPipeline(device, mlaScoresSrc, 'mla_scores'),
    mlaCombine: createPipeline(device, mlaCombineSrc, 'mla_combine'),
    mlaNarrow: createPipeline(device, mlaNarrowSrc, 'mla_narrow'),
  }

  console.log(`[compiler] Done: ${Object.keys(pipelines).length} pipelines`)

  // Activation buffers are NOT allocated here — the engine
  // (src/zero-tvm/engine-core.ts) allocates its own, sized per mode
  // (fused/unfused, f16/int8 KV). compile() returns only the pipelines.
  return { pipelines }
}

/** Allocate per-layer weight buffers */
export function allocateLayerWeights(device: GPUDevice, spec: ModelSpec = PHI3): LayerWeights {
  const f16 = 2
  const S = spec
  return {
    // Weight rows are (out_dim × K/8) u32 words; scales are (out_dim × K/32) f16.
    // K = d for qkv/gate_up, K = qDim for o_proj, K = ffn for down_proj.
    qkvWeights: createBuf(device, S.qkvDim * S.dPacked * 4, storage()),
    qkvScales: createBuf(device, S.qkvDim * S.dScales * f16, storage()),
    oProjWeights: createBuf(device, S.d * (S.qDim / 8) * 4, storage()),
    oProjScales: createBuf(device, S.d * (S.qDim / 32) * f16, storage()),
    normGamma1: createBuf(device, S.d * f16, storage()),
    normGamma2: createBuf(device, S.d * f16, storage()),
    ffnWeights: createBuf(device, 2 * S.ffn * S.dPacked * 4, storage()),
    ffnScales: createBuf(device, 2 * S.ffn * S.dScales * f16, storage()),
    ffnDownWeights: createBuf(device, S.d * (S.ffn / 8) * 4, storage()),
    ffnDownScales: createBuf(device, S.d * (S.ffn / 32) * f16, storage()),
    kvPages: createBuf(device, S.poolPages * S.kvPageStride * f16, storage()),
  }
}
