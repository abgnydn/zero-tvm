/**
 * KV cache layout / engine-mode decisions that affect the KV pool fingerprint.
 * Extracted so pure config builders (poolConfigFor in kv-pool.ts) and unit
 * tests can use the same decision as the engine without importing the WebGPU
 * module scope.
 *
 * VariantFlags.int8KV is the single source (parsed from ?kv8, DEFAULT ON).
 * DecodeEngineOptions no longer carries a separate int8KV knob. MLA is excluded
 * either way — it caches a latent rather than per-head K/V and has no int8 path.
 */
export function resolveInt8Mode(
  variants: { int8KV?: boolean },
  spec: { mla?: unknown },
): boolean {
  if (spec.mla) return false
  return variants.int8KV ?? false
}

/**
 * Fused QKV+RoPE+append engine mode. qkNorm specs and MLX-affine checkpoints
 * use the unfused path: qkv_fused folds RoPE+append with no per-head norm hook,
 * and dequantises symmetric group-32 inline. Same rule as lib/index.ts boot.
 */
export function resolveFusedMode(spec: { qkNorm: boolean; weightFormat?: string }): boolean {
  return !spec.qkNorm && spec.weightFormat !== 'mlx-safetensors'
}
