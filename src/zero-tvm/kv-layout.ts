/**
 * KV cache layout decision — the ONE place that decides whether an engine runs
 * an int8 KV cache. Extracted from engine-core.ts so pure config builders
 * (poolConfigFor in kv-pool.ts) and unit tests can use the decision without
 * importing the engine's WebGPU module scope.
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
