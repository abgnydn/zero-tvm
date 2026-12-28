/**
 * KV pool fingerprint must record the engine's ACTUAL fused mode.
 *
 * lib/index.ts (createEngineRaw) chooses fused = !qkNorm && weightFormat !==
 * 'mlx-safetensors'. agent-native used to hardcode fused:false in its pool
 * config, so a fused-engine run (e.g. PHI3) would be fingerprinted as
 * unfused — a label mismatch on the same contract that makes prefillPath
 * sensitive (kv-pool.ts: "Chunked and per-token are not bit-equal"; fused is
 * part of the pool identity). Numeric KV divergence is not re-measured here
 * (no GPU); this pins the label/identity mismatch.
 */
import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { poolConfigFor } from '../../src/zero-tvm/kv-pool.ts'
import { resolveFusedMode } from '../../src/zero-tvm/kv-layout.ts'
import { PHI3, LLAMA_3_2_1B_INSTRUCT_4BIT, QWEN36_35B_A3B } from '../../src/compiler/model-spec.ts'
import type { VariantFlags } from '../../src/zero-tvm/variants.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '../..')
const v = { subgroups: true, int8KV: false } as unknown as VariantFlags
const adapter = { vendor: 'dawn-node', architecture: 'native' as const }

describe('fused pool identity matches the real engine mode', () => {
  it('resolveFusedMode matches the engine rule for real specs', () => {
    expect(resolveFusedMode(PHI3)).toBe(true) // qkNorm false, MLC => fused engine
    expect(resolveFusedMode(LLAMA_3_2_1B_INSTRUCT_4BIT)).toBe(false) // MLX safetensors => unfused
    expect(resolveFusedMode(QWEN36_35B_A3B)).toBe(false) // qkNorm => unfused
  })

  it('poolConfigFor carries the actual fused mode (label identity)', () => {
    const fused = poolConfigFor(PHI3, v, { fused: resolveFusedMode(PHI3), adapter })
    const unfused = poolConfigFor(PHI3, v, { fused: false, adapter })
    expect(fused.fused).toBe(true)
    expect(unfused.fused).toBe(false)
    // same spec, different fused label => different pool identity (the bug).
    expect(fused.fused).not.toBe(unfused.fused)
  })

  it('agent-native uses the real fused value, not a hardcoded false', () => {
    const src = readFileSync(resolve(ROOT, 'scripts/agent-native.mjs'), 'utf8')
    expect(src).toMatch(/const \{[^}]*\bfused\b[^}]*\} = await createEngineRaw\(/)
    expect(src).not.toMatch(/poolConfigFor\(spec, variants,\s*\{\s*\/\/[^\n]*\n\s*fused:\s*false/)
    expect(src).not.toMatch(/poolConfigFor\(spec, variants,\s*\{\s*fused:\s*false/)
  })
})
