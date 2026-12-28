/**
 * KV pool prefill-path fingerprint must match the engine's chunk gate.
 *
 * Contract (kv-pool.ts): "Chunked and per-token are not bit-equal." A label
 * mismatch stores/restores K/V under the wrong path identity — self-consistent
 * save+restore hides it, but a session that changes the path (e.g. --chunk 0
 * vs default) restores per-token bytes as chunked (or vice versa). The
 * numeric divergence is contract-stated; this test proves the LABEL mismatch
 * with real imported specs and the real poolConfigFor helper (no GPU).
 *
 * Bug witness: agent-native.mjs used to hand-roll
 *   `!spec.moe && variants.subgroups ? 'chunked' : 'per-token'`
 * which disagrees with the engine gate (engine-core.ts: chunked when
 * !partial && !mla && pooledChunkOK && (chunkedPrefill ?? true) && dynReady,
 * where dynReady == variants.subgroups via compile()). It mislabeled MoE
 * non-MLA specs as per-token and ignored the --chunk 0 opt-out.
 */

import { readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { poolConfigFor } from '../../src/zero-tvm/kv-pool.ts'
import {
  DEEPSEEK_V2_LITE,
  LLAMA_3_2_1B_INSTRUCT_4BIT,
  QWEN36_35B_A3B,
  QWEN3_30B_A3B_4BIT,
} from '../../src/compiler/model-spec.ts'
import type { VariantFlags } from '../../src/zero-tvm/variants.ts'

const HERE = dirname(fileURLToPath(import.meta.url))
const ROOT = resolve(HERE, '../..')

const on = { subgroups: true, int8KV: false } as unknown as VariantFlags
const off = { subgroups: false, int8KV: false } as unknown as VariantFlags
const adapter = { vendor: 'dawn-node', architecture: 'native' as const }

describe('poolConfigFor prefillPath (real specs)', () => {
  it('dense non-MLA + subgroups => chunked (engine default)', () => {
    expect(poolConfigFor(LLAMA_3_2_1B_INSTRUCT_4BIT, on, { fused: false, adapter }).prefillPath).toBe('chunked')
  })

  it('dense non-MLA without subgroups/dynReady => per-token', () => {
    expect(poolConfigFor(LLAMA_3_2_1B_INSTRUCT_4BIT, off, { fused: false, adapter }).prefillPath).toBe('per-token')
  })

  it('MLA excluded => per-token even with subgroups', () => {
    expect(poolConfigFor(DEEPSEEK_V2_LITE, on, { fused: false, adapter }).prefillPath).toBe('per-token')
  })

  it('MoE non-MLA + subgroups => chunked (engine chunks MoE; not per-token)', () => {
    // This is the case the old agent-native formula got wrong: it used
    // !spec.moe && variants.subgroups, which returns per-token for MoE.
    expect(QWEN36_35B_A3B.moe).toBeTruthy()
    expect((QWEN36_35B_A3B as { mla?: unknown }).mla).toBeFalsy()
    expect(poolConfigFor(QWEN36_35B_A3B, on, { fused: false, adapter }).prefillPath).toBe('chunked')
    expect(poolConfigFor(QWEN3_30B_A3B_4BIT, on, { fused: false, adapter }).prefillPath).toBe('chunked')

    // Bug witness (old agent-native formula): mislabeled MoE as per-token.
    const oldAgentNative = (spec: { moe?: unknown }, v: { subgroups: boolean }) =>
      !spec.moe && v.subgroups ? 'chunked' : 'per-token'
    expect(oldAgentNative(QWEN36_35B_A3B, on)).toBe('per-token') // wrong
    expect(oldAgentNative(QWEN3_30B_A3B_4BIT, on)).toBe('per-token') // wrong
  })

  it('explicit prefillPath override wins (chunkedPrefill false / pooling opt-out)', () => {
    expect(poolConfigFor(LLAMA_3_2_1B_INSTRUCT_4BIT, on, { fused: false, adapter, prefillPath: 'per-token' }).prefillPath).toBe('per-token')
  })
})

describe('agent-native uses the canonical pool config (no hand-rolled formula)', () => {
  it('delegates to S.poolConfigFor and does not carry the stale moe formula', () => {
    const src = readFileSync(resolve(ROOT, 'scripts/agent-native.mjs'), 'utf8')
    expect(src).toContain('S.poolConfigFor(spec, variants,')
    expect(src).not.toContain('!spec.moe && variants.subgroups')
    // --chunk 0 / pooling must force per-token label.
    expect(src).toMatch(/!CHUNK\s*\|\|\s*EXPERTS/)
  })
})
