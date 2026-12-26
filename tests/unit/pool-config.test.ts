/**
 * UNIT TESTS — poolConfigFor: the KV pool config must describe the engine that
 * actually runs. Regression: agent-host hardcoded int8KV: false while
 * parseVariantFlags defaults ?kv8 ON, so the default agent-host engine ran an
 * int8 cache under a fingerprint that claimed f16.
 */

import { describe, expect, it } from 'vitest'
import { poolConfigFor, poolFingerprint, type PoolConfig } from '../../src/zero-tvm/kv-pool.js'
import { parseVariantFlags } from '../../src/zero-tvm/variants.js'
import { specForParam } from '../../src/zero-tvm/model-registry.js'
import { DEEPSEEK_V2_LITE } from '../../src/compiler/model-spec.js'

const ADAPTER = { vendor: 'browser', architecture: 'webgpu' }
const FLAGS = parseVariantFlags('', { hasSubgroupsFeature: true, sgSizeOk: true })

describe('poolConfigFor — pool fingerprint mirrors the running engine', () => {
  it('default flags (?kv8 defaults ON) produce an int8KV pool config, not f16', () => {
    const spec = specForParam('qwen38')
    expect(FLAGS.int8KV).toBe(true)
    const cfg = poolConfigFor(spec, FLAGS, { fused: false, adapter: ADAPTER })
    expect(cfg.int8KV).toBe(true)
    expect(cfg.variants).toBe(FLAGS)
    expect(cfg.weightRevision).toBe(spec.hfRepo)
    expect(cfg.fused).toBe(false)
    expect(cfg.adapter).toEqual(ADAPTER)
    expect(cfg.prefillPath).toBe('chunked')
  })

  it('?kv8=0 flips the config to f16 and the fingerprint away from int8', () => {
    const spec = specForParam('qwen38')
    const off = parseVariantFlags('?kv8=0', { hasSubgroupsFeature: true, sgSizeOk: true })
    const onCfg = poolConfigFor(spec, FLAGS, { fused: false, adapter: ADAPTER })
    const offCfg = poolConfigFor(spec, off, { fused: false, adapter: ADAPTER })
    expect(off.int8KV).toBe(false)
    expect(offCfg.int8KV).toBe(false)
    expect(poolFingerprint(offCfg)).not.toBe(poolFingerprint(onCfg))
  })

  it('flagship MoE is chunked under subgroups; MLA stays per-token and f16', () => {
    // Absent ?model= boots the flagship Qwen3.6-35B-A3B MoE. MoE chunking has
    // been enabled since 2026-08-13; the old !spec.moe expression labelled it
    // per-token while the engine actually chunks.
    const moe = specForParam(null)
    expect(moe.moe).toBeTruthy()
    expect(poolConfigFor(moe, FLAGS, { fused: false, adapter: ADAPTER }).prefillPath).toBe('chunked')
    const noSg = parseVariantFlags('', { hasSubgroupsFeature: false, sgSizeOk: false })
    expect(poolConfigFor(moe, noSg, { fused: false, adapter: ADAPTER }).prefillPath).toBe('per-token')
    const mlaCfg = poolConfigFor(DEEPSEEK_V2_LITE, FLAGS, { fused: false, adapter: ADAPTER })
    expect(mlaCfg.int8KV).toBe(false)
    expect(mlaCfg.prefillPath).toBe('per-token')
  })

  it('explicit prefillPath override is recorded and changes the fingerprint', () => {
    const spec = specForParam(null)
    const auto = poolConfigFor(spec, FLAGS, { fused: false, adapter: ADAPTER })
    const forced = poolConfigFor(spec, FLAGS, {
      fused: false, adapter: ADAPTER, prefillPath: 'per-token',
    })
    expect(forced.prefillPath).toBe('per-token')
    expect(poolFingerprint(forced)).not.toBe(poolFingerprint(auto))
  })

  it('an int8KV lie in the config changes the fingerprint', () => {
    const spec = specForParam('qwen38')
    const good = poolConfigFor(spec, FLAGS, { fused: false, adapter: ADAPTER })
    const lie: PoolConfig = { ...good, int8KV: false }
    expect(poolFingerprint(lie)).not.toBe(poolFingerprint(good))
  })
})
