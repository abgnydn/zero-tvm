/**
 * UNIT TESTS — a pipeline stage owns only its own runtime state.
 *
 * buildDecodeEngine(..., { layerRange }) builds one stage of a split model,
 * but the KV cache, GDN conv/recur buffers and the rewind ring used to be
 * sized for the WHOLE spec: share.ts passed the full spec to allocKVFor and
 * the engine allocated GDN state for every layer, so each machine of a split
 * held the full model's KV (~0.63 GiB f16 at Qwen3.6's 32k budget) and all
 * GDN buffers instead of its slice — the opposite of the memory relief a
 * split exists for. The engine also indexed KV pages by GLOBAL attention
 * ordinal, which would point stage bind groups past a stage-sized array.
 *
 * Verified here against the real helpers and allocators with a fake device
 * (only createBuffer is called). The two-machine token-identity e2e
 * (scripts/split-serve-e2e.mjs) needs weights + signalling and is UNRUN here.
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import {
  allocKVFor, allocKVPages, allocKVPagesInt8,
  stageGdnLayers, stageKvIndex, layerRangeBounds,
} from '../../src/zero-tvm/engine-core.js'
import { QWEN36_35B_A3B, QWEN3_4B } from '../../src/compiler/model-spec.js'

type FakeBuffer = { size: number; label?: string }
function fakeDevice(): { device: GPUDevice; created: FakeBuffer[] } {
  const created: FakeBuffer[] = []
  const device = {
    createBuffer: (desc: { size: number; label?: string }) => {
      const b = { size: desc.size, label: desc.label }
      created.push(b)
      return b
    },
  } as unknown as GPUDevice
  return { device, created }
}

const SAVED_GPU = (globalThis as Record<string, unknown>).GPUBufferUsage
beforeAll(() => {
  ;(globalThis as Record<string, unknown>).GPUBufferUsage = {
    STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, MAP_READ: 16,
  }
})
afterAll(() => {
  if (SAVED_GPU === undefined) delete (globalThis as Record<string, unknown>).GPUBufferUsage
  else (globalThis as Record<string, unknown>).GPUBufferUsage = SAVED_GPU
})

describe('stageKvIndex', () => {
  it('uses global attention ordinals for the whole model (unchanged)', () => {
    const idx = stageKvIndex(QWEN36_35B_A3B)
    expect(idx.filter((i) => i >= 0).length).toBe(10)
    // full-attention layers 3, 7, 11, ... (fullAttnInterval 4)
    expect(idx[3]).toBe(0)
    expect(idx[7]).toBe(1)
    expect(idx[39]).toBe(9)
    expect(idx[0]).toBe(-1)
  })

  it('restarts attention ordinals at zero inside a stage range', () => {
    const idx = stageKvIndex(QWEN36_35B_A3B, { start: 20, end: 40 })
    // attention layers inside [20, 40): 23, 27, 31, 35, 39
    expect(idx[23]).toBe(0)
    expect(idx[27]).toBe(1)
    expect(idx[31]).toBe(2)
    expect(idx[35]).toBe(3)
    expect(idx[39]).toBe(4)
    // layers outside the stage are not addressable by it
    expect(idx[3]).toBe(-1)
    expect(idx[7]).toBe(-1)
    expect(idx[22]).toBe(-1)
    // pure-attention spec: stage of 8 layers owns 8 KV buffers, 0..7
    const pure = stageKvIndex(QWEN3_4B, { start: 4, end: 12 })
    expect(pure.slice(4, 12)).toEqual([0, 1, 2, 3, 4, 5, 6, 7])
    expect(pure[0]).toBe(-1)
  })

  it('rejects ranges outside the model', () => {
    expect(() => layerRangeBounds(QWEN3_4B, { start: -1, end: 4 })).toThrow()
    expect(() => layerRangeBounds(QWEN3_4B, { start: 0, end: 999 })).toThrow()
    expect(() => layerRangeBounds(QWEN3_4B, { start: 4, end: 4 })).toThrow()
  })
})

describe('stageGdnLayers', () => {
  it('returns only GDN layers inside the range', () => {
    const full = stageGdnLayers(QWEN36_35B_A3B)
    expect(full.length).toBe(30)
    expect(full).not.toContain(3)
    const half = stageGdnLayers(QWEN36_35B_A3B, { start: 20, end: 40 })
    expect(half.length).toBe(15)
    expect(half.every((L) => L >= 20 && L < 40)).toBe(true)
    expect(half).not.toContain(23)
  })

  it('is empty for a pure-attention spec', () => {
    expect(stageGdnLayers(QWEN3_4B, { start: 0, end: 8 })).toEqual([])
  })
})

describe('allocKVPages / allocKVPagesInt8 / allocKVFor honour layerRange', () => {
  const spec = QWEN36_35B_A3B
  const pageBytes = spec.poolPages * spec.kvPageStride * 2

  it('f16: whole model allocates 10 attention layers, stage [20,40) allocates 5', () => {
    const a = fakeDevice()
    const full = allocKVPages(a.device, spec)
    expect(full).toHaveLength(10)
    expect(a.created.every((b) => b.size === pageBytes)).toBe(true)

    const b = fakeDevice()
    const stage = allocKVPages(b.device, spec, { start: 20, end: 40 })
    expect(stage).toHaveLength(5)
    expect(b.created.every((buf) => buf.size === pageBytes)).toBe(true)
    expect(b.created.map((buf) => buf.label)).toEqual([
      'kvPages_0', 'kvPages_1', 'kvPages_2', 'kvPages_3', 'kvPages_4',
    ])
  })

  it('int8: both pages and scales shrink to the stage attention count', () => {
    const d = fakeDevice()
    const full = allocKVPagesInt8(d.device, spec)
    expect(full.pages).toHaveLength(10)
    expect(full.scales).toHaveLength(10)

    const e = fakeDevice()
    const stage = allocKVPagesInt8(e.device, spec, { start: 0, end: 20 })
    expect(stage.pages).toHaveLength(5)
    expect(stage.scales).toHaveLength(5)
    expect(e.created).toHaveLength(10)
  })

  it('allocKVFor threads the range through both layouts', () => {
    const range = { start: 20, end: 40 }
    const f16 = fakeDevice()
    expect(allocKVFor(f16.device, spec, { int8KV: false }, range)).toHaveLength(5)
    const i8 = fakeDevice()
    const kv = allocKVFor(i8.device, spec, { int8KV: true }, range) as { pages: FakeBuffer[]; scales: FakeBuffer[] }
    expect(kv.pages).toHaveLength(5)
    expect(kv.scales).toHaveLength(5)
  })

  it('a stage with no attention layers allocates zero KV buffers', () => {
    const d = fakeDevice()
    expect(allocKVPages(d.device, QWEN36_35B_A3B, { start: 0, end: 3 })).toEqual([])
  })
})
