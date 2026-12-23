/**
 * UNIT TESTS — pool capacity vs per-sequence ceiling (PAGING_PLAN §3.1).
 *
 * `maxPages` used to mean both "pages each layer's KV buffer holds" and
 * "longest sequence". Those are two different ceilings once page-columns are
 * shared between conversations: `maxContext = maxPages × pageSize` bounds ONE
 * sequence's logical pages, while `poolPages >= maxPages` bounds the physical
 * buffers and the page table. This pins the split:
 *   - poolPages defaults to maxPages for every shipped spec;
 *   - maxContext never follows poolPages;
 *   - the allocators size buffers by poolPages;
 *   - specWithCtx moves poolPages with maxPages for default specs, preserves
 *     an explicitly larger pool, and widens it if the new ceiling exceeds it;
 *   - MLA (no page table, Phase 4) refuses a pool larger than maxPages.
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { makeModelSpec, PHI3, QWEN35_4B, DEEPSEEK_V2_LITE } from '../../src/compiler/model-spec.js'
import { specWithCtx, SHIPPED_MODELS } from '../../src/zero-tvm/model-registry.js'
import { allocKVPages, allocKVPagesInt8 } from '../../src/zero-tvm/engine-core.js'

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

describe('poolPages vs maxPages / maxContext', () => {
  it('every shipped spec has poolPages >= maxPages and maxContext === maxPages × pageSize', () => {
    for (const { param, spec } of SHIPPED_MODELS) {
      expect(spec.poolPages, param || '(default)').toBeGreaterThanOrEqual(spec.maxPages)
      expect(spec.maxContext, param || '(default)').toBe(spec.maxPages * spec.pageSize)
      expect(spec.poolPages, param || '(default)').toBe(spec.maxPages)
    }
  })

  it('makeModelSpec accepts a larger pool without changing the sequence ceiling', () => {
    const spec = makeModelSpec({ ...PHI3, poolPages: PHI3.maxPages + 43 })
    expect(spec.maxPages).toBe(PHI3.maxPages)
    expect(spec.poolPages).toBe(PHI3.maxPages + 43)
    expect(spec.maxContext).toBe(PHI3.maxPages * PHI3.pageSize)
    expect(spec.maxContext).not.toBe(spec.poolPages * PHI3.pageSize)
  })

  it('rejects a pool smaller than maxPages or non-integer', () => {
    expect(() => makeModelSpec({ ...PHI3, poolPages: PHI3.maxPages - 1 }))
      .toThrow(/poolPages/)
    expect(() => makeModelSpec({ ...PHI3, poolPages: PHI3.maxPages + 0.5 }))
      .toThrow(/poolPages/)
    expect(() => makeModelSpec({ ...PHI3, poolPages: 0 })).toThrow(/poolPages/)
  })

  it('rejects a pooled MLA spec: MLA has no page table', () => {
    expect(() => makeModelSpec({ ...DEEPSEEK_V2_LITE, poolPages: DEEPSEEK_V2_LITE.maxPages + 1 }))
      .toThrow(/MLA/)
    const spec = makeModelSpec({ ...DEEPSEEK_V2_LITE })
    expect(spec.poolPages).toBe(spec.maxPages)
  })

  it('f16 and int8 allocators size per-layer buffers by poolPages', () => {
    const spec = makeModelSpec({ ...PHI3, poolPages: PHI3.maxPages + 7 })
    const f = fakeDevice()
    const f16 = allocKVPages(f.device, spec)
    expect(f16).toHaveLength(PHI3.layers)
    expect(f.created.every((b) => b.size === spec.poolPages * spec.kvPageStride * 2)).toBe(true)

    const i = fakeDevice()
    const i8 = allocKVPagesInt8(i.device, spec)
    expect(i8.pages).toHaveLength(PHI3.layers)
    expect(i8.pages.every((b) => (b as unknown as FakeBuffer).size === spec.poolPages * spec.kvI8PageWords * 4)).toBe(true)
    expect(i8.scales.every((b) => (b as unknown as FakeBuffer).size === spec.poolPages * spec.kvScalesPerPage * 2)).toBe(true)
  })

  it('specWithCtx moves poolPages with maxPages for default specs', () => {
    const s = specWithCtx(PHI3, 1000)
    expect(s.maxPages).toBe(63)
    expect(s.maxContext).toBe(1008)
    expect(s.poolPages).toBe(63)
  })

  it('specWithCtx preserves an explicitly larger pool and widens it past a larger ceiling', () => {
    const pooled = makeModelSpec({ ...QWEN35_4B, poolPages: QWEN35_4B.maxPages + 52 })
    const shrunk = specWithCtx(pooled, 1000)
    expect(shrunk.maxPages).toBe(63)
    expect(shrunk.poolPages).toBe(pooled.poolPages)
    const grown = specWithCtx(pooled, 262144)
    expect(grown.maxPages).toBe(16384)
    expect(grown.poolPages).toBeGreaterThanOrEqual(grown.maxPages)
    expect(grown.poolPages).toBe(16384)
  })
})
