/**
 * UNIT TESTS — derived engine buffer ownership (ZTVM-013).
 *
 * destroy() used to be a hand-maintained list of buffers, and it drifted:
 * specTopkU and the optimistic-recorder / checkpoint buffers were allocated
 * but never destroyed, and readMoeTrace bypassed the post-destroy guard.
 * Ownership is now derived: every engine-owned buffer is registered through
 * the tracked allocators and destroy() drains the set.
 *
 * This builds a REAL engine against a fake WebGPU device (the build path only
 * needs createShaderModule/createComputePipeline/createBindGroup/
 * createBuffer/queue.writeBuffer) and asserts:
 *   - every buffer allocated during build is destroyed exactly once by
 *     destroy() (including the chunk-prefill buffers when chunking is on);
 *   - caller-owned KV pages are NOT destroyed and weights are never touched;
 *   - destroy() is idempotent;
 *   - guarded methods, including readMoeTrace, throw after destroy().
 *
 * The build runs on PHI3 with the scalar variants plus subgroups so the
 * chunked-prefill path (dyn GEMM) is constructed too. Same-filesystem GPU
 * execution is still covered by the kernel/e2e suites; this test pins the
 * ownership invariant headlessly.
 */

import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { allocKVPages, buildDecodeEngine } from '../../src/zero-tvm/engine-core.js'
import { DEEPSEEK_V2_LITE, makeModelSpec, PHI3 } from '../../src/compiler/model-spec.js'
import { SCALAR_VARIANTS } from '../../src/zero-tvm/variants.js'

class FakeBuffer {
  readonly size: number
  readonly usage: number
  readonly label?: string
  destroyCount = 0

  constructor(desc: { size: number; usage?: number; label?: string }) {
    this.size = desc.size
    this.usage = desc.usage ?? 0
    this.label = desc.label
  }

  destroy(): void { this.destroyCount++ }
  mapAsync(): Promise<void> { return Promise.resolve() }
  getMappedRange(): ArrayBuffer { return new ArrayBuffer(this.size) }
  unmap(): void {}
}

/** A weight buffer stub: must never be destroyed by the engine. */
function makeWeightBuf(): GPUBuffer & { destroyCount: number } {
  const b = {
    size: 16,
    destroyCount: 0,
    destroy(): void { b.destroyCount++ },
  }
  return b as unknown as GPUBuffer & { destroyCount: number }
}

const SAVED_USAGE = (globalThis as Record<string, unknown>).GPUBufferUsage
const SAVED_MAP = (globalThis as Record<string, unknown>).GPUMapMode

beforeAll(() => {
  ;(globalThis as Record<string, unknown>).GPUBufferUsage = {
    STORAGE: 1, COPY_SRC: 2, COPY_DST: 4, UNIFORM: 8, MAP_READ: 16, QUERY_RESOLVE: 32,
  }
  ;(globalThis as Record<string, unknown>).GPUMapMode = { READ: 1, WRITE: 2 }
})

afterAll(() => {
  if (SAVED_USAGE === undefined) delete (globalThis as Record<string, unknown>).GPUBufferUsage
  else (globalThis as Record<string, unknown>).GPUBufferUsage = SAVED_USAGE
  if (SAVED_MAP === undefined) delete (globalThis as Record<string, unknown>).GPUMapMode
  else (globalThis as Record<string, unknown>).GPUMapMode = SAVED_MAP
})

interface FakeWrite { buffer: unknown; offset: number; data: unknown; rest: unknown[] }

function fakeDevice(): { device: GPUDevice; created: FakeBuffer[]; writes: FakeWrite[] } {
  const created: FakeBuffer[] = []
  const writes: FakeWrite[] = []
  const queue = {
    writeBuffer(buffer: unknown, offset: number, data: unknown, ...rest: unknown[]): void {
      // Real queue.writeBuffer copies the view's bytes at call time; the engine
      // reuses one scratch element per page entry, so record a snapshot.
      const copy: unknown = data instanceof Int32Array
        ? data.slice()
        : ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice()
          : data
      writes.push({ buffer, offset, data: copy, rest })
    },
    submit(): void {},
    onSubmittedWorkDone(): Promise<void> { return Promise.resolve() },
  }
  const encoder = {
    copyBufferToBuffer(): void {},
    clearBuffer(): void {},
    resolveQuerySet(): void {},
    beginComputePass(): { setPipeline(): void; setBindGroup(): void; dispatchWorkgroups(): void; end(): void } {
      return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }
    },
    finish(): GPUCommandBuffer { return {} as GPUCommandBuffer },
  }
  const device = {
    features: new Set(['shader-f16', 'subgroups']),
    queue,
    createBuffer: (desc: { size: number; usage?: number; label?: string }) => {
      const b = new FakeBuffer(desc)
      created.push(b)
      return b
    },
    createShaderModule: () => ({}),
    createComputePipeline: (desc: { label?: string }) => ({
      label: desc.label,
      getBindGroupLayout: () => ({}),
    }),
    createBindGroup: () => ({}),
    createCommandEncoder: () => encoder,
    createQuerySet: () => ({}),
  } as unknown as GPUDevice
  return { device, created, writes }
}

/** Minimal LoadedWeights: every field a buffer stub, optional blocks absent. */
function fakeWeights(device: GPUDevice, layers: number): { weights: Record<string, unknown>; weightBufs: ReturnType<typeof makeWeightBuf>[] } {
  const weightBufs: ReturnType<typeof makeWeightBuf>[] = []
  const wb = (): GPUBuffer => {
    const b = makeWeightBuf()
    weightBufs.push(b)
    return b
  }
  // A dense MLC layer: any property build reads gets a stub buffer, except the
  // optional blocks (moe/gdn/mla) and the affine-only biases.
  const layer = new Proxy({}, {
    get(target, prop: string | symbol) {
      if (typeof prop !== 'string') return undefined
      if (prop === 'moe' || prop === 'gdn' || prop === 'mla') return undefined
      if (prop.endsWith('Biases')) return undefined
      if (!(prop in target)) (target as Record<string, unknown>)[prop] = wb()
      return (target as Record<string, unknown>)[prop]
    },
  })
  const weights: Record<string, unknown> = {
    device,
    embdWeights: wb(), embdScales: wb(),
    lmHeadWeights: wb(), lmHeadScales: wb(),
    initNormGamma: wb(), finalNormGamma: wb(),
    layers: Array.from({ length: layers }, () => layer),
  }
  return { weights, weightBufs }
}

describe('buildDecodeEngine derived buffer ownership', () => {
  it('destroys every engine-allocated buffer exactly once and leaves caller-owned state alone', async () => {
    const { device, created } = fakeDevice()
    const kv = allocKVPages(device, PHI3)
    const kvCreated = created.slice()
    expect(kvCreated.length).toBe(PHI3.layers)

    const { weights: weightsObj, weightBufs } = fakeWeights(device, PHI3.layers)
    const weights = weightsObj as unknown as Parameters<typeof buildDecodeEngine>[1]
    const before = created.length

    const engine = await buildDecodeEngine(device, weights, kv, {
      spec: PHI3,
      variants: { ...SCALAR_VARIANTS, subgroups: true },
      fused: false,
      chunkGemm: 'matvec',
    })

    const engineBuffers = created.slice(before)
    expect(engineBuffers.length).toBeGreaterThan(0)
    // Chunked prefill really was constructed (dyn GEMM available with
    // subgroups:true), so its CB/cU buffers are part of the ownership set.
    expect(engineBuffers.some((b) => b.label === 'c.inputIds')).toBe(true)
    expect(engineBuffers.some((b) => b.label === 'c.residual')).toBe(true)
    // Nothing destroyed yet.
    expect(engineBuffers.every((b) => b.destroyCount === 0)).toBe(true)

    engine.destroy()
    expect(engineBuffers.every((b) => b.destroyCount === 1)).toBe(true)
    // Caller-owned KV pages and weights must survive.
    expect(kvCreated.every((b) => b.destroyCount === 0)).toBe(true)
    expect(weightBufs.every((b) => b.destroyCount === 0)).toBe(true)

    // Idempotent.
    engine.destroy()
    expect(engineBuffers.every((b) => b.destroyCount === 1)).toBe(true)
  })

  it('destroys lazily allocated logits/hidden readback buffers created after build', async () => {
    const { device, created } = fakeDevice()
    const kv = allocKVPages(device, PHI3)
    const { weights } = fakeWeights(device, PHI3.layers)
    const engine = await buildDecodeEngine(
      device,
      weights as unknown as Parameters<typeof buildDecodeEngine>[1],
      kv,
      { spec: PHI3, variants: SCALAR_VARIANTS, fused: false, chunkGemm: 'matvec' },
    )
    // Neither lazy readback exists after build; each is allocated on first use.
    expect(created.some((b) => b.label === 'logitsReadback')).toBe(false)
    expect(created.some((b) => b.label === 'hiddenReadback')).toBe(false)
    const before = created.length

    await engine.forwardLogits([1])
    await engine.forwardEmbedding([1])

    const lazy = created.slice(before)
    const lazyLabels = lazy.map((b) => b.label)
    expect(lazyLabels).toContain('logitsReadback')
    expect(lazyLabels).toContain('hiddenReadback')
    // Lazy buffers belong to the engine's ownership set, not the caller's.
    expect(lazy.every((b) => b.destroyCount === 0)).toBe(true)

    engine.destroy()
    expect(lazy.every((b) => b.destroyCount === 1)).toBe(true)
    expect(() => engine.forwardLogits([1])).toThrow(/destroyed/)
  })

  it('guarded methods including readMoeTrace throw after destroy()', async () => {
    const { device } = fakeDevice()
    const kv = allocKVPages(device, PHI3)
    const { weights } = fakeWeights(device, PHI3.layers)
    const engine = await buildDecodeEngine(
      device,
      weights as unknown as Parameters<typeof buildDecodeEngine>[1],
      kv,
      { spec: PHI3, variants: SCALAR_VARIANTS, fused: false, chunkGemm: 'matvec' },
    )

    engine.destroy()
    expect(() => engine.forwardLogits([1])).toThrow(/destroyed/)
    expect(() => engine.readMoeTrace()).toThrow(/destroyed/)
    expect(() => engine.generate([1], 0, 1, () => {})).toThrow(/destroyed/)
    expect(() => engine.readPageTable()).toThrow(/destroyed/)
  })

  it('sizes pageValues by poolPages while maxContext stays maxPages × pageSize', async () => {
    const spec = makeModelSpec({ ...PHI3, poolPages: PHI3.maxPages + 43 })
    const { device, created } = fakeDevice()
    const kv = allocKVPages(device, spec)
    const { weights } = fakeWeights(device, spec.layers)
    const engine = await buildDecodeEngine(
      device,
      weights as unknown as Parameters<typeof buildDecodeEngine>[1],
      kv,
      { spec, variants: SCALAR_VARIANTS, fused: false, chunkGemm: 'matvec' },
    )

    const pageValues = created.find((b) => b.label === 'pageValues')
    expect(pageValues?.size).toBe(spec.poolPages * 4)
    // Physical capacity is larger; the sequence ceiling is NOT.
    expect(engine.maxContext).toBe(PHI3.maxPages * PHI3.pageSize)
    // setPageTable validates against the physical table, not maxPages, and
    // only accepts a permutation of the pool's columns.
    expect(() => engine.setPageTable(new Int32Array(PHI3.maxPages)))
      .toThrow(new RegExp(`${spec.poolPages} entries`))
    const ident = Int32Array.from({ length: spec.poolPages }, (_, i) => i)
    expect(() => engine.setPageTable(ident)).not.toThrow()
    engine.destroy()
  })

  it('maps pages lazily from the pool: one 4-byte table entry per new page, no identity fill', async () => {
    const spec = makeModelSpec({ ...PHI3, poolPages: PHI3.maxPages + 43 })
    const { device, created, writes } = fakeDevice()
    const kv = allocKVPages(device, spec)
    const { weights } = fakeWeights(device, spec.layers)
    const engine = await buildDecodeEngine(
      device,
      weights as unknown as Parameters<typeof buildDecodeEngine>[1],
      kv,
      { spec, variants: SCALAR_VARIANTS, fused: false, chunkGemm: 'matvec' },
    )
    const pageValues = created.find((b) => b.label === 'pageValues')!
    const tableWrites = () => writes
      .filter((w) => w.buffer === pageValues)
      .map((w) => ({ offset: w.offset, value: (w.data as Int32Array)[0], bytes: (w.data as Int32Array).byteLength }))

    // Lazy: building the engine no longer fills the table with the identity.
    expect(tableWrites()).toEqual([])

    // Position 0 maps page 0 → column 0 (ascending default): one entry, 4 bytes.
    await engine.forwardLogits([1])
    expect(tableWrites()).toEqual([{ offset: 0, value: 0, bytes: 4 }])

    // Replaying page 0 writes nothing; token 16 (first of page 1) appends one entry.
    await engine.forwardLogits(Array.from({ length: 17 }, () => 1))
    expect(tableWrites()).toEqual([
      { offset: 0, value: 0, bytes: 4 },
      { offset: 4, value: 1, bytes: 4 },
    ])
    engine.destroy()
  })

  it('pageColumnOrder descending maps page 0 to the highest pool column', async () => {
    const spec = makeModelSpec({ ...PHI3, poolPages: PHI3.maxPages + 43 })
    const { device, created, writes } = fakeDevice()
    const kv = allocKVPages(device, spec)
    const { weights } = fakeWeights(device, spec.layers)
    const engine = await buildDecodeEngine(
      device,
      weights as unknown as Parameters<typeof buildDecodeEngine>[1],
      kv,
      { spec, variants: SCALAR_VARIANTS, fused: false, chunkGemm: 'matvec', pageColumnOrder: 'descending' },
    )
    const pageValues = created.find((b) => b.label === 'pageValues')!
    await engine.forwardLogits([1, 2]) // both positions live on logical page 0
    const tw = writes.filter((w) => w.buffer === pageValues)
    expect(tw).toHaveLength(1)
    expect(tw[0].offset).toBe(0)
    expect((tw[0].data as Int32Array)[0]).toBe(spec.poolPages - 1)

    // The readback seam returns one entry per physical pool column.
    const table = await engine.readPageTable()
    expect(table).toBeInstanceOf(Int32Array)
    expect(table.length).toBe(spec.poolPages)
    engine.destroy()
  })

  it('setPageTable adopts a permutation only once, before any page is mapped', async () => {
    const { device } = fakeDevice()
    const kv = allocKVPages(device, PHI3)
    const { weights } = fakeWeights(device, PHI3.layers)
    const mk = () => buildDecodeEngine(
      device,
      weights as unknown as Parameters<typeof buildDecodeEngine>[1],
      kv,
      { spec: PHI3, variants: SCALAR_VARIANTS, fused: false, chunkGemm: 'matvec' },
    )
    const ident = () => Int32Array.from({ length: PHI3.poolPages }, (_, i) => i)

    const e1 = await mk()
    expect(() => e1.setPageTable(ident())).not.toThrow()
    expect(() => e1.setPageTable(ident())).toThrow(/already mapped/)
    e1.destroy()

    const e2 = await mk()
    expect(() => e2.setPageTable(new Int32Array(PHI3.poolPages).fill(0))).toThrow(/more than once/)
    expect(() => e2.setPageTable(ident())).not.toThrow() // a rejected table consumed nothing
    e2.destroy()
  })

  it('refuses a page-column pool request for MLA (flat cache until Phase 4)', async () => {
    const { device } = fakeDevice()
    const kv = allocKVPages(device, DEEPSEEK_V2_LITE)
    const { weights } = fakeWeights(device, DEEPSEEK_V2_LITE.layers)
    await expect(buildDecodeEngine(
      device,
      weights as unknown as Parameters<typeof buildDecodeEngine>[1],
      kv,
      { spec: DEEPSEEK_V2_LITE, variants: SCALAR_VARIANTS, fused: false, pageColumnOrder: 'descending' },
    )).rejects.toThrow(/MLA|Phase 4/)
  })
})
