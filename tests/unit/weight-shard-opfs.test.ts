/**
 * Torn/truncated MLC shard in OPFS must be repaired by refetch, not reused.
 *
 * Real loadWeights() (no logic copy): fake GPUBufferUsage + fake device +
 * scripted fetch + fake OPFS. The manifest carries real byteOffset/nbytes
 * ranges, so the required shard length is max(byteOffset+nbytes) — the same
 * contract cache-probe.ts enforces and uploadRecord slices by.
 *
 * Red on the unfixed loader: Tier 1 OPFS returns cached bytes with no size
 * check, uploadRecord slices past the end (RangeError), mapLimited retries
 * and reads the same torn OPFS entry again, and no network shard fetch ever
 * happens. The catch then misreports "safely cached (OPFS)".
 *
 * Green: a short/truncated cached shard is treated as unusable; the loader
 * falls through to the network, uploads the full shard, and overwrites the
 * torn OPFS entry. A valid cached shard is still a zero-network hit.
 *
 * Not claimed: same-length corruption detection (hashes would be needed).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { loadWeights, opfsKey } from '../../src/zero-tvm/weight-loader.ts'
import { opfsDirFor } from '../../src/zero-tvm/model-registry.ts'
import type { ModelSpec } from '../../src/compiler/model-spec.js'

const LIMIT = 1024
const SHARD = 'shard-limit.bin'
const HF_PREFIX = 'https://huggingface.co/test/limit-test/resolve/main/'

const testSpec = {
  id: 'limit-test',
  hfRepo: 'test/limit-test',
  manifestName: 'ndarray-cache.json',
  weightFormat: 'mlc',
  layers: 1,
  layerKinds: ['attn'],
  paramNaming: {
    embedWeight: ['model.embed_tokens.weight'],
    embedScale: ['model.embed_tokens.scale'],
    lmHeadWeight: ['model.lm_head.weight'],
    lmHeadScale: ['model.lm_head.scale'],
    finalNorm: ['model.final_norm.weight'],
    layer: () => ({
      norm1: ['l0.input_layernorm.weight'],
      norm2: ['l0.post_attention_layernorm.weight'],
      ffnWeight: ['l0.gate_up.weight'],
      ffnScale: ['l0.gate_up.scale'],
      ffnDownWeight: ['l0.down_proj.weight'],
      ffnDownScale: ['l0.down_proj.scale'],
      qkvWeight: ['l0.qkv.weight'],
      qkvScale: ['l0.qkv.scale'],
      oProjWeight: ['l0.o_proj.weight'],
      oProjScale: ['l0.o_proj.scale'],
    }),
  },
} as unknown as ModelSpec

const enc = (o: unknown): Uint8Array<ArrayBuffer> =>
  new TextEncoder().encode(JSON.stringify(o)) as Uint8Array<ArrayBuffer>
const shardBytes = (len: number) => {
  const b = new Uint8Array(len)
  for (let i = 0; i < len; i++) b[i] = i % 251
  return b
}

function fakeDevice() {
  const creates: Array<{ size: number; label: string | undefined }> = []
  const writes: Array<{ label: string | undefined; bytes: number; data: Uint8Array }> = []
  const device = {
    limits: { maxStorageBufferBindingSize: LIMIT, maxBufferSize: LIMIT },
    createBuffer(desc: { size: number; label?: string }) {
      creates.push({ size: desc.size, label: desc.label })
      return { label: desc.label, destroy() {} }
    },
    createCommandEncoder() {
      return { finish: () => ({}), copyBufferToBuffer() {} }
    },
    queue: {
      writeBuffer(buf: { label?: string }, _offset: number, data: ArrayBufferView) {
        const bytes = new Uint8Array(data.byteLength)
        bytes.set(new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength))
        writes.push({ label: buf.label, bytes: data.byteLength, data: bytes })
      },
      submit(_list: unknown[]) {},
    },
  }
  return { device: device as unknown as GPUDevice, creates, writes }
}

function validManifest() {
  const names: Array<[string, number, string, string]> = [
    ['model.embed_tokens.weight', 512, 'float32', 'f32-to-bf16'],
    ['model.embed_tokens.scale', 64, 'float16', 'float16'],
    ['l0.input_layernorm.weight', 64, 'float16', 'float16'],
    ['model.lm_head.weight', 64, 'float16', 'float16'],
    ['model.lm_head.scale', 64, 'float16', 'float16'],
    ['model.final_norm.weight', 64, 'float16', 'float16'],
    ['l0.post_attention_layernorm.weight', 64, 'float16', 'float16'],
    ['l0.gate_up.weight', 64, 'float16', 'float16'],
    ['l0.gate_up.scale', 64, 'float16', 'float16'],
    ['l0.down_proj.weight', 64, 'float16', 'float16'],
    ['l0.down_proj.scale', 64, 'float16', 'float16'],
    ['l0.qkv.weight', 64, 'float16', 'float16'],
    ['l0.qkv.scale', 64, 'float16', 'float16'],
    ['l0.o_proj.weight', 64, 'float16', 'float16'],
    ['l0.o_proj.scale', 64, 'float16', 'float16'],
  ]
  let off = 0
  const flat: unknown[] = []
  const grouped: unknown[] = []
  names.forEach(([name, nbytes, dtype, format], i) => {
    if (off % 2 !== 0) off++
    const rec = { name, shape: [1, nbytes], dtype, format, dataPath: SHARD, byteOffset: off, nbytes }
    off += nbytes
    ;(i < 7 ? flat : grouped).push(rec)
  })
  return {
    manifest: enc({
      records: [
        ...flat,
        { dataPath: SHARD, format: 'float16', byteOffset: 0, nbytes: off, records: grouped },
      ],
    }),
    shard: shardBytes(off),
    total: off,
  }
}

type Files = Map<string, Uint8Array>

function fileHandleFor(files: Files, name: string) {
  return {
    kind: 'file' as const,
    async getFile() {
      const data = files.get(name) ?? new Uint8Array(0)
      return {
        size: data.byteLength,
        async arrayBuffer() { return data.slice().buffer },
        slice: (a: number, b?: number) => ({ arrayBuffer: async () => data.slice(a, b).buffer }),
      }
    },
    async createWritable() {
      let staged: Uint8Array | null = null
      return {
        async write(d: unknown) { staged = d instanceof Uint8Array ? d.slice() : new Uint8Array(d as ArrayBuffer) },
        async close() { if (staged) files.set(name, staged) },
      }
    },
  }
}

function dirHandleFor(files: Files) {
  return {
    kind: 'directory' as const,
    async getFileHandle(name: string, opts?: { create?: boolean }) {
      if (!files.has(name)) {
        if (!opts?.create) throw new Error(`NotFoundError: ${name}`)
        files.set(name, new Uint8Array(0))
      }
      return fileHandleFor(files, name)
    },
    async removeEntry(_name: string) { /* best-effort cleanup */ },
    async *[Symbol.asyncIterator]() { /* no stale dirs */ },
  }
}

function stubOpfs(filesByDir: Record<string, Files>) {
  const root = {
    async getDirectoryHandle(name: string, opts?: { create?: boolean }) {
      const existing = filesByDir[name]
      if (existing) return dirHandleFor(existing)
      if (!opts?.create) throw new Error(`NotFoundError: ${name}`)
      filesByDir[name] = new Map()
      return dirHandleFor(filesByDir[name])
    },
    async *[Symbol.asyncIterator]() { /* no stale dirs */ },
  }
  vi.stubGlobal('navigator', { storage: { getDirectory: async () => root, persisted: async () => true, persist: async () => true } })
}

function stubFetchWith(
  manifest: Uint8Array<ArrayBuffer>,
  shard: Uint8Array<ArrayBuffer>,
  opts: { shardBodyBytes?: number; shardStatus?: number } = {},
) {
  const calls: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      calls.push(url)
      if (url.startsWith('/local-weights/')) return new Response(null, { status: 404 })
      if (url.endsWith('ndarray-cache.json')) {
        return new Response(manifest, { status: 200, headers: { 'content-length': String(manifest.byteLength) } })
      }
      if (url.endsWith(SHARD)) {
        if (opts.shardStatus && opts.shardStatus !== 200) return new Response(null, { status: opts.shardStatus })
        const body = opts.shardBodyBytes != null ? shard.slice(0, opts.shardBodyBytes) : shard
        // content-length advertises the FULL shard even when body is short: this
        // is the "rejected truncated network source" control (fetchBufWithRetry
        // must not accept it as complete).
        return new Response(body, { status: 200, headers: { 'content-length': String(shard.byteLength) } })
      }
      return new Response(null, { status: 404 })
    }),
  )
  return calls
}

const hfShardCalls = (calls: string[]) => calls.filter((u) => u.startsWith(HF_PREFIX) && u.endsWith(SHARD))
const mirrorShardCalls = (calls: string[]) => calls.filter((u) => u.startsWith('/local-weights/') && u.endsWith(SHARD))
const hfManifestCalls = (calls: string[]) => calls.filter((u) => u.startsWith(HF_PREFIX) && u.endsWith('ndarray-cache.json'))

describe('MLC loadWeights repairs torn OPFS shard cache', () => {
  beforeEach(() => {
    vi.stubGlobal('GPUBufferUsage', { STORAGE: 0x80, COPY_SRC: 0x4, COPY_DST: 0x8 })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('refetches once when a cached OPFS shard is truncated, then loads', { timeout: 20000 }, async () => {
    const { manifest, shard, total } = validManifest()
    const dir = opfsDirFor(testSpec)
    const files: Files = new Map([
      [opfsKey(SHARD), shard.slice(0, 10)], // torn local shard (right name, short)
    ])
    stubOpfs({ [dir]: files })
    const calls = stubFetchWith(manifest, shard)
    const { device } = fakeDevice()

    const loaded = await loadWeights(device, undefined, undefined, testSpec)

    expect(hfShardCalls(calls), 'torn OPFS shard must be refetched once from network').toHaveLength(1)
    expect(mirrorShardCalls(calls).length).toBeLessThanOrEqual(1)
    expect(loaded.layers).toHaveLength(1)
    // The torn entry was overwritten with the full shard.
    expect(files.get(opfsKey(SHARD))?.byteLength).toBe(total)
  })

  it('uses a complete cached OPFS shard with zero network shard fetches (control)', { timeout: 20000 }, async () => {
    const { manifest, shard, total } = validManifest()
    const dir = opfsDirFor(testSpec)
    const files: Files = new Map([
      [opfsKey(SHARD), shard.slice()],
      ['ndarray-cache.json', manifest.slice()],
    ])
    stubOpfs({ [dir]: files })
    const calls = stubFetchWith(manifest, shard)
    const { device } = fakeDevice()

    const loaded = await loadWeights(device, undefined, undefined, testSpec)

    expect(hfShardCalls(calls), 'complete OPFS shard needs no network fetch').toHaveLength(0)
    expect(hfManifestCalls(calls), 'complete OPFS manifest needs no network fetch').toHaveLength(0)
    // Mirror may be probed (404) before OPFS hit in dev mode; no HF fetch means no download.
    expect(loaded.layers).toHaveLength(1)
    expect(files.get(opfsKey(SHARD))?.byteLength).toBe(total)
  })

  it('fetches from network when OPFS is absent (control)', { timeout: 20000 }, async () => {
    const { manifest, shard } = validManifest()
    // No navigator.storage stub => openOPFS returns null (absent).
    const calls = stubFetchWith(manifest, shard)
    const { device } = fakeDevice()

    const loaded = await loadWeights(device, undefined, undefined, testSpec)

    expect(hfShardCalls(calls)).toHaveLength(1)
    expect(loaded.layers).toHaveLength(1)
  })

  it('refetches when Cache API holds a truncated shard (fallback control)', { timeout: 20000 }, async () => {
    const { manifest, shard, total } = validManifest()
    // OPFS absent; Cache API returns a truncated shard body.
    const truncated = shard.slice(0, 10)
    const cacheStore = {
      async match(url: string) {
        if (String(url).endsWith(SHARD)) {
          return new Response(truncated, { status: 200, headers: { 'content-length': String(truncated.byteLength) } })
        }
        return undefined
      },
    }
    vi.stubGlobal('caches', { keys: async () => ['test-cache'], open: async () => cacheStore })
    const calls = stubFetchWith(manifest, shard)
    const { device } = fakeDevice()

    const loaded = await loadWeights(device, undefined, undefined, testSpec)

    expect(hfShardCalls(calls), 'truncated Cache API entry must not be trusted').toHaveLength(1)
    expect(loaded.layers).toHaveLength(1)
    expect(total).toBeGreaterThan(10)
  })

  it('rejects a truncated network shard source (control; no silent acceptance)', { timeout: 90000 }, async () => {
    const { manifest, shard } = validManifest()
    // No OPFS, no Cache API; network serves a body shorter than content-length.
    const calls = stubFetchWith(manifest, shard, { shardBodyBytes: 10 })
    const { device } = fakeDevice()

    const error = await loadWeights(device, undefined, undefined, testSpec).then(
      () => null,
      (e: unknown) => e,
    )

    expect(error, 'truncated network source must not load').toBeInstanceOf(Error)
    // fetchBufWithRetry retries on truncation; it must not succeed.
    expect(hfShardCalls(calls).length).toBeGreaterThan(0)
  })
})
