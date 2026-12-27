/**
 * ZTVM-038 — storage-binding limit preflight on the REAL `loadWeights`.
 *
 * A record whose upload bytes exceed `device.limits.maxStorageBufferBindingSize`
 * is a DETERMINISTIC failure — nothing about a retry can change it. Before the
 * fix the check lived in `uploadRecord`, only AFTER the whole shard was
 * downloaded, so `mapLimited({ retries: 1 })` re-downloaded the shard before
 * failing again, and the outer catch wrapped the error in OPFS/ad-blocker
 * advice that cannot help, plus an impossible "request a higher requiredLimits"
 * remedy (loading-ui already requests the adapter maximum).
 *
 * Red on the unfixed loader: the shard crosses the wire twice and the message
 * carries the wrapper/impossible advice. Green: zero shard requests, an
 * actionable error, and a manifest whose biggest record sits EXACTLY at the
 * limit still loads (allocation `max(uploadBytes, 4)`, bf16→f32 packing
 * doubling the written bytes, raw records uploaded as-is).
 *
 * No GPU, no network, no weights: fetch is scripted and the device is fake.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { loadWeights } from '../../src/zero-tvm/weight-loader.ts'
import type { ModelSpec } from '../../src/compiler/model-spec.js'

const LIMIT = 1024
const SHARD = 'shard-limit.bin'
const HF_PREFIX = 'https://huggingface.co/test/limit-test/resolve/main/'

/** 1-layer pure-attention spec: only the fields loadWeights actually reads. */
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
  const writes: Array<{ label: string | undefined; bytes: number }> = []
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
        writes.push({ label: buf.label, bytes: data.byteLength })
      },
      submit(_list: unknown[]) {},
    },
  }
  return { device: device as unknown as GPUDevice, creates, writes }
}

function stubFetch(manifest: Uint8Array<ArrayBuffer>, shard: Uint8Array<ArrayBuffer>) {
  const calls: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      calls.push(url)
      if (url.startsWith('/local-weights/')) return new Response(null, { status: 404 })
      if (url.endsWith('ndarray-cache.json')) {
        return new Response(manifest, {
          status: 200,
          headers: { 'content-length': String(manifest.byteLength) },
        })
      }
      if (url.endsWith(SHARD)) {
        return new Response(shard, {
          status: 200,
          headers: { 'content-length': String(shard.byteLength) },
        })
      }
      return new Response(null, { status: 404 })
    }),
  )
  return calls
}
const hfShardCalls = (calls: string[]) =>
  calls.filter((u) => u.startsWith(HF_PREFIX) && u.endsWith(SHARD))
const mirrorShardCalls = (calls: string[]) =>
  calls.filter((u) => u.startsWith('/local-weights/') && u.endsWith(SHARD))

// Over the limit by ONE byte: float32/f32-to-bf16 nbytes 513 → 1026 > 1024.
const overEmbed = {
  name: 'model.embed_tokens.weight',
  shape: [1, 513],
  dtype: 'float32',
  format: 'f32-to-bf16',
  dataPath: SHARD,
  byteOffset: 0,
  nbytes: 513,
}
const smallLayer = {
  name: 'l0.qkv.weight',
  shape: [8, 8],
  dtype: 'float16',
  format: 'float16',
  dataPath: SHARD,
  byteOffset: 600,
  nbytes: 64,
}
const redManifest = enc({
  records: [
    overEmbed,
    { dataPath: SHARD, format: 'float16', byteOffset: 0, nbytes: 0, records: [smallLayer] },
  ],
})

/** Every record a 1-layer pure-attention load resolves through `find()`.
 *  The embed record sits EXACTLY at the limit: nbytes 512 → 512*2 = 1024. */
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
    if (off % 2 !== 0) off++ // Uint16Array views need even offsets
    const rec = { name, shape: [1, nbytes], dtype, format, dataPath: SHARD, byteOffset: off, nbytes }
    off += nbytes
    // First seven flat, the rest in one nested shard group: both manifest
    // shapes must group into the SAME single shard.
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

describe('loadWeights storage-binding preflight (ZTVM-038)', () => {
  beforeEach(() => {
    // uploadRecord's usage() reads this WebGPU IDL global lazily.
    vi.stubGlobal('GPUBufferUsage', { STORAGE: 0x80, COPY_SRC: 0x4, COPY_DST: 0x8 })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it(
    'rejects an over-limit record before any shard request (no download, no retry)',
    { timeout: 20000 },
    async () => {
      const calls = stubFetch(redManifest, shardBytes(1024))
      const { device, creates } = fakeDevice()
      const error = await loadWeights(device, undefined, undefined, testSpec).then(
        () => null,
        (e: unknown) => e,
      )
      expect(error, 'loadWeights must reject an over-limit record').toBeInstanceOf(Error)
      // Desired: the deterministic verdict comes from the manifest alone —
      // fetchShard is never called for the shard, so neither the mirror probe
      // nor the HF download (nor mapLimited's retry of either) can happen.
      expect(hfShardCalls(calls)).toEqual([])
      expect(mirrorShardCalls(calls)).toEqual([])
      expect(creates, 'nothing may be uploaded for a rejected load').toEqual([])
    },
  )

  it(
    'names the record, the needed bytes and the limit — with no misleading advice',
    { timeout: 20000 },
    async () => {
      const calls = stubFetch(redManifest, shardBytes(1024))
      const { device } = fakeDevice()
      const error = await loadWeights(device, undefined, undefined, testSpec).then(
        () => null,
        (e: unknown) => e,
      )
      expect(error).toBeInstanceOf(Error)
      const msg = (error as Error).message
      expect(msg).toContain('model.embed_tokens.weight')
      expect(msg).toContain('1026') // bytes the record needs (513 stored bf16 × 2)
      expect(msg).toContain('1024') // the effective device limit
      // The three things the old message got wrong:
      expect(msg).not.toContain('Request a higher requiredLimits') // impossible: loading-ui already asks for the adapter max
      expect(msg).not.toContain('safely cached') // 0 shards were fetched — nothing is cached by this failure
      expect(msg).not.toContain('ad/privacy blocker') // irrelevant to a deterministic limit
      expect(calls.length).toBeGreaterThan(0) // (manifest itself was fetched — sanity)
    },
  )

  it(
    'still loads a manifest whose biggest record sits exactly at the limit',
    { timeout: 20000 },
    async () => {
      const { manifest, shard } = validManifest()
      const calls = stubFetch(manifest, shard)
      const { device, creates, writes } = fakeDevice()
      const loaded = await loadWeights(device, undefined, undefined, testSpec)
      // Exactly one shard download — no retry, no double-serve.
      expect(hfShardCalls(calls)).toHaveLength(1)
      expect(mirrorShardCalls(calls).length).toBeLessThanOrEqual(1)
      expect(loaded.layers).toHaveLength(1)
      expect(loaded.embdWeights).toBeDefined()
      expect(loaded.lmHeadWeights).toBeDefined()
      // Allocation: createBuffer size is max(uploadBytes, 4) per record —
      // the embed record is AT the limit (allowed: the predicate is strict >).
      const sizes = new Map(creates.map((c) => [c.label, c.size]))
      expect(sizes.get('model.embed_tokens.weight')).toBe(LIMIT)
      expect(sizes.get('l0.qkv.weight')).toBe(64)
      expect(creates).toHaveLength(15)
      // Packing: the f32-to-bf16 record uploads nbytes×2 (bf16 → real f32);
      // raw float16 records upload their bytes as-is.
      const written = new Map(writes.map((w) => [w.label, w.bytes]))
      expect(written.get('model.embed_tokens.weight')).toBe(LIMIT) // 512 stored → 1024 f32
      expect(written.get('l0.qkv.weight')).toBe(64)
      expect(writes).toHaveLength(15)
    },
  )
})
