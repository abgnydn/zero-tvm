/**
 * UNIT TESTS — isModelCached MLX completeness.
 *
 * MLX plans are downloaded sequentially but cache writes are fire-and-forget,
 * so "last plan exists" does NOT prove earlier plans exist. Reporting cached on
 * a partial OPFS directory skips the download gate and then triggers range
 * fetches / rebuilds unexpectedly.
 */

import { afterEach, describe, expect, it, vi } from 'vitest'
import { isModelCached } from '../../src/zero-tvm/cache-probe.ts'
import { planModel, planKey } from '../../src/zero-tvm/weight-loader-mlx.ts'
import { opfsKey } from '../../src/zero-tvm/weight-loader.ts'
import { LLAMA_3_2_1B_INSTRUCT_4BIT, PHI3 } from '../../src/compiler/model-spec.ts'

function fakeOpfs(entries: Array<string | { name: string; size: number }>) {
  const map = new Map(entries.map((e) => typeof e === 'string' ? [e, 1] : [e.name, e.size]))
  const dir = {
    async getFileHandle(name: string) {
      if (!map.has(name)) throw new Error('missing ' + name)
      const size = map.get(name) ?? 1
      return { async getFile() { return { size, async text() { return '{}' }, async arrayBuffer() { return new ArrayBuffer(size) } } } }
    },
  }
  return {
    storage: { async getDirectory() { return { async getDirectoryHandle() { return dir } } } },
  }
}

describe('isModelCached (MLX)', () => {
  const spec = LLAMA_3_2_1B_INSTRUCT_4BIT
  const plans = planModel(spec)
  const keys = plans.map(({ plan, layer }) => planKey(plan, layer))

  afterEach(() => { vi.unstubAllGlobals() })

  it('returns false when only the last plan is cached (incomplete download)', async () => {
    vi.stubGlobal('navigator', fakeOpfs([keys[keys.length - 1]]))
    expect(await isModelCached(spec)).toBe(false)
  })

  it('returns false when one middle plan is missing', async () => {
    const partial = keys.filter((_, i) => i !== Math.floor(keys.length / 2))
    vi.stubGlobal('navigator', fakeOpfs(partial))
    expect(await isModelCached(spec)).toBe(false)
  })

  it('returns false when a plan exists but is a 0-byte torn write', async () => {
    const entries = keys.map((name, i) => ({ name, size: i === 0 ? 0 : 1 }))
    vi.stubGlobal('navigator', fakeOpfs(entries))
    expect(await isModelCached(spec)).toBe(false)
  })

  it('returns true only when every plan is cached', async () => {
    vi.stubGlobal('navigator', fakeOpfs(keys))
    expect(await isModelCached(spec)).toBe(true)
  })
})

describe('isModelCached (MLC)', () => {
  const spec = PHI3
  const manifestName = spec.manifestName ?? 'ndarray-cache.json'
  const shards = ['params_shard_1.bin', 'params_shard_2.bin']
  const manifest = JSON.stringify({ records: shards.map((dataPath) => ({ dataPath })) })
  const baseEntries = [
    { name: manifestName, size: manifest.length, text: manifest },
    ...shards.map((s) => ({ name: opfsKey(s), size: 100 })),
  ]

  function fakeMlcOpfs(entries: Array<{ name: string; size: number; text?: string }>) {
    const map = new Map(entries.map((e) => [e.name, e]))
    const dir = {
      async getFileHandle(name: string) {
        const e = map.get(name)
        if (!e) throw new Error('missing ' + name)
        return { async getFile() { return { size: e.size, async text() { return e.text ?? '{}' }, async arrayBuffer() { return new ArrayBuffer(e.size) } } } }
      },
    }
    return { storage: { async getDirectory() { return { async getDirectoryHandle() { return dir } } } } }
  }

  afterEach(() => { vi.unstubAllGlobals() })

  it('returns false when a shard exists but is 0-byte (torn write)', async () => {
    const entries = baseEntries.map((e) => e.name === opfsKey(shards[0]) ? { ...e, size: 0 } : e)
    vi.stubGlobal('navigator', fakeMlcOpfs(entries))
    expect(await isModelCached(spec)).toBe(false)
  })

  it('returns true when manifest and all shards are present', async () => {
    vi.stubGlobal('navigator', fakeMlcOpfs(baseEntries))
    expect(await isModelCached(spec)).toBe(true)
  })

  it('returns false when a shard is non-zero but truncated below manifest range (torn write)', async () => {
    // Realistic manifest: two records in shard 1 spanning 0..200, shard 2 spanning 0..100.
    const sizedManifest = JSON.stringify({
      records: [
        { dataPath: shards[0], byteOffset: 0, nbytes: 120 },
        { dataPath: shards[0], byteOffset: 120, nbytes: 80 },
        { dataPath: shards[1], byteOffset: 0, nbytes: 100 },
      ],
    })
    const entries = [
      { name: manifestName, size: sizedManifest.length, text: sizedManifest },
      { name: opfsKey(shards[0]), size: 150 }, // non-zero but short of required 200
      { name: opfsKey(shards[1]), size: 100 },
    ]
    vi.stubGlobal('navigator', fakeMlcOpfs(entries))
    expect(await isModelCached(spec)).toBe(false)
  })

  it('returns true when shard sizes meet manifest record ranges', async () => {
    const sizedManifest = JSON.stringify({
      records: [
        { dataPath: shards[0], byteOffset: 0, nbytes: 120 },
        { dataPath: shards[0], byteOffset: 120, nbytes: 80 },
        { dataPath: shards[1], byteOffset: 0, nbytes: 100 },
      ],
    })
    const entries = [
      { name: manifestName, size: sizedManifest.length, text: sizedManifest },
      { name: opfsKey(shards[0]), size: 200 },
      { name: opfsKey(shards[1]), size: 100 },
    ]
    vi.stubGlobal('navigator', fakeMlcOpfs(entries))
    expect(await isModelCached(spec)).toBe(true)
  })
})
