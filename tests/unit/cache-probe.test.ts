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
import { LLAMA_3_2_1B_INSTRUCT_4BIT } from '../../src/compiler/model-spec.ts'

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
