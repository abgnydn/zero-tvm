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

function fakeOpfs(files: string[]) {
  const set = new Set(files)
  const dir = {
    async getFileHandle(name: string) {
      if (!set.has(name)) throw new Error('missing ' + name)
      return { async getFile() { return { async text() { return '{}' }, async arrayBuffer() { return new ArrayBuffer(0) } } } }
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

  it('returns true only when every plan is cached', async () => {
    vi.stubGlobal('navigator', fakeOpfs(keys))
    expect(await isModelCached(spec)).toBe(true)
  })
})
