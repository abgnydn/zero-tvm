import test from 'node:test'
import assert from 'node:assert/strict'
import { allocateStageCache } from '../src/cache.mjs'

test('allocates cache metadata for the stage', () => {
  const spec = { layers: 40, slots: 8 }
  const cache = allocateStageCache(spec, { start: 0, end: 40 })
  assert.equal(cache.meta.layers.length, 40)
})
